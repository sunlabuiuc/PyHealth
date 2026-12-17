"""Trains and tests PyHealth models on benchmark tasks, from config dicts.

:class:`ModelBenchmark` takes an environment dict (``env.yaml``: device and
paths) and one dict per task (``<task>.yaml``: task, dataset, split, training
and models). Each ``(task id, model id, version)`` is one evaluation that
trains and tests the model on every split seed; its saved result is reused
until the model's ``version`` (its code's commit SHA) or effective evaluation
configuration changes.
"""

import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any, override

from ._serialization import _resolve
from .base import Benchmark, Evaluation, Result
from .uncertainty import (
    RESAMPLING_UNITS,
    SUPPORTED_UNCERTAINTY_MODES,
    _is_valid_scalar_id,
    evaluate_prediction_uncertainty,
)

RESULT_SCHEMA_VERSION = 3
DEFAULT_BOOTSTRAP_SAMPLES = 1000
DEFAULT_BOOTSTRAP_ALPHA = 0.05
DEFAULT_RESAMPLING_UNIT = "patient"
_MAX_SEED = 2**32 - 1
_ALLOWED_PUBLIC_TOP_KEYS = frozenset({"version", "metrics", "metadata"})
_ALLOWED_METRIC_KEYS = frozenset({"mean", "std"})
_ALLOWED_SEED_ENTRY_KEYS = frozenset({"metrics", "bootstrap_ci", "bootstrap_status"})
_ALLOWED_CI_FLOAT_KEYS = frozenset({"estimate", "lower", "upper", "alpha"})
_ALLOWED_CI_INT_KEYS = frozenset({"n_boot", "n_skipped", "n_nonfinite", "n_clusters"})
_ALLOWED_CI_STR_KEYS = frozenset({"resampling_unit"})
_ALLOWED_CI_KEYS = _ALLOWED_CI_FLOAT_KEYS | _ALLOWED_CI_INT_KEYS | _ALLOWED_CI_STR_KEYS
_ALLOWED_BOOTSTRAP_STATUSES = frozenset(
    {
        "computed",
        "disabled",
        "unsupported_mode",
        "missing_patient_id",
        "legacy_override",
        "insufficient_clusters",
    }
)
_FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "error",
        "patient_id",
        "patient_ids",
        "subject_id",
        "subject_ids",
        "y_true",
        "y_prob",
        "y_pred",
        "predictions",
        "per_patient",
        "indices",
        "draws",
    }
)

logger = logging.getLogger(__name__)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Merges ``override`` over ``base``, recursing into nested mappings.

    Examples:
        >>> deep_merge({"a": 1, "o": {"lr": 1, "wd": 0}}, {"o": {"lr": 2}})
        {'a': 1, 'o': {'lr': 2, 'wd': 0}}
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            value = deep_merge(merged[key], value)
        merged[key] = value
    return merged


def summarize(runs: Sequence[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Mean and population std of each metric over its finite values.

    Examples:
        >>> summarize([{"auc": 0.8}, {"auc": 0.6}, {"auc": float("nan")}])
        {'auc': {'mean': 0.7, 'std': 0.1}}
    """
    summary = {}
    for name in sorted({name for run in runs for name in run}):
        values = [v for run in runs if math.isfinite(v := run.get(name, math.nan))]
        if values:
            mean = sum(values) / len(values)
            std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
            summary[name] = {"mean": round(mean, 10), "std": round(std, 10)}
    return summary


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant: {token!r}.")


def _read_json_strict(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject_json_constant)


def _is_finite_number(val: Any) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, Real)
        and math.isfinite(float(val))
    )


def _is_strict_scalar(val: Any) -> bool:
    if val is None or isinstance(val, (bool, int, str)):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _validate_scalar_mapping(obj: Any, path: str) -> None:
    if not isinstance(obj, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(obj).__name__}.")
    for key, value in obj.items():
        if not isinstance(key, str):
            raise TypeError(f"Non-string key at {path}: {key!r}.")
        if key in _FORBIDDEN_PUBLIC_KEYS:
            raise ValueError(
                f"Forbidden private/debug key {key!r} at {path} cannot be "
                "stored in public result.json."
            )
        if not _is_strict_scalar(value):
            raise ValueError(
                f"{path}.{key} must be a finite scalar value, got {value!r}."
            )


def _validate_public_metrics(metrics: Any, path: str = "root.metrics") -> None:
    if not isinstance(metrics, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(metrics).__name__}.")
    for name, entry in metrics.items():
        if not isinstance(name, str):
            raise TypeError(f"Non-string metric key at {path}: {name!r}.")
        if name in _FORBIDDEN_PUBLIC_KEYS:
            raise ValueError(f"Forbidden metric key {name!r} at {path}.")
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"{path}.{name} must be a {{mean, std}} mapping, got {entry!r}."
            )
        if set(entry.keys()) != _ALLOWED_METRIC_KEYS:
            raise ValueError(
                f"{path}.{name} must contain exact keys {sorted(_ALLOWED_METRIC_KEYS)}, "
                f"got {sorted(entry.keys())}."
            )
        for stat in ("mean", "std"):
            if not _is_finite_number(entry[stat]):
                raise ValueError(
                    f"{path}.{name}.{stat} must be a finite number, got {entry[stat]!r}."
                )


def _validate_public_ci_entry(ci: Any, path: str) -> None:
    if not isinstance(ci, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(ci).__name__}.")
    extra = set(ci.keys()) - _ALLOWED_CI_KEYS
    if extra:
        raise ValueError(f"Unexpected CI keys at {path}: {sorted(extra)}.")
    for key, value in ci.items():
        if key in _ALLOWED_CI_FLOAT_KEYS:
            if value is not None and not _is_finite_number(value):
                raise ValueError(
                    f"{path}.{key} must be a finite float or None, got {value!r}."
                )
        elif key in _ALLOWED_CI_INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{path}.{key} must be a non-negative integer, got {value!r}."
                )
        elif key in _ALLOWED_CI_STR_KEYS and (
            not isinstance(value, str) or value not in RESAMPLING_UNITS
        ):
            raise ValueError(
                f"{path}.{key} must be a valid resampling unit, got {value!r}."
            )


def _validate_public_seeds(seeds: Any, path: str = "root.metadata.seeds") -> None:
    if not isinstance(seeds, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(seeds).__name__}.")
    for seed_key, entry in seeds.items():
        if not isinstance(seed_key, str):
            raise TypeError(f"Non-string seed key at {path}: {seed_key!r}.")
        if not isinstance(entry, Mapping):
            raise TypeError(
                f"{path}.{seed_key} must be a mapping, got {type(entry).__name__}."
            )
        extra = set(entry.keys()) - _ALLOWED_SEED_ENTRY_KEYS
        if extra:
            raise ValueError(
                f"Unexpected seed metadata keys at {path}.{seed_key}: {sorted(extra)}."
            )
        if "metrics" in entry:
            seed_metrics = entry["metrics"]
            if not isinstance(seed_metrics, Mapping):
                raise TypeError(f"{path}.{seed_key}.metrics must be a mapping.")
            for m_name, m_val in seed_metrics.items():
                if not isinstance(m_name, str) or m_name in _FORBIDDEN_PUBLIC_KEYS:
                    raise ValueError(
                        f"Invalid seed metric key {m_name!r} at {path}.{seed_key}.metrics."
                    )
                if m_val is not None and not _is_finite_number(m_val):
                    raise ValueError(
                        f"{path}.{seed_key}.metrics.{m_name} must be finite or None, "
                        f"got {m_val!r}."
                    )
        if "bootstrap_ci" in entry:
            seed_cis = entry["bootstrap_ci"]
            if not isinstance(seed_cis, Mapping):
                raise TypeError(f"{path}.{seed_key}.bootstrap_ci must be a mapping.")
            for m_name, ci_val in seed_cis.items():
                if not isinstance(m_name, str) or m_name in _FORBIDDEN_PUBLIC_KEYS:
                    raise ValueError(
                        f"Invalid CI metric key {m_name!r} at "
                        f"{path}.{seed_key}.bootstrap_ci."
                    )
                _validate_public_ci_entry(
                    ci_val, f"{path}.{seed_key}.bootstrap_ci.{m_name}"
                )
        if "bootstrap_status" in entry:
            status = entry["bootstrap_status"]
            if not isinstance(status, str) or status not in _ALLOWED_BOOTSTRAP_STATUSES:
                raise ValueError(
                    f"Invalid bootstrap_status {status!r} at {path}.{seed_key}."
                )


def _validate_public_metadata(metadata: Any, path: str = "root.metadata") -> None:
    if not isinstance(metadata, Mapping):
        raise TypeError(f"{path} must be a mapping, got {type(metadata).__name__}.")
    for key, value in metadata.items():
        if not isinstance(key, str):
            raise TypeError(f"Non-string metadata key at {path}: {key!r}.")
        if key in _FORBIDDEN_PUBLIC_KEYS:
            raise ValueError(
                f"Forbidden private/debug key {key!r} at {path} cannot be "
                "written to public result.json."
            )
        if key == "seeds":
            _validate_public_seeds(value, f"{path}.seeds")
        elif key in ("evaluation_config", "selected_config"):
            _validate_scalar_mapping(value, f"{path}.{key}")
        elif value is None or isinstance(value, (bool, int)) or _is_finite_number(value):
            continue
        else:
            raise ValueError(
                f"Unwhitelisted public metadata key {key!r} with non-scalar/string "
                f"value type {type(value).__name__} at {path}."
            )


def _config_fingerprint(
    task: Mapping[str, Any], model: Mapping[str, Any]
) -> str:
    """One-way SHA-256 hash of effective task, split, training and model config.

    Never emits raw parameter values (such as ``GoldTestSplit.gold_subjects``)
    into public ``result.json``, while still invalidating stale caches when any
    non-versioned setting changes.
    """
    task_cfg = task.get("task", {})
    split_cfg = task["split"]
    split_params = {
        k: v for k, v in split_cfg.get("params", {}).items() if k != "seeds"
    }
    training = deep_merge(task.get("training", {}), model.get("training", {}))
    payload = {
        "task_target": str(task_cfg.get("target", "")),
        "task_params": task_cfg.get("params", {}),
        "split_target": str(split_cfg.get("target", "")),
        "split_params": split_params,
        "training": training,
        "model_target": str(model.get("target", "")),
        "model_params": model.get("params", {}),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_seed_consistency(
    metadata: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    """Verify per-seed entries match expected seeds and CI count invariants."""
    seeds = metadata.get("seeds")
    if not isinstance(seeds, Mapping):
        raise TypeError("Current result.json metadata must include a 'seeds' mapping.")
    expected_seeds = {s for s in str(expected.get("seeds", "")).split(",") if s}
    if set(seeds.keys()) != expected_seeds:
        raise ValueError(
            f"Cached seeds {sorted(seeds.keys())} do not match expected "
            f"{sorted(expected_seeds)}."
        )
    req_boot = expected.get("requested_n_boot")
    for seed_key, entry in seeds.items():
        if not isinstance(entry, Mapping):
            raise TypeError(f"Seed entry {seed_key!r} must be a mapping.")
        status = entry.get("bootstrap_status")
        seed_cis = entry.get("bootstrap_ci")
        if status == "computed" and (not isinstance(seed_cis, Mapping) or not seed_cis):
            raise ValueError(
                f"Seed {seed_key!r} marked bootstrap_status='computed' but lacks bootstrap_ci."
            )
        if not isinstance(seed_cis, Mapping):
            continue
        seed_metrics = entry.get("metrics") if isinstance(entry.get("metrics"), Mapping) else {}
        for m_name, ci in seed_cis.items():
            lo, hi = ci.get("lower"), ci.get("upper")
            if lo is not None and hi is not None and float(lo) > float(hi):
                raise ValueError(
                    f"Seed {seed_key!r} CI for {m_name!r} has lower > upper ({lo} > {hi})."
                )
            if (
                req_boot is not None
                and "n_boot" in ci
                and "n_skipped" in ci
                and int(ci["n_boot"]) + int(ci["n_skipped"]) != int(req_boot)
            ):
                raise ValueError(
                    f"Seed {seed_key!r} CI for {m_name!r} has "
                    f"n_boot + n_skipped != requested_n_boot."
                )
            if (
                "n_nonfinite" in ci
                and "n_skipped" in ci
                and int(ci["n_nonfinite"]) > int(ci["n_skipped"])
            ):
                raise ValueError(
                    f"Seed {seed_key!r} CI for {m_name!r} has n_nonfinite > n_skipped."
                )
            if m_name in seed_metrics and "estimate" in ci:
                pt = seed_metrics[m_name]
                est = ci["estimate"]
                if (pt is None) != (est is None):
                    raise ValueError(
                        f"Seed {seed_key!r} CI estimate mismatch for {m_name!r}."
                    )
                if pt is not None and not math.isclose(
                    float(pt), float(est), rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"Seed {seed_key!r} CI estimate {est} != point metric {pt}."
                    )


def _validate_public_result(data: Any) -> None:
    """Enforce strict public schema whitelist on ``result.json`` payloads."""
    if not isinstance(data, Mapping):
        raise TypeError(f"Public result must be a mapping, got {type(data).__name__}.")
    extra = set(data.keys()) - _ALLOWED_PUBLIC_TOP_KEYS
    if extra:
        raise ValueError(f"Unexpected top-level result.json keys: {sorted(extra)}.")
    if "version" not in data or not isinstance(data["version"], str):
        raise ValueError("result.json must include string 'version'.")
    _validate_public_metrics(data.get("metrics"))
    _validate_public_metadata(data.get("metadata"))


def _validate_public_payload(obj: Any, path: str = "root") -> None:
    """Reject forbidden keys, non-finite numbers and non-JSON-safe objects."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}.")
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"Non-string JSON key at {path}: {key!r}.")
            if key in _FORBIDDEN_PUBLIC_KEYS:
                raise ValueError(
                    f"Forbidden private/debug key {key!r} at {path} cannot be "
                    "written to public result.json."
                )
            _validate_public_payload(value, f"{path}.{key}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _validate_public_payload(item, f"{path}[{idx}]")
        return
    raise ValueError(
        f"Unsupported non-JSON value type {type(obj).__name__} at {path}."
    )


def _write_json_atomic(path: Path, data: Any) -> None:
    """Writes strict JSON atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)  # mkstemp makes it 0600
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _write_json(path: Path, data: Any) -> None:
    """Writes validated strict JSON atomically (temporary file, then rename)."""
    _validate_public_payload(data)
    _write_json_atomic(path, data)


def _write_public_result(path: Path, data: Mapping[str, Any]) -> None:
    """Validates against the public result.json whitelist and writes atomically."""
    _validate_public_result(data)
    _write_json_atomic(path, data)


def _replace_directory(staging_dir: Path, target_dir: Path) -> None:
    """Atomically swaps ``staging_dir`` into ``target_dir`` with rollback."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        os.rename(staging_dir, target_dir)
        return

    backup_dir = Path(
        tempfile.mkdtemp(prefix=f".{target_dir.name}.backup.", dir=target_dir.parent)
    )
    backup_dir.rmdir()
    os.rename(target_dir, backup_dir)
    try:
        os.rename(staging_dir, target_dir)
    except BaseException:
        with contextlib.suppress(OSError):
            if not target_dir.exists() and backup_dir.exists():
                os.rename(backup_dir, target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _validate_seeds(raw_seeds: Any) -> list[int]:
    if isinstance(raw_seeds, (str, bytes)) or not isinstance(raw_seeds, Sequence):
        raise TypeError(f"split.params.seeds must be a sequence, got {raw_seeds!r}.")
    seeds: list[int] = []
    seen: set[int] = set()
    for raw in raw_seeds:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"Each seed must be an integer, got {raw!r}.")
        if not 0 <= raw <= _MAX_SEED:
            raise ValueError(
                f"Seed {raw} out of valid range [0, {_MAX_SEED}] for RNG seeding."
            )
        if raw in seen:
            raise ValueError(f"Duplicate seed {raw} in split.params.seeds.")
        seen.add(raw)
        seeds.append(raw)
    if not seeds:
        raise ValueError("split.params.seeds must be non-empty.")
    return seeds


def _parse_bootstrap_config(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    boot_cfg = evaluation.get("bootstrap", {})
    if not isinstance(boot_cfg, Mapping):
        raise TypeError(
            f"evaluation.bootstrap must be a mapping, got {type(boot_cfg).__name__}."
        )
    enabled = boot_cfg.get("enabled", True)
    if not isinstance(enabled, bool):
        raise TypeError(
            f"evaluation.bootstrap.enabled must be a bool, got {enabled!r}."
        )
    if not enabled:
        return {
            "enabled": False,
            "n_boot": None,
            "alpha": None,
            "resampling_unit": None,
        }
    n_boot = boot_cfg.get("n_boot", DEFAULT_BOOTSTRAP_SAMPLES)
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot <= 0:
        raise ValueError(
            f"evaluation.bootstrap.n_boot must be a positive integer, got {n_boot!r}."
        )
    alpha = boot_cfg.get("alpha", DEFAULT_BOOTSTRAP_ALPHA)
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(
            f"evaluation.bootstrap.alpha must be a finite real in (0, 1), got {alpha!r}."
        )
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not 0.0 < alpha_f < 1.0:
        raise ValueError(
            f"evaluation.bootstrap.alpha must be in (0, 1), got {alpha!r}."
        )
    unit = boot_cfg.get("resampling_unit", DEFAULT_RESAMPLING_UNIT)
    if not isinstance(unit, str) or unit not in RESAMPLING_UNITS:
        raise ValueError(
            f"evaluation.bootstrap.resampling_unit must be one of "
            f"{sorted(RESAMPLING_UNITS)}, got {unit!r}."
        )
    return {
        "enabled": True,
        "n_boot": n_boot,
        "alpha": alpha_f,
        "resampling_unit": unit,
    }


def _wrap_optional_patient_id_collate(
    base_collate: Callable[[list[Any]], Any],
) -> Callable[[list[Any]], Any]:
    """Normalize partially present ``patient_id`` keys before calling ``base_collate``."""

    def _collate(batch: list[Any]) -> Any:
        if batch and all(isinstance(sample, Mapping) for sample in batch):
            presence = ["patient_id" in sample for sample in batch]
            if any(presence) and not all(presence):
                batch = [
                    {k: v for k, v in sample.items() if k != "patient_id"}
                    for sample in batch
                ]
        return base_collate(batch)

    return _collate


def _save_processors_and_split(parts: Sequence[Any], seed_dir: Path) -> None:
    """Saves one seed's fitted processors and patient split to ``seed_dir``.

    Writes ``processors.pkl``, a copy of the ``schema.pkl`` that ``set_task``
    caches next to the processed samples (the fitted input and output
    processors and the schemas), and ``split.json``, the sorted patient IDs of
    each part (``train``, ``val``, ``test``).

    TODO: temporary solution until the Trainer saves processors and splits
    with its checkpoints.
    """
    seed_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(parts[0].path) / "schema.pkl", seed_dir / "processors.pkl")
    _write_json_atomic(
        seed_dir / "split.json",
        {
            name: sorted(part.patient_to_index)
            for name, part in zip(("train", "val", "test"), parts)
        },
    )


class ModelBenchmark(Benchmark):
    """One evaluation per ``(task id, model id, version)``, over all seeds.

    Outputs of a pair, in ``<output_dir>[/dev]/<task id>/<model id>/``:
        - ``result.json``: the result of the last run, with its ``version``.
        - ``seed<N>/``: the last run's training log and checkpoints, fitted
          processors (``processors.pkl``) and patient split (``split.json``).

    Re-runs execute in an isolated staging directory and only replace the
    existing output directory once training, validation and strict public
    ``result.json`` serialization succeed; a failed refresh preserves the
    previous successful ``result.json`` and checkpoints.

    A pair is run again when its ``result.json`` is missing, holds another
    ``version``, or was produced under a different effective evaluation
    configuration (evaluator class, split target/params, bootstrap settings,
    seeds or requested metrics). ``cache_dir`` only holds the datasets'
    preprocessing cache, so pairs of the same task share the parsed dataset
    and processed splits.

    A result's ``metrics`` hold each test metric's mean and std over the
    seeds (including calibration metrics ``ECE`` and ``brier`` for binary
    tasks, or ``ECE`` and ``brier_top1`` for multiclass tasks).
    ``metadata["seeds"]`` holds each seed's ``metrics``, ``bootstrap_status``
    and per-seed clustered ``bootstrap_ci``, and
    ``metadata["evaluation_config"]`` records the effective evaluation
    parameters.

    Args:
        env: ``{"compute": {"device"}, "paths": {"input_dir", "cache_dir",
            "output_dir"}, "dev"}``. A relative dataset ``root`` in a task is
            resolved against ``input_dir``; absolute roots and URLs are used
            as given.
        tasks: Task dicts with ``task`` (``id``, ``target``, ``params``,
            ``dataset``), ``split`` (``target``, ``params`` with ``seeds``),
            ``training`` (``batch_size``, ``epochs``, ``metrics``,
            ``optimizer``, ``trainer``: :meth:`~pyhealth.trainer.Trainer.train`
            kwargs), optional ``evaluation`` (``{"bootstrap": {"enabled",
            "n_boot", "alpha", "resampling_unit"}}``) and ``models`` (``id``,
            ``version``, ``target``, ``params``, optional ``training`` /
            ``evaluation`` overrides).

    Examples:
        >>> task = {
        ...     "task": {"id": "mortality"},
        ...     "models": [
        ...         {"id": "rnn", "version": "abc123"},
        ...         {"id": "transformer", "version": "abc123"},
        ...     ],
        ... }
        >>> bench = ModelBenchmark({"compute": {"device": "cpu"}}, [task])
        >>> [ev.params["model_id"] for ev in bench.run_configs]
        ['rnn', 'transformer']
        >>> bench.run_output_dir(next(iter(bench.run_configs)), Path("out"))
        PosixPath('out/mortality/rnn')

        ``bench.run()`` then trains and tests each model on every split seed.
    """

    def __init__(
        self,
        env: Mapping[str, Any],
        tasks: Sequence[Mapping[str, Any]],
    ) -> None:
        self.env, self.tasks = env, tasks
        self.dev = bool(env.get("dev", False))
        self.device = env.get("compute", {}).get("device", "cpu")
        self.run_configs = self.build_run_configs(tasks)

    @staticmethod
    def build_run_configs(
        tasks: Sequence[Mapping[str, Any]],
    ) -> dict[Evaluation, tuple[Mapping[str, Any], Mapping[str, Any]]]:
        """Maps each (task, model) pair's evaluation to its task and model configs.

        An evaluation's params are only the task id, model id and model
        ``version``; the configs it runs with are the dict's values.
        """
        return {
            Evaluation(
                {
                    "task_id": task["task"]["id"],
                    "model_id": model["id"],
                    "version": str(model["version"]),
                }
            ): (task, model)
            for task in tasks
            for model in task["models"]
        }

    def _expected_evaluation_config(
        self, task: Mapping[str, Any], model: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Canonical scalar-valued public summary of effective evaluation settings."""
        training = deep_merge(task.get("training", {}), model.get("training", {}))
        evaluation = deep_merge(
            task.get("evaluation", {}), model.get("evaluation", {})
        )
        boot = _parse_bootstrap_config(evaluation)
        split_cfg = task["split"]
        seeds = _validate_seeds(split_cfg["params"]["seeds"])
        metrics = training.get("metrics")
        metrics_key = None if metrics is None else ",".join(str(m) for m in metrics)
        has_legacy_override = (
            type(self)._train_and_test is not ModelBenchmark._train_and_test
        )
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "evaluator": f"{type(self).__module__}.{type(self).__qualname__}",
            "legacy_train_override": has_legacy_override,
            "split_target": str(split_cfg["target"]),
            "config_hash": _config_fingerprint(task, model),
            "bootstrap_enabled": boot["enabled"],
            "requested_n_boot": boot["n_boot"],
            "alpha": boot["alpha"],
            "resampling_unit": boot["resampling_unit"],
            "metrics": metrics_key,
            "seeds": ",".join(str(s) for s in seeds),
        }

    @property
    @override
    def name(self) -> str:
        return "model"

    def run(self) -> dict[Evaluation, Result]:
        """Evaluates every task and model with the env's ``paths``."""
        paths = self.env.get("paths", {})
        cache_dir, output_dir = paths.get("cache_dir"), paths.get("output_dir")
        return self.evaluate(
            list(self.run_configs.keys()),
            Path(cache_dir) if cache_dir else None,
            Path(output_dir) if output_dir else None,
        )

    def run_output_dir(self, ev: Evaluation, output_dir: Path) -> Path:
        """``<output_dir>[/dev]/<task id>/<model id>/``, the outputs of ``ev``."""
        root = output_dir / "dev" if self.dev else output_dir
        return root / ev.params["task_id"] / ev.params["model_id"]

    def saved(
        self,
        ev: Evaluation,
        output_dir: Path | None,
        *,
        match_config: bool = False,
    ) -> Result | None:
        """The saved result if valid and of ``ev``'s version, else None.

        Accepts both current and legacy (pre-``evaluation_config``) files for
        read-only reporting such as ``leaderboard/model/run.py``, while
        enforcing strict JSON and public schema validation. Pass
        ``match_config=True`` to reject saved files whose ``evaluation_config``
        does not match ``ev``'s current task/model configuration.
        """
        if output_dir is None:
            return None
        path = self.run_output_dir(ev, output_dir) / "result.json"
        if not path.is_file():
            return None
        try:
            data = _read_json_strict(path)
            if not isinstance(data, Mapping):
                return None
            if data.get("version") != ev.params["version"]:
                logger.info(
                    f"[new version] {path}: {data.get('version')} -> {ev.params['version']}"
                )
                return None
            _validate_public_result(data)
            metrics = data["metrics"]
            metadata = data["metadata"]
            if match_config:
                if ev not in self.run_configs:
                    return None
                saved_cfg = metadata.get("evaluation_config")
                expected = self._expected_evaluation_config(*self.run_configs[ev])
                if saved_cfg != expected:
                    return None
                _validate_seed_consistency(metadata, expected)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning(f"[invalid cache] {path}: {type(exc).__name__}")
            return None
        return Result("success", dict(metrics), dict(metadata))

    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        results: dict[Evaluation, Result] = {}
        for ev in evaluations:
            task_config, model_config = self.run_configs[ev]
            label = f"{ev.params['task_id']} / {ev.params['model_id']}"
            staging_dir: Path | None = None
            try:
                self._expected_evaluation_config(task_config, model_config)
                hit = self.saved(ev, output_dir, match_config=True)
                if hit is not None:
                    logger.info(f"[done before] {label}")
                    results[ev] = hit
                    continue
                if self.saved(ev, output_dir) is not None:
                    logger.info(
                        f"[new evaluation config] {label}: recomputing cached result"
                    )

                dataset = self._load_dataset(task_config, cache_dir)  # cheap: lazy, cached
                run_output_dir = (
                    self.run_output_dir(ev, output_dir) if output_dir else None
                )
                if run_output_dir is not None:
                    run_output_dir.parent.mkdir(parents=True, exist_ok=True)
                    staging_dir = Path(
                        tempfile.mkdtemp(
                            prefix=f".{run_output_dir.name}.staging.",
                            dir=run_output_dir.parent,
                        )
                    )
                result = self._evaluate_one(
                    task_config, model_config, dataset, staging_dir
                )
                if result.status == "success" and run_output_dir is not None:
                    assert staging_dir is not None
                    _write_public_result(
                        staging_dir / "result.json",
                        {
                            "version": ev.params["version"],
                            "metrics": result.metrics,
                            "metadata": result.metadata,
                        },
                    )
                    _replace_directory(staging_dir, run_output_dir)
                    staging_dir = None
            except Exception as exc:  # one failed pair spares the rest
                logger.exception(f"[failed] {label}")
                results[ev] = Result(
                    "failed", {}, {"error": str(exc), "error_type": type(exc).__name__}
                )
                continue
            finally:
                if staging_dir is not None and staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
            if result.status == "success":
                logger.info(f"[done] {label}: {result.metrics}")
            else:
                logger.warning(
                    f"[failed] {label}: {result.metadata.get('error_type', 'UnknownError')}"
                )
            results[ev] = result
        return results

    def _load_dataset(self, task: Mapping[str, Any], cache_dir: Path | None) -> Any:
        """Builds the task's dataset, with ``cache_dir`` and the env's dev mode."""
        cfg = dict(task["task"]["dataset"])
        input_dir = self.env.get("paths", {}).get("input_dir")
        root = cfg.get("root")
        if input_dir and root and "://" not in root and not Path(root).is_absolute():
            cfg["root"] = str(Path(input_dir) / root)
        return _resolve(cfg.pop("target"))(
            **cfg, dev=self.dev, cache_dir=str(cache_dir) if cache_dir else None
        )

    def _evaluate_one(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        dataset: Any,
        output_dir: Path | None,
    ) -> Result:
        """Trains and tests one model on one task, once per split seed."""
        task_cfg, split_cfg = task["task"], task["split"]
        task_obj = _resolve(task_cfg["target"])(**task_cfg.get("params", {}))
        seeds = _validate_seeds(split_cfg["params"]["seeds"])
        eval_config = self._expected_evaluation_config(task, model)
        split_params = {k: v for k, v in split_cfg["params"].items() if k != "seeds"}
        has_legacy_override = (
            type(self)._train_and_test is not ModelBenchmark._train_and_test
        )

        runs: dict[int, dict[str, float]] = {}
        seed_cis: dict[int, dict[str, dict[str, Any]]] = {}
        seed_statuses: dict[int, str] = {}
        for seed in seeds:
            split = _resolve(split_cfg["target"])(seed=seed, **split_params)
            train, val, test = dataset.set_task(task_obj, split=split)  # cached on disk
            if output_dir is not None:
                _save_processors_and_split((train, val, test), output_dir / f"seed{seed}")
            if has_legacy_override:
                runs[seed] = self._train_and_test(
                    task, model, seed, (train, val, test), output_dir
                )
                seed_cis[seed] = {}
                seed_statuses[seed] = "legacy_override"
            else:
                runs[seed], seed_cis[seed] = self._train_and_evaluate_seed(
                    task, model, seed, (train, val, test), output_dir
                )
                if seed_cis[seed]:
                    insufficient = any(
                        ci.get("n_clusters") is not None and int(ci["n_clusters"]) < 2
                        for ci in seed_cis[seed].values()
                    )
                    seed_statuses[seed] = (
                        "insufficient_clusters" if insufficient else "computed"
                    )
                elif not eval_config["bootstrap_enabled"]:
                    seed_statuses[seed] = "disabled"
                else:
                    seed_statuses[seed] = getattr(
                        self, "_last_bootstrap_status", "unsupported_mode"
                    )
            gc.collect()

        seeds_meta: dict[str, dict[str, Any]] = {}
        for seed, metrics in runs.items():
            entry: dict[str, Any] = {
                "metrics": {
                    k: float(v) if math.isfinite(float(v)) else None
                    for k, v in metrics.items()
                },
                "bootstrap_status": seed_statuses[seed],
            }
            if seed_cis[seed]:
                entry["bootstrap_ci"] = seed_cis[seed]
            seeds_meta[str(seed)] = entry

        metadata: dict[str, Any] = {
            "seeds": seeds_meta,
            "evaluation_config": eval_config,
        }
        return Result("success", summarize(list(runs.values())), metadata)

    def _train_and_test(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        seed: int,
        parts: tuple[Any, Any, Any],
        output_dir: Path | None,
    ) -> dict[str, float]:
        """Trains one model on one seed's (train, val, test).

        Preserves the ``dict[str, float]`` contract for subclasses that invoke
        or override ``_train_and_test`` directly (including calibration metrics
        when using the default implementation).

        Returns:
            The test metrics.
        """
        scores, _ = self._train_and_evaluate_seed(
            task, model, seed, parts, output_dir, compute_bootstrap=False
        )
        return scores

    def _train_and_evaluate_seed(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        seed: int,
        parts: tuple[Any, Any, Any],
        output_dir: Path | None,
        *,
        compute_bootstrap: bool = True,
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
        """Trains one model on one seed and evaluates metrics and bootstrap CIs.

        Returns:
            ``(scores, bootstrap_cis)`` for the test split.
        """
        from pyhealth.datasets import get_dataloader
        from pyhealth.trainer import Trainer
        from pyhealth.utils import set_seed

        train, val, test = parts
        training = deep_merge(task["training"], model.get("training", {}))
        evaluation = deep_merge(
            task.get("evaluation", {}), model.get("evaluation", {})
        )
        optimizer = training.get("optimizer", {})
        batch_size = training["batch_size"]
        requested_metrics = training.get("metrics")

        # Trainer adds a log.txt handler to its module logger and never removes
        # it, so later runs would also log into this seed's log.txt; remove it
        # once this seed is done.
        # TODO: temporary solution until the Trainer cleans up its handler.
        trainer_logger = logging.getLogger(Trainer.__module__)
        handlers = list(trainer_logger.handlers)
        try:
            set_seed(seed)
            trainer = Trainer(
                model=_resolve(model["target"])(dataset=train, **model.get("params", {})),
                metrics=requested_metrics,
                device=self.device,
                enable_logging=output_dir is not None,
                output_path=str(output_dir) if output_dir else None,
                exp_name=f"seed{seed}",
            )
            trainer.train(
                train_dataloader=get_dataloader(
                    train, batch_size, shuffle=True, seed=seed
                ),
                val_dataloader=get_dataloader(val, batch_size),
                epochs=training["epochs"],
                optimizer_class=_resolve(optimizer.get("target", "torch.optim.Adam")),
                optimizer_params=optimizer.get("params"),
                **training.get("trainer", {}),
            )
            scores, bootstrap_cis = self._evaluate_test(
                trainer,
                test,
                batch_size,
                requested_metrics,
                seed,
                evaluation,
                compute_bootstrap=compute_bootstrap,
            )
        finally:
            for handler in trainer_logger.handlers:
                if handler not in handlers:
                    trainer_logger.removeHandler(handler)
                    handler.close()

        return scores, bootstrap_cis

    def _evaluate_test(
        self,
        trainer: Any,
        test: Any,
        batch_size: int,
        metrics: Sequence[str] | None,
        seed: int,
        evaluation: Mapping[str, Any],
        *,
        compute_bootstrap: bool = True,
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
        """Evaluates ``trainer`` on ``test``, adding calibration and bootstrap CIs."""
        from pyhealth.datasets import get_dataloader
        from pyhealth.trainer import _label_processor, model_metrics_kwargs

        if len(test) == 0:
            raise ValueError("Cannot evaluate on an empty test split (0 samples).")

        boot = _parse_bootstrap_config(evaluation)
        label = _label_processor(trainer.model)
        test_loader = get_dataloader(test, batch_size)

        if label is None or label.mode not in SUPPORTED_UNCERTAINTY_MODES:
            self._last_bootstrap_status = "unsupported_mode"
            test_loader.collate_fn = _wrap_optional_patient_id_collate(
                test_loader.collate_fn
            )
            scores = trainer.evaluate(test_loader)
            return {k: float(v) for k, v in scores.items()}, {}

        run_boot = compute_bootstrap and boot["enabled"]
        resampling_unit = boot["resampling_unit"]
        collect_patient_ids = False
        effective_n_boot: int | None = None

        if not run_boot:
            self._last_bootstrap_status = "disabled"
        elif resampling_unit == "patient":
            has_all_patient_ids = all(
                isinstance(sample, Mapping)
                and "patient_id" in sample
                and _is_valid_scalar_id(sample["patient_id"])
                for sample in test
            )
            if not has_all_patient_ids:
                self._last_bootstrap_status = "missing_patient_id"
                logger.warning(
                    "Skipping patient-clustered bootstrap CIs because one or "
                    "more test samples lack a valid patient_id; set "
                    "evaluation.bootstrap.resampling_unit='sample' to opt in "
                    "to independent sample resampling."
                )
            else:
                self._last_bootstrap_status = "computed"
                collect_patient_ids = True
                effective_n_boot = boot["n_boot"]
        else:
            self._last_bootstrap_status = "computed"
            effective_n_boot = boot["n_boot"]

        if not collect_patient_ids:
            test_loader.collate_fn = _wrap_optional_patient_id_collate(
                test_loader.collate_fn
            )
            y_true, y_prob, loss_mean = trainer.inference(test_loader)
            patient_ids = None
        else:
            y_true, y_prob, loss_mean, patient_ids = trainer.inference(
                test_loader, return_patient_ids=True
            )

        alpha = (
            boot["alpha"] if boot["alpha"] is not None else DEFAULT_BOOTSTRAP_ALPHA
        )
        scores, bootstrap_cis = evaluate_prediction_uncertainty(
            label.mode,
            y_true,
            y_prob,
            metrics=metrics,
            patient_ids=patient_ids,
            n_boot=effective_n_boot,
            seed=seed,
            alpha=alpha,
            metrics_kwargs=model_metrics_kwargs(trainer.model, label.metrics_fn),
            resampling_unit=resampling_unit if effective_n_boot is not None else None,
        )
        scores["loss"] = float(loss_mean)
        return scores, bootstrap_cis
