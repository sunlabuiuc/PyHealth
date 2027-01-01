# Author: Junwei He
# Description: ModelBenchmark integration for AutoImprover benchmark arms.

"""Runs :class:`~pyhealth.autoimprove.AutoImprover` as a :class:`ModelBenchmark` arm.

An ``AutoImprover`` arm listed in a task's ``models`` receives the exact same
``(train, val, test)`` split parts and seeds as every other model in
:class:`~pyhealth.benchmarks.ModelBenchmark`, scores prediction-based task
metrics on the held-out test split (omitting batch training ``"loss"`` and
rejecting model-state metrics such as ``"ddi"``), and records the selected
configuration (aggregate and config metadata only, never patient identifiers or
per-sample predictions). Only ``training.metrics`` and ``trainer.monitor`` are
read from ``task["training"]`` (and model-level ``training`` overrides), since
``AutoImprover`` chooses its own ``train_params`` from its ``RunConfig`` and
``SearchSpace``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ._serialization import _is_type_ref, _resolve

__all__ = [
    "AUTOIMPROVE_TARGET",
    "autoimprove_model_entry",
    "is_autoimprove_target",
    "run_autoimprove_seed",
]

AUTOIMPROVE_TARGET = "pyhealth.autoimprove.AutoImprover"

_ALLOWED_PARAMS = frozenset({"config", "proposer", "space", "features", "n_boot"})

# Metrics whose output key differs from their input name, whose direction is not
# handled by autoimprove's greater_is_better, or that require extra inputs not
# available during generic search trials.
_EXCLUDED_SEARCH_METRICS = frozenset({
    "loss",
    "ddi",
    "ECE",
    "ECE_adapt",
    "cwECEt",
    "cwECEt_adapt",
    "mean_rank",
    "rejection_rate",
    "set_size",
    "miscoverage_ps",
    "miscoverage_mean_ps",
    "miscoverage_overall_ps",
    "error_ps",
    "error_mean_ps",
    "error_overall_ps",
})

_TEST_SUMMARY_KEYS = (
    "estimate",
    "lower",
    "upper",
    "n_boot",
    "n_skipped",
    "n_nonfinite",
)


def _resolve_target(target: Any) -> Any:
    """Resolves a dotted path or returns an already-resolved class/function."""
    if isinstance(target, str):
        return _resolve(target)
    if _is_type_ref(target):
        return target
    raise TypeError(
        "Model target must be a dotted import path or a class/function, "
        f"got {type(target).__name__}."
    )


def _validate_entry_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Validates top-level keys of an AutoImprover model entry's ``params``."""
    out = dict(params)
    unknown = sorted(set(out) - _ALLOWED_PARAMS)
    if unknown:
        joined = ", ".join(repr(k) for k in unknown)
        raise ValueError(
            f"Unknown AutoImprover benchmark param(s): {joined}; "
            f"expected subset of {sorted(_ALLOWED_PARAMS)}."
        )
    if "n_boot" in out:
        n_boot = out["n_boot"]
        if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
            raise ValueError(f"n_boot must be a positive int, got {n_boot!r}.")
    return out


def autoimprove_model_entry(
    model_id: str = "autoimprove",
    version: str = "1",
    config: Any = None,
    *,
    name: str = "AutoImprover",
    **params: Any,
) -> dict[str, Any]:
    """Builds a :class:`~pyhealth.benchmarks.ModelBenchmark` model-entry dict.

    The returned mapping can be placed directly in a benchmark task's
    ``models`` list alongside standard :class:`~pyhealth.models.BaseModel`
    entries.

    Args:
        model_id: Unique model identifier within the task's ``models`` list.
        version: Version string (e.g. a commit SHA) controlling result caching.
        config: Optional :class:`~pyhealth.autoimprove.RunConfig`, dict, or
            YAML file path for the ``AutoImprover`` search settings.
        name: Human-readable display name used in leaderboards.
        **params: Additional ``AutoImprover`` arm parameters: ``proposer``,
            ``space``, ``features``, or ``n_boot``.

    Returns:
        A model-entry dict targeting ``"pyhealth.autoimprove.AutoImprover"``.

    Raises:
        ValueError: If ``params`` contains unsupported keys or an invalid
            ``n_boot``.

    Examples:
        >>> entry = autoimprove_model_entry(
        ...     version="v1",
        ...     config={"budget": {"rounds": 2}},
        ...     n_boot=100,
        ... )
        >>> entry["id"], entry["target"]
        ('autoimprove', 'pyhealth.autoimprove.AutoImprover')
        >>> entry["params"]
        {'config': {'budget': {'rounds': 2}}, 'n_boot': 100}
    """
    merged_params: dict[str, Any] = {}
    if config is not None:
        merged_params["config"] = config
    merged_params.update(params)
    validated = _validate_entry_params(merged_params)
    return {
        "id": str(model_id),
        "name": str(name),
        "version": str(version),
        "target": AUTOIMPROVE_TARGET,
        "params": validated,
    }


def is_autoimprove_target(target: Any) -> bool:
    """Returns whether ``target`` resolves to ``AutoImprover`` or a subclass.

    Args:
        target: A dotted import path (e.g.
            ``"pyhealth.autoimprove.AutoImprover"``) or a class/function
            reference.

    Returns:
        ``True`` if ``target`` resolves to
        :class:`~pyhealth.autoimprove.AutoImprover` or a subclass thereof,
        ``False`` otherwise.

    Raises:
        TypeError: If ``target`` is neither a string nor a class/function.
        ValueError: If ``target`` is a string that cannot be resolved.

    Examples:
        >>> is_autoimprove_target("pyhealth.autoimprove.AutoImprover")
        True
        >>> is_autoimprove_target("pyhealth.models.MLP")
        False
    """
    resolved = _resolve_target(target)
    if not isinstance(resolved, type):
        return False
    improver_mod = sys.modules.get("pyhealth.autoimprove.improver")
    if improver_mod is None:
        return False
    return issubclass(resolved, improver_mod.AutoImprover)


def _is_valid_search_metric(metric: Any) -> bool:
    """Returns whether ``metric`` can be used as ``AutoImprover``'s search metric."""
    return (
        isinstance(metric, str)
        and bool(metric)
        and not metric.startswith("hits@")
        and metric not in _EXCLUDED_SEARCH_METRICS
    )


def _pick_default_metric(training: Mapping[str, Any]) -> str | None:
    """Picks a search metric from the task's ``training`` section, if available."""
    trainer_cfg = training.get("trainer")
    if isinstance(trainer_cfg, Mapping):
        monitor = trainer_cfg.get("monitor")
        if _is_valid_search_metric(monitor):
            return str(monitor)
    for metric in training.get("metrics") or ():
        if _is_valid_search_metric(metric):
            return str(metric)
    return None


def _load_config_with_explicit_fields(
    raw_config: Any,
) -> tuple[Any, set[str], set[str], set[str]]:
    """Loads ``RunConfig`` and tracks explicitly supplied keys per section."""
    from pyhealth.autoimprove import RunConfig

    if raw_config is None:
        return RunConfig(), set(), set(), set()
    if isinstance(raw_config, RunConfig):
        top = raw_config.model_fields_set
        explicit_search = (
            set(raw_config.search.model_fields_set) if "search" in top else set()
        )
        explicit_proposer = (
            set(raw_config.proposer.model_fields_set) if "proposer" in top else set()
        )
        explicit_output = (
            set(raw_config.output.model_fields_set) if "output" in top else set()
        )
        return raw_config, explicit_search, explicit_proposer, explicit_output
    if isinstance(raw_config, Mapping):
        data = dict(raw_config)
    elif isinstance(raw_config, (str, Path)):
        loaded = yaml.safe_load(Path(raw_config).read_text(encoding="utf-8"))
        data = {} if loaded is None else loaded
    else:
        raise TypeError(
            "AutoImprover config must be a RunConfig, mapping, YAML path, or "
            f"None, got {type(raw_config).__name__}."
        )
    if isinstance(data, Mapping):
        explicit_search = (
            set(data["search"]) if isinstance(data.get("search"), Mapping) else set()
        )
        explicit_proposer = (
            set(data["proposer"])
            if isinstance(data.get("proposer"), Mapping)
            else set()
        )
        explicit_output = (
            set(data["output"]) if isinstance(data.get("output"), Mapping) else set()
        )
    else:
        explicit_search = set()
        explicit_proposer = set()
        explicit_output = set()
    return (
        RunConfig.model_validate(data),
        explicit_search,
        explicit_proposer,
        explicit_output,
    )


def _resolve_run_config(
    raw_config: Any,
    *,
    seed: int,
    device: str | None,
    seed_dir: Path | None,
    training: Mapping[str, Any],
) -> Any:
    """Builds one seed's ``RunConfig`` with benchmark defaults applied."""
    cfg, explicit_search, explicit_proposer, explicit_output = (
        _load_config_with_explicit_fields(raw_config)
    )
    overrides: dict[str, dict[str, Any]] = {}

    search_overrides: dict[str, Any] = {}
    if "seed" not in explicit_search:
        search_overrides["seed"] = int(seed)
    if "device" not in explicit_search and cfg.search.device is None and device:
        search_overrides["device"] = str(device)

    chosen_metric = cfg.search.metric
    if "metric" not in explicit_search and chosen_metric is None:
        inferred = _pick_default_metric(training)
        if inferred is not None:
            search_overrides["metric"] = inferred
            chosen_metric = inferred

    if "report_metrics" not in explicit_search:
        extra_report = [
            str(m)
            for m in (training.get("metrics") or ())
            if _is_valid_search_metric(m) and m != chosen_metric
        ]
        if extra_report:
            search_overrides["report_metrics"] = list(dict.fromkeys(extra_report))

    if search_overrides:
        overrides["search"] = search_overrides

    if cfg.proposer.type == "random" and "seed" not in explicit_proposer:
        overrides["proposer"] = {"seed": int(seed)}

    if seed_dir is not None and "run_dir" not in explicit_output:
        overrides["output"] = {"run_dir": str(seed_dir / "autoimprove")}

    return cfg.with_overrides(**overrides) if overrides else cfg


def _resolve_proposer(raw: Any) -> Any:
    """Resolves an optional ``proposer`` entry from Python or YAML config."""
    if raw is None:
        return None
    from pyhealth.autoimprove import Proposer, ProposerConfig

    if isinstance(raw, Proposer):
        return raw
    if isinstance(raw, ProposerConfig):
        return raw.build()
    if isinstance(raw, Mapping):
        if "target" in raw:
            cls_or_fn = _resolve_target(raw["target"])
            return cls_or_fn(**dict(raw.get("params") or {}))
        return ProposerConfig.model_validate(dict(raw)).build()
    if isinstance(raw, str):
        return _resolve_target(raw)()
    if isinstance(raw, type):
        return raw()
    if hasattr(raw, "propose"):
        return raw
    if callable(raw):
        return raw()
    raise TypeError(f"Unsupported proposer specification: {type(raw).__name__}.")


def _resolve_space(raw: Any) -> Any:
    """Resolves an optional ``space`` entry from Python or YAML config."""
    if raw is None:
        return None
    from pyhealth.autoimprove import SearchSpace, SpaceConfig

    if isinstance(raw, SearchSpace):
        return raw
    if isinstance(raw, SpaceConfig):
        return raw.build()
    if isinstance(raw, Mapping):
        if "target" in raw and "models" not in raw and "train_params" not in raw:
            cls_or_fn = _resolve_target(raw["target"])
            return cls_or_fn(**dict(raw.get("params") or {}))
        return SpaceConfig.model_validate(dict(raw)).build()
    if isinstance(raw, (str, type)) or callable(raw):
        cls_or_fn = _resolve_target(raw) if isinstance(raw, str) else raw
        return cls_or_fn()
    raise TypeError(f"Unsupported search space specification: {type(raw).__name__}.")


def _resolve_features(raw: Any) -> Any:
    """Resolves an optional ``features`` entry from Python or YAML config."""
    if raw is None:
        return None
    from pyhealth.autoimprove import FeatureSpace

    if isinstance(raw, FeatureSpace):
        return raw
    if isinstance(raw, Mapping) and "target" in raw:
        cls_or_fn = _resolve_target(raw["target"])
        return cls_or_fn(**dict(raw.get("params") or {}))
    if isinstance(raw, (str, type)) or callable(raw):
        cls_or_fn = _resolve_target(raw) if isinstance(raw, str) else raw
        return cls_or_fn()
    raise TypeError(f"Unsupported FeatureSpace specification: {type(raw).__name__}.")


def _sanitize_json(value: Any) -> Any:
    """Recursively converts ``value`` to strict JSON types (NaN/Inf -> ``None``)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    raise TypeError(f"Non-JSON-serializable value of type {type(value).__name__}.")


def _write_json_strict(path: Path, data: Any) -> None:
    """Writes strict JSON (``allow_nan=False``) atomically via temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _build_selected_config(
    improver: Any,
    improve_result: Any,
    holdout_out: Mapping[str, Any],
) -> dict[str, Any]:
    """Builds a patient-free, strict-JSON summary of the selected trial."""
    best = improve_result.best
    if best is None:
        raise ValueError("AutoImprover finished with no successful trial to select.")

    best_holdout = holdout_out.get("best") or {}
    # The headline score uses all selected features, including those still
    # awaiting review. Keep their names alongside the reported estimate.
    raw_test_summary: dict[str, Any] = {
        "metric": str(holdout_out.get("metric", "")),
        "held_back": list(holdout_out.get("held_back", [])),
    }
    for key in _TEST_SUMMARY_KEYS:
        if key in best_holdout:
            raw_test_summary[key] = best_holdout[key]

    summary: dict[str, Any] = {
        "trial_id": int(best.trial_id),
        "model": str(best.config.model),
        "model_params": dict(sorted(best.config.model_params.items())),
        "train_params": dict(sorted(best.config.train_params.items())),
        "features": [dict(spec) for spec in best.features],
        "selection_metric": str(improver.metric),
        "selection_score": best.score,
        "selection_rule": str(improver.selection_rule()),
        "n_trials": len(improve_result.trials),
        "test_summary": raw_test_summary,
    }
    if best.config.code:
        summary["code"] = str(best.config.code)
        summary["code_sha"] = str(best.config.code_sha)

    sanitized = _sanitize_json(summary)
    # Enforce strict JSON serialization (no NaN/Inf, no arbitrary objects).
    json.dumps(sanitized, allow_nan=False)
    return sanitized


def run_autoimprove_seed(
    task: Mapping[str, Any],
    model: Mapping[str, Any],
    seed: int,
    parts: Sequence[Any],
    *,
    task_obj: Any = None,
    device: str | None = "cpu",
    seed_dir: Path | None = None,
    improver_cls: type[Any] | None = None,
    save_predictions: bool = False,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Runs :class:`~pyhealth.autoimprove.AutoImprover` on one benchmark split seed.

    Searches over configurations using only ``train`` and ``val``, retrains and
    evaluates the selected configuration once on ``test`` via
    :meth:`~pyhealth.autoimprove.AutoImprover.evaluate_on_test`, scores the
    prediction-based metrics requested in ``task["training"]["metrics"]`` (with
    model-level ``training`` overrides merged), and records the selected
    configuration.

    Note:
        - Only ``training.metrics`` and ``trainer.monitor`` are read from the
          task's ``training`` block (and model-level ``training`` overrides
          affect only those two fields); ``epochs``, ``batch_size``,
          ``optimizer``, and other ``trainer`` options come from
          ``AutoImprover``'s own ``RunConfig`` and ``SearchSpace``.
        - Because ``AutoImprover.evaluate_on_test`` returns held-out
          predictions rather than batch training-criterion losses, ``"loss"``
          is omitted from ``test_metrics`` even if listed in
          ``task["training"]["metrics"]`` (whereas standard PyTorch arms always
          include ``"loss"`` from :meth:`~pyhealth.trainer.Trainer.evaluate`).
          An explicit empty or loss-only list raises :class:`ValueError`
          before the search. In mixed tasks, keep the task-level metrics
          for standard arms and set ``training.metrics`` to ``None`` on the
          AutoImprover entry to use mode defaults.
        - Metrics requiring extra model-specific state not exposed by
          ``evaluate_on_test`` (specifically ``"ddi"``, which requires
          ``model.ddi_adj_matrix``) raise :class:`ValueError`.

    When ``seed_dir`` is provided, ``selected_config.json`` is written
    atomically under ``seed_dir`` and ``AutoImprover`` writes its aggregate
    search artifacts under ``seed_dir / "autoimprove"`` (unless
    ``output.run_dir`` was explicitly set in ``config``).

    Args:
        task: Task configuration mapping (containing ``training``).
        model: Model-entry configuration mapping (containing ``target``,
            optional ``params``, and optional ``training`` overrides).
        seed: Split and search random seed for this evaluation run.
        parts: ``(train, val, test)`` :class:`~pyhealth.datasets.SampleDataset`
            parts from ``dataset.set_task(task_obj, split=split)``.
        task_obj: Instantiated :class:`~pyhealth.tasks.BaseTask`, passed to
            ``AutoImprover(..., task=task_obj)``.
        device: Torch device string from ``ModelBenchmark.device``.
        seed_dir: Optional per-seed output directory (``.../seed<N>``).
        improver_cls: Optional ``AutoImprover`` class (or subclass). Resolved
            from ``model["target"]`` when omitted.
        save_predictions: Whether to save the test predictions to
            ``seed_dir / "predictions.npz"``, if the labels are 0 or 1.

    Returns:
        A ``(test_metrics, selected_config)`` tuple where ``test_metrics`` maps
        each requested task metric name to its ``float`` score on ``test`` and
        ``selected_config`` is a strict-JSON dictionary describing the chosen
        configuration with zero patient-level data.

    Examples:
        >>> from pyhealth.benchmarks.autoimprove import (
        ...     autoimprove_model_entry,
        ...     run_autoimprove_seed,
        ... )
        >>> arm = autoimprove_model_entry(config={"budget": {"rounds": 1}})
        >>> metrics, selected = run_autoimprove_seed(  # doctest: +SKIP
        ...     task, arm, 42, (train_ds, val_ds, test_ds), task_obj=task_obj
        ... )
    """
    from pyhealth.autoimprove import AutoImprover, score_predictions
    from pyhealth.trainer import get_metrics_fn
    from pyhealth.utils import set_seed

    from .model import _can_save_predictions, _save_predictions, deep_merge

    if len(parts) != 3:
        raise ValueError(
            f"AutoImprover benchmark arm expects (train, val, test) parts, "
            f"got {len(parts)} part(s)."
        )
    train, val, test = parts

    if improver_cls is None:
        target = model.get("target", AUTOIMPROVE_TARGET)
        resolved_cls = _resolve_target(target)
    else:
        resolved_cls = improver_cls
    if not (isinstance(resolved_cls, type) and issubclass(resolved_cls, AutoImprover)):
        raise TypeError(
            f"improver_cls must be AutoImprover or a subclass, got {resolved_cls!r}."
        )

    raw_params = model.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, Mapping):
        params = _validate_entry_params(raw_params)
    else:
        raise TypeError(
            "model['params'] must be a mapping or None, "
            f"got {type(raw_params).__name__}."
        )

    training = deep_merge(task.get("training", {}), model.get("training", {}))
    # Validate the merged request before spending a search budget on this arm.
    raw_metrics = training.get("metrics")
    metric_names = None
    if raw_metrics is not None:
        requested = [str(m) for m in raw_metrics]
        if "ddi" in requested:
            raise ValueError(
                "Metric 'ddi' requires a model-specific 'ddi_adj' adjacency "
                "matrix that is not exposed by AutoImprover.evaluate_on_test; "
                "remove 'ddi' from task['training']['metrics'] or override "
                "model['training']['metrics'] for the AutoImprover arm."
            )
        metric_names = [m for m in requested if m != "loss"]
        if not metric_names:
            raise ValueError(
                "AutoImprover requires at least one prediction metric when "
                "training.metrics is specified. Training 'loss' is unavailable "
                "from held-out predictions."
            )

    resolved_config = _resolve_run_config(
        params.get("config"),
        seed=seed,
        device=device,
        seed_dir=seed_dir,
        training=training,
    )
    proposer = _resolve_proposer(params.get("proposer"))
    space = _resolve_space(params.get("space"))
    features = _resolve_features(params.get("features"))
    n_boot = int(params.get("n_boot", 1000))

    set_seed(seed)
    improver = resolved_cls(
        train,
        val,
        config=resolved_config,
        proposer=proposer,
        space=space,
        features=features,
        task=task_obj,
    )
    improve_result = improver.run()
    if improve_result.best is None:
        raise ValueError("AutoImprover finished with no successful trial to select.")

    holdout_out = improver.evaluate_on_test(
        test,
        n_boot=n_boot,
        return_predictions=True,
    )
    predictions = holdout_out.get("predictions") or {}
    if "y_true" not in predictions or "best" not in predictions:
        raise RuntimeError(
            "AutoImprover.evaluate_on_test(..., return_predictions=True) "
            "did not return 'y_true' and 'best' predictions."
        )
    y_true = predictions["y_true"]
    y_prob = predictions["best"]
    mode = improver.state.mode

    if metric_names is None:
        values = get_metrics_fn(mode)(y_true, y_prob, metrics=None)
        test_metrics = {k: float(v) for k, v in values.items()}
    else:
        test_metrics = score_predictions(y_true, y_prob, mode, metric_names)

    selected_config = _build_selected_config(improver, improve_result, holdout_out)
    if seed_dir is not None:
        _write_json_strict(seed_dir / "selected_config.json", selected_config)
        if save_predictions and _can_save_predictions(mode):
            _save_predictions(
                seed_dir, test=(y_true, y_prob, predictions["patient_ids"])
            )

    return test_metrics, selected_config
