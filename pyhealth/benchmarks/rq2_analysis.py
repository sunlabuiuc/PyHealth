# Author: Junwei He
# Description: RQ2 StageNet agent tool ablations and paper main-table analysis (BTY-86).

"""RQ2 LLM-agent tool ablations and main paper table builder (BTY-86).

Implements step 3 of the RQ2 research protocol (:doc:`/research/rq2_llm_interpreters`):

1. :class:`StageNetToolAblationBenchmark` evaluates the full four-tool
   :class:`~pyhealth.interpret.methods.LLMAgentInterpreter` alongside all four
   single-tool removals (``-perturb_inputs``, ``-read_gradients``,
   ``-call_interpreter``, ``-run_python``; plus optional zero-tool ``no_tools``)
   on the **exact same StageNet checkpoint and patient split per seed**, writing
   isolated privacy-audited aggregate ``result.json`` files under
   ``<output_dir>[/dev]/<dataset_id>/<task_id>/<model_id>/ablations/<ablation_id>/result.json``.
2. :func:`build_rq2_main_table` combines baseline attribution results (from
   :class:`~pyhealth.benchmarks.StageNetAttributionBenchmark`) and tool-ablation
   results into the RQ2 paper's main faithfulness-and-cost table in Markdown,
   LaTeX (``booktabs``), CSV, and structured JSON formats.
"""

from __future__ import annotations

import contextlib
import csv
import gc
import hashlib
import io
import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, override

from pyhealth.datasets.splitter import PatientSplit

from ._serialization import _resolve
from .base import Benchmark, Evaluation, Result
from .model import _save_processors_and_split, _write_json, summarize
from .stagenet_attribution import (
    RQ2_DEFAULT_METHODS,
    RQ2_PERCENTAGES,
    RQ2_SEEDS,
    _assert_no_patient_identifiers,
    _clean_json_float,
    _count_filtered_samples,
    _load_saved_processors_from_dir,
    _validate_int_seed,
    _validate_percentages,
    _validate_positive_int,
    _verify_ckpt_split,
    build_stagenet_interpreters,
    build_synthetic_stagenet_mortality_samples,
    evaluate_interpreter_faithfulness_and_cost,
    make_attribution_sample_filter,
    split_synthetic_stagenet_mortality,
)

logger = logging.getLogger(__name__)

#: Canonical four tools exposed by ``LLMAgentInterpreter``.
RQ2_CANONICAL_TOOLS: tuple[str, ...] = (
    "perturb_inputs",
    "read_gradients",
    "call_interpreter",
    "run_python",
)

#: Default RQ2 tool-ablation suite: full four-tool agent plus each single-tool removal.
RQ2_TOOL_ABLATIONS: dict[str, tuple[str, ...]] = {
    "full": RQ2_CANONICAL_TOOLS,
    "no_perturb_inputs": ("read_gradients", "call_interpreter", "run_python"),
    "no_read_gradients": ("perturb_inputs", "call_interpreter", "run_python"),
    "no_call_interpreter": ("perturb_inputs", "read_gradients", "run_python"),
    "no_run_python": ("perturb_inputs", "read_gradients", "call_interpreter"),
}

#: All supported RQ2 tool-ablation variants, including the optional zero-removal
#: ``full_repeat`` retest row (live-LLM run-to-run variance control) and ``no_tools``.
RQ2_ALL_TOOL_ABLATIONS: dict[str, tuple[str, ...]] = {
    "full": RQ2_CANONICAL_TOOLS,
    "full_repeat": RQ2_CANONICAL_TOOLS,
    **{k: v for k, v in RQ2_TOOL_ABLATIONS.items() if k != "full"},
    "no_tools": (),
}

#: Tool removed by each ablation variant (``None`` for ``full``/``full_repeat``, ``"all"`` for ``no_tools``).
RQ2_TOOL_REMOVED: dict[str, str | None] = {
    "full": None,
    "full_repeat": None,
    "no_perturb_inputs": "perturb_inputs",
    "no_read_gradients": "read_gradients",
    "no_call_interpreter": "call_interpreter",
    "no_run_python": "run_python",
    "no_tools": "all",
}

#: Paper-ready display labels for each agent tool-ablation variant.
RQ2_TOOL_ABLATION_LABELS: dict[str, str] = {
    "full": "LLM Agent (all tools)",
    "full_repeat": "LLM Agent (all tools, repeat)",
    "no_perturb_inputs": "LLM Agent (-perturb_inputs)",
    "no_read_gradients": "LLM Agent (-read_gradients)",
    "no_call_interpreter": "LLM Agent (-call_interpreter)",
    "no_run_python": "LLM Agent (-run_python)",
    "no_tools": "LLM Agent (no tools)",
}

#: Paper-ready display labels for non-agent StageNet attribution baselines.
RQ2_BASELINE_DISPLAY_NAMES: dict[str, str] = {
    "random": "Random Baseline",
    "ig": "Integrated Gradients",
    "deeplift": "DeepLIFT",
    "gim": "GIM",
    "ig_gim": "IG-GIM",
    "shap": "Kernel SHAP",
    "lime": "LIME",
    "avg_ensemble": "Avg Ensemble",
    "crh_ensemble": "CRH Ensemble",
    "var_ensemble": "Var Ensemble",
}

_NON_AGENT_ORDER: tuple[str, ...] = tuple(
    m for m in RQ2_DEFAULT_METHODS if m != "llm_agent"
)


def resolve_rq2_ablation_tools(ablation_id: str) -> tuple[str, ...]:
    """Resolves a canonical RQ2 ablation identifier to its enabled tool tuple.

    Args:
        ablation_id: Key in :data:`RQ2_ALL_TOOL_ABLATIONS` (e.g. ``"full"``,
            ``"no_run_python"``, or ``"no_tools"``).

    Returns:
        Tuple of canonical ``LLMAgentInterpreter`` tool names enabled for
        ``ablation_id``.

    Raises:
        ValueError: If ``ablation_id`` is not a recognized RQ2 ablation key.

    Examples:
        >>> from pyhealth.benchmarks import resolve_rq2_ablation_tools
        >>> resolve_rq2_ablation_tools("no_run_python")
        ('perturb_inputs', 'read_gradients', 'call_interpreter')
    """
    key = str(ablation_id).strip().lower()
    if key not in RQ2_ALL_TOOL_ABLATIONS:
        allowed = ", ".join(RQ2_ALL_TOOL_ABLATIONS.keys())
        raise ValueError(
            f"Unknown RQ2 tool ablation {ablation_id!r}; expected one of: {allowed}."
        )
    return RQ2_ALL_TOOL_ABLATIONS[key]


def _normalize_ablation_list(
    raw: Any, *, include_full_repeat: bool = False
) -> list[str]:
    if not isinstance(include_full_repeat, bool):
        raise TypeError("protocol.include_full_repeat must be a bool.")
    if raw is None:
        parsed = list(RQ2_TOOL_ABLATIONS.keys())
    else:
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            raise TypeError(
                "protocol.ablations must be a sequence of ablation ID strings."
            )
        parsed = [str(item).strip().lower() for item in raw]
        if not parsed:
            raise ValueError("protocol.ablations must not be empty.")
        for item in parsed:
            resolve_rq2_ablation_tools(item)
        if len(set(parsed)) != len(parsed):
            raise ValueError(
                f"protocol.ablations contains duplicate entries: {parsed}."
            )
    if include_full_repeat and "full_repeat" not in parsed:
        insert_at = parsed.index("full") + 1 if "full" in parsed else 0
        parsed.insert(insert_at, "full_repeat")
    return parsed


def _model_state_fingerprint(model: Any) -> str:
    """Computes a compact SHA-256 digest of ``model.state_dict()`` tensors."""
    hasher = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state.keys()):
        tensor = state[name].detach().cpu().contiguous()
        hasher.update(name.encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
        hasher.update(str(tensor.dtype).encode("utf-8"))
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()[:16]


def _split_fingerprint(train_ds: Any, val_ds: Any, test_ds: Any) -> str:
    """Computes a compact SHA-256 digest of sorted train/val/test patient IDs."""
    payload = {
        "train": sorted(str(pid) for pid in getattr(train_ds, "patient_to_index", {})),
        "val": sorted(str(pid) for pid in getattr(val_ds, "patient_to_index", {})),
        "test": sorted(str(pid) for pid in getattr(test_ds, "patient_to_index", {})),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _write_text_atomic(path: Path, text: str) -> None:
    """Writes UTF-8 text atomically via temporary file rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


class StageNetToolAblationBenchmark(Benchmark):
    """RQ2 LLM-agent single-tool ablation benchmark on StageNet (BTY-86).

    Expands each run configuration into one :class:`~pyhealth.benchmarks.Evaluation`
    per ablation variant (default: ``full`` plus the four single-tool removals in
    :data:`RQ2_TOOL_ABLATIONS`), writing isolated privacy-audited aggregate
    ``result.json`` files under
    ``<output_dir>[/dev]/<dataset_id>/<task_id>/<model_id>/ablations/<ablation_id>/result.json``.

    Within each base run, all uncached ablation variants share the **exact same
    trained or loaded StageNet model and PatientSplit test DataLoader per seed**
    (verified via per-seed ``seed_model_fingerprints`` recorded in metadata),
    avoiding redundant training and eliminating weight/split variance across
    tool-ablation rows.

    Args:
        env: Environment mapping ``{"compute": {"device": ...}, "paths":
            {"input_dir", "cache_dir", "output_dir"}, "dev": bool, "force": bool}``.
        runs: Sequence of run configuration dicts describing dataset/task,
            split seeds, StageNet hyperparameters, and protocol settings
            (including optional ``protocol.ablations``).
        agent_llm: Required ``(system, prompt) -> str`` LLM backend (e.g. a local
            loopback ``OpenAILLM`` on credentialed MIMIC-IV or
            ``make_scripted_probing_llm(use_python=True)`` for offline tests).

    Examples:
        >>> from pathlib import Path
        >>> from pyhealth.benchmarks import (
        ...     StageNetToolAblationBenchmark,
        ...     make_scripted_probing_llm,
        ... )
        >>> cfg = {
        ...     "dataset_id": "synthetic_stagenet",
        ...     "task_id": "mortality_stagenet",
        ...     "model": {"id": "stagenet", "version": "demo-v1"},
        ...     "data": {"mode": "synthetic", "n_patients": 24},
        ...     "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
        ... }
        >>> bench = StageNetToolAblationBenchmark(
        ...     {"compute": {"device": "cpu"}},
        ...     [cfg],
        ...     agent_llm=make_scripted_probing_llm(max_probes=4, use_python=True),
        ... )
        >>> len(bench.run_configs)
        5
        >>> ev0 = next(iter(bench.run_configs))
        >>> bench.run_output_dir(ev0, Path("leaderboard/research/rq2")).as_posix()
        'leaderboard/research/rq2/synthetic_stagenet/mortality_stagenet/stagenet/ablations/full'
    """

    def __init__(
        self,
        env: Mapping[str, Any],
        runs: Sequence[Mapping[str, Any]],
        *,
        agent_llm: Callable[[str, str], str] | None = None,
    ) -> None:
        self.env = env
        self.runs = list(runs)
        self.dev = bool(env.get("dev", False))
        self.force = bool(env.get("force", False))
        self.device = str(env.get("compute", {}).get("device", "cpu"))
        self.agent_llm = agent_llm
        self._validate_runs(self.runs, agent_llm=agent_llm)
        self.run_configs = self.build_run_configs(self.runs)

    @staticmethod
    def _validate_runs(
        runs: Sequence[Mapping[str, Any]],
        *,
        agent_llm: Callable[[str, str], str] | None,
    ) -> None:
        if not runs:
            raise ValueError("runs must contain at least one run configuration.")
        if agent_llm is None:
            raise ValueError(
                "StageNetToolAblationBenchmark requires agent_llm=... because "
                "every ablation evaluates LLMAgentInterpreter."
            )
        for idx, cfg in enumerate(runs):
            for req in ("dataset_id", "task_id", "model"):
                if req not in cfg:
                    raise ValueError(f"runs[{idx}] is missing required key {req!r}.")
            data_cfg = cfg.get("data", {})
            mode = str(data_cfg.get("mode", "mimic4")).strip().lower()
            if mode not in ("mimic4", "synthetic"):
                raise ValueError(
                    f"runs[{idx}] unsupported data.mode {mode!r}; expected 'mimic4' or 'synthetic'."
                )
            if mode == "synthetic" and data_cfg.get("ckpt_dir"):
                raise ValueError(
                    f"runs[{idx}] cannot combine data.mode='synthetic' with data.ckpt_dir."
                )
            split_cfg = cfg.get("split", {})
            seeds = split_cfg.get("seeds", RQ2_SEEDS)
            if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence):
                raise TypeError(f"runs[{idx}] split.seeds must be a sequence of integers.")
            parsed_seeds = [_validate_int_seed(s, "seed") for s in seeds]
            if not parsed_seeds:
                raise ValueError(f"runs[{idx}] split.seeds must not be empty.")
            if len(set(parsed_seeds)) != len(parsed_seeds):
                raise ValueError(
                    f"runs[{idx}] split.seeds contains duplicate seeds: {parsed_seeds}."
                )
            protocol = cfg.get("protocol", {})
            _normalize_ablation_list(
                protocol.get("ablations"),
                include_full_repeat=protocol.get("include_full_repeat", False),
            )
            _validate_percentages(protocol.get("percentages", RQ2_PERCENTAGES))
            make_attribution_sample_filter(
                mode=protocol.get("sample_filter_mode", "predicted"),
                pos_threshold=protocol.get("pos_threshold", 0.5),
                neg_threshold=protocol.get("neg_threshold", 0.5),
            )

    @staticmethod
    def build_run_configs(
        runs: Sequence[Mapping[str, Any]],
    ) -> dict[Evaluation, tuple[int, Mapping[str, Any], str]]:
        """Maps each ``(dataset_id, task_id, model_id, ablation_id, version)`` to its config."""
        built: dict[Evaluation, tuple[int, Mapping[str, Any], str]] = {}
        for group_idx, cfg in enumerate(runs):
            model_cfg = cfg["model"]
            proto = cfg.get("protocol", {})
            ablations = _normalize_ablation_list(
                proto.get("ablations"),
                include_full_repeat=proto.get("include_full_repeat", False),
            )
            for ablation_id in ablations:
                ev = Evaluation(
                    {
                        "dataset_id": str(cfg["dataset_id"]),
                        "task_id": str(cfg["task_id"]),
                        "model_id": str(model_cfg["id"]),
                        "ablation_id": ablation_id,
                        "version": str(model_cfg["version"]),
                    }
                )
                if ev in built:
                    raise ValueError(
                        f"Duplicate tool-ablation Evaluation key {ev.params}."
                    )
                built[ev] = (group_idx, cfg, ablation_id)
        return built

    @property
    @override
    def name(self) -> str:
        return "rq2_tool_ablation"

    def run_output_dir(self, ev: Evaluation, output_dir: Path) -> Path:
        """Returns ``<output_dir>[/dev]/<dataset_id>/<task_id>/<model_id>/ablations/<ablation_id>/``."""
        root = output_dir / "dev" if self.dev else output_dir
        return (
            root
            / ev.params["dataset_id"]
            / ev.params["task_id"]
            / ev.params["model_id"]
            / "ablations"
            / ev.params["ablation_id"]
        )

    def _agent_llm_identity(self) -> dict[str, Any]:
        """Returns backend identity and generation-budget fields for hashing and metadata."""
        assert self.agent_llm is not None
        llm = self.agent_llm
        if getattr(llm, "is_scripted_stub", False):
            raw_probes = getattr(llm, "max_probes", None)
            return {
                "agent_llm_kind": "scripted_probing_stub",
                "agent_llm_name": str(
                    getattr(llm, "policy_name", "scripted_probing_stub")
                ),
                "agent_llm_backend": "scripted_probing_stub",
                "agent_llm_max_tokens": None,
                "agent_llm_base_url": None,
                "agent_stub_max_probes": (
                    int(raw_probes) if raw_probes is not None else None
                ),
                "agent_stub_uses_python": bool(getattr(llm, "uses_python", False)),
            }

        backend = f"{type(llm).__module__}.{type(llm).__qualname__}"
        raw_max_tokens = getattr(llm, "max_tokens", None)
        max_tokens = (
            int(raw_max_tokens)
            if isinstance(raw_max_tokens, int) and not isinstance(raw_max_tokens, bool)
            else None
        )
        client = getattr(llm, "client", None)
        raw_url = getattr(client, "base_url", None) or getattr(llm, "base_url", None)
        base_url = str(raw_url).strip() if raw_url else None
        return {
            "agent_llm_kind": "live_llm",
            "agent_llm_name": str(getattr(llm, "model", type(llm).__qualname__)),
            "agent_llm_backend": backend,
            "agent_llm_max_tokens": max_tokens,
            "agent_llm_base_url": base_url,
            "agent_stub_max_probes": None,
            "agent_stub_uses_python": None,
        }

    def _config_hash_for_variant(
        self, run_cfg: Mapping[str, Any], ablation_id: str
    ) -> str:
        """Computes a stable SHA-256 fingerprint for one ablation variant."""
        data_cfg = run_cfg.get("data", {})
        mode = str(data_cfg.get("mode", "mimic4")).strip().lower()
        split_cfg = run_cfg.get("split", {})
        model_cfg = run_cfg.get("model", {})
        train_cfg = run_cfg.get("training", {})
        protocol = run_cfg.get("protocol", {})

        enabled_tools = list(resolve_rq2_ablation_tools(ablation_id))
        llm_id = self._agent_llm_identity()
        normalized_data: dict[str, Any] = {"mode": mode}
        for key, val in sorted(data_cfg.items()):
            if key == "mode":
                continue
            normalized_data[key] = str(val) if isinstance(val, Path) else val

        payload = {
            "benchmark": self.name,
            "dataset_id": str(run_cfg["dataset_id"]),
            "task_id": str(run_cfg["task_id"]),
            "model_id": str(model_cfg["id"]),
            "model_target": str(model_cfg.get("target", "StageNet")),
            "model_params": dict(model_cfg.get("params", {})),
            "data": normalized_data,
            "split": {
                "ratios": [float(r) for r in split_cfg.get("ratios", (0.7, 0.15, 0.15))],
                "seeds": [_validate_int_seed(s, "seed") for s in split_cfg.get("seeds", RQ2_SEEDS)],
            },
            "training": dict(sorted(train_cfg.items())),
            "save_seed_artifacts": bool(run_cfg.get("save_seed_artifacts", False)),
            "ablation_id": ablation_id,
            "protocol": {
                "percentages": _validate_percentages(
                    protocol.get("percentages", RQ2_PERCENTAGES)
                ),
                "ablation_strategy": str(protocol.get("ablation_strategy", "zero")),
                "sample_filter_mode": str(
                    protocol.get("sample_filter_mode", "predicted")
                ),
                "pos_threshold": float(protocol.get("pos_threshold", 0.5)),
                "neg_threshold": float(protocol.get("neg_threshold", 0.5)),
                "agent_tools": enabled_tools,
                "agent_max_steps": int(protocol.get("agent_max_steps", 6)),
                **llm_id,
            },
            "is_smoke_test": bool(run_cfg.get("is_smoke_test", False)),
        }
        canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def saved(self, ev: Evaluation, output_dir: Path | None) -> Result | None:
        """Returns cached ``Result`` when ``result.json`` matches version and config hash."""
        if output_dir is None or self.force:
            return None
        path = self.run_output_dir(ev, output_dir) / "result.json"
        if not path.is_file():
            return None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != ev.params["version"]:
            return None
        if ev in self.run_configs:
            _, run_cfg, ablation_id = self.run_configs[ev]
            expected_hash = self._config_hash_for_variant(run_cfg, ablation_id)
            if data.get("metadata", {}).get("config_hash") != expected_hash:
                return None
        return Result("success", data["metrics"], data["metadata"])

    def run(self) -> dict[Evaluation, Result]:
        """Executes all configured tool ablations using ``env['paths']``."""
        paths = self.env.get("paths", {})
        cache_dir = paths.get("cache_dir")
        output_dir = paths.get("output_dir")
        return self.evaluate(
            list(self.run_configs.keys()),
            Path(cache_dir) if cache_dir else None,
            Path(output_dir) if output_dir else None,
        )

    def _load_mimic4_dataset(
        self, data_cfg: Mapping[str, Any], cache_dir: Path | None
    ) -> Any:
        if "target" in data_cfg:
            cfg = dict(data_cfg)
            target = _resolve(cfg.pop("target"))
            return target(
                **cfg,
                dev=self.dev,
                cache_dir=str(cache_dir) if cache_dir else None,
            )

        from pyhealth.datasets import MIMIC4EHRDataset

        root = data_cfg.get("root")
        if not root:
            raise ValueError("data.root is required when data.mode == 'mimic4'.")
        input_dir = self.env.get("paths", {}).get("input_dir")
        resolved_root = str(root)
        if (
            input_dir
            and "://" not in resolved_root
            and not Path(resolved_root).is_absolute()
        ):
            resolved_root = str(Path(input_dir) / resolved_root)
        tables = list(
            data_cfg.get("tables", ["diagnoses_icd", "procedures_icd", "labevents"])
        )
        return MIMIC4EHRDataset(
            root=resolved_root,
            tables=tables,
            dev=self.dev,
            cache_dir=str(cache_dir) if cache_dir else None,
        )

    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        results: dict[Evaluation, Result] = {}
        pending_by_group: dict[int, list[tuple[Evaluation, Mapping[str, Any], str]]] = {}

        for ev in evaluations:
            if (hit := self.saved(ev, output_dir)) is not None:
                results[ev] = hit
                continue
            group_idx, run_cfg, ablation_id = self.run_configs[ev]
            pending_by_group.setdefault(group_idx, []).append((ev, run_cfg, ablation_id))

        for items in pending_by_group.values():
            run_cfg = items[0][1]
            ablation_evs = [(ev, ab_id) for ev, _, ab_id in items]
            try:
                if output_dir is not None:
                    for ev, _ in ablation_evs:
                        (self.run_output_dir(ev, output_dir) / "result.json").unlink(
                            missing_ok=True
                        )
                group_results, observed_pids = self._evaluate_group(
                    run_cfg=run_cfg,
                    ablation_evs=ablation_evs,
                    cache_dir=cache_dir,
                    output_dir=output_dir,
                )
                for ev, _ in ablation_evs:
                    res = group_results[ev]
                    payload = {
                        "version": ev.params["version"],
                        "metrics": res.metrics,
                        "metadata": res.metadata,
                    }
                    _assert_no_patient_identifiers(payload, observed_pids)
                    if output_dir is not None:
                        _write_json(
                            self.run_output_dir(ev, output_dir) / "result.json",
                            payload,
                        )
                    results[ev] = res
            except Exception as exc:
                logger.exception(
                    "[failed] %s / %s / %s tool ablations",
                    run_cfg["dataset_id"],
                    run_cfg["task_id"],
                    run_cfg["model"]["id"],
                )
                err_res = Result(
                    "failed",
                    {},
                    {"error": str(exc), "error_type": type(exc).__name__},
                )
                for ev, _ in ablation_evs:
                    results[ev] = err_res

        return results

    def _evaluate_group(
        self,
        *,
        run_cfg: Mapping[str, Any],
        ablation_evs: Sequence[tuple[Evaluation, str]],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> tuple[dict[Evaluation, Result], set[str]]:
        """Trains/loads StageNet once per seed and scores all pending ablations on it."""
        from pyhealth.datasets import get_dataloader, split_by_patient
        from pyhealth.models import StageNet
        from pyhealth.tasks import MortalityPredictionStageNetMIMIC4
        from pyhealth.trainer import Trainer
        from pyhealth.utils import set_seed

        data_cfg = dict(run_cfg.get("data", {"mode": "mimic4"}))
        mode = str(data_cfg.get("mode", "mimic4")).strip().lower()
        split_cfg = dict(run_cfg.get("split", {}))
        ratios = tuple(float(r) for r in split_cfg.get("ratios", (0.7, 0.15, 0.15)))
        seeds = [_validate_int_seed(s, "seed") for s in split_cfg.get("seeds", RQ2_SEEDS)]
        padding = _validate_int_seed(int(data_cfg.get("padding", 2)), "padding")

        ckpt_root_raw = data_cfg.get("ckpt_dir")
        ckpt_root = Path(ckpt_root_raw) if ckpt_root_raw else None
        if (
            ckpt_root is not None
            and len(seeds) > 1
            and not all((ckpt_root / f"seed{s}").is_dir() for s in seeds)
        ):
            raise ValueError(
                "Multi-seed evaluation with pre-trained checkpoints requires per-seed "
                f"subdirectories ({ckpt_root}/seed<seed>/) so no seed evaluates on its "
                "own training patients."
            )

        model_cfg = dict(run_cfg["model"])
        model_target = (
            _resolve(model_cfg["target"]) if "target" in model_cfg else StageNet
        )
        model_params = dict(
            model_cfg.get(
                "params",
                {
                    "embedding_dim": 64,
                    "chunk_size": 32,
                    "levels": 3,
                    "dropout": 0.3,
                },
            )
        )

        training_cfg = dict(run_cfg.get("training", {}))
        batch_size = _validate_positive_int(
            int(training_cfg.get("batch_size", 16)), "batch_size"
        )
        eval_batch_size = _validate_positive_int(
            int(training_cfg.get("eval_batch_size", batch_size)), "eval_batch_size"
        )
        epochs = _validate_positive_int(int(training_cfg.get("epochs", 10)), "epochs")
        pred_metrics = list(training_cfg.get("metrics", ["roc_auc", "pr_auc"]))
        optimizer_cfg = dict(training_cfg.get("optimizer", {}))
        trainer_kwargs = dict(training_cfg.get("trainer", {}))
        save_artifacts = bool(run_cfg.get("save_seed_artifacts", False))

        protocol = dict(run_cfg.get("protocol", {}))
        percentages = _validate_percentages(
            protocol.get("percentages", RQ2_PERCENTAGES)
        )
        ablation_strategy = str(protocol.get("ablation_strategy", "zero"))
        sample_filter_mode = str(protocol.get("sample_filter_mode", "predicted"))
        pos_threshold = float(protocol.get("pos_threshold", 0.5))
        neg_threshold_raw = protocol.get("neg_threshold", 0.5)
        neg_threshold = (
            None if neg_threshold_raw is None else float(neg_threshold_raw)
        )
        sample_filter = make_attribution_sample_filter(
            mode=sample_filter_mode,
            pos_threshold=pos_threshold,
            neg_threshold=neg_threshold,
        )
        agent_max_steps = _validate_positive_int(
            int(protocol.get("agent_max_steps", 6)), "agent_max_steps"
        )
        quiet_eval = bool(protocol.get("quiet", True))

        requested_cred = protocol.get("credentialed_data")
        if mode == "mimic4":
            if requested_cred is False:
                raise PermissionError(
                    "protocol.credentialed_data=False is forbidden for MIMIC-IV runs; "
                    "MIMIC-IV data is always credentialed."
                )
            is_credentialed = True
        else:
            is_credentialed = (
                bool(requested_cred) if requested_cred is not None else False
            )

        base_dataset = (
            self._load_mimic4_dataset(data_cfg, cache_dir)
            if mode == "mimic4"
            else None
        )
        synthetic_cohort = (
            build_synthetic_stagenet_mortality_samples(
                n_patients=int(data_cfg.get("n_patients", 120)),
                seed=int(data_cfg.get("cohort_seed", 2026)),
            )
            if mode == "synthetic"
            else None
        )
        task_obj = (
            _resolve(data_cfg["task_target"])(**data_cfg.get("task_params", {}))
            if "task_target" in data_cfg
            else MortalityPredictionStageNetMIMIC4(padding=padding)
        )

        artifact_root: Path | None = None
        if output_dir is not None:
            base_root = output_dir / "dev" if self.dev else output_dir
            artifact_root = (
                base_root
                / str(run_cfg["dataset_id"])
                / str(run_cfg["task_id"])
                / str(model_cfg["id"])
            )

        observed_patient_ids: set[str] = set()
        pred_seed_runs: list[dict[str, float]] = []
        seeds_metadata: dict[str, Any] = {}
        seed_model_fingerprints: dict[str, str] = {}
        seed_split_fingerprints: dict[str, str] = {}

        ablation_ids = [ab_id for _, ab_id in ablation_evs]
        ablation_seed_runs: dict[str, list[dict[str, float]]] = {
            ab_id: [] for ab_id in ablation_ids
        }
        ablation_token_sources: dict[str, str] = {}
        ablation_tool_calls: dict[str, dict[str, int]] = {
            ab_id: {t: 0 for t in RQ2_CANONICAL_TOOLS} for ab_id in ablation_ids
        }
        ablation_fallback_samples: dict[str, int] = {ab_id: 0 for ab_id in ablation_ids}

        for seed in seeds:
            seed_ckpt_dir: Path | None = None
            if ckpt_root is not None:
                candidate = ckpt_root / f"seed{seed}"
                seed_ckpt_dir = candidate if candidate.is_dir() else ckpt_root

            if mode == "synthetic":
                assert synthetic_cohort is not None
                train_ds, val_ds, test_ds = split_synthetic_stagenet_mortality(
                    synthetic_cohort,
                    ratios=ratios,
                    seed=seed,
                    padding=padding,
                )
            elif seed_ckpt_dir is not None:
                in_procs, out_procs = _load_saved_processors_from_dir(seed_ckpt_dir)
                full_sample_ds = base_dataset.set_task(
                    task_obj,
                    input_processors=in_procs,
                    output_processors=out_procs,
                )
                train_ds, val_ds, test_ds = split_by_patient(
                    full_sample_ds, list(ratios), seed=seed
                )
                _verify_ckpt_split(seed_ckpt_dir, (train_ds, val_ds, test_ds))
            else:
                split = PatientSplit(ratios=ratios, seed=seed)
                train_ds, val_ds, test_ds = base_dataset.set_task(task_obj, split=split)
                if (
                    save_artifacts
                    and artifact_root is not None
                    and getattr(train_ds, "path", None)
                ):
                    _save_processors_and_split(
                        (train_ds, val_ds, test_ds), artifact_root / f"seed{seed}"
                    )

            for part in (train_ds, val_ds, test_ds):
                observed_patient_ids.update(
                    str(pid) for pid in getattr(part, "patient_to_index", {})
                )

            split_counts = {
                "n_train_samples": len(train_ds),
                "n_val_samples": len(val_ds),
                "n_test_samples": len(test_ds),
                "n_train_patients": len(train_ds.patient_to_index),
                "n_val_patients": len(val_ds.patient_to_index),
                "n_test_patients": len(test_ds.patient_to_index),
            }

            trainer_logger = logging.getLogger(Trainer.__module__)
            prior_handlers = list(trainer_logger.handlers)
            try:
                set_seed(seed)
                model = model_target(dataset=train_ds, **model_params)
                write_train_logs = bool(
                    save_artifacts
                    and artifact_root is not None
                    and seed_ckpt_dir is None
                )
                trainer = Trainer(
                    model=model,
                    metrics=pred_metrics,
                    device=self.device,
                    enable_logging=write_train_logs,
                    output_path=str(artifact_root) if write_train_logs else None,
                    exp_name=f"seed{seed}",
                )
                if seed_ckpt_dir is not None:
                    ckpt_path = seed_ckpt_dir / "best.ckpt"
                    if not ckpt_path.is_file():
                        ckpt_path = seed_ckpt_dir / "last.ckpt"
                    if not ckpt_path.is_file():
                        raise FileNotFoundError(
                            f"Checkpoint file not found at {seed_ckpt_dir / 'best.ckpt'} "
                            f"or {seed_ckpt_dir / 'last.ckpt'}."
                        )
                    trainer.load_ckpt(str(ckpt_path))
                else:
                    val_loader = (
                        get_dataloader(val_ds, batch_size, shuffle=False)
                        if len(val_ds) > 0
                        else None
                    )
                    train_args = dict(trainer_kwargs)
                    if val_loader is not None and "monitor" not in train_args:
                        train_args["monitor"] = "loss"
                        train_args["monitor_criterion"] = "min"
                    if val_loader is None:
                        train_args.pop("monitor", None)
                        train_args.pop("monitor_criterion", None)
                    trainer.train(
                        train_dataloader=get_dataloader(
                            train_ds, batch_size, shuffle=True, seed=seed
                        ),
                        val_dataloader=val_loader,
                        epochs=epochs,
                        **(
                            {"optimizer_class": _resolve(optimizer_cfg["target"])}
                            if "target" in optimizer_cfg
                            else {}
                        ),
                        optimizer_params=optimizer_cfg.get("params", {"lr": 1e-3}),
                        load_best_model_at_last=val_loader is not None,
                        **train_args,
                    )

                test_loader = get_dataloader(
                    test_ds, eval_batch_size, shuffle=False
                )
                pred_scores_raw = trainer.evaluate(test_loader)
            finally:
                for h in list(trainer_logger.handlers):
                    if h not in prior_handlers:
                        trainer_logger.removeHandler(h)
                        h.close()

            pred_scores = {str(k): float(v) for k, v in pred_scores_raw.items()}
            pred_seed_runs.append(pred_scores)
            model.eval()
            model_fp = _model_state_fingerprint(model)
            split_fp = _split_fingerprint(train_ds, val_ds, test_ds)
            seed_model_fingerprints[str(seed)] = model_fp
            seed_split_fingerprints[str(seed)] = split_fp

            with (
                contextlib.redirect_stdout(io.StringIO())
                if quiet_eval
                else contextlib.nullcontext()
            ):
                precomputed_counts = _count_filtered_samples(
                    model, test_loader, sample_filter
                )

            for ablation_id in ablation_ids:
                enabled_tools = resolve_rq2_ablation_tools(ablation_id)
                interp = build_stagenet_interpreters(
                    model,
                    methods=("llm_agent",),
                    agent_llm=self.agent_llm,
                    agent_tools=enabled_tools,
                    agent_max_steps=agent_max_steps,
                    credentialed_data=bool(is_credentialed),
                    seed=seed,
                )["llm_agent"]
                report = evaluate_interpreter_faithfulness_and_cost(
                    model,
                    test_loader,
                    interp,
                    percentages=percentages,
                    ablation_strategy=ablation_strategy,
                    sample_filter=sample_filter,
                    quiet=quiet_eval,
                    _precomputed_sample_counts=precomputed_counts,
                )
                ablation_seed_runs[ablation_id].append(
                    {
                        "comprehensiveness": report["comprehensiveness"],
                        "sufficiency": report["sufficiency"],
                        "wall_time_seconds": report["wall_time_seconds"],
                        "wall_time_per_sample_seconds": report[
                            "wall_time_per_sample_seconds"
                        ],
                        "llm_calls": float(report["llm_calls"]),
                        "llm_calls_per_sample": report["llm_calls_per_sample"],
                        "prompt_tokens": float(report["prompt_tokens"]),
                        "completion_tokens": float(report["completion_tokens"]),
                        "total_tokens": float(report["total_tokens"]),
                        "tokens_per_sample": report["tokens_per_sample"],
                    }
                )
                ablation_token_sources[ablation_id] = str(report["token_count_source"])
                for tool_name, count in report["tool_calls"].items():
                    ablation_tool_calls[ablation_id][tool_name] = (
                        ablation_tool_calls[ablation_id].get(tool_name, 0) + int(count)
                    )
                ablation_fallback_samples[ablation_id] += int(
                    report["fallback_samples"]
                )

            seeds_metadata[str(seed)] = {
                "model_fingerprint": model_fp,
                "split_fingerprint": split_fp,
                "split_counts": split_counts,
                "evaluation_sample_counts": precomputed_counts,
                "predictive_metrics": {
                    k: _clean_json_float(v) for k, v in pred_scores.items()
                },
            }
            for part in (train_ds, val_ds, test_ds):
                close_fn = getattr(part, "close", None)
                if callable(close_fn):
                    close_fn()
            gc.collect()

        pred_summary = summarize(pred_seed_runs)
        llm_id = self._agent_llm_identity()
        is_smoke_test = bool(
            run_cfg.get(
                "is_smoke_test",
                "demo" in str(run_cfg["dataset_id"]).lower(),
            )
        )

        out_results: dict[Evaluation, Result] = {}
        for ev, ablation_id in ablation_evs:
            enabled_tools = list(resolve_rq2_ablation_tools(ablation_id))
            removed_tool = RQ2_TOOL_REMOVED[ablation_id]
            summarized_agent = summarize(ablation_seed_runs[ablation_id])
            agent_entry: dict[str, Any] = {
                **summarized_agent,
                "token_count_source": ablation_token_sources.get(ablation_id, "none"),
                "tool_calls": dict(ablation_tool_calls[ablation_id]),
            }
            if ablation_fallback_samples[ablation_id] > 0:
                agent_entry["fallback_samples"] = int(
                    ablation_fallback_samples[ablation_id]
                )

            flat_metrics: dict[str, dict[str, float]] = {
                f"predictive/{k}": v for k, v in pred_summary.items()
            }
            for m_name, m_val in summarized_agent.items():
                flat_metrics[f"llm_agent/{m_name}"] = dict(m_val)
            flat_metrics = dict(sorted(flat_metrics.items()))

            metadata: dict[str, Any] = {
                "benchmark": self.name,
                "config_hash": self._config_hash_for_variant(run_cfg, ablation_id),
                "dataset_id": str(run_cfg["dataset_id"]),
                "task_id": str(run_cfg["task_id"]),
                "model_id": str(model_cfg["id"]),
                "ablation_id": ablation_id,
                "ablation_label": RQ2_TOOL_ABLATION_LABELS[ablation_id],
                "removed_tool": removed_tool,
                "enabled_tools": enabled_tools,
                "data_mode": mode,
                "credentialed_data": bool(is_credentialed),
                "is_smoke_test": is_smoke_test,
                "wall_time_scope": "interpreter_attribute_only",
                "seed_model_fingerprints": dict(seed_model_fingerprints),
                "seed_split_fingerprints": dict(seed_split_fingerprints),
                "protocol": {
                    "percentages": percentages,
                    "ablation_strategy": ablation_strategy,
                    "sample_filter_mode": sample_filter_mode,
                    "pos_threshold": pos_threshold,
                    "neg_threshold": neg_threshold,
                    "split_ratios": list(ratios),
                    "seeds": seeds,
                    "methods": ["llm_agent"],
                    "agent_tools": enabled_tools,
                    "agent_max_steps": agent_max_steps,
                    **llm_id,
                },
                "predictive_metrics": pred_summary,
                "methods": {"llm_agent": agent_entry},
                "seeds": seeds_metadata,
            }
            out_results[ev] = Result("success", flat_metrics, metadata)

        return out_results, observed_patient_ids


def _extract_stat(entry: Mapping[str, Any], key: str) -> dict[str, float] | None:
    raw = entry.get(key)
    if not isinstance(raw, Mapping) or "mean" not in raw:
        return None
    return {
        "mean": float(raw["mean"]),
        "std": float(raw.get("std", 0.0)),
    }


def _row_from_method_entry(
    *,
    key: str,
    display_name: str,
    category: str,
    entry: Mapping[str, Any],
    removed_tool: str | None = None,
    enabled_tools: list[str] | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "display_name": display_name,
        "category": category,
        "removed_tool": removed_tool,
        "enabled_tools": enabled_tools,
        "version": version,
        "comprehensiveness": _extract_stat(entry, "comprehensiveness"),
        "sufficiency": _extract_stat(entry, "sufficiency"),
        "delta_comp_vs_full": None,
        "delta_suff_vs_full": None,
        "llm_calls": _extract_stat(entry, "llm_calls") or {"mean": 0.0, "std": 0.0},
        "llm_calls_per_sample": _extract_stat(entry, "llm_calls_per_sample")
        or {"mean": 0.0, "std": 0.0},
        "total_tokens": _extract_stat(entry, "total_tokens")
        or {"mean": 0.0, "std": 0.0},
        "tokens_per_sample": _extract_stat(entry, "tokens_per_sample")
        or {"mean": 0.0, "std": 0.0},
        "wall_time_seconds": _extract_stat(entry, "wall_time_seconds")
        or {"mean": 0.0, "std": 0.0},
        "wall_time_per_sample_seconds": _extract_stat(
            entry, "wall_time_per_sample_seconds"
        )
        or {"mean": 0.0, "std": 0.0},
        "token_count_source": str(entry.get("token_count_source", "none")),
        "tool_calls": {
            str(k): int(v) for k, v in (entry.get("tool_calls") or {}).items()
        },
        "fallback_samples": int(entry.get("fallback_samples", 0)),
    }


def load_rq2_main_table_rows(
    result_path: str | Path | None = None,
    *,
    ablation_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Loads BTY-85 baseline and BTY-86 tool-ablation results into a unified table model.

    Args:
        result_path: Optional path to a BTY-85 ``result.json`` containing the
            non-agent attribution baselines (and optionally baseline ``llm_agent``).
        ablation_dir: Optional directory containing per-variant subdirectories
            ``<ablation_id>/result.json``. When omitted and ``result_path`` is
            provided, defaults to ``result_path.parent / "ablations"`` if that
            directory exists.

    Returns:
        Dictionary with ``dataset_id``, ``task_id``, ``model_id``, ``seeds``,
        ``percentages``, ``predictive_metrics``, ``agent_llm_kind``,
        ``agent_llm_name``, ``is_smoke_test``, ``shared_checkpoint_verified``,
        ``sources``, and ordered ``rows`` (non-agent baselines, full agent, and
        single-tool ablations with deltas relative to ``full``).

    Raises:
        FileNotFoundError: If neither ``result_path`` nor any ablation
            ``result.json`` can be found.
        ValueError: If baseline and ablation artifacts disagree on ``dataset_id``,
            ``task_id``, ``seeds``, or ``percentages``.
    """
    base_data: dict[str, Any] | None = None
    resolved_result = Path(result_path) if result_path is not None else None
    if resolved_result is not None:
        if not resolved_result.is_file():
            raise FileNotFoundError(f"Base result.json not found: {resolved_result}")
        base_data = json.loads(resolved_result.read_text(encoding="utf-8"))

    resolved_ab_dir: Path | None = None
    if ablation_dir is not None:
        resolved_ab_dir = Path(ablation_dir)
        if not resolved_ab_dir.is_dir():
            raise FileNotFoundError(f"Ablation directory not found: {resolved_ab_dir}")
    elif resolved_result is not None:
        candidate_dir = resolved_result.parent / "ablations"
        if candidate_dir.is_dir():
            resolved_ab_dir = candidate_dir

    ablation_payloads: dict[str, tuple[Path, dict[str, Any]]] = {}
    if resolved_ab_dir is not None:
        for ab_id in RQ2_ALL_TOOL_ABLATIONS:
            cand = resolved_ab_dir / ab_id / "result.json"
            if cand.is_file():
                ablation_payloads[ab_id] = (
                    cand,
                    json.loads(cand.read_text(encoding="utf-8")),
                )

    if base_data is None and not ablation_payloads:
        raise FileNotFoundError(
            "Provide at least one of result_path or an ablation_dir containing "
            "<ablation_id>/result.json files."
        )

    anchor = base_data if base_data is not None else next(iter(ablation_payloads.values()))[1]
    anchor_meta = anchor["metadata"]
    anchor_proto = anchor_meta["protocol"]
    dataset_id = str(anchor_meta["dataset_id"])
    task_id = str(anchor_meta["task_id"])
    model_id = str(anchor_meta["model_id"])
    seeds = list(anchor_proto["seeds"])
    split_ratios = [float(r) for r in anchor_proto.get("split_ratios", (0.7, 0.15, 0.15))]
    percentages = list(anchor_proto["percentages"])
    ablation_strategy = str(anchor_proto.get("ablation_strategy", "zero"))
    sample_filter_mode = str(anchor_proto.get("sample_filter_mode", "predicted"))
    pos_threshold = float(anchor_proto.get("pos_threshold", 0.5))
    neg_threshold = anchor_proto.get("neg_threshold", 0.5)

    ab_llm_signature: tuple[Any, ...] | None = None
    for ab_id, (path, payload) in ablation_payloads.items():
        meta = payload["metadata"]
        proto = meta["protocol"]
        expected_tools = resolve_rq2_ablation_tools(ab_id)
        if meta.get("ablation_id") != ab_id or tuple(meta.get("enabled_tools", ())) != expected_tools:
            raise ValueError(
                f"Ablation artifact {path} metadata (ablation_id={meta.get('ablation_id')!r}, "
                f"enabled_tools={meta.get('enabled_tools')!r}) does not match directory {ab_id!r}."
            )
        if (
            str(meta["dataset_id"]) != dataset_id
            or str(meta["task_id"]) != task_id
            or str(meta["model_id"]) != model_id
            or list(proto["seeds"]) != seeds
            or [float(r) for r in proto.get("split_ratios", (0.7, 0.15, 0.15))] != split_ratios
            or list(proto["percentages"]) != percentages
            or str(proto.get("ablation_strategy", "zero")) != ablation_strategy
            or str(proto.get("sample_filter_mode", "predicted")) != sample_filter_mode
            or float(proto.get("pos_threshold", 0.5)) != pos_threshold
            or proto.get("neg_threshold", 0.5) != neg_threshold
        ):
            raise ValueError(
                f"Ablation artifact {path} ({ab_id}) does not match shared protocol "
                f"(dataset={dataset_id}, task={task_id}, model={model_id}, "
                f"seeds={seeds}, split_ratios={split_ratios}, percentages={percentages}, "
                f"filter={sample_filter_mode})."
            )
        cur_sig = (
            proto.get("agent_llm_kind"),
            proto.get("agent_llm_name"),
            proto.get("agent_llm_backend"),
            proto.get("agent_llm_max_tokens"),
            proto.get("agent_llm_base_url"),
            proto.get("agent_max_steps"),
        )
        if ab_llm_signature is None:
            ab_llm_signature = cur_sig
        elif cur_sig != ab_llm_signature:
            raise ValueError(
                f"Ablation artifact {path} ({ab_id}) uses incompatible agent backend/budget "
                f"{cur_sig!r} vs {ab_llm_signature!r}."
            )

    rows: list[dict[str, Any]] = []
    if base_data is not None:
        base_methods = base_data["metadata"].get("methods", {})
        for method_key in _NON_AGENT_ORDER:
            if method_key in base_methods:
                rows.append(
                    _row_from_method_entry(
                        key=method_key,
                        display_name=RQ2_BASELINE_DISPLAY_NAMES.get(
                            method_key, method_key
                        ),
                        category="baseline",
                        entry=base_methods[method_key],
                        version=str(base_data.get("version", "")),
                    )
                )

    agent_llm_kind = anchor_proto.get("agent_llm_kind")
    agent_llm_name = anchor_proto.get("agent_llm_name")
    ablation_model_fps: list[dict[str, str]] = []
    ablation_split_fps: list[dict[str, str]] = []
    expected_seed_keys = {str(s) for s in seeds}

    if ablation_payloads:
        first_ab = next(iter(ablation_payloads.values()))[1]["metadata"]["protocol"]
        agent_llm_kind = first_ab.get("agent_llm_kind")
        agent_llm_name = first_ab.get("agent_llm_name")
        for ab_id, (_, payload) in ablation_payloads.items():
            meta = payload["metadata"]
            entry = meta["methods"]["llm_agent"]
            mfps = meta.get("seed_model_fingerprints")
            if isinstance(mfps, Mapping) and set(map(str, mfps.keys())) == expected_seed_keys:
                ablation_model_fps.append({str(k): str(v) for k, v in mfps.items()})
            sfps = meta.get("seed_split_fingerprints")
            if isinstance(sfps, Mapping) and set(map(str, sfps.keys())) == expected_seed_keys:
                ablation_split_fps.append({str(k): str(v) for k, v in sfps.items()})
            rows.append(
                _row_from_method_entry(
                    key=f"llm_agent:{ab_id}",
                    display_name=RQ2_TOOL_ABLATION_LABELS.get(ab_id, ab_id),
                    category="agent_full" if ab_id == "full" else "agent_ablation",
                    entry=entry,
                    removed_tool=meta.get("removed_tool", RQ2_TOOL_REMOVED.get(ab_id)),
                    enabled_tools=list(
                        meta.get("enabled_tools", resolve_rq2_ablation_tools(ab_id))
                    ),
                    version=str(payload.get("version", "")),
                )
            )
    elif base_data is not None and "llm_agent" in base_data["metadata"].get("methods", {}):
        rows.append(
            _row_from_method_entry(
                key="llm_agent:full",
                display_name=RQ2_TOOL_ABLATION_LABELS["full"],
                category="agent_full",
                entry=base_data["metadata"]["methods"]["llm_agent"],
                removed_tool=None,
                enabled_tools=list(RQ2_CANONICAL_TOOLS),
                version=str(base_data.get("version", "")),
            )
        )

    shared_ckpt_verified = (
        len(ablation_model_fps) == len(ablation_payloads)
        and len(ablation_model_fps) > 0
        and all(fp == ablation_model_fps[0] for fp in ablation_model_fps)
    )
    shared_split_verified = (
        len(ablation_split_fps) == len(ablation_payloads)
        and len(ablation_split_fps) > 0
        and all(fp == ablation_split_fps[0] for fp in ablation_split_fps)
    )

    full_row = next((r for r in rows if r["key"] == "llm_agent:full"), None)
    if full_row is not None and shared_ckpt_verified and shared_split_verified:
        full_comp = full_row["comprehensiveness"]["mean"] if full_row["comprehensiveness"] else None
        full_suff = full_row["sufficiency"]["mean"] if full_row["sufficiency"] else None
        for row in rows:
            if row["category"] == "agent_ablation":
                if full_comp is not None and row["comprehensiveness"] is not None:
                    row["delta_comp_vs_full"] = round(
                        row["comprehensiveness"]["mean"] - full_comp, 10
                    )
                if full_suff is not None and row["sufficiency"] is not None:
                    row["delta_suff_vs_full"] = round(
                        row["sufficiency"]["mean"] - full_suff, 10
                    )

    return {
        "dataset_id": dataset_id,
        "task_id": task_id,
        "model_id": model_id,
        "seeds": seeds,
        "split_ratios": split_ratios,
        "percentages": percentages,
        "is_smoke_test": bool(anchor_meta.get("is_smoke_test", False)),
        "wall_time_scope": str(
            anchor_meta.get("wall_time_scope", "interpreter_attribute_only")
        ),
        "agent_llm_kind": agent_llm_kind,
        "agent_llm_name": agent_llm_name,
        "shared_checkpoint_verified": shared_ckpt_verified,
        "shared_split_verified": shared_split_verified,
        "predictive_metrics": dict(anchor_meta.get("predictive_metrics", {})),
        "sources": {
            "base_result": str(resolved_result) if resolved_result else None,
            "ablations": {ab_id: str(p) for ab_id, (p, _) in ablation_payloads.items()},
        },
        "rows": rows,
    }


def _fmt_mean_std(stat: Mapping[str, float] | None, *, latex: bool = False) -> str:
    if not stat:
        return "N/A"
    sep = r" $\pm$ " if latex else "±"
    return f"{stat['mean']:.4f}{sep}{stat['std']:.4f}"


def _fmt_delta(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:+.4f}"


def _escape_latex(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%")


def format_rq2_main_table_markdown(table_data: Mapping[str, Any]) -> str:
    """Renders RQ2 main faithfulness, cost, and tool-usage tables in Markdown."""
    pred = table_data.get("predictive_metrics", {})
    roc_str = _fmt_mean_std(pred.get("roc_auc"))
    pr_str = _fmt_mean_std(pred.get("pr_auc"))
    lines = [
        f"# RQ2 Main Table: `{table_data['dataset_id']}` / `{table_data['task_id']}` (`{table_data['model_id']}`)",
        "",
        f"- **Seeds:** `{table_data['seeds']}` | **Percentages:** `{table_data['percentages']}`",
        f"- **Predictive StageNet Test Metrics:** `ROC-AUC = {roc_str}`, `PR-AUC = {pr_str}`",
        f"- **Agent Backend:** `{table_data.get('agent_llm_kind')}` (`{table_data.get('agent_llm_name')}`)",
        f"- **Shared Checkpoint Verified:** `{table_data.get('shared_checkpoint_verified')}` | **Shared Split Verified:** `{table_data.get('shared_split_verified')}`",
        f"- **Wall-Time Scope:** `{table_data.get('wall_time_scope')}`",
    ]
    if table_data.get("is_smoke_test"):
        lines.append(
            "- **Note:** Marked `is_smoke_test = true` (pipeline verification only, not a clinical benchmark comparison)."
        )
    lines.extend(
        [
            "",
            "## Faithfulness & Cost",
            "",
            "| Method | Comp (higher) | ΔComp vs Full | Suff (lower) | ΔSuff vs Full | LLM Calls | Tokens / Sample | Wall s / Sample |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in table_data["rows"]:
        lines.append(
            f"| {row['display_name']} | "
            f"{_fmt_mean_std(row['comprehensiveness'])} | "
            f"{_fmt_delta(row['delta_comp_vs_full'])} | "
            f"{_fmt_mean_std(row['sufficiency'])} | "
            f"{_fmt_delta(row['delta_suff_vs_full'])} | "
            f"{row['llm_calls']['mean']:.1f} | "
            f"{row['tokens_per_sample']['mean']:.1f} | "
            f"{row['wall_time_per_sample_seconds']['mean']:.4f} |"
        )

    agent_rows = [
        r for r in table_data["rows"] if r["category"] in ("agent_full", "agent_ablation")
    ]
    if agent_rows:
        lines.extend(
            [
                "",
                "## Agent Tool-Usage Audit (Total Calls Across Seeds)",
                "",
                "| Variant | Removed Tool | `perturb_inputs` | `read_gradients` | `call_interpreter` | `run_python` |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in agent_rows:
            tc = row.get("tool_calls", {})
            removed = f"`{row['removed_tool']}`" if row.get("removed_tool") else "none"
            lines.append(
                f"| {row['display_name']} | {removed} | "
                f"{tc.get('perturb_inputs', 0)} | "
                f"{tc.get('read_gradients', 0)} | "
                f"{tc.get('call_interpreter', 0)} | "
                f"{tc.get('run_python', 0)} |"
            )

    lines.append("")
    return "\n".join(lines)


def format_rq2_main_table_latex(table_data: Mapping[str, Any]) -> str:
    """Renders the RQ2 paper main table as a ``booktabs`` LaTeX ``table`` environment."""
    dataset_lbl = _escape_latex(str(table_data["dataset_id"]))
    task_lbl = _escape_latex(str(table_data["task_id"]))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Method & Comp ($\uparrow$) & Suff ($\downarrow$) & LLM Calls & Tok / Sample & Wall s / Sample \\",
        r"\midrule",
    ]
    prev_cat: str | None = None
    for row in table_data["rows"]:
        cat = row["category"]
        if prev_cat == "baseline" and cat != "baseline":
            lines.append(r"\midrule")
        name = _escape_latex(str(row["display_name"]))
        if cat == "agent_full":
            name = rf"\textbf{{{name}}}"
        lines.append(
            f"{name} & "
            f"{_fmt_mean_std(row['comprehensiveness'], latex=True)} & "
            f"{_fmt_mean_std(row['sufficiency'], latex=True)} & "
            f"{row['llm_calls']['mean']:.1f} & "
            f"{row['tokens_per_sample']['mean']:.1f} & "
            f"{row['wall_time_per_sample_seconds']['mean']:.4f} \\\\"
        )
        prev_cat = cat

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                rf"\caption{{RQ2 StageNet attribution faithfulness and cost on "
                rf"\texttt{{{dataset_lbl}}} / \texttt{{{task_lbl}}} "
                rf"(seeds {table_data['seeds']}).}}"
            ),
            rf"\label{{tab:rq2_{table_data['dataset_id']}_{table_data['task_id']}}}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def format_rq2_main_table_csv(table_data: Mapping[str, Any]) -> str:
    """Renders the RQ2 paper main table as RFC-4180 CSV."""
    buf = io.StringIO()
    fieldnames = [
        "key",
        "display_name",
        "category",
        "removed_tool",
        "comprehensiveness_mean",
        "comprehensiveness_std",
        "delta_comp_vs_full",
        "sufficiency_mean",
        "sufficiency_std",
        "delta_suff_vs_full",
        "llm_calls_mean",
        "total_tokens_mean",
        "tokens_per_sample_mean",
        "wall_time_seconds_mean",
        "wall_time_per_sample_seconds_mean",
        "token_count_source",
        "calls_perturb_inputs",
        "calls_read_gradients",
        "calls_call_interpreter",
        "calls_run_python",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in table_data["rows"]:
        comp = row["comprehensiveness"] or {}
        suff = row["sufficiency"] or {}
        tc = row.get("tool_calls", {})
        writer.writerow(
            {
                "key": row["key"],
                "display_name": row["display_name"],
                "category": row["category"],
                "removed_tool": row.get("removed_tool") or "",
                "comprehensiveness_mean": comp.get("mean", ""),
                "comprehensiveness_std": comp.get("std", ""),
                "delta_comp_vs_full": (
                    "" if row["delta_comp_vs_full"] is None else row["delta_comp_vs_full"]
                ),
                "sufficiency_mean": suff.get("mean", ""),
                "sufficiency_std": suff.get("std", ""),
                "delta_suff_vs_full": (
                    "" if row["delta_suff_vs_full"] is None else row["delta_suff_vs_full"]
                ),
                "llm_calls_mean": row["llm_calls"]["mean"],
                "total_tokens_mean": row["total_tokens"]["mean"],
                "tokens_per_sample_mean": row["tokens_per_sample"]["mean"],
                "wall_time_seconds_mean": row["wall_time_seconds"]["mean"],
                "wall_time_per_sample_seconds_mean": row[
                    "wall_time_per_sample_seconds"
                ]["mean"],
                "token_count_source": row["token_count_source"],
                "calls_perturb_inputs": tc.get("perturb_inputs", 0),
                "calls_read_gradients": tc.get("read_gradients", 0),
                "calls_call_interpreter": tc.get("call_interpreter", 0),
                "calls_run_python": tc.get("run_python", 0),
            }
        )
    return buf.getvalue()


def build_rq2_main_table(
    result_path: str | Path | None = None,
    *,
    ablation_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    stem: str = "main_table",
) -> dict[str, Any]:
    """Builds the RQ2 paper main table from aggregate JSON results and optionally saves it.

    Args:
        result_path: Optional path to BTY-85 ``result.json``.
        ablation_dir: Optional directory containing ``<ablation_id>/result.json``
            files produced by :class:`StageNetToolAblationBenchmark`.
        output_dir: Optional directory where ``<stem>.md``, ``<stem>.tex``, and
            ``<stem>.csv`` are written atomically.
        stem: Filename stem for exported table files (default ``"main_table"``).

    Returns:
        Dictionary containing ``table_data``, ``markdown``, ``latex``, ``csv``,
        and ``written_files`` (mapping format key to output :class:`Path`).
    """
    table_data = load_rq2_main_table_rows(result_path, ablation_dir=ablation_dir)
    md = format_rq2_main_table_markdown(table_data)
    tex = format_rq2_main_table_latex(table_data)
    csv_text = format_rq2_main_table_csv(table_data)

    written: dict[str, Path] = {}
    if output_dir is not None:
        out_root = Path(output_dir)
        md_path = out_root / f"{stem}.md"
        tex_path = out_root / f"{stem}.tex"
        csv_path = out_root / f"{stem}.csv"
        _write_text_atomic(md_path, md)
        _write_text_atomic(tex_path, tex)
        _write_text_atomic(csv_path, csv_text)
        written = {"markdown": md_path, "latex": tex_path, "csv": csv_path}

    return {
        "table_data": table_data,
        "markdown": md,
        "latex": tex,
        "csv": csv_text,
        "written_files": written,
    }
