# Author: Junwei He
# Description: RQ2 StageNet + MIMIC-IV mortality attribution faithfulness and cost benchmark (BTY-85).

"""StageNet attribution faithfulness and cost benchmark for RQ2.

Implements step 2 of the RQ2 research protocol (:doc:`/research/rq2_llm_interpreters`):
scores every StageNet-compatible interpreter in :mod:`pyhealth.interpret.methods`—including
:class:`~pyhealth.interpret.methods.LLMAgentInterpreter`, gradient and propagation methods,
perturbation explainers, attribution ensembles, and a random baseline—using
:func:`~pyhealth.metrics.interpretability.evaluate_attribution` (comprehensiveness and
sufficiency at 1%, 5%, 10%, 20% and 50%) on :class:`~pyhealth.models.StageNet` for
:class:`~pyhealth.tasks.MortalityPredictionStageNetMIMIC4` (as well as synthetic
multi-visit StageNet cohorts), while recording LLM token usage and wall-clock time.

Privacy and leakage guarantees:
    - For fresh training runs, patient-level splits (:class:`~pyhealth.datasets.PatientSplit`)
      are passed directly to ``dataset.set_task(task, split=...)`` (and applied prior to
      processor fitting on synthetic cohorts) so vocabularies and imputers fit strictly on
      each seed's training patients. When evaluating a pre-trained ``ckpt_dir``, saved
      train-fitted processors are loaded from the checkpoint directory and the matching
      patient split is reconstructed via :func:`~pyhealth.datasets.split_by_patient`; if
      ``split.json`` is present in the checkpoint directory, train/val/test patient IDs
      are verified against it fail-closed (otherwise callers must match training ratios
      and seeds).
    - Third-party cloud LLM endpoints are blocked fail-closed on credentialed MIMIC-IV data
      by :class:`~pyhealth.interpret.methods.LLMAgentInterpreter`.
    - Aggregate ``result.json`` files are recursively audited prior to disk write to ensure
      no observed patient IDs or identifier-named keys (e.g. ``patient_id``, ``hadm_id``,
      ``visit_id``) are emitted.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import json
import logging
import math
import pickle
import random
import time
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np

from pyhealth.datasets.splitter import PatientSplit

from ._serialization import _resolve
from .base import Benchmark, Evaluation, Result
from .model import _save_processors_and_split, _write_json, summarize

if TYPE_CHECKING:
    from pyhealth.interpret.methods.base_interpreter import BaseInterpreter
    from pyhealth.metrics.interpretability.utils import SampleFilterFn
    from pyhealth.models import BaseModel

logger = logging.getLogger(__name__)

#: Standard RQ2 feature-removal/retention percentages for comprehensiveness and sufficiency.
RQ2_PERCENTAGES: tuple[float, ...] = (1.0, 5.0, 10.0, 20.0, 50.0)

#: Standard RQ2 patient-split evaluation seeds.
RQ2_SEEDS: tuple[int, ...] = (42, 1337, 2024)

#: StageNet-compatible attribution methods compared in RQ2.
RQ2_DEFAULT_METHODS: tuple[str, ...] = (
    "random",
    "ig",
    "deeplift",
    "gim",
    "ig_gim",
    "shap",
    "lime",
    "avg_ensemble",
    "crh_ensemble",
    "var_ensemble",
    "llm_agent",
)

#: Default attribution experts (>= 3 required) used by RQ2 ensemble interpreters.
RQ2_ENSEMBLE_EXPERTS: tuple[str, ...] = ("ig", "deeplift", "gim")

_CANONICAL_METHOD_ALIASES: dict[str, str] = {
    "random": "random",
    "randombaseline": "random",
    "ig": "ig",
    "integratedgradients": "ig",
    "deeplift": "deeplift",
    "gim": "gim",
    "iggim": "ig_gim",
    "integratedgradientgim": "ig_gim",
    "shap": "shap",
    "shapexplainer": "shap",
    "lime": "lime",
    "limeexplainer": "lime",
    "avgensemble": "avg_ensemble",
    "avg": "avg_ensemble",
    "crhensemble": "crh_ensemble",
    "crh": "crh_ensemble",
    "varensemble": "var_ensemble",
    "var": "var_ensemble",
    "llmagent": "llm_agent",
    "llmagentinterpreter": "llm_agent",
    "agent": "llm_agent",
}

_INCOMPATIBLE_STAGENET_METHODS: dict[str, str] = {
    "basicgradient": (
        "BasicGradientSaliencyMaps targets image tensors (image_key='image') and "
        "is incompatible with StageNet temporal EHR inputs."
    ),
    "basicgradientsaliencymaps": (
        "BasicGradientSaliencyMaps targets image tensors (image_key='image') and "
        "is incompatible with StageNet temporal EHR inputs."
    ),
    "gradcam": "GradCAM targets spatial CNN layers and is incompatible with StageNet.",
    "chefer": (
        "CheferRelevance requires Transformer self-attention blocks and is "
        "incompatible with recurrent StageNet layers."
    ),
    "cheferrelevance": (
        "CheferRelevance requires Transformer self-attention blocks and is "
        "incompatible with recurrent StageNet layers."
    ),
    "attentionrollout": (
        "AttentionRollout requires Transformer self-attention blocks and is "
        "incompatible with recurrent StageNet layers."
    ),
    "rawattention": (
        "RawAttention requires Transformer self-attention blocks and is "
        "incompatible with recurrent StageNet layers."
    ),
    "treeshap": (
        "TreeSHAP applies only to GradientBoostedTreeModel and is incompatible "
        "with StageNet."
    ),
}

_FORBIDDEN_IDENTIFIER_KEYS: frozenset[str] = frozenset(
    {"patient_id", "patient_ids", "subject_id", "hadm_id", "visit_id", "stay_id"}
)


def _validate_int_seed(seed: int, name: str = "seed") -> int:
    """Validates an integer parameter while rejecting booleans."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, not {type(seed).__name__}.")
    return int(seed)


def _validate_positive_int(value: int, name: str) -> int:
    """Validates a strictly positive integer parameter while rejecting booleans."""
    parsed = _validate_int_seed(value, name=name)
    if parsed < 1:
        raise ValueError(f"{name} must be >= 1, got {parsed}.")
    return parsed


def _validate_percentages(percentages: Sequence[float]) -> list[float]:
    """Validates a non-empty sequence of unique attribution percentages in ``(0, 100]``."""
    if isinstance(percentages, (str, bytes)) or not isinstance(
        percentages, (Sequence, np.ndarray)
    ):
        raise TypeError("percentages must be a sequence of real numbers in (0, 100].")
    cleaned: list[float] = []
    seen: set[float] = set()
    for raw in percentages:
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Real):
            raise TypeError(
                f"Each percentage must be a real number, not {type(raw).__name__}."
            )
        val = float(raw)
        if not math.isfinite(val) or not (0.0 < val <= 100.0):
            raise ValueError(f"Each percentage must be in (0, 100], got {raw!r}.")
        if val in seen:
            raise ValueError(f"Duplicate percentage {val} in percentages.")
        seen.add(val)
        cleaned.append(val)
    if not cleaned:
        raise ValueError("percentages must contain at least one value in (0, 100].")
    return cleaned


def _validate_probability(value: float, name: str) -> float:
    """Validates a probability threshold in ``[0.0, 1.0]``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number in [0, 1], not {type(value).__name__}.")
    parsed = float(value)
    if not math.isfinite(parsed) or not (0.0 <= parsed <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}.")
    return parsed


def normalize_stagenet_interpreter_name(name: str) -> str:
    """Normalizes an interpreter identifier to its canonical RQ2 StageNet method key.

    Accepts lowercase keys, class names, and hyphen/underscore variants for the 11
    StageNet-compatible RQ2 methods (:data:`RQ2_DEFAULT_METHODS`), and raises an
    informative :class:`ValueError` when an image-, Transformer-attention-, or
    tree-only explainer is requested.

    Args:
        name: Method identifier or class name (for example ``"IntegratedGradients"``,
            ``"ig"``, ``"crh"``, or ``"LLMAgentInterpreter"``).

    Returns:
        Canonical method key in :data:`RQ2_DEFAULT_METHODS`.

    Raises:
        TypeError: If ``name`` is not a string.
        ValueError: If ``name`` is unknown or incompatible with ``StageNet``.

    Examples:
        >>> from pyhealth.benchmarks import normalize_stagenet_interpreter_name
        >>> normalize_stagenet_interpreter_name("IntegratedGradients")
        'ig'
        >>> normalize_stagenet_interpreter_name("LLMAgentInterpreter")
        'llm_agent'
        >>> normalize_stagenet_interpreter_name("CRH")
        'crh_ensemble'
    """
    if not isinstance(name, str):
        raise TypeError(f"Interpreter name must be a string, not {type(name).__name__}.")
    compact = "".join(ch for ch in name.strip().lower() if ch.isalnum())
    if compact in _CANONICAL_METHOD_ALIASES:
        return _CANONICAL_METHOD_ALIASES[compact]
    if compact in _INCOMPATIBLE_STAGENET_METHODS:
        raise ValueError(_INCOMPATIBLE_STAGENET_METHODS[compact])
    raise ValueError(
        f"Unknown StageNet interpreter {name!r}; supported methods are "
        f"{list(RQ2_DEFAULT_METHODS)}."
    )


def make_attribution_sample_filter(
    mode: str = "predicted",
    pos_threshold: float = 0.5,
    neg_threshold: float | None = 0.5,
) -> SampleFilterFn:
    """Builds a sample filter for binary/multiclass faithfulness evaluation.

    In ``"predicted"`` mode, binary predictions with ``P(y=1) >= pos_threshold`` are
    evaluated as :attr:`~pyhealth.metrics.interpretability.utils.SampleClass.POSITIVE`
    and predictions with ``P(y=1) < neg_threshold`` are evaluated as
    :attr:`~pyhealth.metrics.interpretability.utils.SampleClass.NEGATIVE` (measuring
    confidence drop with respect to predicted class ``0`` via negated attributions),
    while intermediate predictions in ``[neg_threshold, pos_threshold)`` are marked
    ``IGNORE``. In ``"positive"`` mode, only samples with ``P(y=1) >= pos_threshold``
    are evaluated (matching ``threshold_sample_filter(pos_threshold)``).

    Args:
        mode: Either ``"predicted"`` (evaluate both predicted-positive and
            predicted-negative binary samples) or ``"positive"`` (predicted-positive
            samples only).
        pos_threshold: Minimum ``P(y=1)`` for ``SampleClass.POSITIVE`` in ``[0, 1]``.
        neg_threshold: Maximum ``P(y=1)`` (exclusive) for ``SampleClass.NEGATIVE``
            when ``mode="predicted"``. Defaults to ``0.5``; if ``None``, defaults to
            ``pos_threshold``.

    Returns:
        A ``(y_probs, classifier_type) -> sample_classes`` callable compatible with
        :func:`~pyhealth.metrics.interpretability.evaluate_attribution`.

    Raises:
        ValueError: If ``mode`` is unknown or ``neg_threshold > pos_threshold``.
        TypeError: If thresholds are non-numeric or boolean.

    Examples:
        >>> import torch
        >>> from pyhealth.benchmarks import make_attribution_sample_filter
        >>> filt = make_attribution_sample_filter("predicted", pos_threshold=0.6, neg_threshold=0.4)
        >>> probs = torch.tensor([0.15, 0.50, 0.85])
        >>> filt(probs, "binary").tolist()
        [-1, 0, 1]
    """
    from pyhealth.metrics.interpretability.utils import (
        SampleClass,
        threshold_sample_filter,
    )

    if not isinstance(mode, str):
        raise TypeError(f"mode must be a string, not {type(mode).__name__}.")
    clean_mode = mode.strip().lower()
    pos_t = _validate_probability(pos_threshold, "pos_threshold")

    if clean_mode == "positive":
        return threshold_sample_filter(pos_t)
    if clean_mode != "predicted":
        raise ValueError(
            f"Unknown sample filter mode {mode!r}; expected 'predicted' or 'positive'."
        )

    neg_t = pos_t if neg_threshold is None else _validate_probability(neg_threshold, "neg_threshold")
    if neg_t > pos_t:
        raise ValueError(
            f"neg_threshold ({neg_t}) cannot exceed pos_threshold ({pos_t})."
        )

    def _predicted_class_filter(y_probs: Any, classifier_type: str) -> Any:
        import torch

        result = torch.full(
            (y_probs.shape[0],),
            SampleClass.POSITIVE,
            dtype=torch.long,
            device=y_probs.device,
        )
        if classifier_type in ("binary", "multilabel"):
            result[y_probs < pos_t] = SampleClass.IGNORE
            result[y_probs < neg_t] = SampleClass.NEGATIVE
        return result

    return _predicted_class_filter


_SCRIPTED_PYTHON_ANALYSIS_CODE = (
    "import numpy as np\n"
    "def analyze(context):\n"
    "    shapes = context['shapes']\n"
    "    masks = context['masks']\n"
    "    values = context['values']\n"
    "    is_token = context['is_token']\n"
    "    cached = context.get('cached_attributions', {})\n"
    "    perts = context.get('perturbations', [])\n"
    "    out = {}\n"
    "    for k, shp in shapes.items():\n"
    "        acc = np.zeros(shp, dtype=np.float32)\n"
    "        n_src = 0\n"
    "        for src in cached.values():\n"
    "            arr = np.asarray(src[k], dtype=np.float32)\n"
    "            scale = float(np.sum(np.abs(arr)))\n"
    "            if scale > 1e-12:\n"
    "                acc = acc + arr / scale\n"
    "                n_src += 1\n"
    "        if n_src > 0:\n"
    "            acc = acc / float(n_src)\n"
    "        elif not perts:\n"
    "            vals = np.asarray(values[k], dtype=np.float32)\n"
    "            acc = np.ones(shp, dtype=np.float32) if is_token[k] else np.abs(vals)\n"
    "        mask = np.asarray(masks[k], dtype=np.float32)\n"
    "        while mask.ndim < acc.ndim and mask.shape == acc.shape[:mask.ndim]:\n"
    "            mask = mask[..., None]\n"
    "        if mask.shape != acc.shape and not (\n"
    "            mask.ndim == acc.ndim\n"
    "            and all(m in (1, a) for m, a in zip(mask.shape, acc.shape))\n"
    "        ):\n"
    "            raise ValueError(f'Unexpected attribution mask shape {mask.shape} for {acc.shape}')\n"
    "        out[k] = acc * mask\n"
    "    for rec in perts:\n"
    "        fk = rec.get('feature')\n"
    "        idxs = rec.get('indices')\n"
    "        drop = float(rec.get('logit_drop', 0.0))\n"
    "        if fk in out and idxs:\n"
    "            coord = idxs[0]\n"
    "            if isinstance(coord, list):\n"
    "                out[fk][tuple(int(c) for c in coord)] += drop\n"
    "            else:\n"
    "                out[fk].reshape(-1)[int(coord)] += drop\n"
    "    return {'attributions': out, 'n_sources': len(cached), 'n_perts': len(perts)}\n"
)


def make_scripted_probing_llm(
    max_probes: int = 16,
    *,
    use_python: bool = False,
) -> Callable[[str, str], str]:
    """Creates a deterministic offline probing policy for testing ``LLMAgentInterpreter``.

    .. note::
        This callable is a **scripted deterministic tool-use policy** (marked with
        ``is_scripted_stub = True``), **not** a live language model. It exercises
        the multi-turn ``LLMAgentInterpreter`` tool loop (``read_gradients``,
        ``call_interpreter``, batched ``perturb_inputs``, and optionally
        ``run_python`` when ``use_python=True``) for reproducible unit tests and
        credential-free pipeline verification.

    Args:
        max_probes: Maximum number of top candidate feature coordinates to probe via
            ``perturb_inputs`` per sample (``>= 1``, default ``16``).
        use_python: If ``True``, also invoke the sandboxed ``run_python`` tool
            whenever enabled to fuse L1-normalized cached attributions with
            perturbation drops and feature masks (default ``False``).

    Returns:
        A ``(system, prompt) -> json_str`` callable compatible with
        :class:`~pyhealth.interpret.methods.LLMAgentInterpreter`.

    Raises:
        TypeError: If ``max_probes`` is not an integer.
        ValueError: If ``max_probes < 1``.

    Examples:
        >>> import json
        >>> from pyhealth.benchmarks import make_scripted_probing_llm
        >>> stub = make_scripted_probing_llm(max_probes=4)
        >>> getattr(stub, "is_scripted_stub", False)
        True
        >>> first_turn = json.loads(
        ...     stub(
        ...         "sys",
        ...         json.dumps(
        ...             {
        ...                 "enabled_tools": ["read_gradients", "perturb_inputs"],
        ...                 "cached_attributions": [],
        ...                 "features": {"labs": {"entries": [{"index": [0, 0], "value": 1.0}]}},
        ...                 "history": [],
        ...             }
        ...         ),
        ...     )
        ... )
        >>> (first_turn["action"], first_turn["tool"])
        ('tool', 'read_gradients')
    """
    probe_budget = _validate_positive_int(max_probes, "max_probes")
    enable_python = bool(use_python)

    def _scripted_probing_policy(system: str, prompt: str) -> str:
        del system
        state = json.loads(prompt)
        enabled = set(state.get("enabled_tools", []))
        cached = set(state.get("cached_attributions", []))
        history = state.get("history", [])
        final_warning = bool(state.get("final_step_warning", False))
        used_tools = {
            entry.get("tool")
            for entry in history
            if isinstance(entry, Mapping) and "tool" in entry
        }

        if not final_warning:
            if "read_gradients" in enabled and "gradients" not in cached:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "read_gradients",
                        "args": {"steps": 8},
                    }
                )

            if (
                "call_interpreter" in enabled
                and "interpreter:integrated_gradients" not in cached
                and "interpreter:ig" not in cached
                and "call_interpreter" not in used_tools
            ):
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "ig", "kwargs": {"steps": 16}},
                    }
                )

            if "perturb_inputs" in enabled and "perturb_inputs" not in used_tools:
                candidates: list[tuple[float, str, Any]] = []
                seen_coords: set[tuple[str, str]] = set()
                for entry in reversed(history):
                    obs = entry.get("observation") if isinstance(entry, Mapping) else None
                    feat_map = obs.get("features") if isinstance(obs, Mapping) else None
                    if not isinstance(feat_map, Mapping):
                        continue
                    for feat_key, summary in feat_map.items():
                        for item in summary.get("top_k", []):
                            coord = item["index"]
                            coord_tag = json.dumps(coord)
                            if (feat_key, coord_tag) not in seen_coords:
                                seen_coords.add((feat_key, coord_tag))
                                candidates.append(
                                    (abs(float(item.get("attribution", 0.0))), feat_key, coord)
                                )
                candidates.sort(key=lambda row: row[0], reverse=True)

                if not candidates:
                    for feat_key, meta in state.get("features", {}).items():
                        for item in meta.get("entries", []):
                            coord = item["index"]
                            coord_tag = json.dumps(coord)
                            if (feat_key, coord_tag) not in seen_coords:
                                seen_coords.add((feat_key, coord_tag))
                                candidates.append((1.0, feat_key, coord))

                selected = candidates[:probe_budget]
                if selected:
                    perturbations = [
                        {
                            "feature": feat_key,
                            "indices": [coord],
                            "mode": "zero",
                        }
                        for _, feat_key, coord in selected
                    ]
                    return json.dumps(
                        {
                            "action": "tool",
                            "tool": "perturb_inputs",
                            "args": {"perturbations": perturbations},
                        }
                    )

            if (
                enable_python
                and "run_python" in enabled
                and "python" not in cached
                and "run_python" not in used_tools
            ):
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "run_python",
                        "args": {"code": _SCRIPTED_PYTHON_ANALYSIS_CODE},
                    }
                )

        if enable_python and "python" in cached:
            return json.dumps({"action": "final", "use_cached": "python"})

        adjustments: dict[str, dict[str, float]] = {}
        for entry in history:
            if not isinstance(entry, Mapping) or entry.get("tool") != "perturb_inputs":
                continue
            obs = entry.get("observation")
            if not isinstance(obs, Mapping):
                continue
            for item in obs.get("results", []):
                feat_key = item.get("feature")
                indices = item.get("indices")
                if not feat_key or not indices:
                    continue
                coord = indices[0]
                coord_key = (
                    ",".join(str(int(c)) for c in coord)
                    if isinstance(coord, list)
                    else str(int(coord))
                )
                adjustments.setdefault(feat_key, {})[coord_key] = float(
                    item.get("logit_drop", 0.0)
                )

        weights: dict[str, float] = {}
        if "interpreter:integrated_gradients" in cached:
            weights["interpreter:integrated_gradients"] = 0.5
        if "gradients" in cached:
            weights["gradients"] = 0.5 if weights else 1.0
        elif weights:
            weights["interpreter:integrated_gradients"] = 1.0

        if weights:
            payload: dict[str, Any] = {"action": "final", "weights": weights}
            if adjustments:
                payload["adjustments"] = adjustments
            return json.dumps(payload)

        if adjustments:
            return json.dumps({"action": "final", "attributions": adjustments})

        sparse_fallback: dict[str, dict[str, float]] = {}
        for feat_key, meta in state.get("features", {}).items():
            feat_scores: dict[str, float] = {}
            for item in meta.get("entries", []):
                coord = item["index"]
                coord_key = (
                    ",".join(str(int(c)) for c in coord)
                    if isinstance(coord, list)
                    else str(int(coord))
                )
                raw_val = item.get("value", 0.0)
                feat_scores[coord_key] = (
                    abs(float(raw_val)) if not meta.get("is_token") else 1.0
                )
            sparse_fallback[feat_key] = feat_scores
        return json.dumps({"action": "final", "attributions": sparse_fallback})

    _scripted_probing_policy.is_scripted_stub = True  # type: ignore[attr-defined]
    _scripted_probing_policy.max_probes = probe_budget  # type: ignore[attr-defined]
    _scripted_probing_policy.uses_python = enable_python  # type: ignore[attr-defined]
    suffix = ",use_python=True" if enable_python else ""
    _scripted_probing_policy.policy_name = (  # type: ignore[attr-defined]
        f"scripted_probing_stub(max_probes={probe_budget}{suffix})"
    )
    return _scripted_probing_policy


def build_stagenet_interpreters(
    model: BaseModel,
    methods: Sequence[str] = RQ2_DEFAULT_METHODS,
    *,
    agent_llm: Callable[[str, str], str] | None = None,
    agent_tools: Sequence[str] | None = None,
    agent_max_steps: int = 5,
    credentialed_data: bool | None = None,
    ig_steps: int = 32,
    gim_temperature: float = 2.0,
    shap_background_samples: int = 32,
    shap_max_coalitions: int = 256,
    lime_n_samples: int = 200,
    crh_n_iter: int = 20,
    ensemble_experts: Sequence[str] = RQ2_ENSEMBLE_EXPERTS,
    seed: int = 42,
) -> dict[str, BaseInterpreter]:
    """Instantiates StageNet-compatible RQ2 attribution methods in requested order.

    Supports all 11 RQ2 StageNet attribution methods (:data:`RQ2_DEFAULT_METHODS`):
    ``"random"``, ``"ig"``, ``"deeplift"``, ``"gim"``, ``"ig_gim"``, ``"shap"``,
    ``"lime"``, ``"avg_ensemble"``, ``"crh_ensemble"``, ``"var_ensemble"``, and
    ``"llm_agent"``.

    Args:
        model: Trained PyHealth :class:`~pyhealth.models.StageNet` (or any
            :class:`~pyhealth.interpret.api.Interpretable` :class:`~pyhealth.models.BaseModel`).
        methods: Sequence of method names to instantiate (duplicates are deduplicated
            preserving order).
        agent_llm: ``(system, prompt) -> str`` LLM backend required when
            ``"llm_agent"`` is included in ``methods``.
        agent_tools: Optional tool subset for ``LLMAgentInterpreter`` (``None``
            enables all four default tools).
        agent_max_steps: Maximum reasoning/tool turns per sample for
            ``LLMAgentInterpreter`` (default ``5``).
        credentialed_data: Explicit credentialed-data flag forwarded to
            ``LLMAgentInterpreter`` (``True`` blocks third-party cloud APIs).
        ig_steps: Riemann-sum interpolation steps for ``IntegratedGradients`` and
            ``IntegratedGradientGIM`` (default ``32``).
        gim_temperature: Softmax temperature ``>= 1.0`` for ``GIM`` and
            ``IntegratedGradientGIM`` (default ``2.0``).
        shap_background_samples: Background sample count for ``ShapExplainer``.
        shap_max_coalitions: Maximum sampled coalitions for ``ShapExplainer``.
        lime_n_samples: Perturbed neighborhood samples for ``LimeExplainer``.
        crh_n_iter: Maximum truth-discovery iterations for ``CrhEnsemble``.
        ensemble_experts: At least 3 non-ensemble, non-agent expert method names used
            to construct ``AvgEnsemble``, ``CrhEnsemble``, and ``VarEnsemble``.
        seed: Random seed forwarded to stochastic explainers (``RandomBaseline``,
            ``ShapExplainer``, ``LimeExplainer``).

    Returns:
        Ordered dictionary mapping canonical method keys to initialized
        :class:`~pyhealth.interpret.methods.BaseInterpreter` instances.

    Raises:
        TypeError: If ``methods`` is a bare string or parameters have invalid types.
        ValueError: If ``methods`` is empty, names an incompatible explainer, has
            fewer than 3 ensemble experts, or includes ``"llm_agent"`` without
            ``agent_llm``.

    Examples:
        >>> from pyhealth.benchmarks import (
        ...     build_stagenet_interpreters,
        ...     build_synthetic_stagenet_mortality_samples,
        ...     make_scripted_probing_llm,
        ...     split_synthetic_stagenet_mortality,
        ... )
        >>> from pyhealth.models import StageNet
        >>> samples = build_synthetic_stagenet_mortality_samples(n_patients=30, seed=7)
        >>> train_ds, _, _ = split_synthetic_stagenet_mortality(samples, seed=7)
        >>> model = StageNet(dataset=train_ds, embedding_dim=16, chunk_size=8, levels=2)
        >>> interps = build_stagenet_interpreters(
        ...     model,
        ...     methods=("random", "ig", "avg_ensemble", "llm_agent"),
        ...     agent_llm=make_scripted_probing_llm(max_probes=4),
        ...     ig_steps=4,
        ... )
        >>> list(interps.keys())
        ['random', 'ig', 'avg_ensemble', 'llm_agent']
    """
    from pyhealth.interpret.methods import (
        GIM,
        AvgEnsemble,
        CrhEnsemble,
        DeepLift,
        IntegratedGradientGIM,
        IntegratedGradients,
        LimeExplainer,
        LLMAgentInterpreter,
        RandomBaseline,
        ShapExplainer,
        VarEnsemble,
    )

    if isinstance(methods, (str, bytes)) or not isinstance(methods, Sequence):
        raise TypeError("methods must be a sequence of method name strings, not a bare string.")
    canonical_methods = list(
        dict.fromkeys(normalize_stagenet_interpreter_name(m) for m in methods)
    )
    if not canonical_methods:
        raise ValueError("methods must contain at least one interpreter name.")

    clean_seed = _validate_int_seed(seed, "seed")
    clean_ig_steps = _validate_positive_int(ig_steps, "ig_steps")
    clean_shap_bg = _validate_positive_int(
        shap_background_samples, "shap_background_samples"
    )
    clean_shap_coalitions = _validate_positive_int(
        shap_max_coalitions, "shap_max_coalitions"
    )
    clean_lime_samples = _validate_positive_int(lime_n_samples, "lime_n_samples")
    clean_crh_iter = _validate_positive_int(crh_n_iter, "crh_n_iter")
    clean_agent_steps = _validate_positive_int(agent_max_steps, "agent_max_steps")
    if isinstance(gim_temperature, (bool, np.bool_)) or not isinstance(
        gim_temperature, Real
    ):
        raise TypeError("gim_temperature must be a real number >= 1.0.")
    clean_temp = float(gim_temperature)
    if not math.isfinite(clean_temp) or clean_temp < 1.0:
        raise ValueError(f"gim_temperature must be >= 1.0, got {gim_temperature!r}.")

    if "llm_agent" in canonical_methods and agent_llm is None:
        raise ValueError(
            "agent_llm must be provided when 'llm_agent' is included in methods."
        )

    def _build_single(key: str) -> BaseInterpreter:
        if key == "random":
            return RandomBaseline(model, random_seed=clean_seed)
        if key == "ig":
            return IntegratedGradients(
                model, use_embeddings=True, steps=clean_ig_steps
            )
        if key == "deeplift":
            return DeepLift(model, use_embeddings=True)
        if key == "gim":
            return GIM(model, temperature=clean_temp)
        if key == "ig_gim":
            return IntegratedGradientGIM(
                model, temperature=clean_temp, steps=clean_ig_steps
            )
        if key == "shap":
            return ShapExplainer(
                model,
                use_embeddings=True,
                n_background_samples=clean_shap_bg,
                max_coalitions=clean_shap_coalitions,
                random_seed=clean_seed,
            )
        if key == "lime":
            return LimeExplainer(
                model,
                use_embeddings=True,
                n_samples=clean_lime_samples,
                random_seed=clean_seed,
            )
        raise ValueError(f"Unsupported base expert interpreter {key!r}.")

    needs_ensembles = any(
        m in ("avg_ensemble", "crh_ensemble", "var_ensemble")
        for m in canonical_methods
    )
    expert_instances: list[BaseInterpreter] = []
    single_cache: dict[str, BaseInterpreter] = {}

    if needs_ensembles:
        if isinstance(ensemble_experts, (str, bytes)) or not isinstance(
            ensemble_experts, Sequence
        ):
            raise TypeError("ensemble_experts must be a sequence of method names.")
        canonical_experts = list(
            dict.fromkeys(
                normalize_stagenet_interpreter_name(e) for e in ensemble_experts
            )
        )
        disallowed = [
            e
            for e in canonical_experts
            if e in ("avg_ensemble", "crh_ensemble", "var_ensemble", "llm_agent")
        ]
        if disallowed:
            raise ValueError(
                f"ensemble_experts must name base single-pass interpreters, not {disallowed}."
            )
        if len(canonical_experts) < 3:
            raise ValueError(
                "PyHealth attribution ensembles require at least 3 distinct experts, "
                f"got {canonical_experts}."
            )
        for exp_key in canonical_experts:
            single_cache[exp_key] = _build_single(exp_key)
            expert_instances.append(single_cache[exp_key])

    built: dict[str, BaseInterpreter] = {}
    for key in canonical_methods:
        if key in ("random", "ig", "deeplift", "gim", "ig_gim", "shap", "lime"):
            if key not in single_cache:
                single_cache[key] = _build_single(key)
            built[key] = single_cache[key]
        elif key == "avg_ensemble":
            built[key] = AvgEnsemble(model, list(expert_instances))
        elif key == "crh_ensemble":
            built[key] = CrhEnsemble(
                model, list(expert_instances), n_iter=clean_crh_iter
            )
        elif key == "var_ensemble":
            built[key] = VarEnsemble(model, list(expert_instances))
        elif key == "llm_agent":
            assert agent_llm is not None
            helper_interpreters: dict[str, BaseInterpreter] = {}
            for helper_key in ("ig", "deeplift", "gim", "ig_gim", "random"):
                if helper_key not in single_cache:
                    single_cache[helper_key] = _build_single(helper_key)
                helper_interpreters[helper_key] = single_cache[helper_key]
            built[key] = LLMAgentInterpreter(
                model,
                agent_llm,
                tools=agent_tools,
                interpreters=helper_interpreters,
                max_steps=clean_agent_steps,
                use_embeddings=True,
                credentialed_data=credentialed_data,
            )
    return built


def _detect_classifier_type(model: BaseModel) -> str:
    """Detects ``'binary'``, ``'multiclass'``, ``'multilabel'``, or ``'unknown'``."""
    dataset = getattr(model, "dataset", None)
    output_schema = getattr(dataset, "output_schema", None)
    if not isinstance(output_schema, Mapping) or not output_schema:
        return "unknown"
    if hasattr(model, "label_processors"):
        mode = getattr(model, "mode", None)
        return str(mode).lower() if isinstance(mode, str) else "unknown"
    first_entry = next(iter(output_schema.values()))
    if isinstance(first_entry, str):
        return first_entry.lower()
    if hasattr(first_entry, "__name__"):
        return str(first_entry.__name__).lower()
    return "unknown"


def _move_batch_to_device(batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
    """Moves tensor and StageNet ``(time, values)`` tuple entries onto ``device``."""
    import torch

    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        elif isinstance(value, tuple) and len(value) >= 2:
            time_part = value[0]
            if isinstance(time_part, torch.Tensor):
                time_part = time_part.to(device)
            values_part = value[1]
            if isinstance(values_part, torch.Tensor):
                values_part = values_part.to(device)
            moved[key] = (time_part, values_part) + value[2:]
        else:
            moved[key] = value
    return moved


def _count_filtered_samples(
    model: BaseModel,
    dataloader: Any,
    sample_filter: SampleFilterFn,
) -> dict[str, int]:
    """Counts total, evaluated, positive, negative, and ignored samples once in no-grad mode."""
    import torch

    from pyhealth.metrics.interpretability.utils import (
        SampleClass,
        get_model_predictions,
    )

    model.eval()
    device = next(model.parameters()).device
    classifier_type = _detect_classifier_type(model)

    total = 0
    pos_count = 0
    neg_count = 0
    ign_count = 0

    with torch.no_grad():
        for batch in dataloader:
            on_device = _move_batch_to_device(batch, device)
            _, _, sample_classes = get_model_predictions(
                model,
                on_device,
                classifier_type=classifier_type,
                sample_filter=sample_filter,
            )
            total += int(sample_classes.numel())
            pos_count += int((sample_classes == SampleClass.POSITIVE).sum().item())
            neg_count += int((sample_classes == SampleClass.NEGATIVE).sum().item())
            ign_count += int((sample_classes == SampleClass.IGNORE).sum().item())

    return {
        "n_test_samples": total,
        "n_evaluated_samples": pos_count + neg_count,
        "n_positive_samples": pos_count,
        "n_negative_samples": neg_count,
        "n_ignored_samples": ign_count,
    }


class _TimedInterpreter:
    """Lightweight proxy that times only ``interpreter.attribute(...)`` calls."""

    def __init__(
        self,
        inner: BaseInterpreter,
        *,
        device: Any,
        sync_cuda: bool,
    ) -> None:
        self._inner = inner
        self._device = device
        self._sync_cuda = sync_cuda
        self.elapsed_seconds = 0.0

    def attribute(self, *args: Any, **kwargs: Any) -> Any:
        import torch

        if self._sync_cuda:
            torch.cuda.synchronize(self._device)
        t0 = time.perf_counter()
        try:
            return self._inner.attribute(*args, **kwargs)
        finally:
            if self._sync_cuda:
                torch.cuda.synchronize(self._device)
            self.elapsed_seconds += time.perf_counter() - t0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def evaluate_interpreter_faithfulness_and_cost(
    model: BaseModel,
    dataloader: Any,
    interpreter: BaseInterpreter,
    *,
    percentages: Sequence[float] = RQ2_PERCENTAGES,
    ablation_strategy: str = "zero",
    sample_filter: SampleFilterFn | None = None,
    quiet: bool = True,
    _precomputed_sample_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Scores one interpreter with ``evaluate_attribution`` and records token/time cost.

    Runs :func:`~pyhealth.metrics.interpretability.evaluate_attribution` **once** over
    ``dataloader`` for ``comprehensiveness`` and ``sufficiency`` across ``percentages``,
    times ``interpreter.attribute(...)`` calls separately from perturbation/ablation
    forward passes (synchronizing CUDA timers when ``model`` lives on a GPU), and
    aggregates per-batch LLM token/call/tool telemetry when ``interpreter`` (or
    ``interpreter.llm``) records usage history.

    Args:
        model: Trained PyHealth :class:`~pyhealth.models.BaseModel` to explain.
        dataloader: Evaluation ``DataLoader`` yielding batches for ``model``.
        interpreter: Initialized :class:`~pyhealth.interpret.methods.BaseInterpreter`.
        percentages: Feature percentages in ``(0, 100]`` passed to
            ``evaluate_attribution`` (defaults to :data:`RQ2_PERCENTAGES`
            ``(1.0, 5.0, 10.0, 20.0, 50.0)``).
        ablation_strategy: Feature ablation mode (``"zero"``, ``"mean"``, or
            ``"noise"``; default ``"zero"``).
        sample_filter: Optional sample filter callable; defaults to
            ``make_attribution_sample_filter("predicted")`` so both predicted-positive
            and predicted-negative binary predictions are scored.
        quiet: If ``True`` (default), suppresses ``Evaluator`` per-batch stdout logs.

    Returns:
        Dictionary containing ``comprehensiveness``, ``sufficiency``, ``wall_time_seconds``
        (pure ``interpreter.attribute(...)`` wall time), ``wall_time_per_sample_seconds``,
        ``eval_wall_time_seconds`` (full ``evaluate_attribution`` wall time including
        perturbation/ablation passes), ``llm_calls``, ``llm_calls_per_sample``,
        ``prompt_tokens``, ``completion_tokens``, ``total_tokens``, ``tokens_per_sample``,
        ``token_count_source`` (``"provider"`` when ``interpreter`` or ``interpreter.llm``
        populates ``usage_history``, ``"char_div_4_estimate"`` otherwise—including the
        shipped ``pyhealth.autoimprove.utils.llm`` backends—or ``"none"``),
        ``tool_calls``, ``fallback_samples``, and aggregate sample counts.

    Raises:
        ValueError: If ``percentages`` or ``ablation_strategy`` is invalid.

    Examples:
        >>> from pyhealth.benchmarks import (
        ...     build_synthetic_stagenet_mortality_samples,
        ...     evaluate_interpreter_faithfulness_and_cost,
        ...     split_synthetic_stagenet_mortality,
        ... )
        >>> from pyhealth.datasets import get_dataloader
        >>> from pyhealth.interpret.methods import RandomBaseline
        >>> from pyhealth.models import StageNet
        >>> samples = build_synthetic_stagenet_mortality_samples(n_patients=24, seed=3)
        >>> train_ds, _, test_ds = split_synthetic_stagenet_mortality(samples, seed=3)
        >>> model = StageNet(dataset=train_ds, embedding_dim=16, chunk_size=8, levels=2)
        >>> loader = get_dataloader(test_ds, batch_size=4, shuffle=False)
        >>> report = evaluate_interpreter_faithfulness_and_cost(
        ...     model, loader, RandomBaseline(model, random_seed=3), percentages=(10.0, 50.0)
        ... )
        >>> report["total_tokens"]
        0
        >>> report["n_test_samples"] == len(test_ds)
        True
    """
    import torch

    from pyhealth.metrics.interpretability import evaluate_attribution

    clean_pcts = _validate_percentages(percentages)
    if ablation_strategy not in ("zero", "mean", "noise"):
        raise ValueError(
            f"ablation_strategy must be 'zero', 'mean', or 'noise', got {ablation_strategy!r}."
        )
    resolved_filter = (
        sample_filter
        if sample_filter is not None
        else make_attribution_sample_filter("predicted")
    )

    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        counts = (
            dict(_precomputed_sample_counts)
            if _precomputed_sample_counts is not None
            else _count_filtered_samples(model, dataloader, resolved_filter)
        )

    interp_history = getattr(interpreter, "usage_history", None)
    prev_interp_len = len(interp_history) if isinstance(interp_history, list) else None

    llm_obj = getattr(interpreter, "llm", None)
    llm_history = getattr(llm_obj, "usage_history", None)
    prev_llm_len = len(llm_history) if isinstance(llm_history, list) else None

    device = next(model.parameters()).device
    sync_cuda = device.type == "cuda" and torch.cuda.is_available()
    timed_interpreter = _TimedInterpreter(
        interpreter, device=device, sync_cuda=sync_cuda
    )
    if sync_cuda:
        torch.cuda.synchronize(device)

    t_start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        faithfulness = evaluate_attribution(
            model,
            dataloader,
            timed_interpreter,  # type: ignore[arg-type]
            metrics=["comprehensiveness", "sufficiency"],
            percentages=clean_pcts,
            ablation_strategy=ablation_strategy,
            sample_filter=resolved_filter,
        )
    if sync_cuda:
        torch.cuda.synchronize(device)
    eval_wall_seconds = time.perf_counter() - t_start
    wall_seconds = timed_interpreter.elapsed_seconds

    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    fallback_samples = 0
    tool_calls: dict[str, int] = {}
    token_source = "none"

    if prev_interp_len is not None and isinstance(interp_history, list):
        new_records = interp_history[prev_interp_len:]
        llm_calls = sum(int(r.get("llm_calls", 0)) for r in new_records)
        prompt_tokens = sum(int(r.get("prompt_tokens_est", 0)) for r in new_records)
        completion_tokens = sum(
            int(r.get("completion_tokens_est", 0)) for r in new_records
        )
        total_tokens = sum(int(r.get("total_tokens_est", 0)) for r in new_records)
        fallback_samples = sum(int(r.get("fallback_samples", 0)) for r in new_records)
        for rec in new_records:
            for tool_name, count in (rec.get("tool_calls") or {}).items():
                tool_calls[str(tool_name)] = tool_calls.get(str(tool_name), 0) + int(
                    count
                )
        token_source = "char_div_4_estimate"

    if prev_llm_len is not None and isinstance(llm_history, list):
        provider_records = llm_history[prev_llm_len:]
        if provider_records and all(
            isinstance(r, Mapping) and "total_tokens" in r for r in provider_records
        ):
            prompt_tokens = sum(
                int(r.get("prompt_tokens", 0)) for r in provider_records
            )
            completion_tokens = sum(
                int(r.get("completion_tokens", 0)) for r in provider_records
            )
            total_tokens = sum(
                int(r.get("total_tokens", 0)) for r in provider_records
            )
            if prev_interp_len is None:
                llm_calls = len(provider_records)
            token_source = "provider"

    n_samples = counts["n_test_samples"]
    denom = float(n_samples) if n_samples > 0 else 0.0

    return {
        "comprehensiveness": float(faithfulness["comprehensiveness"]),
        "sufficiency": float(faithfulness["sufficiency"]),
        "wall_time_seconds": float(wall_seconds),
        "wall_time_per_sample_seconds": (
            float(wall_seconds) / denom if denom > 0.0 else 0.0
        ),
        "eval_wall_time_seconds": float(eval_wall_seconds),
        "llm_calls": int(llm_calls),
        "llm_calls_per_sample": float(llm_calls) / denom if denom > 0.0 else 0.0,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total_tokens),
        "tokens_per_sample": float(total_tokens) / denom if denom > 0.0 else 0.0,
        "token_count_source": token_source,
        "tool_calls": tool_calls,
        "fallback_samples": int(fallback_samples),
        **counts,
    }


def build_synthetic_stagenet_mortality_samples(
    n_patients: int = 120,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generates multi-visit StageNet mortality samples matching MIMIC-IV schema.

    Produces patient-level records with nested ``icd_codes`` ``(visit_times,
    codes_per_visit)``, 10-dimensional ``labs`` ``(lab_times, vectors_10d)``
    mirroring :class:`~pyhealth.tasks.MortalityPredictionStageNetMIMIC4`, and binary
    ``mortality`` labels driven by planted high-risk clinical codes (``"ICD_SEPTIC"``,
    ``"ICD_AKI"``) plus elevated anion-gap and glucose trajectories (channels ``7``
    and ``4``) so trained ``StageNet`` models learn a genuine multimodal temporal
    signal without requiring credentialed PhysioNet files.

    Args:
        n_patients: Number of distinct synthetic patients to generate (``>= 6``).
        seed: Random seed for reproducible cohort generation.

    Returns:
        List of raw sample dicts ready for patient-level splitting via
        :func:`split_synthetic_stagenet_mortality`.

    Raises:
        TypeError: If ``n_patients`` or ``seed`` is not an integer.
        ValueError: If ``n_patients < 6``.

    Examples:
        >>> from pyhealth.benchmarks import build_synthetic_stagenet_mortality_samples
        >>> cohort = build_synthetic_stagenet_mortality_samples(n_patients=12, seed=42)
        >>> len(cohort)
        12
        >>> sorted(cohort[0].keys())
        ['icd_codes', 'labs', 'mortality', 'patient_id']
        >>> len(cohort[0]["labs"][1][0])
        10
    """
    count = _validate_int_seed(n_patients, "n_patients")
    if count < 6:
        raise ValueError(f"n_patients must be >= 6 for train/val/test splits, got {count}.")
    clean_seed = _validate_int_seed(seed, "seed")
    rng = random.Random(clean_seed)

    benign_pool = [f"ICD_BENIGN_{idx:02d}" for idx in range(24)]
    samples: list[dict[str, Any]] = []

    for p_idx in range(count):
        mortality = int(p_idx % 2 == 1)
        n_visits = rng.randint(2, 4)
        icd_times: list[float] = []
        icd_visits: list[list[str]] = []

        for v_idx in range(n_visits):
            icd_times.append(0.0 if v_idx == 0 else round(rng.uniform(12.0, 96.0), 2))
            n_codes = rng.randint(2, 4)
            visit_codes = rng.sample(benign_pool, n_codes)
            if mortality == 1 and v_idx == n_visits - 1:
                visit_codes[0] = "ICD_SEPTIC"
                if len(visit_codes) > 1 and rng.random() < 0.85:
                    visit_codes[1] = "ICD_AKI"
            elif mortality == 0 and rng.random() < 0.08:
                visit_codes[0] = "ICD_SEPTIC"
            icd_visits.append(visit_codes)

        n_lab_steps = rng.randint(3, 5)
        lab_times: list[float] = []
        lab_vectors: list[list[float | None]] = []
        elapsed = 0.0
        for t_idx in range(n_lab_steps):
            if t_idx > 0:
                elapsed += round(rng.uniform(4.0, 12.0), 2)
            lab_times.append(round(elapsed, 2))
            vec: list[float | None] = [
                round(rng.gauss(0.0, 0.45), 3) for _ in range(10)
            ]
            if mortality == 1 and t_idx >= n_lab_steps - 2:
                vec[4] = round(rng.uniform(2.2, 3.4), 3)  # Glucose surge
                vec[7] = round(rng.uniform(2.4, 3.6), 3)  # Anion Gap elevation
                vec[1] = round(rng.uniform(1.5, 2.5), 3)  # Potassium elevation
            else:
                vec[4] = round(rng.uniform(-0.6, 0.6), 3)
                vec[7] = round(rng.uniform(-0.6, 0.6), 3)
            # Keep index [0][0] finite so StageNetTensorProcessor.fit detects 2D width=10,
            # while testing forward-fill imputation on occasional missing later channels.
            if t_idx > 0 and rng.random() < 0.15:
                vec[9] = None
            lab_vectors.append(vec)

        samples.append(
            {
                "patient_id": f"syn_patient_{p_idx:04d}",
                "icd_codes": (icd_times, icd_visits),
                "labs": (lab_times, lab_vectors),
                "mortality": mortality,
            }
        )

    rng.shuffle(samples)
    return samples


def split_synthetic_stagenet_mortality(
    samples: Sequence[Mapping[str, Any]],
    *,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    padding: int = 2,
    dataset_name: str = "synthetic_stagenet_mortality",
) -> tuple[Any, Any, Any]:
    """Splits raw synthetic StageNet samples by patient and fits processors on train only.

    Partitions ``samples`` with :class:`~pyhealth.datasets.PatientSplit` **before**
    fitting :class:`~pyhealth.processors.StageNetProcessor` and
    :class:`~pyhealth.processors.StageNetTensorProcessor`, then reuses the training
    processors on validation and test splits so zero validation/test vocabulary or
    sequence-width information leaks into preprocessing.

    Args:
        samples: Raw patient-level StageNet sample mappings from
            :func:`build_synthetic_stagenet_mortality_samples`.
        ratios: ``(train, val, test)`` patient split ratios summing to ``1.0``.
        seed: Random seed passed to :class:`~pyhealth.datasets.PatientSplit`.
        padding: Extra inner-visit code padding passed to ``("stagenet", {"padding": ...})``.
        dataset_name: Dataset name attached to the resulting ``SampleDataset`` splits
            (defaults to a non-credentialed synthetic identifier).

    Returns:
        ``(train_dataset, val_dataset, test_dataset)`` tuple with disjoint patients
        and processors fitted strictly on ``train_dataset``.

    Raises:
        ValueError: If ``ratios`` does not have 3 parts, ``padding < 0``, or any split
            part is empty.

    Examples:
        >>> from pyhealth.benchmarks import (
        ...     build_synthetic_stagenet_mortality_samples,
        ...     split_synthetic_stagenet_mortality,
        ... )
        >>> raw = build_synthetic_stagenet_mortality_samples(n_patients=20, seed=11)
        >>> train_ds, val_ds, test_ds = split_synthetic_stagenet_mortality(raw, seed=11)
        >>> (len(train_ds), len(val_ds), len(test_ds))
        (14, 3, 3)
        >>> set(train_ds.patient_to_index).isdisjoint(test_ds.patient_to_index)
        True
    """
    from pyhealth.datasets import create_sample_dataset

    clean_seed = _validate_int_seed(seed, "seed")
    clean_padding = _validate_int_seed(padding, "padding")
    if clean_padding < 0:
        raise ValueError(f"padding must be >= 0, got {clean_padding}.")
    if len(ratios) != 3:
        raise ValueError(
            f"ratios must have exactly 3 parts (train, val, test), got {ratios}."
        )

    splitter = PatientSplit(ratios=tuple(float(r) for r in ratios), seed=clean_seed)
    patient_to_index: dict[str, list[int]] = {}
    sample_list = [dict(s) for s in samples]
    for idx, sample in enumerate(sample_list):
        pid = str(sample["patient_id"])
        patient_to_index.setdefault(pid, []).append(idx)

    train_idx, val_idx, test_idx = splitter.split_indices(patient_to_index)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            "PatientSplit produced an empty split part "
            f"(train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}); "
            "increase n_patients or adjust ratios."
        )

    input_schema: dict[str, Any] = {
        "icd_codes": ("stagenet", {"padding": clean_padding}),
        "labs": ("stagenet_tensor", {}),
    }
    output_schema: dict[str, Any] = {"mortality": "binary"}
    task_name = "MortalityPredictionStageNetSynthetic"

    train_samples = [sample_list[int(i)] for i in train_idx]
    val_samples = [sample_list[int(i)] for i in val_idx]
    test_samples = [sample_list[int(i)] for i in test_idx]

    train_ds = create_sample_dataset(
        samples=train_samples,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name=dataset_name,
        task_name=task_name,
    )
    val_ds = create_sample_dataset(
        samples=val_samples,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name=dataset_name,
        task_name=task_name,
        input_processors=train_ds.input_processors,
        output_processors=train_ds.output_processors,
    )
    test_ds = create_sample_dataset(
        samples=test_samples,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name=dataset_name,
        task_name=task_name,
        input_processors=train_ds.input_processors,
        output_processors=train_ds.output_processors,
    )
    return train_ds, val_ds, test_ds


def _assert_no_patient_identifiers(
    payload: Any,
    disallowed_ids: set[str],
) -> None:
    """Recursively verifies that a serialized result structure contains zero patient IDs."""
    non_empty_ids = {pid for pid in disallowed_ids if pid}

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                key_str = str(k)
                if key_str.lower() in _FORBIDDEN_IDENTIFIER_KEYS:
                    raise ValueError(
                        f"Privacy violation: forbidden identifier key {key_str!r} at {path}."
                    )
                if key_str in non_empty_ids:
                    raise ValueError(
                        f"Privacy violation: patient identifier leaked as key at {path}."
                    )
                _walk(v, f"{path}.{key_str}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, str) and node in non_empty_ids:
            raise ValueError(
                f"Privacy violation: patient identifier leaked as value at {path}."
            )

    _walk(payload, "$")


def _clean_json_float(val: float) -> float | None:
    """Converts non-finite floats (``NaN`` / ``Inf``) to ``None`` for strict JSON."""
    return float(val) if math.isfinite(val) else None


def _load_saved_processors_from_dir(ckpt_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Loads ``(input_processors, output_processors)`` from a checkpoint directory."""
    from pyhealth.datasets.utils import load_processors

    if (ckpt_dir / "input_processors.pkl").is_file() and (
        ckpt_dir / "output_processors.pkl"
    ).is_file():
        with contextlib.redirect_stdout(io.StringIO()):
            return load_processors(str(ckpt_dir))

    schema_file = ckpt_dir / "processors.pkl"
    if schema_file.is_file():
        with open(schema_file, "rb") as f:
            schema = pickle.load(f)
        return dict(schema["input_processors"]), dict(schema["output_processors"])

    raise FileNotFoundError(
        f"Expected input_processors.pkl + output_processors.pkl or processors.pkl in {ckpt_dir}."
    )


def _verify_ckpt_split(seed_ckpt_dir: Path, parts: tuple[Any, Any, Any]) -> None:
    """Verifies reconstructed splits against ``split.json`` when present."""
    split_file = seed_ckpt_dir / "split.json"
    if not split_file.is_file():
        logger.warning(
            "No split.json in %s; ensure split ratios and seed match checkpoint training.",
            seed_ckpt_dir,
        )
        return
    saved = json.loads(split_file.read_text(encoding="utf-8"))
    for name, part in zip(("train", "val", "test"), parts):
        expected = sorted(str(pid) for pid in saved.get(name, ()))
        actual = sorted(str(pid) for pid in part.patient_to_index)
        if actual != expected:
            raise ValueError(
                f"Reconstructed {name!r} patient split does not match {split_file}; "
                "pass matching split ratios and seed to prevent train/test leakage."
            )


class StageNetAttributionBenchmark(Benchmark):
    """RQ2 StageNet mortality attribution faithfulness and cost benchmark (BTY-85).

    Each :class:`~pyhealth.benchmarks.Evaluation` corresponds to one
    ``(dataset_id, task_id, model_id, version)`` configuration evaluated over all
    configured ``PatientSplit`` seeds. On each seed, the benchmark:

    1. Splits patients via :class:`~pyhealth.datasets.PatientSplit` and fits
       feature processors strictly on that seed's training patients (or loads a
       seed-matched pre-trained checkpoint directory ``<ckpt_dir>/seed<seed>/``).
    2. Trains (or loads) :class:`~pyhealth.models.StageNet` and records predictive
       test metrics (``roc_auc``, ``pr_auc``, ``loss``).
    3. Scores every requested interpreter in :data:`RQ2_DEFAULT_METHODS` on the
       exact same test ``DataLoader`` with
       :func:`evaluate_interpreter_faithfulness_and_cost` at
       :data:`RQ2_PERCENTAGES` ``(1, 5, 10, 20, 50)``.
    4. Aggregates mean and population standard deviation across seeds, audits the
       payload to confirm zero patient IDs appear anywhere, and writes atomic
       ``result.json`` under
       ``<output_dir>[/dev]/<dataset_id>/<task_id>/<model_id>/result.json``.

    Args:
        env: Environment mapping ``{"compute": {"device": ...}, "paths":
            {"input_dir", "cache_dir", "output_dir"}, "dev": bool}``.
        runs: Sequence of run configuration dicts describing dataset/task,
            split seeds, StageNet model & training hyperparameters, and
            attribution protocol settings.
        agent_llm: Optional ``(system, prompt) -> str`` LLM backend used when
            ``"llm_agent"`` is evaluated. Cannot be embedded inside
            ``Evaluation.params`` when stateful; passed directly here.

    Examples:
        >>> from pathlib import Path
        >>> from pyhealth.benchmarks import (
        ...     StageNetAttributionBenchmark,
        ...     make_scripted_probing_llm,
        ... )
        >>> run_cfg = {
        ...     "dataset_id": "synthetic_stagenet",
        ...     "task_id": "mortality_stagenet",
        ...     "model": {"id": "stagenet", "version": "demo-v1"},
        ...     "data": {"mode": "synthetic", "n_patients": 30},
        ...     "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
        ...     "protocol": {"methods": ["random", "ig"]},
        ... }
        >>> bench = StageNetAttributionBenchmark(
        ...     {"compute": {"device": "cpu"}},
        ...     [run_cfg],
        ...     agent_llm=make_scripted_probing_llm(max_probes=4),
        ... )
        >>> ev = next(iter(bench.run_configs))
        >>> bench.run_output_dir(ev, Path("leaderboard/research/rq2")).as_posix()
        'leaderboard/research/rq2/synthetic_stagenet/mortality_stagenet/stagenet'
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
        """Validates run configuration dictionaries eagerly prior to execution."""
        if not runs:
            raise ValueError("runs must contain at least one run configuration.")
        for idx, cfg in enumerate(runs):
            for req in ("dataset_id", "task_id", "model"):
                if req not in cfg:
                    raise ValueError(f"runs[{idx}] is missing required key {req!r}.")
            data_cfg = cfg.get("data", {})
            mode = str(data_cfg.get("mode", "mimic4")).strip().lower()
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
            methods = protocol.get("methods", RQ2_DEFAULT_METHODS)
            if isinstance(methods, (str, bytes)) or not isinstance(methods, Sequence):
                raise TypeError(f"runs[{idx}] protocol.methods must be a sequence of strings.")
            canonical = [normalize_stagenet_interpreter_name(m) for m in methods]
            if not canonical:
                raise ValueError(f"runs[{idx}] protocol.methods must not be empty.")
            if "llm_agent" in canonical and agent_llm is None:
                raise ValueError(
                    f"runs[{idx}] includes 'llm_agent' in protocol.methods, so "
                    "StageNetAttributionBenchmark(..., agent_llm=...) is required."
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
    ) -> dict[Evaluation, Mapping[str, Any]]:
        """Maps each ``(dataset_id, task_id, model_id, version)`` evaluation to its config.

        Args:
            runs: Sequence of RQ2 attribution run configuration mappings.

        Returns:
            Ordered dictionary from :class:`~pyhealth.benchmarks.Evaluation` to run config.

        Examples:
            >>> from pyhealth.benchmarks import StageNetAttributionBenchmark
            >>> cfgs = StageNetAttributionBenchmark.build_run_configs(
            ...     [
            ...         {
            ...             "dataset_id": "mimic4",
            ...             "task_id": "mortality_stagenet",
            ...             "model": {"id": "stagenet", "version": "v1"},
            ...         }
            ...     ]
            ... )
            >>> next(iter(cfgs)).params["dataset_id"]
            'mimic4'
        """
        built: dict[Evaluation, Mapping[str, Any]] = {}
        for cfg in runs:
            model_cfg = cfg["model"]
            ev_params: dict[str, Any] = {
                "dataset_id": str(cfg["dataset_id"]),
                "task_id": str(cfg["task_id"]),
                "model_id": str(model_cfg["id"]),
                "version": str(model_cfg["version"]),
            }
            ablation_id = cfg.get("ablation_id")
            if ablation_id is not None and str(ablation_id).strip():
                ev_params["ablation_id"] = str(ablation_id).strip()
            ev = Evaluation(ev_params)
            if ev in built:
                raise ValueError(
                    f"Duplicate Evaluation key {ev_params}; provide distinct "
                    "model.id or ablation_id values for runs differing in "
                    "protocol.agent_tools or other settings."
                )
            built[ev] = cfg
        return built

    @property
    @override
    def name(self) -> str:
        return "rq2_stagenet_attribution"

    def run_output_dir(self, ev: Evaluation, output_dir: Path) -> Path:
        """Returns ``<output_dir>[/dev]/<dataset_id>/<task_id>/<model_id>[/ablations/<ablation_id>]/``."""
        root = output_dir / "dev" if self.dev else output_dir
        base = (
            root
            / ev.params["dataset_id"]
            / ev.params["task_id"]
            / ev.params["model_id"]
        )
        ablation_id = ev.params.get("ablation_id")
        return base / "ablations" / str(ablation_id) if ablation_id else base

    def _agent_llm_identity(
        self, canonical_methods: Sequence[str]
    ) -> tuple[str, str | None, int | None]:
        """Returns ``(agent_llm_kind, agent_llm_name, stub_max_probes)``."""
        if "llm_agent" not in canonical_methods or self.agent_llm is None:
            return "none", None, None
        if getattr(self.agent_llm, "is_scripted_stub", False):
            raw_probes = getattr(self.agent_llm, "max_probes", None)
            max_probes = int(raw_probes) if raw_probes is not None else None
            base_name = str(
                getattr(self.agent_llm, "policy_name", "scripted_probing_stub")
            )
            if max_probes is not None and "max_probes=" not in base_name:
                base_name = f"{base_name}(max_probes={max_probes})"
            return "scripted_probing_stub", base_name, max_probes
        return (
            "live_llm",
            str(
                getattr(
                    self.agent_llm,
                    "model",
                    type(self.agent_llm).__qualname__,
                )
            ),
            None,
        )

    def _config_hash_for_run(self, run_cfg: Mapping[str, Any]) -> str:
        """Computes a stable SHA-256 fingerprint over the effective run configuration."""
        data_cfg = run_cfg.get("data", {})
        mode = str(data_cfg.get("mode", "mimic4")).strip().lower()
        split_cfg = run_cfg.get("split", {})
        model_cfg = run_cfg.get("model", {})
        train_cfg = run_cfg.get("training", {})
        protocol = run_cfg.get("protocol", {})

        raw_methods = protocol.get("methods", RQ2_DEFAULT_METHODS)
        canonical_methods = list(
            dict.fromkeys(normalize_stagenet_interpreter_name(m) for m in raw_methods)
        )
        agent_llm_kind, agent_llm_name, stub_max_probes = self._agent_llm_identity(
            canonical_methods
        )
        normalized_data: dict[str, Any] = {"mode": mode}
        for key, val in sorted(data_cfg.items()):
            if key == "mode":
                continue
            normalized_data[key] = str(val) if isinstance(val, Path) else val

        payload = {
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
            "protocol": {
                "methods": canonical_methods,
                "percentages": _validate_percentages(
                    protocol.get("percentages", RQ2_PERCENTAGES)
                ),
                "ablation_strategy": str(protocol.get("ablation_strategy", "zero")),
                "sample_filter_mode": str(
                    protocol.get("sample_filter_mode", "predicted")
                ),
                "pos_threshold": float(protocol.get("pos_threshold", 0.5)),
                "neg_threshold": float(protocol.get("neg_threshold", 0.5)),
                "ig_steps": int(protocol.get("ig_steps", 32)),
                "gim_temperature": float(protocol.get("gim_temperature", 2.0)),
                "shap_background_samples": int(
                    protocol.get("shap_background_samples", 32)
                ),
                "shap_max_coalitions": int(protocol.get("shap_max_coalitions", 256)),
                "lime_n_samples": int(protocol.get("lime_n_samples", 200)),
                "crh_n_iter": int(protocol.get("crh_n_iter", 20)),
                "ensemble_experts": list(
                    protocol.get("ensemble_experts", RQ2_ENSEMBLE_EXPERTS)
                ),
                "agent_tools": (
                    list(protocol["agent_tools"])
                    if protocol.get("agent_tools") is not None
                    else None
                ),
                "agent_max_steps": int(protocol.get("agent_max_steps", 5)),
                "agent_llm_kind": agent_llm_kind,
                "agent_llm_name": agent_llm_name,
                "agent_stub_max_probes": stub_max_probes,
            },
            "is_smoke_test": bool(run_cfg.get("is_smoke_test", False)),
        }
        canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def saved(self, ev: Evaluation, output_dir: Path | None) -> Result | None:
        """Returns the cached ``Result`` when ``result.json`` matches ``ev``'s version and config."""
        if output_dir is None or self.force:
            return None
        path = self.run_output_dir(ev, output_dir) / "result.json"
        if not path.is_file():
            return None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != ev.params["version"]:
            logger.info(
                "[new version] %s: %s -> %s",
                path,
                data.get("version"),
                ev.params["version"],
            )
            return None
        if ev in self.run_configs:
            expected_hash = self._config_hash_for_run(self.run_configs[ev])
            stored_hash = data.get("metadata", {}).get("config_hash")
            if stored_hash != expected_hash:
                logger.info(
                    "[config changed] %s: %s -> %s",
                    path,
                    stored_hash,
                    expected_hash,
                )
                return None
        return Result("success", data["metrics"], data["metadata"])

    def run(self) -> dict[Evaluation, Result]:
        """Executes all configured evaluations using ``env['paths']``."""
        paths = self.env.get("paths", {})
        cache_dir = paths.get("cache_dir")
        output_dir = paths.get("output_dir")
        return self.evaluate(
            list(self.run_configs.keys()),
            Path(cache_dir) if cache_dir else None,
            Path(output_dir) if output_dir else None,
        )

    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        results: dict[Evaluation, Result] = {}
        for ev in evaluations:
            run_cfg = self.run_configs[ev]
            label = (
                f"{ev.params['dataset_id']} / {ev.params['task_id']} / "
                f"{ev.params['model_id']}"
            )
            if (hit := self.saved(ev, output_dir)) is not None:
                logger.info("[done before] %s", label)
                results[ev] = hit
                continue
            try:
                run_dir = self.run_output_dir(ev, output_dir) if output_dir else None
                if run_dir is not None:
                    # Only clear stale result.json; preserve existing checkpoints
                    # so --ckpt-dir may safely point inside run_dir (e.g. seed<N>/).
                    (run_dir / "result.json").unlink(missing_ok=True)
                result, observed_pids = self._evaluate_one(run_cfg, cache_dir, run_dir)
                payload = {
                    "version": ev.params["version"],
                    "metrics": result.metrics,
                    "metadata": result.metadata,
                }
                _assert_no_patient_identifiers(payload, observed_pids)
                if run_dir is not None:
                    _write_json(run_dir / "result.json", payload)
            except Exception as exc:
                logger.exception("[failed] %s", label)
                results[ev] = Result(
                    "failed",
                    {},
                    {"error": str(exc), "error_type": type(exc).__name__},
                )
                continue

            logger.info("[done] %s", label)
            results[ev] = result
        return results

    def _load_mimic4_dataset(
        self,
        data_cfg: Mapping[str, Any],
        cache_dir: Path | None,
    ) -> Any:
        """Initializes ``MIMIC4EHRDataset`` (or custom dataset target) lazily."""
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
            data_cfg.get(
                "tables",
                ["diagnoses_icd", "procedures_icd", "labevents"],
            )
        )
        return MIMIC4EHRDataset(
            root=resolved_root,
            tables=tables,
            dev=self.dev,
            cache_dir=str(cache_dir) if cache_dir else None,
        )

    def _evaluate_one(
        self,
        run_cfg: Mapping[str, Any],
        cache_dir: Path | None,
        run_dir: Path | None,
    ) -> tuple[Result, set[str]]:
        """Runs all configured split seeds for a single RQ2 StageNet configuration."""
        from pyhealth.datasets import get_dataloader, split_by_patient
        from pyhealth.models import StageNet
        from pyhealth.tasks import MortalityPredictionStageNetMIMIC4
        from pyhealth.trainer import Trainer
        from pyhealth.utils import set_seed

        data_cfg = dict(run_cfg.get("data", {"mode": "mimic4"}))
        mode = str(data_cfg.get("mode", "mimic4")).strip().lower()
        if mode not in ("mimic4", "synthetic"):
            raise ValueError(
                f"Unsupported data.mode {mode!r}; expected 'mimic4' or 'synthetic'."
            )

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
            _resolve(model_cfg["target"])
            if "target" in model_cfg
            else StageNet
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
        pred_metrics = list(
            training_cfg.get("metrics", ["roc_auc", "pr_auc"])
        )
        optimizer_cfg = dict(training_cfg.get("optimizer", {}))
        trainer_kwargs = dict(training_cfg.get("trainer", {}))
        save_artifacts = bool(run_cfg.get("save_seed_artifacts", False))

        protocol = dict(run_cfg.get("protocol", {}))
        canonical_methods = list(
            dict.fromkeys(
                normalize_stagenet_interpreter_name(m)
                for m in protocol.get("methods", RQ2_DEFAULT_METHODS)
            )
        )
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

        observed_patient_ids: set[str] = set()
        pred_seed_runs: list[dict[str, float]] = []
        method_seed_runs: dict[str, list[dict[str, float]]] = {
            m: [] for m in canonical_methods
        }
        method_token_sources: dict[str, str] = {}
        method_tool_calls: dict[str, dict[str, int]] = {
            m: {} for m in canonical_methods
        }
        method_fallback_samples: dict[str, int] = {m: 0 for m in canonical_methods}
        seeds_metadata: dict[str, Any] = {}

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
                train_ds, val_ds, test_ds = base_dataset.set_task(
                    task_obj, split=split
                )
                if save_artifacts and run_dir is not None and getattr(train_ds, "path", None):
                    _save_processors_and_split(
                        (train_ds, val_ds, test_ds), run_dir / f"seed{seed}"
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
                    save_artifacts and run_dir is not None and seed_ckpt_dir is None
                )
                trainer = Trainer(
                    model=model,
                    metrics=pred_metrics,
                    device=self.device,
                    enable_logging=write_train_logs,
                    output_path=str(run_dir) if write_train_logs else None,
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
                        **({"optimizer_class": _resolve(optimizer_cfg["target"])} if "target" in optimizer_cfg else {}),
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

            pred_scores = {
                str(k): float(v) for k, v in pred_scores_raw.items()
            }
            pred_seed_runs.append(pred_scores)

            model.eval()
            interpreters = build_stagenet_interpreters(
                model,
                methods=canonical_methods,
                agent_llm=self.agent_llm,
                agent_tools=protocol.get("agent_tools"),
                agent_max_steps=int(protocol.get("agent_max_steps", 5)),
                credentialed_data=bool(is_credentialed),
                ig_steps=int(protocol.get("ig_steps", 32)),
                gim_temperature=float(protocol.get("gim_temperature", 2.0)),
                shap_background_samples=int(
                    protocol.get("shap_background_samples", 32)
                ),
                shap_max_coalitions=int(protocol.get("shap_max_coalitions", 256)),
                lime_n_samples=int(protocol.get("lime_n_samples", 200)),
                crh_n_iter=int(protocol.get("crh_n_iter", 20)),
                ensemble_experts=protocol.get(
                    "ensemble_experts", RQ2_ENSEMBLE_EXPERTS
                ),
                seed=seed,
            )

            with (
                contextlib.redirect_stdout(io.StringIO())
                if quiet_eval
                else contextlib.nullcontext()
            ):
                precomputed_counts = _count_filtered_samples(
                    model, test_loader, sample_filter
                )

            for method_key, interp in interpreters.items():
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
                numeric_method_metrics = {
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
                method_seed_runs[method_key].append(numeric_method_metrics)
                method_token_sources[method_key] = str(report["token_count_source"])
                for tool_name, count in report["tool_calls"].items():
                    method_tool_calls[method_key][tool_name] = (
                        method_tool_calls[method_key].get(tool_name, 0) + int(count)
                    )
                method_fallback_samples[method_key] += int(report["fallback_samples"])

            seeds_metadata[str(seed)] = {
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

        _llm_cost_keys = {
            "llm_calls",
            "llm_calls_per_sample",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "tokens_per_sample",
        }
        methods_summary: dict[str, Any] = {}
        for method_key in canonical_methods:
            summarized = summarize(method_seed_runs[method_key])
            token_src = method_token_sources.get(method_key, "none")
            has_llm_usage = token_src != "none" or any(
                summarized.get(k, {}).get("mean", 0.0) > 0.0 for k in _llm_cost_keys
            )
            summarized_entry: dict[str, Any] = {
                k: v
                for k, v in summarized.items()
                if has_llm_usage or k not in _llm_cost_keys
            }
            summarized_entry["token_count_source"] = token_src
            if method_tool_calls[method_key]:
                summarized_entry["tool_calls"] = dict(method_tool_calls[method_key])
            if method_fallback_samples[method_key] > 0:
                summarized_entry["fallback_samples"] = int(
                    method_fallback_samples[method_key]
                )
            methods_summary[method_key] = summarized_entry

        agent_llm_kind, agent_llm_name, stub_max_probes = self._agent_llm_identity(
            canonical_methods
        )
        config_hash = self._config_hash_for_run(run_cfg)
        is_smoke_test = bool(
            run_cfg.get(
                "is_smoke_test",
                "demo" in str(run_cfg["dataset_id"]).lower(),
            )
        )

        pred_summary = summarize(pred_seed_runs)
        flat_metrics: dict[str, dict[str, float]] = {
            f"predictive/{k}": v for k, v in pred_summary.items()
        }
        for method_key, entry in methods_summary.items():
            for m_name, m_val in entry.items():
                if isinstance(m_val, Mapping) and "mean" in m_val and "std" in m_val:
                    flat_metrics[f"{method_key}/{m_name}"] = dict(m_val)
        flat_metrics = dict(sorted(flat_metrics.items()))

        metadata: dict[str, Any] = {
            "benchmark": self.name,
            "config_hash": config_hash,
            "dataset_id": str(run_cfg["dataset_id"]),
            "task_id": str(run_cfg["task_id"]),
            "model_id": str(model_cfg["id"]),
            "data_mode": mode,
            "credentialed_data": bool(is_credentialed),
            "is_smoke_test": is_smoke_test,
            "wall_time_scope": "interpreter_attribute_only",
            "protocol": {
                "percentages": percentages,
                "ablation_strategy": ablation_strategy,
                "sample_filter_mode": sample_filter_mode,
                "pos_threshold": pos_threshold,
                "neg_threshold": neg_threshold,
                "split_ratios": list(ratios),
                "seeds": seeds,
                "methods": canonical_methods,
                "agent_tools": (
                    list(protocol["agent_tools"])
                    if protocol.get("agent_tools") is not None
                    else None
                ),
                "agent_max_steps": int(protocol.get("agent_max_steps", 5)),
                "agent_llm_kind": agent_llm_kind,
                "agent_llm_name": agent_llm_name,
                "agent_stub_max_probes": stub_max_probes,
            },
            "predictive_metrics": pred_summary,
            "methods": methods_summary,
            "seeds": seeds_metadata,
        }
        return Result("success", flat_metrics, metadata), observed_patient_ids
