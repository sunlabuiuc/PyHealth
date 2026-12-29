"""RQ7 clinical translation benchmark suite and task-view adapters.

Implements the unified benchmark suite for RQ7
(``docs/research/rq7_clinical_tasks.rst``):

- A single registry (:func:`get_rq7_task_registry`, :func:`register_rq7_task`)
  covering the existing MIMIC-IV benchmark tasks (YAIB mortality, AKI, sepsis;
  MIMIC-IV in-hospital mortality and readmission) and the new clinical tasks
  (``DKAPredictionMIMIC4``, plus extensible hooks for CAUTI, cardiac arrest,
  unplanned intubation, asthma exacerbation, antibiotic susceptibility and
  retinopathy of prematurity).
- Deterministic task-view adapters (:class:`RQ7TaskViewAdapter`,
  :func:`adapt_task_for_view`) that project any task onto each RQ1 model
  family's native view (``tabular``, ``sequence``, ``stagenet``, ``jagged``,
  ``events``) while preserving the exact patient cohort, split assignment and
  labels (and causal per-hour alignment for ``timeseries_binary`` tasks) so
  all families share identical patient-level test cohorts.
- Core-dependency baselines (:class:`HistGradientBoostingModel` and
  :class:`RQ7FoundationModel`) so all six RQ1 model families run out of the
  box without optional dependencies or gated network downloads during smoke
  and synthetic verification.
- :class:`RQ7BenchmarkSuite`, a :class:`~pyhealth.benchmarks.TranslationBenchmark`
  subclass that dispatches per-model task views, supports
  ``fit_outside_trainer`` models alongside PyTorch models, and writes
  ``result.json`` files directly consumed by
  :mod:`~pyhealth.benchmarks.translation_report` and
  ``examples/clinical_tasks/rq7_report.py``.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import pickle
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, override

import numpy as np
import torch
import yaml
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from threadpoolctl import threadpool_limits

from pyhealth.datasets import SampleDataset, create_sample_dataset, get_dataloader
from pyhealth.metrics.clinical import MIN_CELL
from pyhealth.models.clmbr import CLMBR, CLMBRConfig, CLMBRTokenizer
from pyhealth.models.gradient_boosted_trees import GradientBoostedTreeModel
from pyhealth.tasks import BaseTask

from .model import _resolve_or_callable, deep_merge
from .translation import ALERT_RATES, TranslationBenchmark
from .translation_report import (
    build_translation_report,
    load_report_config,
    load_results,
)

logger = logging.getLogger(__name__)

#: Default patient-split seeds for the RQ7 protocol.
RQ7_SEEDS: tuple[int, ...] = (42, 1337, 2024)

#: Default train / validation / test patient-split ratios.
RQ7_SPLIT_RATIOS: tuple[float, float, float] = (0.8, 0.1, 0.1)

#: Fixed alert rates evaluated by ``alert_rate_metrics``.
RQ7_ALERT_RATES: tuple[float, ...] = ALERT_RATES

#: Supported model-family task views.
RQ7_TASK_VIEWS: tuple[str, ...] = (
    "native",
    "tabular",
    "sequence",
    "stagenet",
    "jagged",
    "events",
)

#: Model families and canonical model IDs matching ``rq7_report.yaml``.
RQ7_MODEL_FAMILIES: dict[str, tuple[str, ...]] = {
    "Logistic regression": ("logistic_regression",),
    "Gradient boosting": ("gradient_boosting",),
    "RNN": ("rnn_gru", "rnn_lstm"),
    "Transformer": ("transformer",),
    "StageNet": ("stagenet",),
    "Foundation model": ("ehr_foundation_model",),
}

#: Default task view paired with each canonical RQ7 model ID.
RQ7_DEFAULT_VIEWS: dict[str, str] = {
    "logistic_regression": "tabular",
    "gradient_boosting": "tabular",
    "rnn_gru": "jagged",
    "rnn_lstm": "jagged",
    "transformer": "sequence",
    "stagenet": "stagenet",
    "ehr_foundation_model": "events",
}

_YAIB_TABLES: tuple[str, ...] = (
    "labevents",
    "chartevents",
    "outputevents",
    "inputevents",
    "procedureevents",
    "microbiologyevents",
    "transfers",
)
_LAB_TABLES: tuple[str, ...] = ("labevents",)
_HOSP_CODE_TABLES: tuple[str, ...] = (
    "diagnoses_icd",
    "procedures_icd",
    "prescriptions",
)
_DKA_TABLES: tuple[str, ...] = (
    "diagnoses_icd",
    "procedures_icd",
    "labevents",
)
_ANCHOR_TIME = datetime(2020, 1, 1, 0, 0, 0)
_DEFAULT_BIRTH = datetime(1970, 1, 1, 0, 0, 0)


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RQ7TaskSpec:
    """Metadata describing one task in the RQ7 clinical translation suite.

    Attributes:
        task_id: Short task identifier (e.g. ``"dka"``).
        dataset: Dataset namespace (e.g. ``"mimic4"``).
        role: ``"existing"`` or ``"new"``.
        display_name: Human-readable table label matching ``rq7_report.yaml``.
        target: Dotted import path of the :class:`~pyhealth.tasks.BaseTask`
            class, or ``None`` when the task is registered as a placeholder for
            an upcoming clinical task bounty.
        dataset_target: Dotted import path of the dataset class, or ``None``.
        tables: Dataset tables required by the task.
        label_mode: ``"binary"`` or ``"timeseries_binary"``.
        bounty: Optional bounty identifier (e.g. ``"BTY-118"``).
        supported_views: Task views supported for this task.
        notes: Short description of cohort or clinical label definition.

    Examples:
        >>> spec = RQ7TaskSpec(
        ...     task_id="dka",
        ...     dataset="mimic4",
        ...     role="new",
        ...     display_name="Diabetic ketoacidosis",
        ...     target="pyhealth.tasks.DKAPredictionMIMIC4",
        ...     dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
        ...     tables=("diagnoses_icd", "procedures_icd", "labevents"),
        ... )
        >>> spec.report_key, spec.implemented
        ('mimic4/dka', True)
    """

    task_id: str
    dataset: str
    role: str
    display_name: str
    target: str | None = None
    dataset_target: str | None = None
    tables: tuple[str, ...] = ()
    label_mode: str = "binary"
    bounty: str | None = None
    supported_views: tuple[str, ...] = RQ7_TASK_VIEWS
    notes: str = ""

    def __post_init__(self) -> None:
        if self.role not in ("existing", "new"):
            raise ValueError(
                f"role must be 'existing' or 'new', got {self.role!r}"
            )
        if self.label_mode not in ("binary", "timeseries_binary"):
            raise ValueError(
                "label_mode must be 'binary' or 'timeseries_binary', "
                f"got {self.label_mode!r}"
            )

    @property
    def report_key(self) -> str:
        """Key ``<dataset>/<task_id>`` matching ``rq7_report.yaml``."""
        return f"{self.dataset}/{self.task_id}"

    @property
    def implemented(self) -> bool:
        """Whether a concrete PyHealth task class is wired to this entry."""
        return self.target is not None


def _default_task_specs() -> dict[str, RQ7TaskSpec]:
    specs = (
        RQ7TaskSpec(
            task_id="yaib_mimic4_mortality",
            dataset="mimic4",
            role="existing",
            display_name="YAIB ICU mortality",
            target="pyhealth.tasks.YAIBMortalityMIMIC4",
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_YAIB_TABLES,
            label_mode="binary",
            notes="Predict ICU death from the first 24 hours of the ICU stay.",
        ),
        RQ7TaskSpec(
            task_id="yaib_mimic4_aki",
            dataset="mimic4",
            role="existing",
            display_name="YAIB acute kidney injury",
            target="pyhealth.tasks.YAIBAKIMIMIC4",
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_YAIB_TABLES,
            label_mode="timeseries_binary",
            notes="Predict KDIGO AKI onset within 6 hours at every ICU hour.",
        ),
        RQ7TaskSpec(
            task_id="yaib_mimic4_sepsis",
            dataset="mimic4",
            role="existing",
            display_name="YAIB sepsis",
            target="pyhealth.tasks.YAIBSepsisMIMIC4",
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_YAIB_TABLES,
            label_mode="timeseries_binary",
            notes="Predict Sepsis-3 onset within 6 hours at every ICU hour.",
        ),
        RQ7TaskSpec(
            task_id="mortality",
            dataset="mimic4",
            role="existing",
            display_name="In-hospital mortality",
            target="pyhealth.tasks.InHospitalMortalityMIMIC4",
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_LAB_TABLES,
            label_mode="binary",
            notes=(
                "Predict current-stay in-hospital mortality from the first "
                "48 hours of lab results."
            ),
        ),
        RQ7TaskSpec(
            task_id="readmission",
            dataset="mimic4",
            role="existing",
            display_name="Readmission",
            target="pyhealth.tasks.ReadmissionPredictionMIMIC4",
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_HOSP_CODE_TABLES,
            label_mode="binary",
            notes="Predict 15-day hospital readmission from visit clinical codes.",
        ),
        RQ7TaskSpec(
            task_id="dka",
            dataset="mimic4",
            role="new",
            display_name="Diabetic ketoacidosis",
            target="pyhealth.tasks.DKAPredictionMIMIC4",
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_DKA_TABLES,
            label_mode="binary",
            bounty="BTY-118",
            notes="Patient-level pre-DKA prediction from prior ICD codes and labs.",
        ),
        RQ7TaskSpec(
            task_id="cauti",
            dataset="mimic4",
            role="new",
            display_name="Catheter-associated UTI",
            target=None,
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=(
                "diagnoses_icd",
                "procedures_icd",
                "labevents",
                "microbiologyevents",
                "chartevents",
            ),
            label_mode="binary",
            bounty="BTY-119",
            notes="Hook for BTY-119 CAUTI task on MIMIC-IV.",
        ),
        RQ7TaskSpec(
            task_id="cardiac_arrest",
            dataset="mimic4",
            role="new",
            display_name="In-hospital cardiac arrest",
            target=None,
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_YAIB_TABLES,
            label_mode="binary",
            bounty="BTY-120",
            notes="Hook for BTY-120 in-hospital cardiac arrest task on MIMIC-IV.",
        ),
        RQ7TaskSpec(
            task_id="unplanned_intubation",
            dataset="mimic4",
            role="new",
            display_name="Unplanned intubation",
            target=None,
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=_YAIB_TABLES,
            label_mode="binary",
            bounty="BTY-120",
            notes="Hook for BTY-120 unplanned intubation task on MIMIC-IV.",
        ),
        RQ7TaskSpec(
            task_id="asthma_exacerbation",
            dataset="mimic4",
            role="new",
            display_name="Asthma exacerbation",
            target=None,
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=("diagnoses_icd", "prescriptions", "labevents"),
            label_mode="binary",
            bounty="BTY-121",
            notes="Hook for BTY-121 asthma exacerbation task on MIMIC-IV.",
        ),
        RQ7TaskSpec(
            task_id="antibiotic_susceptibility",
            dataset="mimic4",
            role="new",
            display_name="Antibiotic susceptibility",
            target=None,
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=(
                "diagnoses_icd",
                "prescriptions",
                "labevents",
                "microbiologyevents",
            ),
            label_mode="binary",
            bounty="BTY-122",
            notes="Hook for BTY-122 microbiology susceptibility task on MIMIC-IV.",
        ),
        RQ7TaskSpec(
            task_id="rop",
            dataset="fundus_rop",
            role="new",
            display_name="Retinopathy of prematurity",
            target=None,
            dataset_target=None,
            tables=(),
            label_mode="binary",
            bounty="BTY-123",
            supported_views=("native",),
            notes="Hook for BTY-123 fundus-image RoP task.",
        ),
    )
    return {spec.report_key: spec for spec in specs}


_RQ7_TASK_REGISTRY: dict[str, RQ7TaskSpec] = _default_task_specs()


def get_rq7_task_registry() -> dict[str, RQ7TaskSpec]:
    """Returns a shallow copy of the RQ7 task registry keyed by ``dataset/task``.

    Examples:
        >>> reg = get_rq7_task_registry()
        >>> reg["mimic4/dka"].implemented
        True
        >>> reg["mimic4/cauti"].bounty
        'BTY-119'
    """
    return dict(_RQ7_TASK_REGISTRY)


def register_rq7_task(
    spec: RQ7TaskSpec, *, overwrite: bool = False
) -> RQ7TaskSpec:
    """Registers or updates a task entry in the unified RQ7 suite registry.

    Clinical task PRs (e.g. ``BTY-119`` through ``BTY-123``) call this helper
    with ``overwrite=True`` to bind their task class to a placeholder key or
    add a new task to the suite.

    Args:
        spec: The :class:`RQ7TaskSpec` to register.
        overwrite: Allow replacing an existing entry with the same
            ``report_key``.

    Returns:
        The registered :class:`RQ7TaskSpec`.

    Raises:
        ValueError: If ``spec.report_key`` already exists and ``overwrite`` is
            False.

    Examples:
        >>> spec = RQ7TaskSpec(
        ...     task_id="custom_demo",
        ...     dataset="mimic4",
        ...     role="new",
        ...     display_name="Custom demo",
        ... )
        >>> out = register_rq7_task(spec, overwrite=True)
        >>> out.report_key
        'mimic4/custom_demo'
    """
    key = spec.report_key
    if key in _RQ7_TASK_REGISTRY and not overwrite:
        raise ValueError(
            f"RQ7 task {key!r} is already registered; pass overwrite=True to replace."
        )
    _RQ7_TASK_REGISTRY[key] = spec
    return spec


def list_rq7_tasks(
    *, role: str | None = None, implemented_only: bool = False
) -> list[RQ7TaskSpec]:
    """Lists registered RQ7 tasks, optionally filtered by role or status.

    Args:
        role: Optional filter: ``"existing"`` or ``"new"``.
        implemented_only: When True, omit placeholder entries whose ``target``
            is ``None``.

    Returns:
        Matching :class:`RQ7TaskSpec` objects in registration order.

    Examples:
        >>> [s.task_id for s in list_rq7_tasks(role="existing")]
        ['yaib_mimic4_mortality', 'yaib_mimic4_aki', 'yaib_mimic4_sepsis', 'mortality', 'readmission']
    """
    if role is not None and role not in ("existing", "new"):
        raise ValueError(f"role must be 'existing', 'new' or None, got {role!r}")
    return [
        spec
        for spec in _RQ7_TASK_REGISTRY.values()
        if (role is None or spec.role == role)
        and (not implemented_only or spec.implemented)
    ]


def _lookup_task_spec(spec_or_id: RQ7TaskSpec | str) -> RQ7TaskSpec:
    if isinstance(spec_or_id, RQ7TaskSpec):
        return spec_or_id
    if spec_or_id in _RQ7_TASK_REGISTRY:
        return _RQ7_TASK_REGISTRY[spec_or_id]
    matches = [s for s in _RQ7_TASK_REGISTRY.values() if s.task_id == spec_or_id]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        keys = [s.report_key for s in matches]
        raise ValueError(
            f"Ambiguous task id {spec_or_id!r}; use a full key among {keys}."
        )
    raise KeyError(f"Unknown RQ7 task {spec_or_id!r}.")


# ---------------------------------------------------------------------------
# Task-view adapters (bridging model families until #1590 task views land)
# ---------------------------------------------------------------------------


def _schema_name(spec: Any) -> str:
    raw = spec[0] if isinstance(spec, tuple) else spec
    if isinstance(raw, str):
        return raw
    return getattr(raw, "__name__", str(raw))


def _schema_kwargs(spec: Any) -> dict[str, Any]:
    if isinstance(spec, tuple) and len(spec) > 1 and isinstance(spec[1], Mapping):
        return dict(spec[1])
    return {}


def _is_single_jagged(spec: Any) -> bool:
    levels = _schema_kwargs(spec).get("levels") or []
    return len(levels) == 1 and levels[0].get("ordering") == "single"


def _clean_code_list(codes: Any) -> list[str]:
    if not codes:
        return ["<empty>"]
    flat: list[str] = []
    for item in codes:
        if isinstance(item, (list, tuple)):
            flat.extend(str(sub) for sub in item if sub is not None and str(sub))
        elif item is not None and str(item):
            flat.append(str(item))
    return flat or ["<empty>"]


def _summarize_matrix(values: Any) -> list[float]:
    """Fixed-width finite summary ``[last, mean, min, max, obs_frac]`` per col."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] == 0:
        return [0.0]
    width = arr.shape[1]
    if arr.shape[0] == 0:
        return [0.0] * (5 * width)
    finite = np.isfinite(arr)
    obs_frac = finite.mean(axis=0)
    last = np.zeros(width, dtype=np.float64)
    mean = np.zeros(width, dtype=np.float64)
    vmin = np.zeros(width, dtype=np.float64)
    vmax = np.zeros(width, dtype=np.float64)
    for col in range(width):
        valid = arr[finite[:, col], col]
        if valid.size:
            last[col] = valid[-1]
            mean[col] = valid.mean()
            vmin[col] = valid.min()
            vmax[col] = valid.max()
    summary = np.concatenate([last, mean, vmin, vmax, obs_frac])
    return [float(v) if math.isfinite(v) else 0.0 for v in summary]


def _summarize_static(values: Any) -> list[float]:
    """Finite values concatenated with observed-indicator mask."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return [0.0, 0.0]
    finite = np.isfinite(arr)
    filled = np.where(finite, arr, 0.0)
    mask = finite.astype(np.float64)
    return [float(v) for v in np.concatenate([filled, mask])]


def _timeseries_hours_and_matrix(val: Any) -> tuple[list[float], np.ndarray]:
    """Unpacks a ``timeseries`` ``(timestamps, values)`` pair to hours and 2D array."""
    if isinstance(val, tuple) and len(val) == 2:
        raw_times, raw_vals = val
    else:
        raw_times, raw_vals = None, val
    arr = np.asarray(raw_vals, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        arr = arr.reshape(-1, 1) if arr.size else np.empty((0, 1), dtype=np.float64)
    n_steps = arr.shape[0]
    if raw_times is None or len(raw_times) != n_steps or n_steps == 0:
        return ([float(i) for i in range(n_steps)], arr)
    if isinstance(raw_times[0], datetime):
        t0 = raw_times[0]
        hours = [max(0.0, (t - t0).total_seconds() / 3600.0) for t in raw_times]
    else:
        hours = [float(t) for t in raw_times]
    return (hours, arr)


def _as_stagenet_numeric(
    times: Sequence[float] | None, values: Any, *, deltas: bool = False
) -> tuple[list[float], list[list[float]]]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        width = arr.shape[1] if arr.ndim == 2 and arr.shape[1] > 0 else 1
        return ([0.0], [[0.0] * width])
    rows = [
        [float(v) if math.isfinite(v) else math.nan for v in row]
        for row in arr
    ]
    if times is None or len(times) != len(rows):
        t_list = [float(i) for i in range(len(rows))]
    else:
        t_list = [float(t) for t in times]
    if deltas and len(t_list) > 1:
        t_list = [0.0, *[max(0.0, b - a) for a, b in itertools.pairwise(t_list)]]
    elif deltas:
        t_list = [0.0]
    return (t_list, rows)


def _as_stagenet_codes(codes: Any) -> tuple[list[float], list[Any]]:
    if isinstance(codes, tuple) and len(codes) == 2:
        t_raw, val_raw = codes
        if not val_raw:
            return ([0.0], ["<empty>"])
        t_list = (
            [float(t) for t in t_raw]
            if t_raw is not None and len(t_raw) == len(val_raw)
            else [0.0, *([1.0] * (len(val_raw) - 1))]
        )
        return (t_list, val_raw)
    if isinstance(codes, list) and codes and isinstance(codes[0], list):
        cleaned = [_clean_code_list(visit) for visit in codes]
        t_list = [0.0, *([1.0] * (len(cleaned) - 1))]
        return (t_list, cleaned)
    flat = _clean_code_list(codes)
    t_list = [0.0, *([1.0] * (len(flat) - 1))]
    return (t_list, flat)


def _sample_to_events(
    sample: Mapping[str, Any], input_schema: Mapping[str, Any]
) -> tuple[list[tuple[datetime, str, float | None, None]], datetime]:
    """Converts one sample's features into a time-ordered FM event list."""
    events: list[tuple[datetime, str, float | None, None]] = []
    birth = _DEFAULT_BIRTH

    for field, spec in input_schema.items():
        if field not in sample or sample[field] is None:
            continue
        kind = _schema_name(spec)
        val = sample[field]

        if kind == "sequence":
            for idx, code in enumerate(_clean_code_list(val)):
                ts = _ANCHOR_TIME + timedelta(hours=idx)
                events.append((ts, f"{field}/{code}", None, None))
        elif kind == "nested_sequence":
            for visit_idx, visit in enumerate(val or []):
                ts = _ANCHOR_TIME + timedelta(days=visit_idx)
                for code in _clean_code_list(visit):
                    events.append((ts, f"{field}/{code}", None, None))
        elif kind == "stagenet":
            t_raw, code_raw = val
            cum_hours = 0.0
            for step, item in enumerate(code_raw or []):
                if t_raw is not None and step < len(t_raw):
                    delta = float(t_raw[step])
                    if math.isfinite(delta) and delta >= 0:
                        cum_hours += delta
                else:
                    cum_hours = float(step)
                ts = _ANCHOR_TIME + timedelta(hours=cum_hours)
                step_codes = item if isinstance(item, (list, tuple)) else [item]
                for code in _clean_code_list(step_codes):
                    events.append((ts, f"{field}/{code}", None, None))
        elif kind == "stagenet_tensor":
            t_raw, mat = val
            arr = np.asarray(mat, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            cum_hours = 0.0
            for step in range(arr.shape[0]):
                if t_raw is not None and step < len(t_raw):
                    delta = float(t_raw[step])
                    if math.isfinite(delta) and delta >= 0:
                        cum_hours += delta
                else:
                    cum_hours = float(step)
                ts = _ANCHOR_TIME + timedelta(hours=cum_hours)
                for col, num in enumerate(arr[step]):
                    if math.isfinite(num):
                        events.append((ts, f"{field}/f{col}", float(num), None))
        elif kind == "jagged" and isinstance(val, Mapping):
            raw_vals = val.get("values")
            if raw_vals is None:
                continue
            arr = np.asarray(raw_vals, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if _is_single_jagged(spec) or "time" not in val:
                flat = arr.reshape(-1)
                if flat.size > 0 and math.isfinite(flat[0]) and 18.0 <= flat[0] <= 120.0:
                    birth = _ANCHOR_TIME - timedelta(days=float(flat[0]) * 365.25)
                for col, num in enumerate(flat):
                    if math.isfinite(num):
                        events.append(
                            (_ANCHOR_TIME, f"{field}/f{col}", float(num), None)
                        )
            else:
                t_raw = val.get("time") or list(range(arr.shape[0]))
                for step in range(arr.shape[0]):
                    hour = float(t_raw[step]) if step < len(t_raw) else float(step)
                    ts = _ANCHOR_TIME + timedelta(hours=max(0.0, hour))
                    for col, num in enumerate(arr[step]):
                        if math.isfinite(num):
                            events.append((ts, f"{field}/f{col}", float(num), None))
        elif kind == "timeseries":
            hours, arr = _timeseries_hours_and_matrix(val)
            for step in range(arr.shape[0]):
                hour = hours[step] if step < len(hours) else float(step)
                ts = _ANCHOR_TIME + timedelta(hours=max(0.0, hour))
                for col, num in enumerate(arr[step]):
                    if math.isfinite(num):
                        events.append(
                            (ts, f"{field}/f{col}", float(num), None)
                        )
        elif kind in ("tensor", "multi_hot"):
            flat = np.asarray(val, dtype=np.float64).reshape(-1)
            for col, num in enumerate(flat):
                if math.isfinite(num):
                    events.append(
                        (_ANCHOR_TIME, f"{field}/f{col}", float(num), None)
                    )

    if not events:
        events.append((_ANCHOR_TIME, "empty/token", None, None))
    events.sort(key=lambda item: item[0])
    return events, birth


class _StableTaskRef:
    """Picklable wrapper giving a ``BaseTask`` a deterministic cache-key ``str``."""

    def __init__(self, task: BaseTask) -> None:
        self.task = task
        self.key = json.dumps(
            {
                "cls": f"{type(task).__module__}.{type(task).__qualname__}",
                "task_name": getattr(task, "task_name", type(task).__name__),
                "input_schema": getattr(task, "input_schema", {}),
                "output_schema": getattr(task, "output_schema", {}),
                "attrs": {
                    k: v
                    for k, v in vars(task).items()
                    if k not in ("input_schema", "output_schema")
                },
            },
            sort_keys=True,
            default=str,
        )

    def __str__(self) -> str:
        return self.key


class RQ7TaskViewAdapter(BaseTask):
    """Wraps any :class:`~pyhealth.tasks.BaseTask` into a model-family view.

    Preserves the wrapped task's exact cohort, ``patient_id`` and labels.
    For ``timeseries_binary`` tasks (e.g. ``YAIBAKIMIMIC4``,
    ``YAIBSepsisMIMIC4``), non-jagged views causally expand each stay into
    per-hour prefix samples so every model family is evaluated on the exact
    same ``(patient_id, label)`` rows without future leakage.

    Args:
        base_task: Underlying PyHealth task.
        view: Target view among :data:`RQ7_TASK_VIEWS`.

    Examples:
        >>> from pyhealth.tasks import BaseTask
        >>> class DemoTask(BaseTask):
        ...     task_name = "demo"
        ...     input_schema = {"codes": "sequence"}
        ...     output_schema = {"label": "binary"}
        ...     def __call__(self, patient):
        ...         return [{"patient_id": f"p{patient}", "codes": ["A", "B"], "label": 1}]
        >>> adapter = RQ7TaskViewAdapter(DemoTask(), view="events")
        >>> sorted(adapter.input_schema)
        ['birth_datetime', 'events']
        >>> adapter(0)[0]["events"][0][1]
        'codes/A'
    """

    def __init__(self, base_task: BaseTask, view: str = "native") -> None:
        if view not in RQ7_TASK_VIEWS:
            raise ValueError(
                f"view must be one of {RQ7_TASK_VIEWS}, got {view!r}"
            )
        self._base_ref = _StableTaskRef(base_task)
        self.view = view
        self.task_name = f"{base_task.task_name}__{view}"
        self._base_input_schema = dict(base_task.input_schema)
        self._base_output_schema = dict(base_task.output_schema)
        self._expand_timeseries = (
            view not in ("native", "jagged")
            and self._timeseries_label_key() is not None
        )
        self.input_schema = self._build_input_schema()
        self.output_schema = self._build_output_schema()

    @property
    def base_task(self) -> BaseTask:
        """The wrapped :class:`~pyhealth.tasks.BaseTask`."""
        return self._base_ref.task

    def _timeseries_label_key(self) -> str | None:
        for key, spec in self._base_output_schema.items():
            if _schema_name(spec) == "timeseries_binary":
                return key
        return None

    def _build_input_schema(self) -> dict[str, Any]:
        if self.view in ("native", "jagged"):
            return dict(self._base_input_schema)
        if self.view == "events":
            return {"events": "raw", "birth_datetime": "raw"}

        out: dict[str, Any] = {}
        for field, spec in self._base_input_schema.items():
            kind = _schema_name(spec)
            if self.view == "tabular":
                if kind in ("sequence", "nested_sequence", "stagenet"):
                    out[field] = "sequence"
                elif kind in ("stagenet_tensor", "jagged", "tensor", "timeseries"):
                    out[field] = "tensor"
                else:
                    out[field] = spec
            elif self.view == "sequence":
                if kind in ("sequence", "nested_sequence", "stagenet"):
                    out[field] = "sequence"
                elif kind == "jagged":
                    out[field] = (
                        "tensor"
                        if _is_single_jagged(spec)
                        else ("stagenet_tensor", {})
                    )
                else:
                    out[field] = spec
            elif self.view == "stagenet":
                if kind in ("stagenet", "stagenet_tensor"):
                    out[field] = spec
                elif kind in ("sequence", "nested_sequence"):
                    out[field] = ("stagenet", {"padding": 0})
                elif kind == "timeseries":
                    out[field] = ("stagenet_tensor", {})
                elif kind == "jagged":
                    out[field] = (
                        "tensor"
                        if _is_single_jagged(spec)
                        else ("stagenet_tensor", {})
                    )
                else:
                    out[field] = spec
        return out

    def _build_output_schema(self) -> dict[str, Any]:
        if not self._expand_timeseries:
            return dict(self._base_output_schema)
        out: dict[str, Any] = {}
        for key, spec in self._base_output_schema.items():
            out[key] = (
                "binary" if _schema_name(spec) == "timeseries_binary" else spec
            )
        return out

    def pre_filter(self, df: Any) -> Any:
        return self.base_task.pre_filter(df)

    def _expand_causal_prefixes(
        self, sample: Mapping[str, Any], label_key: str
    ) -> list[dict[str, Any]]:
        label_spec = self._base_output_schema[label_key]
        timeline_fields = set(_schema_kwargs(label_spec).get("timeline") or [])
        label_obj = sample[label_key]
        label_times = [float(t) for t in label_obj["time"]]
        label_vals = np.asarray(label_obj["values"], dtype=np.float64).reshape(-1)
        expanded: list[dict[str, Any]] = []
        for step_idx, (t_cut, y_val) in enumerate(zip(label_times, label_vals)):
            row = dict(sample)
            for field in timeline_fields:
                if field not in sample:
                    continue
                rec = sample[field]
                if isinstance(rec, Mapping) and "time" in rec and "values" in rec:
                    rec_times = [float(t) for t in rec["time"]]
                    rec_vals = np.asarray(rec["values"], dtype=np.float64)
                    keep = [i for i, t in enumerate(rec_times) if t <= t_cut]
                    if keep:
                        row[field] = {
                            "time": [rec_times[i] for i in keep],
                            "values": rec_vals[keep],
                        }
                    else:
                        width = rec_vals.shape[1] if rec_vals.ndim == 2 else 1
                        row[field] = {
                            "time": [t_cut],
                            "values": np.full((1, width), np.nan),
                        }
            row[label_key] = round(float(y_val))
            row["_step_index"] = step_idx
            expanded.append(row)
        return expanded

    def _transform_sample(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        if self.view in ("native", "jagged"):
            return dict(sample)
        out = {
            k: v
            for k, v in sample.items()
            if k not in self._base_input_schema
        }
        if self.view == "events":
            events, birth = _sample_to_events(sample, self._base_input_schema)
            out["events"] = events
            out["birth_datetime"] = birth
            return out

        for field, spec in self._base_input_schema.items():
            kind = _schema_name(spec)
            val = sample[field]
            if self.view == "tabular":
                if kind in ("sequence", "nested_sequence"):
                    out[field] = _clean_code_list(val)
                elif kind == "stagenet":
                    _, codes = val
                    out[field] = _clean_code_list(codes)
                elif kind == "stagenet_tensor":
                    _, mat = val
                    out[field] = _summarize_matrix(mat)
                elif kind == "jagged" and isinstance(val, Mapping):
                    if _is_single_jagged(spec) or "time" not in val:
                        out[field] = _summarize_static(val["values"])
                    else:
                        out[field] = _summarize_matrix(val["values"])
                elif kind == "timeseries":
                    _, arr = _timeseries_hours_and_matrix(val)
                    out[field] = _summarize_matrix(arr)
                elif kind == "tensor":
                    out[field] = _summarize_static(val)
                else:
                    out[field] = val
            elif self.view == "sequence":
                if kind in ("sequence", "nested_sequence"):
                    out[field] = _clean_code_list(val)
                elif kind == "stagenet":
                    _, codes = val
                    out[field] = _clean_code_list(codes)
                elif kind == "jagged" and isinstance(val, Mapping):
                    if _is_single_jagged(spec) or "time" not in val:
                        out[field] = _summarize_static(val["values"])
                    else:
                        out[field] = _as_stagenet_numeric(
                            val.get("time"), val["values"], deltas=False
                        )
                else:
                    out[field] = val
            elif self.view == "stagenet":
                if kind in ("stagenet", "stagenet_tensor"):
                    out[field] = val
                elif kind in ("sequence", "nested_sequence"):
                    out[field] = _as_stagenet_codes(val)
                elif kind == "timeseries":
                    hours, arr = _timeseries_hours_and_matrix(val)
                    out[field] = _as_stagenet_numeric(hours, arr, deltas=True)
                elif kind == "jagged" and isinstance(val, Mapping):
                    if _is_single_jagged(spec) or "time" not in val:
                        out[field] = _summarize_static(val["values"])
                    else:
                        out[field] = _as_stagenet_numeric(
                            val.get("time"), val["values"], deltas=True
                        )
                else:
                    out[field] = val
        return out

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        samples = self.base_task(patient)
        if not samples:
            return []
        if self._expand_timeseries:
            label_key = self._timeseries_label_key()
            assert label_key is not None
            expanded: list[dict[str, Any]] = []
            for sample in samples:
                expanded.extend(self._expand_causal_prefixes(sample, label_key))
            samples = expanded
        return [self._transform_sample(sample) for sample in samples]


def adapt_task_for_view(task: BaseTask, view: str = "native") -> BaseTask:
    """Returns a task emitting ``view`` for the requested model family.

    If ``task`` natively exposes a task-views selector (forward-compatible
    with PyHealth PR #1590, e.g. ``task.for_view(view)``), it is used
    directly; otherwise ``task`` is wrapped with :class:`RQ7TaskViewAdapter`.

    Args:
        task: Base PyHealth task instance.
        view: Target view among :data:`RQ7_TASK_VIEWS`.

    Returns:
        A :class:`~pyhealth.tasks.BaseTask` instance for ``view``.

    Examples:
        >>> from pyhealth.tasks import (
        ...     InHospitalMortalityMIMIC4,
        ...     ReadmissionPredictionMIMIC4,
        ... )
        >>> adapt_task_for_view(InHospitalMortalityMIMIC4(), "stagenet").input_schema["labs"]
        ('stagenet_tensor', {})
        >>> adapt_task_for_view(
        ...     ReadmissionPredictionMIMIC4(), "stagenet"
        ... ).input_schema["conditions"]
        ('stagenet', {'padding': 0})
    """
    if view not in RQ7_TASK_VIEWS:
        raise ValueError(f"view must be one of {RQ7_TASK_VIEWS}, got {view!r}")
    if view == "native":
        return task
    for_view = getattr(task, "for_view", None)
    if callable(for_view):
        return for_view(view)
    return RQ7TaskViewAdapter(task, view=view)


def _build_view_task(
    base_target: Any,
    base_params: Mapping[str, Any],
    view: str,
) -> BaseTask:
    """Module-level factory so ``RQ7BenchmarkSuite`` stays picklable."""
    base_task = _resolve_or_callable(base_target)(**dict(base_params))
    return adapt_task_for_view(base_task, view)


# ---------------------------------------------------------------------------
# Core-dependency RQ7 model baselines
# ---------------------------------------------------------------------------


class HistGradientBoostingModel(GradientBoostedTreeModel):
    """Histogram gradient boosting backed by scikit-learn's core estimator.

    Subclasses :class:`~pyhealth.models.GradientBoostedTreeModel`, so multi-
    field ``tensor``, ``multi_hot``, and ``sequence`` (``bag_of_codes=True``)
    inputs, ``fit_outside_trainer``, and ``weights_only=True`` checkpoint
    round-trips all work without optional XGBoost or LightGBM packages.

    Args:
        dataset: Fitted training :class:`~pyhealth.datasets.SampleDataset`.
        max_iter: Maximum boosting iterations.
        max_depth: Maximum tree depth (``None`` for unlimited).
        learning_rate: Shrinkage learning rate.
        min_samples_leaf: Minimum samples per leaf.
        l2_regularization: L2 leaf penalty.
        max_leaf_nodes: Maximum leaves per tree.
        random_state: Deterministic estimator seed.
        bag_of_codes: Encode code sequences as bag-of-codes counts.
        feature_names: Optional per-field column names.
        scale_pos_weight: Optional positive-class weight for binary/multilabel.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> rows = [
        ...     {"patient_id": f"p{i}", "x": [float(i), float(i % 2)],
        ...      "label": int(i >= 10)}
        ...     for i in range(20)
        ... ]
        >>> ds = create_sample_dataset(rows, {"x": "tensor"}, {"label": "binary"})
        >>> loader = get_dataloader(ds, batch_size=10, shuffle=False)
        >>> model = HistGradientBoostingModel(ds, max_iter=15, min_samples_leaf=2)
        >>> _ = model.fit(loader)
        >>> model(**next(iter(loader)))["y_prob"].shape
        torch.Size([10, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        max_iter: int = 100,
        max_depth: int | None = 5,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 10,
        l2_regularization: float = 1.0,
        max_leaf_nodes: int | None = 31,
        random_state: int = 42,
        bag_of_codes: bool = True,
        feature_names: dict[str, Sequence[str]] | None = None,
        scale_pos_weight: float | Sequence[float] | str | None = None,
    ) -> None:
        super().__init__(
            dataset=dataset,
            bag_of_codes=bag_of_codes,
            feature_names=feature_names,
            scale_pos_weight=scale_pos_weight,
        )
        self.max_iter = int(max_iter)
        self.max_depth = max_depth
        self.learning_rate = float(learning_rate)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = int(random_state)

    def _make_estimator(self, scale_pos_weight: float | None) -> Any:
        common: dict[str, Any] = {
            "max_iter": self.max_iter,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_samples_leaf": self.min_samples_leaf,
            "l2_regularization": self.l2_regularization,
            "max_leaf_nodes": self.max_leaf_nodes,
            "early_stopping": False,
            "random_state": self.random_state,
        }
        if self.mode == "regression":
            return HistGradientBoostingRegressor(**common)
        est = HistGradientBoostingClassifier(**common)
        est._rq7_pos_weight = scale_pos_weight  # type: ignore[attr-defined]
        return est

    def _fit_estimator(
        self,
        estimator: Any,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None,
    ) -> None:
        del eval_set
        pos_weight = getattr(estimator, "_rq7_pos_weight", None)
        sample_weight = None
        if pos_weight is not None and self.mode in ("binary", "multilabel"):
            sample_weight = np.where(y == 1, float(pos_weight), 1.0)
        with threadpool_limits(limits=1, user_api="openmp"):
            estimator.fit(X, y, sample_weight=sample_weight)

    def _predict_margin(self, estimator: Any, X: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1, user_api="openmp"):
            if self.mode == "regression":
                return np.asarray(estimator.predict(X), dtype=np.float32)
            classes = [int(c) for c in estimator.classes_]
            if self.mode in ("binary", "multilabel") and len(classes) < 2:
                val = 10.0 if (classes and classes[0] == 1) else -10.0
                return np.full(X.shape[0], val, dtype=np.float32)
            return np.asarray(estimator.decision_function(X), dtype=np.float32)

    def _predict_value(self, estimator: Any, X: np.ndarray) -> np.ndarray:
        with threadpool_limits(limits=1, user_api="openmp"):
            if self.mode == "regression":
                return np.asarray(estimator.predict(X), dtype=np.float32)
            proba = np.asarray(estimator.predict_proba(X), dtype=np.float32)
            classes = [int(c) for c in estimator.classes_]
            if self.mode in ("binary", "multilabel") and len(classes) < 2:
                p1 = 1.0 - 1e-6 if (classes and classes[0] == 1) else 1e-6
                out = np.empty((X.shape[0], 2), dtype=np.float32)
                out[:, 0] = 1.0 - p1
                out[:, 1] = p1
                return out
            if self.mode == "multilabel":
                return proba[:, classes.index(1)]
            return proba

    def _contributions(self, estimator: Any, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "HistGradientBoostingModel does not expose exact TreeSHAP "
            "contributions; use XGBoostModel or LightGBMModel for explain()."
        )

    def _to_bytes(self, estimator: Any) -> bytes:
        return pickle.dumps(estimator, protocol=pickle.HIGHEST_PROTOCOL)

    def _from_bytes(self, raw: bytes) -> Any:
        return pickle.loads(raw)


def build_clmbr_dictionary(
    dataset: SampleDataset,
    *,
    max_vocab_size: int = 2048,
    n_bins: int = 5,
    events_key: str = "events",
) -> dict[str, Any]:
    """Builds a deterministic femr-format :class:`CLMBRTokenizer` dictionary.

    Fits discrete code entries and numeric quantile bins strictly on
    ``dataset`` (pass the training split only).

    Args:
        dataset: Training :class:`~pyhealth.datasets.SampleDataset` with raw
            ``(timestamp, code, value, unit)`` event lists.
        max_vocab_size: Upper bound on vocabulary size.
        n_bins: Number of quantile bins per numeric feature code.
        events_key: Field holding the event list.

    Returns:
        Dictionary payload accepted by :class:`~pyhealth.models.CLMBRTokenizer`.

    Examples:
        >>> from datetime import datetime
        >>> from pyhealth.datasets import create_sample_dataset
        >>> t = datetime(2020, 1, 1)
        >>> ds = create_sample_dataset(
        ...     [
        ...         {"patient_id": "p0", "events": [(t, "A/1", None, None),
        ...           (t, "L/0", 2.5, None)], "birth_datetime": t, "label": 1},
        ...         {"patient_id": "p1", "events": [(t, "A/2", None, None),
        ...           (t, "L/0", 1.0, None)], "birth_datetime": t, "label": 0},
        ...     ],
        ...     input_schema={"events": "raw", "birth_datetime": "raw"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> d = build_clmbr_dictionary(ds, n_bins=2)
        >>> len(d["vocab"]) >= 2
        True
    """
    code_counts: Counter[str] = Counter()
    numeric_values: dict[str, list[float]] = {}
    for sample in dataset:
        for event in sample.get(events_key) or []:
            if len(event) < 2:
                continue
            code = str(event[1])
            val = event[2] if len(event) > 2 else None
            if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
                val, bool
            ):
                num = float(val)
                if math.isfinite(num):
                    numeric_values.setdefault(code, []).append(num)
                    continue
            code_counts[code] += 1

    vocab: list[dict[str, Any]] = []
    for code in sorted(numeric_values):
        vals = np.asarray(numeric_values[code], dtype=np.float64)
        edges = np.unique(
            np.quantile(vals, np.linspace(0.0, 1.0, max(2, n_bins) + 1)[1:-1])
        )
        bounds = [float("-inf"), *[float(e) for e in edges], float("inf")]
        for lo, hi in itertools.pairwise(bounds):
            if len(vocab) >= max_vocab_size:
                break
            vocab.append(
                {
                    "type": "numeric",
                    "code_string": code,
                    "val_start": lo,
                    "val_end": hi,
                }
            )
        if len(vocab) >= max_vocab_size:
            break

    ranked_codes = sorted(
        code_counts.items(), key=lambda pair: (-pair[1], pair[0])
    )
    for code, _ in ranked_codes:
        if len(vocab) >= max_vocab_size:
            break
        vocab.append({"type": "code", "code_string": code})

    if not vocab:
        vocab.append({"type": "code", "code_string": "empty/token"})

    return {
        "is_hierarchical": False,
        "age_stats": {"mean": 0.0, "std": 1.0},
        "vocab": vocab,
    }


class RQ7FoundationModel(CLMBR):
    """CLMBR-backed EHR foundation model arm for the RQ7 benchmark suite.

    In pretrained mode (``auto_vocab=False``), loads a published
    :class:`~pyhealth.models.CLMBR` checkpoint (e.g.
    ``StanfordShahLab/clmbr-t-base``). In offline / synthetic mode
    (``auto_vocab=True``), deterministically builds the
    :class:`~pyhealth.models.CLMBRTokenizer` dictionary from the training
    split and initializes a compact CLMBR transformer with a fixed seed so
    checkpoint reloads in :class:`~pyhealth.benchmarks.TranslationBenchmark`
    reproduce test losses identically without network access.

    Args:
        dataset: Training :class:`~pyhealth.datasets.SampleDataset` with raw
            ``events`` (and optional ``birth_datetime``).
        auto_vocab: Build tokenizer dictionary from ``dataset`` and initialize
            weights locally instead of downloading a Hugging Face checkpoint.
        model_name: Hugging Face repo or local directory when
            ``auto_vocab=False``.
        mode: ``"frozen"`` or ``"finetune"``.
        max_length: Maximum tokens kept per timeline.
        hidden_size: Backbone hidden dimension when ``auto_vocab=True``.
        intermediate_size: Feed-forward hidden dimension when
            ``auto_vocab=True``.
        n_heads: Attention heads when ``auto_vocab=True``.
        n_layers: Transformer layers when ``auto_vocab=True``.
        attention_width: Local causal attention window when
            ``auto_vocab=True``.
        max_vocab_size: Maximum vocabulary size when ``auto_vocab=True``.
        n_bins: Quantile bins per numeric code when ``auto_vocab=True``.
        init_seed: Deterministic seed for local backbone initialization.
        **kwargs: Forwarded to :class:`~pyhealth.models.CLMBR`.

    Examples:
        >>> from datetime import datetime
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> t = datetime(2020, 1, 1)
        >>> samples = [
        ...     {"patient_id": f"p{i}", "birth_datetime": t,
        ...      "events": [(t, f"C/{i % 3}", None, None)], "label": i % 2}
        ...     for i in range(4)
        ... ]
        >>> ds = create_sample_dataset(
        ...     samples,
        ...     input_schema={"events": "raw", "birth_datetime": "raw"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> fm = RQ7FoundationModel(
        ...     ds, auto_vocab=True, hidden_size=16, intermediate_size=32,
        ...     n_heads=2, n_layers=1,
        ... )
        >>> batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        >>> fm(**batch)["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        auto_vocab: bool = False,
        model_name: str = "StanfordShahLab/clmbr-t-base",
        mode: str = "finetune",
        max_length: int = 256,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        n_heads: int = 2,
        n_layers: int = 1,
        attention_width: int = 64,
        max_vocab_size: int = 2048,
        n_bins: int = 5,
        init_seed: int = 0,
        **kwargs: Any,
    ) -> None:
        if not auto_vocab:
            super().__init__(
                dataset=dataset,
                model_name=model_name,
                mode=mode,
                max_length=max_length,
                **kwargs,
            )
            return

        dictionary = build_clmbr_dictionary(
            dataset,
            max_vocab_size=max_vocab_size,
            n_bins=n_bins,
            events_key=kwargs.get("events_key") or "events",
        )
        tokenizer = CLMBRTokenizer(dictionary)
        config = CLMBRConfig(
            vocab_size=max(len(tokenizer), 2),
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            n_heads=n_heads,
            n_layers=n_layers,
            attention_width=attention_width,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed)
            super().__init__(
                dataset=dataset,
                model_name=model_name,
                mode=mode,
                max_length=max_length,
                config=config,
                dictionary=tokenizer,
                random_init=True,
                **kwargs,
            )


# ---------------------------------------------------------------------------
# Unified RQ7 benchmark runner
# ---------------------------------------------------------------------------


class RQ7BenchmarkSuite(TranslationBenchmark):
    """Unified RQ7 benchmark runner with per-model task views and tree support.

    Extends :class:`~pyhealth.benchmarks.TranslationBenchmark` with:

    1. **Per-model task views**: a model entry may set ``view`` (among
       :data:`RQ7_TASK_VIEWS`) to wrap the task via
       :func:`adapt_task_for_view` while sharing the exact patient split and
       test cohort across families.
    2. **Outside-trainer models**: models setting ``fit_outside_trainer = True``
       (e.g. :class:`HistGradientBoostingModel`,
       :class:`~pyhealth.models.LightGBMModel`,
       :class:`~pyhealth.models.XGBoostModel`) are fitted with
       ``model.fit(train_loader, val_loader)``, checkpointed, verified on reload,
       and scored with :func:`~pyhealth.benchmarks.translation_details` in the
       exact same ``result.json`` schema as PyTorch models.

    Args:
        env: Environment config dict (``compute``, ``paths``, ``dev``).
        tasks: Sequence of task config dicts.
        n_boot: Bootstrap draws per seed.
        alert_rates: Fixed alert rates for ``alert_rate_metrics``.
        min_count: Minimum patients per group for HIPAA cell suppression.

    Examples:
        >>> task = {
        ...     "task": {"id": "dka"},
        ...     "models": [
        ...         {"id": "logistic_regression", "version": "v1", "view": "tabular"},
        ...         {"id": "gradient_boosting", "version": "v1", "view": "tabular"},
        ...     ],
        ... }
        >>> suite = RQ7BenchmarkSuite({"compute": {"device": "cpu"}}, [task])
        >>> [ev.params["model_id"] for ev in suite.run_configs]
        ['logistic_regression', 'gradient_boosting']
    """

    def __init__(
        self,
        env: Mapping[str, Any],
        tasks: Sequence[Mapping[str, Any]],
        n_boot: int = 500,
        alert_rates: Sequence[float] = RQ7_ALERT_RATES,
        min_count: int = MIN_CELL,
    ) -> None:
        super().__init__(
            env=env,
            tasks=tasks,
            n_boot=n_boot,
            alert_rates=alert_rates,
            min_count=min_count,
        )

    @override
    def _evaluate_one(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        dataset: Any,
        output_dir: Path | None,
    ) -> Any:
        view = model.get("view")
        if view and view != "native":
            task_inner = dict(task["task"])
            task = {
                **task,
                "task": {
                    **task_inner,
                    "target": _build_view_task,
                    "params": {
                        "base_target": task_inner["target"],
                        "base_params": dict(task_inner.get("params", {})),
                        "view": view,
                    },
                },
            }
        return super()._evaluate_one(task, model, dataset, output_dir)

    @override
    def _train_and_test(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        seed: int,
        parts: tuple[Any, Any, Any],
        output_dir: Path | None,
    ) -> dict[str, float]:
        model_cls = _resolve_or_callable(model["target"])
        if not getattr(model_cls, "fit_outside_trainer", False):
            return super()._train_and_test(task, model, seed, parts, output_dir)

        from pyhealth.trainer import Trainer
        from pyhealth.utils import set_seed

        train, val, test = parts
        training = deep_merge(task["training"], model.get("training", {}))
        batch_size = training["batch_size"]
        params = dict(model.get("params", {}))
        if "random_state" not in params and hasattr(model_cls, "__init__"):
            import inspect

            sig = inspect.signature(model_cls.__init__)
            if "random_state" in sig.parameters:
                params["random_state"] = seed

        set_seed(seed)
        fitted = model_cls(dataset=train, **params)
        train_loader = get_dataloader(train, batch_size, shuffle=False)
        val_loader = get_dataloader(val, batch_size, shuffle=False)
        test_loader = get_dataloader(test, batch_size, shuffle=False)
        fitted.fit(train_loader, val_loader)

        trainer = Trainer(
            model=fitted,
            metrics=training["metrics"],
            device=self.device,
            enable_logging=False,
        )
        scores = {k: float(v) for k, v in trainer.evaluate(test_loader).items()}

        seed_dir = Path(output_dir) / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = seed_dir / "best.ckpt"
        trainer.save_ckpt(str(checkpoint))

        mode = getattr(fitted, "mode", None)
        if mode not in ("binary", "timeseries_binary"):
            self._details.append(None)
            return scores
        if "patient_id" not in test[0]:
            self._details.append(self._describe(mode, [], [], [], seed))
            return scores

        rebuilt = model_cls(dataset=train, **params)
        reloaded = Trainer(model=rebuilt, device=self.device, enable_logging=False)
        reloaded.load_ckpt(str(checkpoint))
        y_true, y_prob, loss, patient_ids = reloaded.inference(
            test_loader, return_patient_ids=True
        )
        if not np.isclose(loss, scores["loss"], rtol=1e-3, atol=1e-6, equal_nan=True):
            raise RuntimeError(
                f"The model restored from {checkpoint} has test loss {loss}, "
                f"but the trained model had {scores['loss']}, so its "
                "predictions cannot be described."
            )
        self._details.append(self._describe(mode, y_true, y_prob, patient_ids, seed))
        return scores


# ---------------------------------------------------------------------------
# Config builders & validators
# ---------------------------------------------------------------------------


def _default_rnn_embedding_dim(spec: RQ7TaskSpec) -> dict[str, Any]:
    if spec.task_id.startswith("yaib_mimic4_"):
        return {
            "dynamic": [{"values": 64}],
            "static": [{"values": 16}],
        }
    if spec.task_id == "mortality":
        return {
            "labs": [{"values": 64}],
        }
    if spec.task_id == "dka":
        return {
            "icd_codes": [{"tokens": [64]}, {}],
            "labs": [{"values": 32}],
        }
    return {
        "conditions": [{"tokens": [64]}],
        "procedures": [{"tokens": [64]}],
        "drugs": [{"tokens": [64]}],
    }


def _default_model_entries(
    spec: RQ7TaskSpec,
    *,
    version: str,
    synthetic_models: bool = False,
) -> list[dict[str, Any]]:
    emb_dim = 16 if synthetic_models else 64
    hidden_dim = 16 if synthetic_models else 128
    rnn_emb = _default_rnn_embedding_dim(spec)
    if synthetic_models:
        rnn_emb = copy.deepcopy(rnn_emb)
        for levels in rnn_emb.values():
            for level in levels:
                if "values" in level:
                    level["values"] = 16
                if "tokens" in level:
                    level["tokens"] = [16] * len(level["tokens"])

    fm_params: dict[str, Any] = (
        {
            "auto_vocab": True,
            "mode": "finetune",
            "max_length": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "n_heads": 2,
            "n_layers": 1,
            "attention_width": 32,
            "init_seed": 0,
        }
        if synthetic_models
        else {
            "auto_vocab": False,
            "model_name": "StanfordShahLab/clmbr-t-base",
            "mode": "frozen",
            "max_length": 496,
        }
    )

    return [
        {
            "id": "logistic_regression",
            "name": "Logistic Regression",
            "version": version,
            "view": "tabular",
            "target": "pyhealth.models.LogisticRegression",
            "params": {"embedding_dim": emb_dim},
        },
        {
            "id": "gradient_boosting",
            "name": "Gradient Boosting",
            "version": version,
            "view": "tabular",
            "target": "pyhealth.benchmarks.HistGradientBoostingModel",
            "params": {
                "max_iter": 25 if synthetic_models else 200,
                "max_depth": 4,
                "learning_rate": 0.05,
                "min_samples_leaf": 5 if synthetic_models else 20,
                "bag_of_codes": True,
            },
        },
        {
            "id": "rnn_gru",
            "name": "RNN (GRU)",
            "version": version,
            "view": "jagged",
            "target": "pyhealth.models.RNN_V2",
            "params": {
                "embedding_dim": rnn_emb,
                "hidden_dim": hidden_dim,
                "rnn_type": "GRU",
                "dropout": 0.2 if synthetic_models else 0.3,
                "bidirectional": False,
                "mask": "concat",
            },
        },
        {
            "id": "rnn_lstm",
            "name": "RNN (LSTM)",
            "version": version,
            "view": "jagged",
            "target": "pyhealth.models.RNN_V2",
            "params": {
                "embedding_dim": copy.deepcopy(rnn_emb),
                "hidden_dim": hidden_dim,
                "rnn_type": "LSTM",
                "dropout": 0.2 if synthetic_models else 0.3,
                "bidirectional": False,
                "mask": "concat",
            },
        },
        {
            "id": "transformer",
            "name": "Transformer",
            "version": version,
            "view": "sequence",
            "target": "pyhealth.models.Transformer",
            "params": {
                "embedding_dim": emb_dim,
                "heads": 2,
                "num_layers": 1 if synthetic_models else 2,
                "dropout": 0.2,
            },
        },
        {
            "id": "stagenet",
            "name": "StageNet",
            "version": version,
            "view": "stagenet",
            "target": "pyhealth.models.StageNet",
            "params": {
                "embedding_dim": emb_dim,
                "chunk_size": 12 if synthetic_models else 64,
                "levels": 2 if synthetic_models else 3,
                "conv_size": 3 if synthetic_models else 10,
                "dropout": 0.2,
                "dropconnect": 0.2,
                "dropres": 0.2,
            },
        },
        {
            "id": "ehr_foundation_model",
            "name": "EHR Foundation Model (CLMBR)",
            "version": version,
            "view": "events",
            "target": "pyhealth.benchmarks.RQ7FoundationModel",
            "params": fm_params,
        },
    ]


def build_rq7_task_config(
    spec_or_id: RQ7TaskSpec | str,
    *,
    dataset_root: str = "physionet.org/files/mimiciv/3.1",
    model_ids: Sequence[str] | None = None,
    version: str = "1.0",
    seeds: Sequence[int] = RQ7_SEEDS,
    ratios: Sequence[float] = RQ7_SPLIT_RATIOS,
    epochs: int = 10,
    batch_size: int = 64,
    synthetic_models: bool = False,
) -> dict[str, Any]:
    """Builds a schema-compliant RQ7 benchmark task config dictionary.

    Args:
        spec_or_id: Registered :class:`RQ7TaskSpec`, ``report_key`` (e.g.
            ``"mimic4/dka"``), or short ``task_id`` (e.g. ``"dka"``).
        dataset_root: Dataset path (relative to ``env.yaml`` ``input_dir``).
        model_ids: Optional subset of canonical model IDs to include.
        version: Model version string written into ``result.json``.
        seeds: Patient-split random seeds.
        ratios: Train / validation / test split ratios.
        epochs: Training epochs for PyTorch models.
        batch_size: Mini-batch size.
        synthetic_models: Use compact CPU-friendly hyperparameters and local
            ``auto_vocab`` CLMBR initialization.

    Returns:
        Task config mapping accepted by :class:`RQ7BenchmarkSuite`.

    Raises:
        ValueError: If the task has no concrete ``target`` implementation yet
            or an unknown model ID is requested.

    Examples:
        >>> cfg = build_rq7_task_config("mimic4/dka", model_ids=["logistic_regression"])
        >>> cfg["task"]["id"], cfg["split"]["params"]["seeds"]
        ('dka', [42, 1337, 2024])
    """
    spec = _lookup_task_spec(spec_or_id)
    if not spec.implemented or spec.dataset_target is None:
        raise ValueError(
            f"RQ7 task {spec.report_key!r} is registered as a placeholder "
            f"(bounty {spec.bounty}) and has no task class target yet."
        )
    entries = _default_model_entries(
        spec, version=version, synthetic_models=synthetic_models
    )
    if model_ids is not None:
        by_id = {m["id"]: m for m in entries}
        unknown = [mid for mid in model_ids if mid not in by_id]
        if unknown:
            raise ValueError(
                f"Unknown RQ7 model id(s): {unknown}; valid ids: {sorted(by_id)}"
            )
        entries = [by_id[mid] for mid in model_ids]

    return {
        "version": "1.0",
        "task": {
            "id": spec.task_id,
            "name": spec.display_name,
            "description": spec.notes,
            "tags": ["rq7", spec.role, spec.dataset, spec.label_mode],
            "target": spec.target,
            "params": {},
            "dataset": {
                "target": spec.dataset_target,
                "root": dataset_root,
                "tables": list(spec.tables),
                "num_workers": 4,
            },
        },
        "split": {
            "target": "pyhealth.datasets.PatientSplit",
            "params": {
                "ratios": [float(r) for r in ratios],
                "seeds": [int(s) for s in seeds],
            },
        },
        "training": {
            "batch_size": int(batch_size),
            "epochs": int(epochs),
            "metrics": ["roc_auc", "pr_auc"],
            "optimizer": {
                "target": "torch.optim.AdamW",
                "params": {"lr": 0.005 if synthetic_models else 0.001},
            },
            "trainer": {
                "weight_decay": 0.0,
                "max_grad_norm": 5.0,
                "monitor": "loss",
                "monitor_criterion": "min",
                "load_best_model_at_last": True,
            },
        },
        "models": entries,
    }


def validate_rq7_suite_config(
    task_cfg: Mapping[str, Any],
    report_config: Mapping[str, Any] | None = None,
) -> list[str]:
    """Validates an RQ7 leaderboard task YAML against protocol invariants.

    Checks required top-level sections, ``PatientSplit`` ratios and seeds
    ``[42, 1337, 2024]``, canonical model IDs, valid ``view`` declarations,
    ``RNN_V2`` ``embedding_dim`` completeness for YAIB static+dynamic fields,
    and alignment with ``examples/clinical_tasks/rq7_report.yaml`` when
    ``report_config`` is provided.

    Args:
        task_cfg: Parsed task YAML dictionary.
        report_config: Optional parsed ``rq7_report.yaml`` dictionary.

    Returns:
        List of validation error messages (empty when valid).

    Examples:
        >>> cfg = build_rq7_task_config("mimic4/dka")
        >>> validate_rq7_suite_config(cfg)
        []
    """
    errors: list[str] = []
    for section in ("task", "split", "training", "models"):
        if section not in task_cfg:
            errors.append(f"Missing top-level section {section!r}.")
    if errors:
        return errors

    task_info = task_cfg["task"]
    task_id = task_info.get("id")
    if not task_id:
        errors.append("task.id must be a non-empty string.")
    if not task_info.get("target"):
        errors.append("task.target must be specified.")
    if not isinstance(task_info.get("dataset"), Mapping):
        errors.append("task.dataset must be a mapping.")

    split = task_cfg["split"]
    if split.get("target") != "pyhealth.datasets.PatientSplit":
        errors.append(
            f"split.target must be 'pyhealth.datasets.PatientSplit', "
            f"got {split.get('target')!r}."
        )
    split_params = split.get("params") or {}
    if tuple(split_params.get("seeds") or ()) != RQ7_SEEDS:
        errors.append(
            f"split.params.seeds must be {list(RQ7_SEEDS)}, "
            f"got {split_params.get('seeds')!r}."
        )
    ratios = split_params.get("ratios") or []
    if len(ratios) != 3 or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        errors.append(f"split.params.ratios must be 3 floats summing to 1, got {ratios!r}.")

    metrics = set((task_cfg["training"] or {}).get("metrics") or [])
    for required in ("roc_auc", "pr_auc"):
        if required not in metrics:
            errors.append(f"training.metrics must include {required!r}.")

    models = task_cfg["models"] or []
    if not models:
        errors.append("models must contain at least one model entry.")
    seen_ids: set[str] = set()
    allowed_models = {
        mid for ids in RQ7_MODEL_FAMILIES.values() for mid in ids
    }
    if report_config is not None:
        allowed_models = {
            mid for ids in report_config["families"].values() for mid in ids
        }
        report_task_ids = {
            key.split("/", 1)[-1]
            for role in ("existing", "new")
            for key in report_config["tasks"][role]
        }
        if task_id not in report_task_ids:
            errors.append(
                f"task.id {task_id!r} is not listed in rq7_report.yaml."
            )

    for model in models:
        mid = model.get("id")
        if not mid:
            errors.append("Every model entry must define 'id'.")
            continue
        if mid in seen_ids:
            errors.append(f"Duplicate model id {mid!r}.")
        seen_ids.add(mid)
        if mid not in allowed_models:
            errors.append(
                f"Model id {mid!r} is not in RQ7 families {sorted(allowed_models)}."
            )
        view = model.get("view", "native")
        if view not in RQ7_TASK_VIEWS:
            errors.append(f"Model {mid!r} has invalid view {view!r}.")
        if not model.get("version"):
            errors.append(f"Model {mid!r} must define 'version'.")
        if not model.get("target"):
            errors.append(f"Model {mid!r} must define 'target'.")
        if (
            model.get("target") == "pyhealth.models.RNN_V2"
            and isinstance(task_id, str)
            and task_id.startswith("yaib_mimic4_")
        ):
            emb = (model.get("params") or {}).get("embedding_dim") or {}
            if "dynamic" not in emb or "static" not in emb:
                errors.append(
                    f"Model {mid!r} on {task_id!r} must configure both "
                    "'dynamic' and 'static' in params.embedding_dim."
                )
        if (
            model.get("target") == "pyhealth.models.RNN_V2"
            and task_info.get("target") == "pyhealth.tasks.InHospitalMortalityMIMIC4"
        ):
            emb = (model.get("params") or {}).get("embedding_dim") or {}
            if "labs" not in emb:
                errors.append(
                    f"Model {mid!r} on {task_id!r} must configure 'labs' "
                    "in params.embedding_dim."
                )
    return errors


def load_rq7_suite_configs(
    config_dir: str | Path,
    task_ids: Sequence[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Loads ``env.yaml`` and task YAMLs from an RQ7 leaderboard config folder.

    Args:
        config_dir: Directory holding ``env.yaml`` and task ``*.yaml`` files
            (e.g. ``leaderboard/model/rq7``).
        task_ids: Optional list of ``task.id`` values to select.

    Returns:
        ``(env_config, task_configs)``.

    Raises:
        FileNotFoundError: If ``env.yaml`` is missing.
        ValueError: If any requested task ID is missing or a YAML fails
            validation.

    Examples:
        >>> from pathlib import Path
        >>> root = Path("leaderboard/model/rq7")
        >>> env, tasks = load_rq7_suite_configs(root)  # doctest: +SKIP
        >>> len(tasks) >= 6  # doctest: +SKIP
        True
    """
    folder = Path(config_dir)
    env_path = folder / "env.yaml"
    if not env_path.is_file():
        raise FileNotFoundError(f"Missing env.yaml in {folder}")
    env = yaml.safe_load(env_path.read_text(encoding="utf-8")) or {}

    all_tasks: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.yaml")):
        if path.name == "env.yaml":
            continue
        parsed = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "task" not in parsed:
            continue
        errs = validate_rq7_suite_config(parsed)
        if errs:
            raise ValueError(f"Invalid RQ7 config {path}: {'; '.join(errs)}")
        all_tasks.append(parsed)

    if task_ids is not None:
        by_id = {cfg["task"]["id"]: cfg for cfg in all_tasks}
        missing = [tid for tid in task_ids if tid not in by_id]
        if missing:
            raise ValueError(
                f"Requested RQ7 task(s) {missing} not found in {folder}; "
                f"available: {sorted(by_id)}"
            )
        all_tasks = [by_id[tid] for tid in task_ids]
    return env, all_tasks


# ---------------------------------------------------------------------------
# Synthetic MIMIC-IV-like end-to-end verification dataset & tasks
# ---------------------------------------------------------------------------


class _SyntheticYAIBMortalityTask(BaseTask):
    """Synthetic YAIB ICU mortality task matching ``YAIBMortalityMIMIC4`` schema."""

    task_name: str = "SyntheticYAIBMortalityMIMIC4"
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "series",
                        "values": [8],
                        "impute": [
                            {"method": "forward_fill"},
                            {"method": "mean", "by_dims": ()},
                            {"method": "zero"},
                        ],
                        "normalize": {"method": "zscore"},
                        "missing_indicator": True,
                    }
                ]
            },
        ),
        "static": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "single",
                        "values": [4],
                        "impute": [
                            {"method": "mean", "by_dims": ()},
                            {"method": "zero"},
                        ],
                        "normalize": {"method": "zscore"},
                        "missing_indicator": True,
                    }
                ]
            },
        ),
    }
    output_schema: ClassVar[dict[str, Any]] = {"mortality": "binary"}

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(1000 + patient)
        risk = float(rng.normal(0.0, 1.0))
        prob = 1.0 / (1.0 + math.exp(-(1.3 * risk - 0.8)))
        label = int(rng.random() < prob)
        hours = 8
        times = [float(h) for h in range(hours)]
        trend = np.linspace(0.0, 1.0, hours)[:, None]
        dyn = rng.normal(0.0, 0.9, size=(hours, 8))
        dyn[:, 0] += 1.4 * risk * trend[:, 0]
        dyn[:, 1] += 1.1 * label - 0.4
        dyn[rng.random(dyn.shape) < 0.15] = np.nan
        static = [
            float(np.clip(62.0 + 12.0 * risk + rng.normal(0, 5), 20.0, 95.0)),
            float(patient % 2),
            float(170.0 + rng.normal(0, 8)),
            float(76.0 + rng.normal(0, 12)),
        ]
        return [
            {
                "patient_id": f"syn_p{patient:04d}",
                "dynamic": {"time": times, "values": dyn},
                "static": {"values": [static]},
                "mortality": label,
            }
        ]


class _SyntheticYAIBAKITask(BaseTask):
    """Synthetic per-hour AKI task matching ``YAIBAKIMIMIC4`` schema."""

    task_name: str = "SyntheticYAIBAKIMIMIC4"
    input_schema: ClassVar[dict[str, Any]] = (
        _SyntheticYAIBMortalityTask.input_schema
    )
    output_schema: ClassVar[dict[str, Any]] = {
        "aki": ("timeseries_binary", {"timeline": ["dynamic"]})
    }

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(2000 + patient)
        hours = 4
        times = [float(h) for h in range(hours)]
        base = float(rng.normal(0.0, 1.0))
        labels = np.zeros(hours, dtype=float)
        if rng.random() < 1.0 / (1.0 + math.exp(-(1.1 * base - 0.6))):
            onset = int(rng.integers(1, hours))
            labels[onset:] = 1.0
        dyn = rng.normal(0.0, 0.8, size=(hours, 8))
        dyn[:, 0] += 1.5 * labels + 0.5 * base
        dyn[:, 2] -= 0.9 * labels
        static = [
            float(np.clip(60.0 + 10.0 * base, 20.0, 95.0)),
            float(patient % 2),
            170.0,
            75.0,
        ]
        return [
            {
                "patient_id": f"syn_p{patient:04d}",
                "dynamic": {"time": times, "values": dyn},
                "static": {"values": [static]},
                "aki": {"time": times, "values": labels[:, None].tolist()},
            }
        ]


class _SyntheticInHospitalMortalityTask(BaseTask):
    """Synthetic 48-hour lab task matching ``InHospitalMortalityMIMIC4`` schema."""

    task_name: str = "SyntheticInHospitalMortalityMIMIC4"
    input_schema: ClassVar[dict[str, Any]] = {"labs": "timeseries"}
    output_schema: ClassVar[dict[str, Any]] = {"mortality": "binary"}

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(3000 + patient)
        risk = float(rng.normal(0.0, 1.0))
        label = int(rng.random() < 1.0 / (1.0 + math.exp(-(1.4 * risk - 0.7))))
        n_obs = int(rng.integers(3, 9))
        offsets = sorted(float(h) for h in rng.uniform(0.0, 47.0, size=n_obs))
        timestamps = [_ANCHOR_TIME + timedelta(hours=h) for h in offsets]
        trend = np.linspace(0.0, 1.0, n_obs)[:, None]
        vals = rng.normal(0.0, 0.9, size=(n_obs, 10))
        vals[:, 0] += 1.5 * risk * trend[:, 0]
        vals[:, 1] += 1.2 * label - 0.4
        vals[:, 2] -= 1.0 * label
        vals[rng.random(vals.shape) < 0.2] = np.nan
        return [
            {
                "patient_id": f"syn_p{patient:04d}",
                "admission_id": f"syn_a{patient:04d}",
                "labs": (timestamps, vals),
                "mortality": label,
            }
        ]


class _SyntheticCodeTask(BaseTask):
    """Synthetic hospital code task matching MIMIC-IV readmission."""

    task_name: str = "SyntheticCodeTaskMIMIC4"
    input_schema: ClassVar[dict[str, Any]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}

    def __init__(self, seed_offset: int = 3000, label_key: str = "label") -> None:
        self.seed_offset = int(seed_offset)
        self.label_key = label_key
        self.task_name = f"SyntheticCodeTask_{label_key}"
        self.output_schema = {label_key: "binary"}

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(self.seed_offset + patient)
        risk = float(rng.normal(0.0, 1.0))
        label = int(rng.random() < 1.0 / (1.0 + math.exp(-(1.4 * risk - 0.7))))
        cond_pool = ["I50", "J44", "N18", "E11", "I10", "A41", "J18", "K70"]
        proc_pool = ["3E0", "0BH", "5A1", "02H", "0DJ", "302"]
        drug_pool = ["NDC01", "NDC02", "NDC03", "NDC04", "NDC05", "NDC06"]
        high_cond = ["A41", "I50"] if label else ["I10", "E11"]
        conditions = [
            high_cond[int(rng.integers(0, len(high_cond)))],
            *[cond_pool[int(i)] for i in rng.integers(0, len(cond_pool), size=3)],
        ]
        procedures = [
            "5A1" if (label and rng.random() < 0.7) else proc_pool[0],
            *[proc_pool[int(i)] for i in rng.integers(0, len(proc_pool), size=2)],
        ]
        drugs = [
            "NDC06" if (label and rng.random() < 0.7) else drug_pool[0],
            *[drug_pool[int(i)] for i in rng.integers(0, len(drug_pool), size=2)],
        ]
        return [
            {
                "patient_id": f"syn_p{patient:04d}",
                "conditions": conditions,
                "procedures": procedures,
                "drugs": drugs,
                self.label_key: label,
            }
        ]


class _SyntheticDKATask(BaseTask):
    """Synthetic pre-DKA task matching ``DKAPredictionMIMIC4`` StageNet schema."""

    task_name: str = "SyntheticDKAPredictionMIMIC4"
    input_schema: ClassVar[dict[str, Any]] = {
        "icd_codes": ("stagenet", {"padding": 0}),
        "labs": ("stagenet_tensor", {}),
    }
    output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(5000 + patient)
        latent = float(rng.normal(0.0, 1.0))
        label = int(rng.random() < 1.0 / (1.0 + math.exp(-(1.3 * latent - 0.8))))
        n_visits = int(rng.integers(2, 5))
        times = [0.0, *[float(rng.uniform(5.0, 40.0)) for _ in range(n_visits - 1)]]
        base_codes = ["D_E119", "D_I10", "D_E785", "P_3E0", "D_N183", "D_K219"]
        visits: list[list[str]] = []
        labs: list[list[float]] = []
        for step in range(n_visits):
            v_codes = [
                base_codes[int(i)]
                for i in rng.integers(0, len(base_codes), size=3)
            ]
            if label and (step == n_visits - 1 or rng.random() < 0.65):
                v_codes.append("D_E109")
            visits.append(v_codes)
            # 10D lab vector matching DKAPredictionMIMIC4: glucose/bicarb/anion gap
            row = [
                float(138.0 + rng.normal(0, 3.0)),
                float(4.2 + 0.4 * label + rng.normal(0, 0.4)),
                float(102.0 + rng.normal(0, 3.0)),
                float(24.0 - 5.0 * label * (step + 1) / n_visits + rng.normal(0, 2.0)),
                float(110.0 + 130.0 * label * (step + 1) / n_visits + rng.normal(0, 25.0)),
                float(9.0 + rng.normal(0, 0.5)),
                float(2.0 + rng.normal(0, 0.2)),
                float(11.0 + 6.5 * label * (step + 1) / n_visits + rng.normal(0, 2.0)),
                float(290.0 + 12.0 * label + rng.normal(0, 5.0)),
                float(3.5 + rng.normal(0, 0.5)),
            ]
            if rng.random() < 0.15:
                row[int(rng.integers(0, 10))] = math.nan
            labs.append(row)
        return [
            {
                "patient_id": f"syn_p{patient:04d}",
                "icd_codes": (times, visits),
                "labs": (times, labs),
                "label": label,
            }
        ]


class _SyntheticMIMIC4Cohort:
    """In-memory synthetic MIMIC-IV cohort implementing ``set_task(task, split)``."""

    def __init__(
        self, n_patients: int = 360, dev: bool = False, cache_dir: str | None = None
    ) -> None:
        del cache_dir
        self.n_patients = min(int(n_patients), 120) if dev else int(n_patients)
        self.patients = list(range(self.n_patients))

    def set_task(self, task: BaseTask, split: Any) -> list[SampleDataset]:
        by_patient: dict[str, list[dict[str, Any]]] = {}
        for patient in self.patients:
            for sample in task(patient):
                pid = str(sample["patient_id"])
                by_patient.setdefault(pid, []).append(sample)
        ordered_pids = list(by_patient)
        pid_to_idx = {pid: [idx] for idx, pid in enumerate(ordered_pids)}
        parts: list[SampleDataset] = []
        fitted: dict[str, Any] = {}
        for part_indices in split.split_indices(pid_to_idx):
            part_samples = [
                sample
                for idx in part_indices
                for sample in by_patient[ordered_pids[idx]]
            ]
            ds = create_sample_dataset(
                part_samples,
                task.input_schema,
                task.output_schema,
                in_memory=False,
                **fitted,
            )
            if not fitted:
                fitted = {
                    "input_processors": ds.input_processors,
                    "output_processors": ds.output_processors,
                }
            parts.append(ds)
        return parts


def run_rq7_synthetic_suite(
    output_dir: str | Path,
    *,
    n_patients: int = 360,
    seeds: Sequence[int] = RQ7_SEEDS,
    n_boot: int = 50,
    epochs: int = 3,
    batch_size: int = 32,
    include_hourly: bool = False,
    run_report: bool = True,
    report_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Runs the full RQ7 suite end-to-end on synthetic MIMIC-IV-like cohorts.

    Trains and evaluates all six RQ1 model families on synthetic existing
    tasks (``yaib_mimic4_mortality``, ``mortality``, ``readmission``, plus
    optional hourly ``yaib_mimic4_aki``) and the new ``dka`` task, writes
    ``result.json`` artifacts tagged ``version="synthetic"`` under
    ``<output_dir>/results/mimic4/<task>/<model>/``, and optionally builds
    the RQ7 translation report via
    :func:`~pyhealth.benchmarks.build_translation_report`.

    Args:
        output_dir: Directory where ``results/`` and ``report/`` are written.
        n_patients: Synthetic cohort size (use >= 300 with ``[0.6, 0.1, 0.3]``
            or >= 400 so test cohorts clear HIPAA ``MIN_CELL`` suppression).
        seeds: Split seeds (defaults to ``(42, 1337, 2024)``).
        n_boot: Bootstrap draws per seed.
        epochs: Training epochs for PyTorch models.
        batch_size: Mini-batch size.
        include_hourly: Also run the per-hour ``yaib_mimic4_aki`` task.
        run_report: Run :func:`~pyhealth.benchmarks.build_translation_report`
            on the generated ``result.json`` files.
        report_config_path: Path to ``rq7_report.yaml`` (defaults to
            ``examples/clinical_tasks/rq7_report.yaml``).

    Returns:
        Dict with ``"results_dir"``, ``"evaluations"``, ``"report"`` (or
        ``None``), and ``"report_files"``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
        ...     out = run_rq7_synthetic_suite(tmp, n_patients=240, seeds=(42,),
        ...                                   n_boot=10, epochs=1)
        ...     out["report"] is not None
        True
    """
    out_root = Path(output_dir)
    results_root = out_root / "results"
    mimic_out = results_root / "mimic4"

    synthetic_targets: list[tuple[str, Any, dict[str, Any]]] = [
        ("mimic4/yaib_mimic4_mortality", _SyntheticYAIBMortalityTask, {}),
        ("mimic4/mortality", _SyntheticInHospitalMortalityTask, {}),
        ("mimic4/readmission", _SyntheticCodeTask, {"seed_offset": 4000, "label_key": "readmission"}),
        ("mimic4/dka", _SyntheticDKATask, {}),
    ]
    if include_hourly:
        synthetic_targets.insert(1, ("mimic4/yaib_mimic4_aki", _SyntheticYAIBAKITask, {}))

    task_configs: list[dict[str, Any]] = []
    for key, target_cls, task_params in synthetic_targets:
        cfg = build_rq7_task_config(
            key,
            version="synthetic",
            seeds=seeds,
            ratios=(0.6, 0.1, 0.3),
            epochs=epochs,
            batch_size=batch_size,
            synthetic_models=True,
        )
        cfg["task"]["target"] = target_cls
        cfg["task"]["params"] = task_params
        cfg["task"]["dataset"] = {
            "target": _SyntheticMIMIC4Cohort,
            "n_patients": int(n_patients),
        }
        task_configs.append(cfg)

    env = {
        "compute": {"device": "cpu"},
        "paths": {"output_dir": str(mimic_out)},
        "dev": False,
    }
    suite = RQ7BenchmarkSuite(env, task_configs, n_boot=n_boot)
    evaluations = suite.run()

    report = None
    report_files: list[Path] = []
    if run_report:
        if report_config_path is None:
            report_config_path = (
                Path(__file__).resolve().parents[2]
                / "examples"
                / "clinical_tasks"
                / "rq7_report.yaml"
            )
        report_cfg = load_report_config(report_config_path)
        saved = load_results(results_root)
        report = build_translation_report(saved, report_cfg)
        report_files = report.write(out_root / "report")

    return {
        "results_dir": results_root,
        "evaluations": evaluations,
        "report": report,
        "report_files": report_files,
    }
