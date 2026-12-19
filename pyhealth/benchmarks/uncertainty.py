"""Uncertainty and calibration scoring helpers for :mod:`pyhealth.benchmarks`.

Computes point metrics, calibration scores (``ECE`` with 20 equal-width bins
and ``brier`` for binary tasks; ``ECE`` and ``brier_top1`` for multiclass
tasks—note that ``brier_top1`` scores top-1 confidence against top-1 accuracy,
not the full multiclass probability vector), and clustered percentile bootstrap
confidence intervals via :func:`pyhealth.metrics.bootstrap.bootstrap_metrics_ci`.

Both per-sample tasks (``binary``, ``multiclass``, ``regression``) and per-step
timeseries tasks (``timeseries_binary``, ``timeseries_multiclass``,
``timeseries_regression``) are supported:

- ``resampling_unit="patient"`` resamples whole patients (repeating each
  sample's patient ID across its labeled steps in timeseries modes).
- ``resampling_unit="sample"`` resamples whole source examples (repeating each
  source sequence index across its labeled steps in timeseries modes).
- ``resampling_unit="step"`` (timeseries modes only) resamples individual
  labeled steps independently.

Point estimates are pooled over all labeled steps (which can differ from an
equal-weight average across patients when stays have unequal lengths). Validity
predicates are metric-specific: metrics defined on single-class resamples (such
as ``brier``, ``ECE`` and ``accuracy``) retain all legal draws, whereas rank
metrics requiring multiple classes (such as ``roc_auc``) skip only undefined
draws.

Returned CI summaries contain aggregate statistics only (no per-patient
outputs) and map non-finite floats to ``None`` for strict JSON serialization.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np

from pyhealth.metrics.binary import binary_metrics_fn
from pyhealth.metrics.bootstrap import (
    MetricSpec,
    _encode_object_groups,
    bootstrap_metrics_ci,
)
from pyhealth.metrics.multiclass import multiclass_metrics_fn
from pyhealth.metrics.regression import regression_metrics_fn

BINARY_CALIBRATION_METRICS: tuple[str, ...] = ("ECE", "brier")
"""Calibration metrics appended by default for binary benchmark evaluations."""

MULTICLASS_CALIBRATION_METRICS: tuple[str, ...] = ("ECE", "brier_top1")
"""Calibration metrics appended by default for multiclass benchmark evaluations.

``brier_top1`` is the top-1 confidence Brier score from
:func:`pyhealth.metrics.calibration.brier_top1` (not the full-vector multiclass
Brier score).
"""

DEFAULT_METRICS_BY_MODE: dict[str, tuple[str, ...]] = {
    "binary": ("pr_auc", "roc_auc", "f1"),
    "timeseries_binary": ("pr_auc", "roc_auc", "f1"),
    "multiclass": ("accuracy", "f1_macro", "f1_micro"),
    "timeseries_multiclass": ("accuracy", "f1_macro", "f1_micro"),
    "regression": ("kl_divergence", "mse", "mae"),
    "timeseries_regression": ("kl_divergence", "mse", "mae"),
}
"""Default metric names matching each label processor's metrics function."""

SUPPORTED_UNCERTAINTY_MODES: frozenset[str] = frozenset(DEFAULT_METRICS_BY_MODE)
"""Label processor modes supported by :func:`evaluate_prediction_uncertainty`."""

RESAMPLING_UNITS: frozenset[str] = frozenset({"patient", "sample", "step"})
"""Supported bootstrap resampling units."""

_BINARY_KNOWN_METRICS: frozenset[str] = frozenset(
    {
        "pr_auc",
        "roc_auc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall",
        "cohen_kappa",
        "jaccard",
        "ECE",
        "ECE_adapt",
        "brier",
        "oe_ratio",
        "calibration_slope",
        "calibration_intercept",
    }
)

_MULTICLASS_AUC_METRICS: frozenset[str] = frozenset(
    {
        "roc_auc_macro_ovo",
        "roc_auc_macro_ovr",
        "roc_auc_weighted_ovo",
        "roc_auc_weighted_ovr",
    }
)

_MULTICLASS_PREDSET_METRICS: frozenset[str] = frozenset(
    {
        "rejection_rate",
        "set_size",
        "miscoverage_mean_ps",
        "miscoverage_ps",
        "miscoverage_overall_ps",
        "error_mean_ps",
        "error_ps",
        "error_overall_ps",
    }
)

_MULTICLASS_KNOWN_SCALAR_METRICS: frozenset[str] = (
    _MULTICLASS_AUC_METRICS
    | frozenset(
        {
            "accuracy",
            "balanced_accuracy",
            "f1_micro",
            "f1_macro",
            "f1_weighted",
            "jaccard_micro",
            "jaccard_macro",
            "jaccard_weighted",
            "cohen_kappa",
            "brier_top1",
            "ECE",
            "ECE_adapt",
            "cwECEt",
            "cwECEt_adapt",
            "hits@n",
            "mean_rank",
        }
    )
)

_REGRESSION_KNOWN_METRICS: frozenset[str] = frozenset({"kl_divergence", "mse", "mae"})
_PROB_TOL = 1e-6
_ROW_SUM_TOL = 1e-3


def _json_float(value: float) -> float | None:
    val = float(value)
    return val if math.isfinite(val) else None


def _validate_n_boot_and_alpha(
    n_boot: int | None, alpha: float
) -> tuple[int | None, float]:
    if n_boot is not None and (
        isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot <= 0
    ):
        raise ValueError(f"n_boot must be a positive integer or None, got {n_boot!r}.")
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(f"alpha must be a finite real in (0, 1), got {alpha!r}.")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not 0.0 < alpha_f < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    return n_boot, alpha_f


def _sanitize_ci(
    ci: Mapping[str, Any], *, alpha: float, resampling_unit: str
) -> dict[str, Any]:
    return {
        "estimate": _json_float(ci["estimate"]),
        "lower": _json_float(ci["lower"]),
        "upper": _json_float(ci["upper"]),
        "n_boot": int(ci["n_boot"]),
        "n_skipped": int(ci["n_skipped"]),
        "n_nonfinite": int(ci["n_nonfinite"]),
        "n_clusters": int(ci["n_clusters"]),
        "resampling_unit": resampling_unit,
        "alpha": float(alpha),
    }


def _is_valid_scalar_id(pid: Any) -> bool:
    if pid is None or isinstance(pid, bool):
        return False
    if isinstance(pid, str):
        return bool(pid.strip())
    if isinstance(pid, bytes):
        return bool(pid.strip())
    if isinstance(pid, Integral):
        return True
    if isinstance(pid, Real):
        return math.isfinite(float(pid))
    return False


def _validate_scalar_patient_ids(
    patient_ids: Sequence[Any], expected_len: int
) -> list[Any]:
    if isinstance(patient_ids, (str, bytes)):
        raise TypeError(
            "patient_ids must be a sequence of scalar identifiers, not a bare str/bytes."
        )
    pids = list(patient_ids)
    if len(pids) != expected_len:
        raise ValueError(f"Expected {expected_len} patient_ids, got {len(pids)}.")
    for idx, pid in enumerate(pids):
        if pid is None or isinstance(pid, bool):
            raise ValueError(
                f"patient_ids[{idx}] must be a non-null scalar identifier, got {pid!r}."
            )
        if isinstance(pid, str):
            if not pid.strip():
                raise ValueError(
                    f"patient_ids[{idx}] must be a non-empty string, got {pid!r}."
                )
            continue
        if isinstance(pid, bytes):
            if not pid.strip():
                raise ValueError(
                    f"patient_ids[{idx}] must be non-empty bytes, got {pid!r}."
                )
            continue
        if isinstance(pid, Integral):
            continue
        if isinstance(pid, Real):
            if not math.isfinite(float(pid)):
                raise ValueError(
                    f"patient_ids[{idx}] must be finite, got {pid!r}."
                )
            continue
        raise ValueError(
            f"patient_ids[{idx}] must be a scalar identifier (str or int), "
            f"got compound/unsupported type {type(pid).__name__}."
        )
    return pids


def _encode_cluster_ids(ids: np.ndarray) -> np.ndarray:
    """Map validated scalar IDs to deterministic sorted integer cluster codes."""
    codes, _ = _encode_object_groups(ids.tolist())
    return codes


def _as_1d_scalar(arr: Any, name: str, *, allow_empty: bool = False) -> np.ndarray:
    data = np.asarray(arr)
    if data.ndim == 1:
        out = data
    elif data.ndim == 2 and data.shape[1] == 1:
        out = data[:, 0]
    else:
        raise ValueError(
            f"{name} must have shape (N,) or (N, 1), got {data.shape}."
        )
    if not allow_empty and out.shape[0] == 0:
        raise ValueError(f"{name} must be non-empty.")
    return out


def _as_2d_probs(arr: Any, name: str, *, allow_empty: bool = False) -> np.ndarray:
    data = np.asarray(arr, dtype=float)
    if allow_empty and data.size == 0:
        if data.ndim == 1:
            return data.reshape(0, 0)
        if data.ndim == 2 and data.shape[0] == 0:
            if data.shape[1] == 1:
                raise ValueError(
                    f"Empty {name} has invalid class count {data.shape[1]} (expected >= 2)."
                )
            return data
        raise ValueError(f"Empty {name} has unexpected shape {data.shape}.")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(
            f"{name} must have shape (N, C) with C >= 2, got {data.shape}."
        )
    if not allow_empty and data.shape[0] == 0:
        raise ValueError(f"{name} must be non-empty.")
    return data


def _pool_scalar_predictions(
    y_true: np.ndarray | Sequence[np.ndarray],
    y_prob: np.ndarray | Sequence[np.ndarray],
    patient_ids: Sequence[Any] | None = None,
    *,
    timeseries: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[int] | None]:
    """Validate and flatten scalar per-sample or per-step targets/predictions."""
    if timeseries:
        if isinstance(y_true, (str, bytes)) or isinstance(y_prob, (str, bytes)):
            raise TypeError("Timeseries predictions must be sequences of step arrays.")
        seq_true = list(y_true)
        seq_prob = list(y_prob)
        if not seq_true:
            raise ValueError("y_true must be non-empty.")
        if len(seq_true) != len(seq_prob):
            raise ValueError(
                f"Expected {len(seq_true)} prediction sequences, got {len(seq_prob)}."
            )
        validated_pids = (
            _validate_scalar_patient_ids(patient_ids, len(seq_true))
            if patient_ids is not None
            else None
        )
        targets: list[np.ndarray] = []
        preds: list[np.ndarray] = []
        step_counts: list[int] = []
        for i, (yt, yp) in enumerate(zip(seq_true, seq_prob)):
            t_arr = _as_1d_scalar(yt, f"y_true[{i}]", allow_empty=True)
            p_arr = _as_1d_scalar(yp, f"y_prob[{i}]", allow_empty=True)
            if t_arr.shape[0] != p_arr.shape[0]:
                raise ValueError(
                    f"Sample {i} has {t_arr.shape[0]} labels and "
                    f"{p_arr.shape[0]} predictions."
                )
            targets.append(t_arr)
            preds.append(p_arr)
            step_counts.append(int(t_arr.shape[0]))

        flat_true = np.concatenate(targets, axis=0)
        flat_prob = np.concatenate(preds, axis=0)
        if flat_true.shape[0] == 0:
            raise ValueError("Pooled timeseries predictions must be non-empty.")
        if validated_pids is None:
            return flat_true, flat_prob, None, step_counts
        pid_arr = np.empty(len(validated_pids), dtype=object)
        pid_arr[:] = validated_pids
        flat_groups = np.repeat(pid_arr, step_counts)
        return flat_true, flat_prob, flat_groups, step_counts

    flat_true = _as_1d_scalar(y_true, "y_true")
    flat_prob = _as_1d_scalar(y_prob, "y_prob")
    if flat_true.shape[0] != flat_prob.shape[0]:
        raise ValueError(
            f"y_true ({flat_true.shape[0]}) and y_prob ({flat_prob.shape[0]}) "
            "length mismatch."
        )
    if patient_ids is None:
        return flat_true, flat_prob, None, None
    validated_pids = _validate_scalar_patient_ids(patient_ids, flat_true.shape[0])
    flat_groups = np.empty(len(validated_pids), dtype=object)
    flat_groups[:] = validated_pids
    return flat_true, flat_prob, flat_groups, None


def _pool_multiclass_predictions(
    y_true: np.ndarray | Sequence[np.ndarray],
    y_prob: np.ndarray | Sequence[np.ndarray],
    patient_ids: Sequence[Any] | None = None,
    *,
    timeseries: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[int] | None]:
    """Validate and pool multiclass labels and class-probability matrices."""
    if timeseries:
        if isinstance(y_true, (str, bytes)) or isinstance(y_prob, (str, bytes)):
            raise TypeError("Timeseries predictions must be sequences of step arrays.")
        seq_true = list(y_true)
        seq_prob = list(y_prob)
        if not seq_true:
            raise ValueError("y_true must be non-empty.")
        if len(seq_true) != len(seq_prob):
            raise ValueError(
                f"Expected {len(seq_true)} prediction sequences, got {len(seq_prob)}."
            )
        validated_pids = (
            _validate_scalar_patient_ids(patient_ids, len(seq_true))
            if patient_ids is not None
            else None
        )
        targets: list[np.ndarray] = []
        preds: list[np.ndarray] = []
        step_counts: list[int] = []
        n_classes: int | None = None
        for i, (yt, yp) in enumerate(zip(seq_true, seq_prob)):
            t_arr = _as_1d_scalar(yt, f"y_true[{i}]", allow_empty=True)
            p_arr = _as_2d_probs(yp, f"y_prob[{i}]", allow_empty=True)
            if t_arr.shape[0] != p_arr.shape[0]:
                raise ValueError(
                    f"Sample {i} has {t_arr.shape[0]} labels and "
                    f"{p_arr.shape[0]} predictions."
                )
            if p_arr.shape[1] > 0:
                if n_classes is None:
                    n_classes = int(p_arr.shape[1])
                elif p_arr.shape[1] != n_classes:
                    raise ValueError(
                        f"Sample {i} has {p_arr.shape[1]} classes, expected {n_classes}."
                    )
            if t_arr.shape[0] > 0:
                targets.append(t_arr)
                preds.append(p_arr)
            step_counts.append(int(t_arr.shape[0]))

        if not targets:
            raise ValueError("Pooled timeseries predictions must be non-empty.")
        flat_true = np.concatenate(targets, axis=0)
        flat_prob = np.concatenate(preds, axis=0)
        if validated_pids is None:
            return flat_true, flat_prob, None, step_counts
        pid_arr = np.empty(len(validated_pids), dtype=object)
        pid_arr[:] = validated_pids
        flat_groups = np.repeat(pid_arr, step_counts)
        return flat_true, flat_prob, flat_groups, step_counts

    flat_true = _as_1d_scalar(y_true, "y_true")
    flat_prob = _as_2d_probs(y_prob, "y_prob")
    if flat_true.shape[0] != flat_prob.shape[0]:
        raise ValueError(
            f"y_true ({flat_true.shape[0]}) and y_prob ({flat_prob.shape[0]}) "
            "length mismatch."
        )
    if patient_ids is None:
        return flat_true, flat_prob, None, None
    validated_pids = _validate_scalar_patient_ids(patient_ids, flat_true.shape[0])
    flat_groups = np.empty(len(validated_pids), dtype=object)
    flat_groups[:] = validated_pids
    return flat_true, flat_prob, flat_groups, None


def _validate_binary_values(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if not np.isfinite(yt).all():
        raise ValueError("Binary y_true contains non-finite values.")
    if not np.isfinite(yp).all():
        raise ValueError("Binary y_prob contains non-finite values.")
    if not np.all((yt == 0.0) | (yt == 1.0)):
        raise ValueError("Binary y_true must contain only 0 and 1 labels.")
    if np.any(yp < -_PROB_TOL) or np.any(yp > 1.0 + _PROB_TOL):
        raise ValueError("Binary y_prob values must lie in [0, 1].")
    return yt.astype(int), np.clip(yp, 0.0, 1.0)


def _validate_regression_values(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if not np.isfinite(yt).all():
        raise ValueError("Regression y_true contains non-finite values.")
    if not np.isfinite(yp).all():
        raise ValueError("Regression y_prob contains non-finite values.")
    return yt, yp


def _validate_multiclass_values(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if np.asarray(y_true).dtype == bool:
        raise ValueError("Multiclass y_true must contain integer class indices, not bool.")
    yt_f = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=np.float64)
    if not np.isfinite(yt_f).all():
        raise ValueError("Multiclass y_true contains non-finite values.")
    if not np.all(np.floor(yt_f) == yt_f):
        raise ValueError("Multiclass y_true must contain integer class indices.")
    yt = yt_f.astype(int)
    n_classes = int(yp.shape[1])
    if np.any(yt < 0) or np.any(yt >= n_classes):
        raise ValueError(
            f"Multiclass y_true contains labels outside [0, {n_classes - 1}]."
        )
    if not np.isfinite(yp).all():
        raise ValueError("Multiclass y_prob contains non-finite values.")
    if np.any(yp < -_PROB_TOL) or np.any(yp > 1.0 + _PROB_TOL):
        raise ValueError("Multiclass y_prob values must lie in [0, 1].")
    row_sums = yp.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=_ROW_SUM_TOL):
        raise ValueError(
            f"Multiclass y_prob rows must sum to 1 (tolerance {_ROW_SUM_TOL})."
        )
    yp = np.clip(yp, 0.0, 1.0)
    clipped_sums = yp.sum(axis=1, keepdims=True)
    if np.any(clipped_sums <= 0.0):
        raise ValueError("Multiclass y_prob rows must have positive total probability.")
    return yt, yp / clipped_sums


def _resolve_resampling_groups(
    resampling_unit: str | None,
    flat_groups: np.ndarray | None,
    *,
    timeseries: bool,
    step_counts: list[int] | None,
) -> tuple[str, np.ndarray | None]:
    if resampling_unit is None:
        unit = "patient" if flat_groups is not None else "sample"
    else:
        if not isinstance(resampling_unit, str):
            raise TypeError(
                f"resampling_unit must be a string or None, got {resampling_unit!r}."
            )
        if resampling_unit not in RESAMPLING_UNITS:
            raise ValueError(
                f"resampling_unit must be one of {sorted(RESAMPLING_UNITS)}, "
                f"got {resampling_unit!r}."
            )
        unit = resampling_unit

    if unit == "patient":
        if flat_groups is None:
            raise ValueError("patient_ids is required when resampling_unit='patient'.")
        return unit, _encode_cluster_ids(flat_groups)
    if flat_groups is not None:
        raise ValueError(
            f"patient_ids must be None when resampling_unit={unit!r}."
        )
    if unit == "sample":
        if timeseries:
            assert step_counts is not None
            return unit, np.repeat(np.arange(len(step_counts), dtype=np.int64), step_counts)
        return unit, None
    # unit == "step"
    if not timeseries:
        raise ValueError("resampling_unit='step' is only valid for timeseries modes.")
    return unit, None


def pool_binary_predictions(
    y_true: np.ndarray | Sequence[np.ndarray],
    y_prob: np.ndarray | Sequence[np.ndarray],
    patient_ids: Sequence[Any] | None = None,
    *,
    timeseries: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and flatten scalar binary targets, probabilities and patient IDs.

    For per-step ``timeseries_binary`` tasks, each sample's labeled steps are
    validated and pooled while repeating its scalar ``patient_id`` across its
    labeled steps so bootstrap resampling resamples whole patients.

    Args:
        y_true: Per-sample 0/1 array of shape ``(N,)`` or ``(N, 1)``, or (when
            ``timeseries=True``) one array of labeled steps per sample.
        y_prob: Predicted probabilities matching ``y_true``.
        patient_ids: Optional non-null scalar patient ID for each sample.
        timeseries: Whether ``y_true`` and ``y_prob`` hold one array per sample
            over variable-length labeled time steps.

    Returns:
        ``(flat_true, flat_prob, flat_groups)`` as 1-D NumPy arrays, with
        ``flat_groups=None`` when ``patient_ids`` is omitted.

    Raises:
        ValueError: If inputs are empty, have invalid shapes, mismatched
            sample/step lengths, or null/compound/blank patient IDs.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.benchmarks.uncertainty import pool_binary_predictions
        >>> y_t = [np.array([0, 1]), np.array([1])]
        >>> y_p = [np.array([0.2, 0.8]), np.array([0.7])]
        >>> flat_t, flat_p, groups = pool_binary_predictions(
        ...     y_t, y_p, patient_ids=["p0", "p1"], timeseries=True
        ... )
        >>> flat_t.tolist(), groups.tolist()
        ([0, 1, 1], ['p0', 'p0', 'p1'])
    """
    flat_true, flat_prob, flat_groups, _ = _pool_scalar_predictions(
        y_true, y_prob, patient_ids=patient_ids, timeseries=timeseries
    )
    return flat_true, flat_prob, flat_groups


def _binary_metric_spec(name: str, threshold: float) -> MetricSpec:
    if name not in _BINARY_KNOWN_METRICS:
        raise ValueError(f"Unknown metric for binary classification: {name!r}.")

    def _fn(yt: np.ndarray, yp: np.ndarray, m: str = name) -> float:
        return float(binary_metrics_fn(yt, yp, metrics=[m], threshold=threshold)[m])

    if name == "roc_auc":
        return (_fn, lambda yt: int(np.unique(yt).size) >= 2)
    if name == "pr_auc":
        return (_fn, lambda yt: bool(np.any(yt == 1)))
    return (_fn, None)


def _multiclass_metric_specs(
    requested: Sequence[str], n_classes: int
) -> dict[str, MetricSpec]:
    specs: dict[str, MetricSpec] = {}
    for name in requested:
        if name in _MULTICLASS_PREDSET_METRICS:
            raise ValueError(
                f"Prediction set metric {name!r} is not supported by "
                "evaluate_prediction_uncertainty."
            )
        if name == "hits@n":
            for k in (1, 5, 10):
                out_key = f"HITS@{k}"
                specs[out_key] = (
                    lambda yt, yp, mk=f"hits@{k}", ok=out_key: float(
                        multiclass_metrics_fn(yt, yp, metrics=[mk])[ok]
                    ),
                    None,
                )
            continue
        if name.startswith("hits@"):
            cutoff = name.split("@", 1)[1]
            if not cutoff.isdigit() or int(cutoff) < 1:
                raise ValueError(f"Unknown metric for multiclass classification: {name!r}.")
            out_key = f"HITS@{int(cutoff)}"
            specs[out_key] = (
                lambda yt, yp, mk=name, ok=out_key: float(
                    multiclass_metrics_fn(yt, yp, metrics=[mk])[ok]
                ),
                None,
            )
            continue
        if name == "mean_rank":
            for out_key in ("mean_rank", "mean_reciprocal_rank"):
                specs[out_key] = (
                    lambda yt, yp, ok=out_key: float(
                        multiclass_metrics_fn(yt, yp, metrics=["mean_rank"])[ok]
                    ),
                    None,
                )
            continue
        if name not in _MULTICLASS_KNOWN_SCALAR_METRICS:
            raise ValueError(f"Unknown metric for multiclass classification: {name!r}.")
        valid_fn: Callable[[np.ndarray], bool] | None = (
            (lambda yt, nc=n_classes: int(np.unique(yt).size) == nc)
            if name in _MULTICLASS_AUC_METRICS
            else None
        )
        specs[name] = (
            lambda yt, yp, mk=name: float(
                multiclass_metrics_fn(yt, yp, metrics=[mk])[mk]
            ),
            valid_fn,
        )
    return specs


def _regression_metric_specs(requested: Sequence[str]) -> dict[str, MetricSpec]:
    specs: dict[str, MetricSpec] = {}
    for name in requested:
        if name not in _REGRESSION_KNOWN_METRICS:
            raise ValueError(f"Unknown metric for regression task: {name!r}.")
        specs[name] = (
            lambda yt, yp, mk=name: float(
                regression_metrics_fn(yt, yp, metrics=[mk])[mk]
            ),
            None,
        )
    return specs


def _score_specs(
    flat_true: np.ndarray,
    flat_prob: np.ndarray,
    specs: Mapping[str, MetricSpec],
    *,
    flat_groups: np.ndarray | None,
    resampling_unit: str | None,
    timeseries: bool,
    step_counts: list[int] | None,
    n_boot: int | None,
    seed: int,
    alpha: float,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    if n_boot is None:
        point_metrics: dict[str, float] = {}
        for name, spec in specs.items():
            fn, valid_fn = spec if isinstance(spec, tuple) else (spec, None)
            if valid_fn is not None and not valid_fn(flat_true):
                point_metrics[name] = float("nan")
            else:
                point_metrics[name] = float(fn(flat_true, flat_prob))
        return point_metrics, {}

    unit, encoded_groups = _resolve_resampling_groups(
        resampling_unit,
        flat_groups,
        timeseries=timeseries,
        step_counts=step_counts,
    )
    raw_cis = bootstrap_metrics_ci(
        flat_true,
        flat_prob,
        specs,
        groups=encoded_groups,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        min_clusters=2,
    )
    point_metrics = {name: float(ci["estimate"]) for name, ci in raw_cis.items()}
    sanitized_cis = {
        name: _sanitize_ci(ci, alpha=alpha, resampling_unit=unit)
        for name, ci in raw_cis.items()
    }
    return point_metrics, sanitized_cis


def evaluate_binary_uncertainty(
    y_true: np.ndarray | Sequence[np.ndarray],
    y_prob: np.ndarray | Sequence[np.ndarray],
    metrics: Sequence[str] | None,
    patient_ids: Sequence[Any] | None = None,
    *,
    timeseries: bool = False,
    calibration_metrics: Sequence[str] = BINARY_CALIBRATION_METRICS,
    n_boot: int | None = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    threshold: float = 0.5,
    resampling_unit: str | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Compute binary point metrics, calibration scores and bootstrap CIs.

    Appends ``calibration_metrics`` (``ECE`` and ``brier`` by default) without
    duplicating names, then evaluates point metrics and clustered percentile
    bootstrap intervals with metric-specific validity rules: ``roc_auc`` skips
    single-class draws and ``pr_auc`` skips zero-positive draws, while
    ``brier``, ``ECE`` and ``accuracy`` retain all legal draws.

    Args:
        y_true: Ground-truth binary labels (or per-sample step arrays when
            ``timeseries=True``).
        y_prob: Predicted positive-class probabilities matching ``y_true``.
        metrics: Metric names accepted by :func:`binary_metrics_fn`, or
            ``None`` to use ``("pr_auc", "roc_auc", "f1")``.
        patient_ids: Optional non-null scalar patient IDs for cluster bootstrap.
        timeseries: Whether inputs are variable-length per-sample step arrays.
        calibration_metrics: Calibration metric names to ensure are evaluated.
        n_boot: Number of bootstrap resamples, or ``None`` to skip CIs.
        seed: Deterministic random seed for bootstrap resampling.
        alpha: Significance level in ``(0, 1)`` (``0.05`` yields 95% CIs).
        threshold: Decision threshold forwarded to thresholded binary metrics.
        resampling_unit: Optional explicit unit (``"patient"``, ``"sample"``,
            or ``"step"`` for timeseries). Defaults to ``"patient"`` when
            ``patient_ids`` is given and ``"sample"`` otherwise.

    Returns:
        ``(point_metrics, bootstrap_cis)`` where ``point_metrics`` maps each
        metric name to a ``float`` (possibly ``nan`` when undefined on the
        observed labels, e.g. ``roc_auc`` on an all-negative test set) and
        ``bootstrap_cis`` maps each metric name to a strict-JSON-safe dict.

    Raises:
        ValueError: If parameters, shapes, values, patient IDs or metric names
            are invalid.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.benchmarks.uncertainty import evaluate_binary_uncertainty
        >>> y_t = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        >>> y_p = np.array([0.1, 0.3, 0.7, 0.8, 0.4, 0.6, 0.2, 0.9])
        >>> pids = ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"]
        >>> scores, cis = evaluate_binary_uncertainty(
        ...     y_t, y_p, ["roc_auc"], patient_ids=pids, n_boot=50, seed=0
        ... )
        >>> sorted(scores)
        ['ECE', 'brier', 'roc_auc']
        >>> sorted(cis["roc_auc"])
        ['alpha', 'estimate', 'lower', 'n_boot', 'n_clusters', 'n_nonfinite', 'n_skipped', 'resampling_unit', 'upper']
    """
    n_boot, alpha = _validate_n_boot_and_alpha(n_boot, alpha)
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError(
            f"threshold must be a finite real in [0, 1], got {threshold!r}."
        )
    threshold_f = float(threshold)
    if not math.isfinite(threshold_f) or not 0.0 <= threshold_f <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}.")

    base_metrics = (
        DEFAULT_METRICS_BY_MODE["binary"] if metrics is None else tuple(metrics)
    )
    all_metrics = list(dict.fromkeys([*base_metrics, *calibration_metrics]))
    if not all_metrics:
        raise ValueError("At least one metric must be requested.")

    flat_true, flat_prob, flat_groups, step_counts = _pool_scalar_predictions(
        y_true, y_prob, patient_ids=patient_ids, timeseries=timeseries
    )
    flat_true, flat_prob = _validate_binary_values(flat_true, flat_prob)
    specs = {name: _binary_metric_spec(name, threshold_f) for name in all_metrics}
    return _score_specs(
        flat_true,
        flat_prob,
        specs,
        flat_groups=flat_groups,
        resampling_unit=resampling_unit,
        timeseries=timeseries,
        step_counts=step_counts,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )


def evaluate_prediction_uncertainty(
    mode: str,
    y_true: np.ndarray | Sequence[np.ndarray],
    y_prob: np.ndarray | Sequence[np.ndarray],
    metrics: Sequence[str] | None,
    patient_ids: Sequence[Any] | None = None,
    *,
    n_boot: int | None = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    metrics_kwargs: Mapping[str, Any] | None = None,
    calibration_metrics: Sequence[str] | None = None,
    resampling_unit: str | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Compute point metrics, calibration scores and bootstrap CIs by label mode.

    Dispatches across ``binary``, ``timeseries_binary``, ``multiclass``,
    ``timeseries_multiclass``, ``regression`` and ``timeseries_regression``:

    - Binary modes append ``ECE`` and ``brier`` (unless ``calibration_metrics``
      is overridden) with metric-specific validity (``roc_auc`` skips
      single-class draws; ``pr_auc`` skips zero-positive draws; ``brier``,
      ``ECE`` and ``accuracy`` retain all legal draws).
    - Multiclass modes append ``ECE`` and ``brier_top1`` (top-1 confidence
      Brier score) and skip only missing-class draws for ``roc_auc_*``.
    - Regression modes score the requested regression metrics (e.g. ``mae``,
      ``mse``) with no class filter and no calibration metrics.

    Pass ``n_boot=None`` to skip bootstrap resampling while still computing
    point and calibration metrics.

    Args:
        mode: Label processor mode in :data:`SUPPORTED_UNCERTAINTY_MODES`.
        y_true: Ground-truth labels (array, or per-sample sequence for
            ``timeseries_*`` modes).
        y_prob: Model predictions matching ``y_true``.
        metrics: Requested metric names, or ``None`` for the mode's defaults.
        patient_ids: Optional non-null scalar patient IDs for cluster bootstrap.
        n_boot: Number of bootstrap draws, or ``None`` to skip CIs.
        seed: Deterministic random seed for bootstrap resampling.
        alpha: Significance level in ``(0, 1)``.
        metrics_kwargs: Optional scalar keyword arguments forwarded to the
            underlying metrics function (currently ``threshold`` for binary
            modes; per-sample array kwargs such as ``y_predset`` are rejected).
        calibration_metrics: Optional override for appended calibration metric
            names (pass ``()`` to score only ``metrics``).
        resampling_unit: Optional explicit unit (``"patient"``, ``"sample"``,
            or ``"step"`` for timeseries). Defaults to ``"patient"`` when
            ``patient_ids`` is given and ``"sample"`` otherwise.

    Returns:
        ``(point_metrics, bootstrap_cis)`` where ``bootstrap_cis`` holds
        strict-JSON-safe aggregate CI dicts (or ``{}`` when ``n_boot is None``).

    Raises:
        ValueError: If ``mode``, parameters, shapes, values, patient IDs,
            metric names or ``metrics_kwargs`` are invalid.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.benchmarks.uncertainty import evaluate_prediction_uncertainty
        >>> y_t = np.array([1.0, 2.0, 3.0, 4.0])
        >>> y_p = np.array([1.2, 1.8, 3.1, 3.9])
        >>> scores, cis = evaluate_prediction_uncertainty(
        ...     "regression", y_t, y_p, ["mae"], patient_ids=["p0", "p0", "p1", "p1"],
        ...     n_boot=30, seed=0,
        ... )
        >>> sorted(scores), cis["mae"]["n_boot"]
        (['mae'], 30)
    """
    if mode not in SUPPORTED_UNCERTAINTY_MODES:
        raise ValueError(
            f"Unsupported label mode {mode!r}; expected one of "
            f"{sorted(SUPPORTED_UNCERTAINTY_MODES)}."
        )
    n_boot, alpha = _validate_n_boot_and_alpha(n_boot, alpha)

    kwargs = dict(metrics_kwargs or {})
    timeseries = mode.startswith("timeseries_")
    base_mode = mode.removeprefix("timeseries_")

    if base_mode == "binary":
        extra = set(kwargs) - {"threshold"}
        if extra:
            raise ValueError(
                f"Unsupported metrics_kwargs for binary mode: {sorted(extra)}."
            )
        threshold = kwargs.get("threshold", 0.5)
        cal = (
            BINARY_CALIBRATION_METRICS
            if calibration_metrics is None
            else tuple(calibration_metrics)
        )
        return evaluate_binary_uncertainty(
            y_true,
            y_prob,
            metrics,
            patient_ids=patient_ids,
            timeseries=timeseries,
            calibration_metrics=cal,
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
            threshold=threshold,
            resampling_unit=resampling_unit,
        )

    if base_mode == "regression":
        if kwargs:
            raise ValueError(
                f"Unsupported metrics_kwargs for regression mode: {sorted(kwargs)}."
            )
        base_metrics = (
            DEFAULT_METRICS_BY_MODE[mode] if metrics is None else tuple(metrics)
        )
        extra_cal = () if calibration_metrics is None else tuple(calibration_metrics)
        all_metrics = list(dict.fromkeys([*base_metrics, *extra_cal]))
        if not all_metrics:
            raise ValueError("At least one metric must be requested.")
        flat_true, flat_prob, flat_groups, step_counts = _pool_scalar_predictions(
            y_true, y_prob, patient_ids=patient_ids, timeseries=timeseries
        )
        flat_true, flat_prob = _validate_regression_values(flat_true, flat_prob)
        specs = _regression_metric_specs(all_metrics)
        return _score_specs(
            flat_true,
            flat_prob,
            specs,
            flat_groups=flat_groups,
            resampling_unit=resampling_unit,
            timeseries=timeseries,
            step_counts=step_counts,
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
        )

    # Multiclass / timeseries_multiclass.
    if "y_predset" in kwargs and kwargs["y_predset"] is not None:
        raise ValueError(
            "Per-sample y_predset / prediction set metrics are not supported "
            "by evaluate_prediction_uncertainty."
        )
    extra = {k for k, v in kwargs.items() if v is not None}
    if extra:
        raise ValueError(
            f"Unsupported metrics_kwargs for multiclass mode: {sorted(extra)}."
        )

    base_metrics = DEFAULT_METRICS_BY_MODE[mode] if metrics is None else tuple(metrics)
    cal = (
        MULTICLASS_CALIBRATION_METRICS
        if calibration_metrics is None
        else tuple(calibration_metrics)
    )
    all_metrics = list(dict.fromkeys([*base_metrics, *cal]))
    if not all_metrics:
        raise ValueError("At least one metric must be requested.")

    flat_true, flat_prob, flat_groups, step_counts = _pool_multiclass_predictions(
        y_true, y_prob, patient_ids=patient_ids, timeseries=timeseries
    )
    flat_true, flat_prob = _validate_multiclass_values(flat_true, flat_prob)
    specs = _multiclass_metric_specs(all_metrics, n_classes=int(flat_prob.shape[1]))
    return _score_specs(
        flat_true,
        flat_prob,
        specs,
        flat_groups=flat_groups,
        resampling_unit=resampling_unit,
        timeseries=timeseries,
        step_counts=step_counts,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )


def summarize_bootstrap_cis(
    seed_cis: Sequence[Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Descriptive mean of per-seed bootstrap bounds across seeds.

    This computes the arithmetic mean of each seed's point estimate and
    confidence bounds over seeds with valid finite bounds. Because quantiles do
    not commute with averaging and splits may share test patients, the result
    is a **descriptive summary of per-seed bounds**, not an overall confidence
    interval for the cross-seed mean. :class:`~pyhealth.benchmarks.ModelBenchmark`
    does not write this into ``result.json``; use per-seed
    ``metadata["seeds"][seed]["bootstrap_ci"]`` instead.

    Args:
        seed_cis: One ``{metric: ci_dict}`` mapping per seed.

    Returns:
        ``{metric: {"estimate", "lower", "upper", "alpha", "n_seeds"}}`` where
        ``estimate``, ``lower`` and ``upper`` are averaged over the same set of
        seeds with finite bounds (or ``None`` if no seed has finite bounds).

    Raises:
        ValueError: If any entry supplies a non-finite/out-of-range ``alpha``
            or if seeds for the same metric mix distinct or missing ``alpha``
            levels.

    Examples:
        >>> from pyhealth.benchmarks.uncertainty import summarize_bootstrap_cis
        >>> s1 = {"roc_auc": {"estimate": 0.8, "lower": 0.7, "upper": 0.9, "alpha": 0.05}}
        >>> s2 = {"roc_auc": {"estimate": 0.9, "lower": 0.8, "upper": 1.0, "alpha": 0.05}}
        >>> out = summarize_bootstrap_cis([s1, s2])
        >>> out["roc_auc"]["estimate"], out["roc_auc"]["lower"], out["roc_auc"]["n_seeds"]
        (0.85, 0.75, 2)
    """
    metric_names = sorted({name for run in seed_cis for name in run})
    summary: dict[str, dict[str, Any]] = {}
    for name in metric_names:
        entries = [run[name] for run in seed_cis if name in run]
        alphas: list[float] = []
        has_missing_alpha = False
        for entry in entries:
            if "alpha" in entry and entry["alpha"] is not None:
                raw_alpha = entry["alpha"]
                if isinstance(raw_alpha, bool) or not isinstance(raw_alpha, Real):
                    raise ValueError(
                        f"Invalid alpha for metric {name!r}: {raw_alpha!r}."
                    )
                alpha_f = float(raw_alpha)
                if not math.isfinite(alpha_f) or not 0.0 < alpha_f < 1.0:
                    raise ValueError(
                        f"alpha for metric {name!r} must be finite in (0, 1), "
                        f"got {raw_alpha!r}."
                    )
                alphas.append(alpha_f)
            else:
                has_missing_alpha = True
        if alphas and has_missing_alpha:
            raise ValueError(
                f"Cannot summarize mixed missing and specified alpha levels for metric {name!r}."
            )
        if alphas and not all(math.isclose(a, alphas[0], abs_tol=1e-12) for a in alphas):
            raise ValueError(
                f"Cannot summarize mixed alpha levels for metric {name!r}: {alphas}."
            )

        matched: list[tuple[float, float, float]] = []
        for entry in entries:
            est = entry.get("estimate")
            lo = entry.get("lower")
            hi = entry.get("upper")
            if est is None or lo is None or hi is None:
                continue
            est_f, lo_f, hi_f = float(est), float(lo), float(hi)
            if math.isfinite(est_f) and math.isfinite(lo_f) and math.isfinite(hi_f):
                matched.append((est_f, lo_f, hi_f))

        if matched:
            mean_est = float(np.mean([row[0] for row in matched]))
            mean_lo = float(np.mean([row[1] for row in matched]))
            mean_hi = float(np.mean([row[2] for row in matched]))
            est_out = round(mean_est, 10) if math.isfinite(mean_est) else None
            lo_out = round(mean_lo, 10) if math.isfinite(mean_lo) else None
            hi_out = round(mean_hi, 10) if math.isfinite(mean_hi) else None
        else:
            est_out = lo_out = hi_out = None

        summary[name] = {
            "estimate": est_out,
            "lower": lo_out,
            "upper": hi_out,
            "alpha": alphas[0] if alphas else None,
            "n_seeds": len(matched),
        }
    return summary
