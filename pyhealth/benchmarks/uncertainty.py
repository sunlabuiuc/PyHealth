"""Uncertainty and calibration scoring helpers for :mod:`pyhealth.benchmarks`.

Computes binary discrimination and calibration point metrics (including ``ECE``
and ``brier``) alongside patient-clustered percentile bootstrap confidence
intervals via :func:`pyhealth.metrics.bootstrap.bootstrap_ci`. Both per-sample
binary tasks and per-step ``timeseries_binary`` tasks are supported while
resampling whole patients rather than individual visits or time steps.

Returned summaries contain aggregate statistics only (no per-patient outputs)
and map non-finite floats to ``None`` so they serialize cleanly as strict JSON.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pyhealth.metrics._timeseries import _pool_steps
from pyhealth.metrics.binary import binary_metrics_fn
from pyhealth.metrics.bootstrap import bootstrap_ci

BINARY_CALIBRATION_METRICS: tuple[str, ...] = ("ECE", "brier")
"""Calibration metrics appended by default for binary benchmark evaluations."""


def _json_float(value: float) -> float | None:
    val = float(value)
    return val if math.isfinite(val) else None


def _sanitize_ci(ci: Mapping[str, Any], alpha: float) -> dict[str, Any]:
    return {
        "estimate": _json_float(ci["estimate"]),
        "lower": _json_float(ci["lower"]),
        "upper": _json_float(ci["upper"]),
        "n_boot": int(ci["n_boot"]),
        "n_skipped": int(ci["n_skipped"]),
        "n_nonfinite": int(ci["n_nonfinite"]),
        "alpha": float(alpha),
    }


def pool_binary_predictions(
    y_true: np.ndarray | Sequence[np.ndarray],
    y_prob: np.ndarray | Sequence[np.ndarray],
    patient_ids: Sequence[Any] | None = None,
    *,
    timeseries: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Flatten binary targets, probabilities and optional patient cluster IDs.

    For per-step ``timeseries_binary`` tasks, each sample's labeled steps are
    pooled via :func:`pyhealth.metrics._timeseries._pool_steps` and its
    ``patient_id`` is repeated across all of its steps so bootstrap resampling
    still resamples whole patients.

    Args:
        y_true: Per-sample 0/1 array, or (when ``timeseries=True``) one array
            of labeled steps per sample.
        y_prob: Predicted probabilities matching ``y_true``.
        patient_ids: Optional patient identifier for each sample.
        timeseries: Whether ``y_true`` and ``y_prob`` hold one array per sample
            over variable-length labeled time steps.

    Returns:
        ``(flat_true, flat_prob, flat_groups)`` as 1-D NumPy arrays, with
        ``flat_groups=None`` when ``patient_ids`` is omitted.

    Raises:
        ValueError: If inputs are empty or have mismatched sample/step lengths.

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
    if timeseries:
        seq_true = list(y_true)
        seq_prob = list(y_prob)
        if not seq_true:
            raise ValueError("y_true must be non-empty.")
        flat_true, flat_prob = _pool_steps(seq_true, seq_prob)
        if flat_true.size == 0:
            raise ValueError("Pooled timeseries predictions must be non-empty.")
        if patient_ids is None:
            return flat_true, flat_prob, None
        pids = list(patient_ids)
        if len(pids) != len(seq_true):
            raise ValueError(
                f"Expected {len(seq_true)} patient_ids, got {len(pids)}."
            )
        step_counts = [np.ravel(y).size for y in seq_true]
        flat_groups = np.concatenate(
            [
                np.full(count, pid, dtype=object)
                for pid, count in zip(pids, step_counts)
                if count > 0
            ]
        )
        return flat_true, flat_prob, flat_groups

    flat_true = np.asarray(y_true).ravel()
    flat_prob = np.asarray(y_prob).ravel()
    if flat_true.size == 0:
        raise ValueError("y_true must be non-empty.")
    if flat_true.size != flat_prob.size:
        raise ValueError(
            f"y_true ({flat_true.size}) and y_prob ({flat_prob.size}) length mismatch."
        )
    if patient_ids is None:
        return flat_true, flat_prob, None
    flat_groups = np.asarray(list(patient_ids), dtype=object)
    if flat_groups.ndim != 1 or flat_groups.size != flat_true.size:
        raise ValueError(
            f"Expected {flat_true.size} patient_ids, got shape {flat_groups.shape}."
        )
    return flat_true, flat_prob, flat_groups


def evaluate_binary_uncertainty(
    y_true: np.ndarray | Sequence[np.ndarray],
    y_prob: np.ndarray | Sequence[np.ndarray],
    metrics: Sequence[str],
    patient_ids: Sequence[Any] | None = None,
    *,
    timeseries: bool = False,
    calibration_metrics: Sequence[str] = BINARY_CALIBRATION_METRICS,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    threshold: float = 0.5,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Compute binary point metrics, calibration scores and bootstrap CIs.

    Appends ``calibration_metrics`` (``ECE`` and ``brier`` by default) to
    ``metrics`` without duplicating names, then computes point values with
    :func:`pyhealth.metrics.binary.binary_metrics_fn` and patient-clustered
    percentile bootstrap intervals with
    :func:`pyhealth.metrics.bootstrap.bootstrap_ci`.

    Args:
        y_true: Ground-truth binary labels (or per-sample step arrays when
            ``timeseries=True``).
        y_prob: Predicted positive-class probabilities matching ``y_true``.
        metrics: Metric names accepted by :func:`binary_metrics_fn`.
        patient_ids: Optional per-sample patient IDs for cluster bootstrap.
        timeseries: Whether inputs are variable-length per-sample step arrays.
        calibration_metrics: Calibration metric names to ensure are evaluated.
        n_boot: Number of bootstrap resamples per metric.
        seed: Deterministic random seed for bootstrap resampling.
        alpha: Significance level (``0.05`` yields a 95% confidence interval).
        threshold: Decision threshold forwarded to thresholded binary metrics.

    Returns:
        ``(point_metrics, bootstrap_cis)`` where ``point_metrics`` maps each
        metric name to a ``float`` and ``bootstrap_cis`` maps each metric name
        to a JSON-safe dict with keys ``estimate``, ``lower``, ``upper``,
        ``n_boot``, ``n_skipped``, ``n_nonfinite`` and ``alpha``.

    Raises:
        ValueError: If ``n_boot <= 0``, ``alpha`` is outside ``(0, 1)``, inputs
            are empty/mismatched, or a metric name is unknown.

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
        ['alpha', 'estimate', 'lower', 'n_boot', 'n_nonfinite', 'n_skipped', 'upper']
    """
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    all_metrics = list(dict.fromkeys([*metrics, *calibration_metrics]))
    if not all_metrics:
        raise ValueError("At least one metric must be requested.")

    flat_true, flat_prob, flat_groups = pool_binary_predictions(
        y_true, y_prob, patient_ids=patient_ids, timeseries=timeseries
    )

    raw_scores = binary_metrics_fn(
        flat_true, flat_prob, metrics=all_metrics, threshold=threshold
    )
    point_metrics = {name: float(val) for name, val in raw_scores.items()}

    bootstrap_cis: dict[str, dict[str, Any]] = {}
    for name in all_metrics:

        def _score_one(
            yt: np.ndarray, yp: np.ndarray, metric_name: str = name
        ) -> float:
            return float(
                binary_metrics_fn(
                    yt, yp, metrics=[metric_name], threshold=threshold
                )[metric_name]
            )

        ci = bootstrap_ci(
            flat_true,
            flat_prob,
            _score_one,
            groups=flat_groups,
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
        )
        bootstrap_cis[name] = _sanitize_ci(ci, alpha=alpha)

    return point_metrics, bootstrap_cis
