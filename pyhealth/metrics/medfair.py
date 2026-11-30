"""MEDFAIR group fairness metrics and model-selection criteria.

Paper:
    Yongshuo Zong, Yongxin Yang, and Timothy Hospedales.
    "MEDFAIR: Benchmarking Fairness for Medical Imaging."
    International Conference on Learning Representations (ICLR 2023).
    https://arxiv.org/abs/2210.01725

Official code:
    https://github.com/ys-zong/MEDFAIR
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SUPPORTED_SELECTION_CRITERIA = (
    "worst_auc",
    "overall_auc",
    "equalized_odds",
    "loss",
)


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Return ROC-AUC or NaN when only one class is present."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _sensitivity_at_specificity(
    y_true: np.ndarray, y_prob: np.ndarray, specificity: float = 0.8
) -> float:
    """Compute sensitivity (TPR) at a target specificity (TNR)."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=1)
    tnr = 1.0 - fpr
    # roc_curve returns fpr ascending, so tnr is descending; reverse for np.interp
    return float(np.interp(specificity, tnr[::-1], tpr[::-1]))


def _expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, num_bins: int = 10
) -> float:
    """Compute L1 Expected Calibration Error (ECE) over equal-width bins."""
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == num_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(
                float(y_prob[mask].mean()) - float(y_true[mask].mean())
            )
    return float(ece)


def _fpr_fnr(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float]:
    """Compute (FPR, FNR) with NaN when a class has zero support."""
    neg = y_true == 0
    pos = y_true == 1
    fpr = float(np.mean(y_pred[neg] == 1)) if np.any(neg) else float("nan")
    fnr = float(np.mean(y_pred[pos] == 0)) if np.any(pos) else float("nan")
    return fpr, fnr


def medfair_metrics_fn(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sensitive_attributes: np.ndarray,
    threshold: float = 0.5,
    specificity: float = 0.8,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute MEDFAIR group fairness metrics for binary medical imaging tasks.

    Evaluates overall and subgroup ROC-AUC (including worst-group AUC and
    AUC gap), subgroup FPR/FNR and gaps, equalized odds, sensitivity at a
    target specificity, and subgroup Expected Calibration Error (ECE).

    Args:
        y_true: Binary ground-truth labels of shape ``(n_samples,)``.
        y_prob: Predicted positive-class probabilities of shape ``(n_samples,)``.
        sensitive_attributes: Subgroup identifiers of shape ``(n_samples,)``
            (e.g., sex, age group, or skin tone).
        threshold: Probability cutoff for binary predictions. Default is 0.5.
        specificity: Target specificity for sensitivity-at-specificity.
            Default is 0.8.
        num_bins: Number of bins for Expected Calibration Error. Default is 10.

    Returns:
        Dictionary containing overall metrics, per-group dictionaries, worst-group
        performance, subgroup disparity gaps, and equalized odds.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.metrics.medfair import medfair_metrics_fn
        >>> y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        >>> y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.4, 0.6, 0.45, 0.55])
        >>> groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        >>> res = medfair_metrics_fn(y_true, y_prob, groups)
        >>> round(res["overall_auc"], 2), round(res["worst_auc"], 2)
        (1.0, 1.0)
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    groups = np.asarray(sensitive_attributes).reshape(-1)

    if not (len(y_true) == len(y_prob) == len(groups)):
        raise ValueError(
            "y_true, y_prob, and sensitive_attributes must have the same length."
        )
    if len(y_true) == 0:
        raise ValueError("Inputs must not be empty.")

    y_pred = (y_prob >= threshold).astype(np.int64)
    overall_auc = _safe_roc_auc(y_true, y_prob)
    overall_fpr, overall_fnr = _fpr_fnr(y_true, y_pred)
    overall_ece = _expected_calibration_error(y_true, y_prob, num_bins=num_bins)

    unique_groups = sorted(set(groups.tolist()), key=str)
    group_aucs: dict[Any, float] = {}
    group_fprs: dict[Any, float] = {}
    group_fnrs: dict[Any, float] = {}
    group_tpr_at_spec: dict[Any, float] = {}
    group_eces: dict[Any, float] = {}

    for g in unique_groups:
        mask = groups == g
        group_aucs[g] = _safe_roc_auc(y_true[mask], y_prob[mask])
        g_fpr, g_fnr = _fpr_fnr(y_true[mask], y_pred[mask])
        group_fprs[g] = g_fpr
        group_fnrs[g] = g_fnr
        group_tpr_at_spec[g] = _sensitivity_at_specificity(
            y_true[mask], y_prob[mask], specificity=specificity
        )
        group_eces[g] = _expected_calibration_error(
            y_true[mask], y_prob[mask], num_bins=num_bins
        )

    valid_aucs = {g: v for g, v in group_aucs.items() if not np.isnan(v)}
    if valid_aucs:
        worst_group = min(valid_aucs, key=valid_aucs.__getitem__)
        worst_auc = valid_aucs[worst_group]
        auc_gap = max(valid_aucs.values()) - worst_auc
    else:
        worst_group = None
        worst_auc = float("nan")
        auc_gap = float("nan")

    valid_fprs = [v for v in group_fprs.values() if not np.isnan(v)]
    valid_fnrs = [v for v in group_fnrs.values() if not np.isnan(v)]
    fpr_gap = (
        float(max(valid_fprs) - min(valid_fprs)) if valid_fprs else float("nan")
    )
    fnr_gap = (
        float(max(valid_fnrs) - min(valid_fnrs)) if valid_fnrs else float("nan")
    )
    if not np.isnan(fpr_gap) and not np.isnan(fnr_gap):
        equalized_odds = float(1.0 - 0.5 * (fpr_gap + fnr_gap))
    else:
        equalized_odds = float("nan")

    valid_tprs = [v for v in group_tpr_at_spec.values() if not np.isnan(v)]
    worst_tpr_at_spec = float(min(valid_tprs)) if valid_tprs else float("nan")

    return {
        "overall_auc": overall_auc,
        "worst_auc": worst_auc,
        "worst_group": worst_group,
        "auc_gap": auc_gap,
        "group_aucs": group_aucs,
        "overall_fpr": overall_fpr,
        "overall_fnr": overall_fnr,
        "fpr_gap": fpr_gap,
        "fnr_gap": fnr_gap,
        "group_fprs": group_fprs,
        "group_fnrs": group_fnrs,
        "equalized_odds": equalized_odds,
        "group_tpr_at_specificity": group_tpr_at_spec,
        "worst_tpr_at_specificity": worst_tpr_at_spec,
        "overall_ece": overall_ece,
        "group_eces": group_eces,
    }


def medfair_model_selection_score(
    metrics: dict[str, Any], criterion: str = "worst_auc"
) -> float:
    """Extract a higher-is-better scalar score for MEDFAIR model selection.

    Args:
        metrics: Metrics dictionary returned by :func:`medfair_metrics_fn`
            (optionally including ``"loss"``).
        criterion: Selection criterion, one of ``"worst_auc"`` (default),
            ``"overall_auc"``, ``"equalized_odds"``, or ``"loss"`` (negated so
            larger is better).

    Returns:
        Scalar score where larger values indicate a better checkpoint.

    Examples:
        >>> from pyhealth.metrics.medfair import medfair_model_selection_score
        >>> medfair_model_selection_score({"worst_auc": 0.82, "loss": 0.4}, "worst_auc")
        0.82
        >>> medfair_model_selection_score({"worst_auc": 0.82, "loss": 0.4}, "loss")
        -0.4
    """
    if criterion not in SUPPORTED_SELECTION_CRITERIA:
        raise ValueError(
            f"Unsupported criterion {criterion!r}; expected one of "
            f"{SUPPORTED_SELECTION_CRITERIA}."
        )
    if criterion not in metrics:
        raise KeyError(f"Metric {criterion!r} not found in metrics dictionary.")
    value = float(metrics[criterion])
    return -value if criterion == "loss" else value


def select_best_checkpoint(
    candidates: Sequence[dict[str, Any]], criterion: str = "worst_auc"
) -> dict[str, Any]:
    """Select the best validation checkpoint using a MEDFAIR selection criterion.

    Args:
        candidates: Non-empty sequence of checkpoint metric dictionaries.
        criterion: MEDFAIR model-selection criterion (``"worst_auc"``,
            ``"overall_auc"``, ``"equalized_odds"``, or ``"loss"``).

    Returns:
        The dictionary from ``candidates`` with the highest selection score.

    Examples:
        >>> from pyhealth.metrics.medfair import select_best_checkpoint
        >>> ckpts = [
        ...     {"epoch": 1, "overall_auc": 0.85, "worst_auc": 0.70},
        ...     {"epoch": 2, "overall_auc": 0.83, "worst_auc": 0.79},
        ... ]
        >>> select_best_checkpoint(ckpts, criterion="worst_auc")["epoch"]
        2
    """
    if not candidates:
        raise ValueError("candidates must be a non-empty sequence.")
    scored = [
        (medfair_model_selection_score(c, criterion=criterion), idx, c)
        for idx, c in enumerate(candidates)
    ]
    valid = [item for item in scored if not np.isnan(item[0])]
    if not valid:
        raise ValueError(
            f"All candidates have NaN score for criterion {criterion!r}."
        )
    return max(valid, key=lambda item: (item[0], -item[1]))[2]
