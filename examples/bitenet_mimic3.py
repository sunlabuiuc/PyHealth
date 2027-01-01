"""Supervised MIMIC-III evaluation for BiteNet (Peng et al., ICDM 2020).

Reference https://github.com/Xueping/BiteNet/blob/f9760e5/utils/evaluation.py
Use complete held-out predictions in the same category order as the labels.
"""

import numpy as np
from sklearn.metrics import auc, precision_recall_curve


def _paired_arrays(y_true, y_prob):
    """Validate a complete evaluation set before any aggregation."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_prob, dtype=float)
    if labels.shape != scores.shape or not labels.size:
        raise ValueError("Labels and predictions must have matching nonempty shapes")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Expected binary labels and finite predictions")
    return labels, scores


def readmission_pr_auc(y_true, y_prob) -> float:
    """Integrate precision over recall by trapezoids, as in metric_pred."""
    labels, scores = _paired_arrays(y_true, y_prob)
    if labels.ndim != 1 and not (labels.ndim == 2 and labels.shape[1] == 1):
        raise ValueError("Expected one readmission prediction per patient")
    if np.unique(labels).size != 2:
        raise ValueError("Readmission evaluation requires both classes")
    precision, recall, _ = precision_recall_curve(labels.ravel(), scores.ravel())
    return float(auc(recall, precision))


def diagnosis_precision_at_k(y_true, y_prob) -> dict[str, float]:
    """Return the paper's precision@k and population SD across patients.

    The authors call this recall_top. Each row is one patient's final visit.
    Ties retain category order, matching heapq.nlargest in BiteNet_mh_DX.py.
    """
    labels, scores = _paired_arrays(y_true, y_prob)
    if labels.ndim != 2:
        raise ValueError("Expected patient-by-category matrices")
    # Count hits as integers so float32 model labels yield double-precision ratios.
    labels = labels.astype(np.int64, copy=False)
    counts = labels.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("Each patient needs at least one true category")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :30]
    hits = np.take_along_axis(labels, order, axis=1).cumsum(axis=1)
    results = {}
    for k in (5, 10, 15, 20, 25, 30):
        values = hits[:, min(k, hits.shape[1]) - 1] / np.minimum(k, counts)
        results[f"precision@{k}"] = float(values.mean())
        results[f"precision@{k}_std"] = float(values.std())
    return results
