"""Conformal outlier detection: p-values for "is this point an outlier?" with false discovery rate control.

Given a score that is larger for stranger points, fitted without the calibration or test data, and a calibration
set of inliers, the conformal p-value of a test point is the share of calibration scores at least as extreme as
its own, with the +1 that makes it valid in finite samples. Testing many new points at once then needs a
multiplicity correction; Benjamini-Hochberg on these p-values controls the false discovery rate, even though the
p-values are dependent through the shared calibration set.

Paper:

    Bates, Stephen, Emmanuel Candes, Lihua Lei, Yaniv Romano, and Matteo Sesia. "Testing for Outliers with
    Conformal p-Values." Annals of Statistics 51(1), 2023. https://arxiv.org/abs/2104.08279
    (Eq. 3 for the p-value, Theorem 2 and Corollary 1 for the dependence and the FDR bound of Benjamini-Hochberg.)

The paper scores with ``s(x)`` small for outliers; here scores are large for outliers, so the p-value counts calibration
scores ``>=`` the test score. Bonferroni (``p <= alpha / m``) and the per-point rule (``p <= alpha``, no
correction) are included as references: the first is conservative, the second controls the error of one test only
and not the share of false discoveries among many.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "PROCEDURES",
    "benjamini_hochberg",
    "bonferroni",
    "conformal_pvalues",
    "pointwise",
    "reject",
]

PROCEDURES = ("bh", "bonferroni", "pointwise")


def conformal_pvalues(calibration_scores, test_scores):
    """Conformal p-values of test points against inlier calibration scores (Eq. 3 of Bates et al.).

    ``p = (1 + #{i : calibration_i >= test}) / (n + 1)`` with scores large for outliers.

    Examples:
        >>> conformal_pvalues([0.1, 0.5, 0.9], [0.0, 0.5, 1.0]).tolist()
        [1.0, 0.75, 0.25]
    """
    calibration = np.sort(np.asarray(calibration_scores, dtype=np.float64).reshape(-1))
    if calibration.size == 0:
        raise ValueError("calibration scores are empty")
    test = np.asarray(test_scores, dtype=np.float64).reshape(-1)
    if np.isnan(calibration).any() or np.isnan(test).any():
        raise ValueError("outlier scores contain NaN; check the model outputs")
    at_least = calibration.size - np.searchsorted(calibration, test, side="left")
    return (1.0 + at_least) / (calibration.size + 1.0)


def benjamini_hochberg(pvalues, alpha):
    """Boolean rejections of the Benjamini-Hochberg step-up procedure at level ``alpha``.

    Rejects every hypothesis with ``p <= alpha * R / m`` where ``R`` is the largest ``r`` with at least ``r``
    p-values at or below ``alpha * r / m``.

    Examples:
        >>> benjamini_hochberg([0.001, 0.2, 0.012, 0.9], 0.05).tolist()
        [True, False, True, False]
    """
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.sort(p)
    passing = np.nonzero(order <= alpha * np.arange(1, m + 1) / m)[0]
    if passing.size == 0:
        return np.zeros(m, dtype=bool)
    return p <= order[passing[-1]]


def bonferroni(pvalues, alpha):
    """Reject where ``p <= alpha / m``: controls the chance of any false discovery.

    Examples:
        >>> bonferroni([0.001, 0.02, 0.9], 0.05).tolist()
        [True, False, False]
    """
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    return p <= alpha / max(p.size, 1)


def pointwise(pvalues, alpha):
    """Reject where ``p <= alpha``, with no multiplicity correction.

    Examples:
        >>> pointwise([0.001, 0.02, 0.9], 0.05).tolist()
        [True, True, False]
    """
    return np.asarray(pvalues, dtype=np.float64).reshape(-1) <= alpha


def reject(pvalues, alpha, procedure="bh"):
    """Apply a named procedure ("bh", "bonferroni" or "pointwise").

    Examples:
        >>> reject([0.001, 0.02, 0.9], 0.05, "pointwise").tolist()
        [True, True, False]
    """
    if procedure not in PROCEDURES:
        raise ValueError(f"procedure must be one of {PROCEDURES}, got {procedure!r}")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return {"bh": benjamini_hochberg, "bonferroni": bonferroni, "pointwise": pointwise}[procedure](
        pvalues, alpha
    )
