"""A conformal outlier detector: a fitted outlier score, inlier calibration scores, and a multiple-testing rule."""

from __future__ import annotations

import numpy as np

from pyhealth.calib.outlier.conformal import PROCEDURES, conformal_pvalues, reject
from pyhealth.calib.outlier.scores import make_scorer

__all__ = ["ConformalOutlierDetector"]


class ConformalOutlierDetector:
    """Flag the test points that are outliers, controlling the false discovery rate.

    Fit the score on the training outputs, calibrate on outputs of inliers only, then
    :meth:`detect` returns conformal p-values (Bates et al. 2023, Eq. 3) and the rejections of the chosen procedure.

    Args:
        alpha: Target level in (0, 1): the false discovery rate for ``"bh"``, the family-wise error rate for
            ``"bonferroni"`` and the per-point error for ``"pointwise"``.
        score: ``"msp"``, ``"entropy"``, ``"energy"``, ``"mahalanobis"`` or ``"knn"``; see
            :mod:`pyhealth.calib.outlier.scores`.
        procedure: ``"bh"`` (Benjamini-Hochberg, default), ``"bonferroni"`` or ``"pointwise"``.
        score_params: Extra arguments of the score (for example ``{"k": 20}`` for ``"knn"``).

    Examples:
        >>> det = ConformalOutlierDetector(alpha=0.1, score="msp")
        >>> det = det.fit({}).calibrate({"y_prob": np.tile([[0.9, 0.05, 0.05]], (99, 1))})
        >>> out = det.detect({"y_prob": np.array([[0.98, 0.01, 0.01], [0.4, 0.3, 0.3]])})
        >>> out["p_value"].tolist(), out["rejected"].tolist()
        ([1.0, 0.01], [False, True])
    """

    def __init__(self, alpha: float = 0.1, score: str = "msp", procedure: str = "bh", score_params=None):
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if procedure not in PROCEDURES:
            raise ValueError(f"procedure must be one of {PROCEDURES}, got {procedure!r}")
        self.alpha = float(alpha)
        self.procedure = procedure
        self.scorer = make_scorer(score, **(score_params or {}))
        self.calibration_scores = None

    @property
    def needs(self):
        """Model outputs the score reads from calibration and test points."""
        return self.scorer.needs

    @property
    def needs_train(self):
        """Model outputs the score is fitted on (empty if it needs no fitting)."""
        return self.scorer.needs_train

    def fit(self, train):
        """Fit the score on the training outputs (a dict of arrays).

        Calibration scores from before belong to the previous fit, so they are discarded: calibrate again.
        """
        self.calibration_scores = None
        self.scorer.fit(train)
        return self

    def calibrate(self, calibration):
        """Store the scores of the inlier calibration points."""
        scores = self.scorer.score(calibration)
        if len(scores) == 0:
            raise ValueError("calibration outputs are empty")
        if np.isnan(scores).any():
            raise ValueError("calibration scores contain NaN")
        self.calibration_scores = np.sort(scores)
        return self

    def detect(self, test):
        """Outlier scores, conformal p-values and the rejections for the test points."""
        if self.calibration_scores is None:
            raise RuntimeError("ConformalOutlierDetector must be calibrated before detect")
        scores = self.scorer.score(test)
        p = conformal_pvalues(self.calibration_scores, scores)
        return {"score": scores, "p_value": p, "rejected": reject(p, self.alpha, self.procedure)}
