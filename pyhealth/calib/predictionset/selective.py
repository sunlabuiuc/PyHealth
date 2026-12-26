"""Selective classification with a distribution-free guarantee on the error among accepted predictions.

Learn then Test (Angelopoulos, Bates, Candes, Jordan and Lei, https://arxiv.org/abs/2110.01052), Section 3.2: the prediction is the top class when its
probability exceeds ``lambda`` and the empty set (abstention) otherwise; the risk is the error among the accepted predictions,
``P(top class != Y | accepted)``. Thresholds are tested from the largest one down by fixed sequence testing (Algorithm 1 with one start) with the exact
binomial tail p-value of the Hoeffding-Bentkus bound (the paper's Proposition 1 without the factor ``e``, as it states for a binary loss), stopping at the
first threshold that is not certified; the smallest certified one is used. With probability at least ``1 - delta`` over the calibration data the selective
error of the chosen threshold is at most ``alpha``. As in the paper, thresholds that accept fewer than 25 calibration points are left out.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import binom

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset

__all__ = ["SelectiveLTT", "select_threshold"]


def select_threshold(confidence: np.ndarray, wrong: np.ndarray, alpha: float, delta: float, grid: np.ndarray, min_accepted: int = 25):
    """The smallest threshold of ``grid`` certified by fixed sequence testing, as ``(threshold, accepted, errors)``; ``threshold`` is ``None`` when none is.

    Examples:
        >>> conf = np.array([0.9] * 30)
        >>> select_threshold(conf, np.zeros(30, dtype=bool), alpha=0.1, delta=0.1, grid=np.array([0.0, 0.5, 0.8]))
        (0.0, 30, 0)
        >>> select_threshold(conf, np.ones(30, dtype=bool), alpha=0.1, delta=0.1, grid=np.array([0.0, 0.5, 0.8]))
        (None, 0, 0)
    """
    order = np.argsort(confidence, kind="stable")
    ascending = confidence[order]
    # errors among the points above each threshold, from cumulative sums over the points sorted by confidence
    tail_errors = np.concatenate([np.cumsum(wrong[order][::-1])[::-1], [0]])        # tail_errors[i]: errors among the points from index i up
    chosen = None
    for value in sorted(grid, reverse=True):                                         # the most selective threshold first
        first = int(np.searchsorted(ascending, value, side="right"))                # points with confidence > value are ascending[first:]
        n = len(ascending) - first
        if n < min_accepted:
            continue                                                                 # clipped, as in the paper
        errors = int(tail_errors[first])
        if binom.cdf(errors, n, alpha) <= delta:                                     # exact binomial tail of the selective error
            chosen = (float(value), n, errors)
        else:
            break                                                                    # the first failure ends the sequence
    return chosen if chosen is not None else (None, 0, 0)


class SelectiveLTT(SetPredictor):
    """Selective classification with Learn then Test risk control (see the module description).

    The set is the top class when its probability exceeds the chosen threshold, and empty otherwise; ``empty_rate`` is the abstention rate and
    ``singleton_accuracy`` the selective accuracy. If no threshold can be certified the predictor abstains on everything.

    Args:
        model: A trained binary or multiclass classifier.
        alpha: Target error among accepted predictions, in (0, 1).
        delta: Probability that the guarantee fails, in (0, 1); 0.1 as in the paper's examples.
        n_grid: Thresholds ``0, 1/(n_grid - 1), ..., 1`` (1001, a step of 0.001, as in the paper).
        min_accepted: Thresholds accepting fewer calibration points are left out (25, as in the paper).

    Examples:
        >>> from pyhealth.calib.predictionset import SelectiveLTT
        >>> SelectiveLTT.__mro__[1].__name__
        'SetPredictor'
    """

    def __init__(self, model, alpha: float = 0.1, delta: float = 0.1, n_grid: int = 1001, min_accepted: int = 25, debug: bool = False, **kwargs) -> None:
        super().__init__(model, **kwargs)
        if self.model.mode != "multiclass":
            raise NotImplementedError("SelectiveLTT supports binary and multiclass classification")
        if isinstance(alpha, np.ndarray) and alpha.ndim == 0:
            alpha = alpha.item()
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be a number in (0, 1)")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not 0.0 < float(delta) < 1.0:
            raise ValueError("delta must be a number in (0, 1)")
        if int(n_grid) < 2 or int(min_accepted) < 1:
            raise ValueError("n_grid must be at least 2 and min_accepted at least 1")
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.alpha, self.delta, self.n_grid, self.min_accepted = float(alpha), float(delta), int(n_grid), int(min_accepted)
        self.debug = debug
        self.device = getattr(model, "device", torch.device("cpu"))
        self.threshold = None
        self._calibrated = False
        self.fit_info: dict = {}

    def calibrate(self, cal_dataset) -> None:
        """Choose the threshold on the calibration split."""
        data = prepare_numpy_dataset(self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug)
        probs = np.asarray(data["y_prob"], dtype=np.float64)
        if probs.ndim == 1 or probs.shape[1] == 1:
            probs = np.stack([1.0 - probs.reshape(-1), probs.reshape(-1)], axis=1)
        labels = np.asarray(data["y_true"]).reshape(-1).astype(int)
        confidence, predicted = probs.max(axis=1), probs.argmax(axis=1)
        grid = np.linspace(0.0, 1.0, self.n_grid)
        threshold, accepted, errors = select_threshold(confidence, predicted != labels, self.alpha, self.delta, grid, self.min_accepted)
        self.threshold = math.inf if threshold is None else threshold
        self._calibrated = True
        self.fit_info = {"threshold": self.threshold, "n_accepted_calibration": accepted,
                         "calibration_selective_error": (errors / accepted) if accepted else float("nan")}

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        if not self._calibrated:
            raise RuntimeError("Model must be calibrated before inference. Call calibrate() first.")
        pred = self.model(**kwargs)
        probs = pred["y_prob"].detach().cpu().numpy().astype(np.float64)
        confidence, top = probs.max(axis=1), probs.argmax(axis=1)
        keep = np.zeros(probs.shape, dtype=bool)
        accept = confidence > self.threshold
        keep[np.arange(len(probs))[accept], top[accept]] = True
        pred["y_predset"] = torch.as_tensor(keep, device=pred["y_prob"].device)
        return pred
