"""Calibrated-mass prediction sets: the non-conformal reference for classification.

A well-calibrated classifier already says how likely each class is, so a set that
holds the most probable classes until their calibrated probabilities add up to
``1 - alpha`` should cover the label about ``1 - alpha`` of the time. This is
the obvious alternative to conformal prediction: recalibrate the probabilities
(or not), then threshold the cumulative mass. It has *no* distribution-free
guarantee, because the recalibrated probabilities are only as good as the
recalibration, so its coverage can fall short when the model is miscalibrated
in a way the recalibrator cannot repair, under shift, or in a rare class.
Comparing it with the conformal methods shows what the guarantee buys.

The set for one example, with calibrated probabilities ``q`` sorted from the
largest, keeps classes up to and including the first one where the running sum
reaches ``1 - alpha``. It is never empty and always holds the top class.

Calibrators (all fitted on the calibration split, working on the model's
predicted probabilities; ``y_prob`` and its logarithm are interchangeable for
the softmax-based ones, so no logits are needed):

* ``"none"``: use the model's probabilities as they are.
* ``"temperature"``: one temperature ``T`` for the whole model, chosen to
  minimise the negative log-likelihood of ``softmax(log p / T)``
  (Guo, Pleiss, Sun, Weinberger, "On calibration of modern neural networks",
  ICML 2017).
* ``"histogram"``: per class, equal-mass bins on the predicted probability,
  each replaced by the observed frequency of that class in the bin, then rows
  renormalised to sum to one (Zadrozny and Elkan, "Obtaining calibrated
  probability estimates from decision trees and naive Bayesian classifiers",
  ICML 2001; one-vs-rest with normalisation as in Zadrozny and Elkan 2002).
* ``"venn_abers"``: binary only. The inductive Venn-Abers predictor (Vovk, Petej and Fedorova, "Large-scale probabilistic prediction with and
  without validity guarantees", NeurIPS 2015, arXiv:1511.00213, Section 2): for a test score ``s`` an isotonic calibrator is fitted to the
  calibration scores together with ``(s, 0)`` and then with ``(s, 1)``, giving the pair ``(p0, p1)`` at ``s``. All pairs are precomputed once
  from the calibration scores with the paper's Algorithms 1-4, so a test row costs a binary search. The pair is merged into one probability by
  the minimax rule for log loss, ``p = p1 / (1 - p0 + p1)`` (Vovk and Petej, "Venn-Abers predictors", UAI 2014, Eq. 10); the merged
  probability carries no validity guarantee of its own.
* ``"dirichlet"``: multinomial logistic regression on ``log p`` with an L2
  penalty, i.e. matrix scaling, the Dirichlet calibration family of Kull,
  Perello-Nieto, Kangsepp, Silva Filho, Song, Flach, "Beyond temperature
  scaling: obtaining well-calibrated multiclass probabilities with Dirichlet
  calibration", NeurIPS 2019 (a plain ridge penalty, not the off-diagonal
  penalty of the paper).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset

__all__ = ["CALIBRATORS", "CalibratedMassSet", "venn_abers_pair"]

CALIBRATORS = ("none", "temperature", "histogram", "dirichlet", "venn_abers")
_FLOOR = 1e-12


def _log(probs: np.ndarray) -> np.ndarray:
    return np.log(np.clip(probs, _FLOOR, 1.0))


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def _fit_temperature(probs: np.ndarray, labels: np.ndarray):
    logits = _log(probs)
    rows = np.arange(len(labels))

    def nll(log_t: float) -> float:
        out = _softmax(logits / np.exp(log_t))
        return float(-np.log(np.clip(out[rows, labels], _FLOOR, 1.0)).mean())

    best = minimize_scalar(nll, bounds=(-4.0, 4.0), method="bounded")
    temperature = float(np.exp(best.x))
    return (lambda p: _softmax(_log(p) / temperature)), {"temperature": temperature}


def _fit_histogram(probs: np.ndarray, labels: np.ndarray, n_bins: int):
    _, k = probs.shape
    edges, values = [], []
    for c in range(k):
        column = probs[:, c]
        cuts = np.unique(np.quantile(column, np.linspace(0, 1, n_bins + 1)[1:-1]))
        bin_of = np.searchsorted(cuts, column, side="right")
        hit = (labels == c).astype(float)
        means = np.full(len(cuts) + 1, hit.mean())
        for b in range(len(cuts) + 1):
            mask = bin_of == b
            if mask.any():
                means[b] = hit[mask].mean()
        edges.append(cuts)
        values.append(means)

    def apply(p: np.ndarray) -> np.ndarray:
        out = np.empty_like(p, dtype=float)
        for c in range(k):
            out[:, c] = values[c][np.searchsorted(edges[c], p[:, c], side="right")]
        total = out.sum(axis=1, keepdims=True)
        uniform = np.full_like(out, 1.0 / k)
        return np.where(total > 0, out / np.where(total > 0, total, 1.0), uniform)

    return apply, {"bins": [len(v) for v in values]}


def _turn(a, b, c) -> int:
    """Cross product of ``b - a`` and ``c - b`` for integer points: negative for a right turn."""
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])


def _venn_abers_tables(scores: np.ndarray, labels: np.ndarray):
    """The distinct calibration scores and every possible ``p0`` and ``p1`` (Vovk, Petej and Fedorova 2015, Algorithms 1-4).

    Returns ``(distinct, p0, p1)`` with ``p0`` and ``p1`` of length ``len(distinct) + 1``: at score ``s`` the pair is
    ``p0[searchsorted(distinct, s, "right")]``, ``p1[searchsorted(distinct, s, "left")]``. All points are integers, so the
    turn tests are exact.
    """
    distinct, inverse = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
    k = len(distinct)
    weights = np.bincount(inverse, minlength=k)
    positives = np.bincount(inverse, weights=np.asarray(labels, dtype=np.float64), minlength=k)
    # cumulative sum diagram, tied scores pooled into one corner
    points = list(zip([0] + np.cumsum(weights).tolist(), [0] + np.cumsum(positives).astype(np.int64).tolist()))

    # p1: corners of the minorant with the extra point (-1, -1) in front (Algorithm 1), then slide it rightwards (Algorithm 2)
    stack = [(-1, -1), points[0]]
    for point in points[1:]:
        while len(stack) > 1 and _turn(stack[-2], stack[-1], point) <= 0:
            stack.pop()
        stack.append(point)
    stack.reverse()
    p1 = np.ones(k + 1)
    moved = (-1, -1)
    for i in range(1, k + 1):
        top, following = stack[-1], stack[-2]
        p1[i - 1] = (following[1] - top[1]) / (following[0] - top[0])
        moved = (moved[0] + points[i][0] - points[i - 1][0], moved[1] + points[i][1] - points[i - 1][1])
        if (following[0] - top[0]) * (moved[1] - top[1]) - (following[1] - top[1]) * (moved[0] - top[0]) >= 0:
            continue
        stack.pop()
        while len(stack) > 1 and _turn(moved, stack[-1], stack[-2]) <= 0:
            stack.pop()
        stack.append(moved)

    # p0: the mirror image, with the extra (label 0) point one step to the right of the last corner (Algorithms 3 and 4)
    end = (points[k][0] + 1, points[k][1])
    stack = [end, points[k]]
    for point in reversed(points[:k]):
        while len(stack) > 1 and _turn(stack[-2], stack[-1], point) >= 0:
            stack.pop()
        stack.append(point)
    stack.reverse()
    p0 = np.zeros(k + 1)
    moved = end
    for i in range(k, 0, -1):
        top, following = stack[-1], stack[-2]
        p0[i] = (top[1] - following[1]) / (top[0] - following[0])
        moved = (points[i - 1][0] + moved[0] - points[i][0], points[i - 1][1] + moved[1] - points[i][1])
        if (top[0] - following[0]) * (moved[1] - following[1]) - (top[1] - following[1]) * (moved[0] - following[0]) >= 0:
            continue
        stack.pop()
        while len(stack) > 1 and _turn(moved, stack[-1], stack[-2]) >= 0:
            stack.pop()
        stack.append(moved)
    return distinct, p0, p1


def _venn_abers_lookup(tables, scores: np.ndarray):
    distinct, p0, p1 = tables
    return p0[np.searchsorted(distinct, scores, side="right")], p1[np.searchsorted(distinct, scores, side="left")]


def venn_abers_pair(scores: np.ndarray, labels: np.ndarray, score: float) -> tuple[float, float]:
    """``(p0, p1)`` of the inductive Venn-Abers predictor at one score (Vovk, Petej and Fedorova 2015).

    Examples:
        >>> venn_abers_pair(np.array([0.1, 0.4, 0.6, 0.9]), np.array([0, 0, 1, 1]), 0.5)
        (0.0, 1.0)
        >>> p0, p1 = venn_abers_pair(np.array([0.1, 0.4, 0.6, 0.9]), np.array([0, 0, 1, 1]), 0.65)
        >>> round(p0, 3), p1
        (0.5, 1.0)
    """
    p0, p1 = _venn_abers_lookup(_venn_abers_tables(scores, labels), np.float64(score))
    return float(p0), float(p1)


def _fit_venn_abers(probs: np.ndarray, labels: np.ndarray):
    if probs.shape[1] != 2:
        raise ValueError("Venn-Abers calibration here is binary only")
    scores = np.asarray(probs[:, 1], dtype=np.float64)
    truth = np.asarray(labels).reshape(-1).astype(int)
    if len(scores) < 2:
        raise ValueError("Venn-Abers calibration needs at least two calibration rows")
    tables = _venn_abers_tables(scores, truth)

    def apply(p: np.ndarray) -> np.ndarray:
        p0, p1 = _venn_abers_lookup(tables, np.asarray(p[:, 1], dtype=np.float64))
        merged = p1 / (1.0 - p0 + p1)
        return np.stack([1.0 - merged, merged], axis=1)

    return apply, {"n_calibration": len(scores), "base_rate": float(truth.mean())}


def _fit_dirichlet(probs: np.ndarray, labels: np.ndarray, c: float):
    from sklearn.linear_model import LogisticRegression

    present = np.unique(labels)
    if len(present) < 2:
        raise ValueError(
            "dirichlet calibration needs at least two classes in the calibration split"
        )
    k = probs.shape[1]
    model = LogisticRegression(C=c, max_iter=2000).fit(_log(probs), labels)

    def apply(p: np.ndarray) -> np.ndarray:
        found = model.predict_proba(_log(p))
        out = np.zeros((len(p), k))
        out[:, model.classes_] = found     # a class never seen in calibration gets zero mass
        return out

    return apply, {"classes_seen": len(present)}


class CalibratedMassSet(SetPredictor):
    """Keep the classes whose calibrated probabilities add up to ``1 - alpha``.

    Not a conformal method and without a coverage guarantee: the coverage is
    only as good as the probabilities. Use it as the reference that shows what
    conformal calibration adds.

    Args:
        model: A trained binary or multiclass classifier with ``y_prob``.
        alpha: Target miscoverage in (0, 1). A single number: the rule has no
            class-conditional form.
        calibrator: ``"none"``, ``"temperature"`` (default), ``"histogram"``,
            ``"dirichlet"`` or ``"venn_abers"`` (binary only); see the module description.
        n_bins: Equal-mass bins per class for ``"histogram"``. Default 15.
        dirichlet_c: Inverse L2 strength for ``"dirichlet"``. Default 1.0.
        debug: Process fewer calibration batches (testing only).

    Examples:
        >>> predictor = CalibratedMassSet(model, alpha=0.1, calibrator="temperature")  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset)  # doctest: +SKIP
        >>> predictor.fit_info  # doctest: +SKIP
        {'temperature': 1.8}
    """

    def __init__(
        self,
        model,
        alpha: float = 0.1,
        calibrator: str = "temperature",
        n_bins: int = 15,
        dirichlet_c: float = 1.0,
        debug: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if self.model.mode != "multiclass":
            raise NotImplementedError(
                "CalibratedMassSet only supports binary and multiclass classification"
            )
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError("alpha must be a single number (no class-conditional form)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if calibrator not in CALIBRATORS:
            raise ValueError(f"calibrator must be one of {CALIBRATORS}, got {calibrator!r}")
        if int(n_bins) < 2:
            raise ValueError("n_bins must be at least 2")
        if float(dirichlet_c) <= 0:
            raise ValueError("dirichlet_c must be positive")
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.alpha = float(alpha)
        self.calibrator = calibrator
        self.n_bins = int(n_bins)
        self.dirichlet_c = float(dirichlet_c)
        self.debug = debug
        self.device = getattr(model, "device", torch.device("cpu"))
        self._apply = None
        self.fit_info: dict = {}

    def calibrate(self, cal_dataset) -> None:
        """Fit the chosen calibrator on the calibration split."""
        data = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
        )
        probs = np.asarray(data["y_prob"], dtype=float)
        labels = np.asarray(data["y_true"]).reshape(-1).astype(int)
        if self.calibrator == "none":
            self._apply, self.fit_info = (lambda p: np.asarray(p, dtype=float)), {}
        elif self.calibrator == "temperature":
            self._apply, self.fit_info = _fit_temperature(probs, labels)
        elif self.calibrator == "histogram":
            self._apply, self.fit_info = _fit_histogram(probs, labels, self.n_bins)
        elif self.calibrator == "venn_abers":
            self._apply, self.fit_info = _fit_venn_abers(probs, labels)
        else:
            self._apply, self.fit_info = _fit_dirichlet(probs, labels, self.dirichlet_c)

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        if self._apply is None:
            raise RuntimeError(
                "Model must be calibrated before inference. Call calibrate() first."
            )
        pred = self.model(**kwargs)
        probs = pred["y_prob"].detach().cpu().numpy().astype(float)
        mass = self._apply(probs)
        order = np.argsort(-mass, axis=1, kind="stable")
        ranked = np.take_along_axis(mass, order, axis=1)
        # keep a class while the mass above it is still below 1 - alpha
        keep_sorted = (np.cumsum(ranked, axis=1) - ranked) < (1.0 - self.alpha)
        keep = np.zeros_like(keep_sorted)
        np.put_along_axis(keep, order, keep_sorted, axis=1)
        pred["y_predset"] = torch.as_tensor(keep, device=pred["y_prob"].device)
        return pred
