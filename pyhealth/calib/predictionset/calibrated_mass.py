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

__all__ = ["CALIBRATORS", "CalibratedMassSet"]

CALIBRATORS = ("none", "temperature", "histogram", "dirichlet")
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
            or ``"dirichlet"``; see the module description.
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
        if getattr(model, "mode", None) != "multiclass":
            raise NotImplementedError("CalibratedMassSet supports multiclass models; binary models need the two-class view of #1455")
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
        else:
            self._apply, self.fit_info = _fit_dirichlet(probs, labels, self.dirichlet_c)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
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
