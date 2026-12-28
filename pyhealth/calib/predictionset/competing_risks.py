"""Conformal prediction sets for the cause of the first event at a fixed horizon under right censoring.

Paper: Yang and Zhao, "Conformal prediction of the cause of failure under censoring" (arXiv 2610.08602, 2026).

The label is the horizon label ``Y = epsilon`` if the first event (of cause ``epsilon`` in ``1..K``) happens by the horizon ``t*`` and ``Y = 0`` otherwise. A
subject censored before ``min(T, t*)`` has an unknown label; the others are *label-complete*. The score of a label is ``1 - pi_l(x)`` for the model's probability
``pi_l`` at the horizon, and the set at threshold ``q`` is ``{l : pi_l(x) >= 1 - q}``.

``weighted=True`` is the paper's weighted procedure: the label-complete calibration subjects are weighted by ``1 / G_hat(m)`` (``m = min(T_tilde, t*)``,
``G_hat`` the Kaplan-Meier curve of the censoring distribution on the training split, floored at ``g_min`` before inversion), and the test subject's unknown weight is
replaced by the dominating atom ``A = 1 / max(G_hat(t*), g_min)`` at ``+inf``: ``q_hat = inf{q : sum_i p_i 1{V_i <= q} >= 1 - alpha}`` with
``p_i = w_i / (sum_j w_j + A)``. ``weighted=False`` is the paper's unweighted comparison, split conformal prediction on the label-complete subjects (every weight and the
atom 1), which carries no guarantee for the full population. The coverage floor ``1 - alpha - Delta_w`` of the paper's Theorem 1 needs censoring independent of the
outcome given the covariates, positivity ``G(t* | x) >= g_min``, and a model and censoring curve fitted on data independent of calibration; the Kaplan-Meier curve is
the paper's marginal version (its Corollary 1, censoring independent of the covariates too).
"""

from __future__ import annotations

import numpy as np
import torch

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset

__all__ = ["CauseSetConformal", "censoring_survival", "horizon_labels", "weighted_score_quantile"]


def censoring_survival(durations, censored, query) -> np.ndarray:
    """Kaplan-Meier estimate of ``P(C >= u)`` (closed inequality) at the times ``query``: the product over censoring times strictly before ``u``.

    ``censored`` marks the subjects whose observed time is a censoring time (the others have an event, which censors the censoring time at that point).

    Examples:
        >>> censoring_survival([1.0, 2.0, 3.0, 4.0], [True, False, True, False], [0.5, 1.0, 1.5, 3.0, 9.0]).tolist()
        [1.0, 1.0, 0.75, 0.75, 0.375]
    """
    durations = np.asarray(durations, dtype=float).reshape(-1)
    censored = np.asarray(censored, dtype=bool).reshape(-1)
    times, index, counts = np.unique(durations, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(counts[::-1])[::-1]
    censorings = np.bincount(index, weights=censored.astype(float), minlength=times.size)
    survival = np.concatenate([[1.0], np.cumprod(1.0 - censorings / at_risk)])
    return survival[np.searchsorted(times, np.asarray(query, dtype=float), side="left")]


def horizon_labels(duration, event, horizon: float):
    """``(Y, complete, m)``: the horizon label, whether it is known, and ``m = min(duration, horizon)``.

    ``event`` is 0 for a censored subject and the cause ``1..K`` of the first event otherwise. A subject with an event by the horizon has that cause as its label, one with
    an event after it or censored at or after it is event-free (label 0), and one censored before the horizon is not label-complete (its label entry is 0 and meaningless).

    Examples:
        >>> y, ok, m = horizon_labels([1.0, 5.0, 2.0, 9.0], [2, 1, 0, 0], horizon=4.0)
        >>> y.tolist(), ok.tolist(), m.tolist()
        ([2, 0, 0, 0], [True, True, False, True], [1.0, 4.0, 2.0, 4.0])
    """
    duration = np.asarray(duration, dtype=float).reshape(-1)
    event = np.asarray(event).reshape(-1).astype(int)
    happened = (event > 0) & (duration <= horizon)
    complete = (event > 0) | (duration >= horizon)
    labels = np.where(happened, event, 0)
    return labels, complete, np.minimum(duration, horizon)


def weighted_score_quantile(scores, weights, atom: float, alpha: float) -> float:
    """``inf{q : sum_i p_i 1{V_i <= q} >= 1 - alpha}`` with ``p_i = w_i / (sum_j w_j + atom)``; ``inf`` when the mass at the scores stays below ``1 - alpha``.

    Examples:
        >>> weighted_score_quantile([0.1, 0.4, 0.7, 0.9], [1, 1, 1, 1], atom=1.0, alpha=0.4)
        0.7
        >>> weighted_score_quantile([0.1, 0.4, 0.7, 0.9], [1, 1, 1, 1], atom=1.0, alpha=0.1)
        inf
        >>> weighted_score_quantile([0.1, 0.4, 0.7, 0.9], [1, 1, 2, 4], atom=2.0, alpha=0.5)
        0.9
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if scores.shape != weights.shape or scores.size == 0:
        raise ValueError("scores and weights must be nonempty and of the same length")
    if (weights < 0).any() or not np.isfinite(weights).all() or atom < 0:
        raise ValueError("weights and the atom must be finite and nonnegative")
    order = np.argsort(scores, kind="stable")
    mass = np.cumsum(weights[order]) / (weights.sum() + atom)
    first = int(np.searchsorted(mass, 1.0 - alpha - 1e-12, side="left"))
    return float("inf") if first >= len(scores) else float(scores[order][first])


class CauseSetConformal(SetPredictor):
    """Prediction sets over the causes ``{0 (event-free), 1, ..., K}`` at a fixed horizon (the procedure is described at the top of this file).

    Args:
        model: A competing-risks model (:class:`~pyhealth.models.MultinomialHazardCR`, :class:`~pyhealth.models.DeepHitCR` or
            :class:`~pyhealth.models.NeuralFineGrayCR`) whose ``y_prob`` holds ``[P(event-free),
            P(cause 1), ..., P(cause K)]`` at its ``horizon``, with ``y_true`` of ``(duration, event)``.
        alpha: Miscoverage level in ``(0, 1)``.
        weighted: The paper's weighted procedure (default) or its unweighted comparison on the label-complete subjects.
        g_min: Floor of the censoring survival before inversion, in ``(0, 1]`` (the paper uses 0.05).

    ``y_set`` of the forward output is the boolean membership matrix ``[batch, K + 1]``.

    Examples:
        >>> predictor = CauseSetConformal(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset, train_dataset)  # doctest: +SKIP
        >>> predictor(**batch)["y_set"]  # doctest: +SKIP
    """

    def __init__(self, model: torch.nn.Module, alpha: float = 0.1, weighted: bool = True, g_min: float = 0.05, debug: bool = False, **kwargs):
        super().__init__(model, **kwargs)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        if not 0.0 < float(g_min) <= 1.0:
            raise ValueError("g_min must be in (0, 1]")
        horizon = getattr(model, "horizon", None)
        if horizon is None or not float(horizon) > 0:
            raise ValueError("the model needs a positive `horizon` attribute (a competing-risks model)")
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.alpha, self.weighted, self.g_min, self.horizon, self.debug = float(alpha), bool(weighted), float(g_min), float(horizon), debug
        self.q_hat: float | None = None
        self.num_complete: int | None = None

    def _collect(self, dataset):
        data = prepare_numpy_dataset(self.model, dataset, ["y_prob", "y_true"], debug=self.debug)
        prob, truth = np.asarray(data["y_prob"], dtype=float), np.asarray(data["y_true"], dtype=float)
        if truth.ndim != 2 or truth.shape[1] != 2 or len(truth) == 0:
            raise ValueError("y_true must hold (duration, event) per sample")
        if not np.isfinite(truth).all() or (truth[:, 0] < 0).any() or (truth[:, 1] != np.round(truth[:, 1])).any() or not ((truth[:, 1] >= 0) & (truth[:, 1] < prob.shape[1])).all():
            raise ValueError("durations must be finite and nonnegative, events 0 or a cause below the number of outcomes")
        return prob, truth[:, 0], truth[:, 1].astype(int)

    def calibrate(self, cal_dataset, train_dataset=None):
        """Threshold from the label-complete calibration subjects.

        Args:
            cal_dataset: Right-censored data not used to train the model.
            train_dataset: The data the censoring curve is fitted on (the model's training split, as the paper requires independence from calibration); needed for the
                weighted procedure.
        """
        prob, duration, event = self._collect(cal_dataset)
        labels, complete, m = horizon_labels(duration, event, self.horizon)
        if not complete.any():
            self.q_hat, self.num_complete = float("inf"), 0
            return
        scores = 1.0 - prob[np.arange(len(labels)), labels]
        if self.weighted:
            if train_dataset is None:
                raise ValueError("the weighted procedure needs train_dataset for the censoring curve")
            _, train_duration, train_event = self._collect(train_dataset)
            curve = lambda u: np.maximum(censoring_survival(train_duration, train_event == 0, u), self.g_min)
            weights, atom = 1.0 / curve(m[complete]), float(1.0 / curve(np.array([self.horizon]))[0])
        else:
            weights, atom = np.ones(int(complete.sum())), 1.0
        self.q_hat = weighted_score_quantile(scores[complete], weights, atom, self.alpha)
        self.num_complete = int(complete.sum())

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """The model's outputs with ``y_set`` added: label ``l`` is in the set when ``1 - pi_l <= q_hat``."""
        if self.q_hat is None:
            raise RuntimeError(f"{type(self).__name__} must be calibrated before forward")
        pred = self.model(**kwargs)
        pred["y_set"] = (1.0 - pred["y_prob"]) <= self.q_hat
        return pred
