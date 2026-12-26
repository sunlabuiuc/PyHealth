"""
Conformalized survival analysis for general right-censored data.

Paper:

    Davidov, Hen, Shai Feldman, Gil Shamai, Ron Kimmel, and Yaniv Romano.
    "Conformalized Survival Analysis for General Right-Censored Data." ICLR 2025.

Candès, Lei and Ren (JRSSB 2023) and Gui, Hore, Ren and Barber need every patient's
censoring time. Here only ``min(T, C)`` and the event indicator ``e = 1{T < C}`` are
observed, as in most clinical data, and the calibration cannot be written as a covariate
shift problem. The three calibrations of :class:`GeneralCensoringCSA` keep a finite-sample
guarantee under the same conditionally independent censoring assumption.
"""

from collections.abc import Sequence

import numpy as np
import torch

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset

from .drcosarc import _grid
from .survival import _percentile_times

__all__ = ["GeneralCensoringCSA"]

CALIBRATIONS = ("naive", "focused", "fused")
_MIN_PROBABILITY = 1e-6  # keeps inverse-probability weights finite
_TOLERANCE = 1e-9


class GeneralCensoringCSA(SetPredictor):
    """Lower prediction bounds for survival times from right-censored data.

    The bound of a patient is the survival model's own ``tau``-quantile of the event
    time, ``q(x; tau)``, with the quantile level ``tau`` tuned on calibration data to
    the largest level whose estimated miscoverage ``P(T < q(X; tau))`` stays at most
    ``alpha`` (``tau_hat = sup{tau : sup_{tau' <= tau} alpha_hat(tau') <= alpha}``).
    The calibrations differ in how ``alpha_hat`` uses the observed data:

    * ``"naive"`` (Algorithm 1): all calibration patients, with their observed time
      ``min(T, C)``, which is never above ``T``. Valid but conservative.
    * ``"focused"`` (Algorithm 2): only patients with the event observed
      (``e = 1``), weighted by ``1 / P(e = 1 | X)``, which corrects the selection
      those patients represent.
    * ``"fused"`` (Algorithm 3, default): the patients with the event observed plus
      the censored patients ``s_tau(x) = 1`` selects, those whose chance of an observed
      time below the bound is smaller when censored (``e = 0``) than with the event
      observed (``e = 1``), where using every patient gives the tighter estimate. It
      interpolates between the two others and stays valid however well ``s`` is
      estimated. In the paper's experiments it is about as informative as the better
      of the two.

    ``P(e = 1 | X)`` and ``s_tau`` are fitted on the training data with scikit-learn's
    ``HistGradientBoostingClassifier`` (the paper allows any binary classifier). The
    features are the survival model's predicted curve, a function of the patient's
    features, so the classifiers need no access to the raw inputs.

    With probability ``1 - delta``, coverage is at least ``1 - alpha - Delta``. For
    ``"naive"``, ``Delta = sqrt(log(1 / delta) / n)`` (Theorem A.1). For ``"focused"``
    and ``"fused"`` it also depends on the error of the weights (Theorem 3.1) and
    shrinks as they improve and the calibration set grows. ``"fused"`` stacks one copy
    of the training data per selection level to fit its classifier.

    The model must return ``y_prob``, survival probabilities of shape
    ``(batch, len(time_grid))``, and ``y_true`` of shape ``(batch, 2)`` with duration
    and event indicator, as :class:`~pyhealth.models.SurvivalMDN` does.

    Args:
        model: A trained survival model of the event time.
        alpha: Target miscoverage in (0, 1).
        calibration: ``"naive"``, ``"focused"`` or ``"fused"``.
        grid_points: Number of quantile levels ``tau`` searched, ``0, 1/g, ...``.
        selection_levels: ``"fused"`` only: number of levels (spread over the grid)
            the selection classifier is trained on, with the level as a feature.
        time_grid: Times of ``model``'s ``y_prob``. Default ``model.time_grid``.
        random_state: Seed of the classifiers.
        debug: Read only part of each dataset. A quick check of a pipeline: the level
            then rests on those patients only.

    Examples:
        >>> from pyhealth.calib.predictioninterval import GeneralCensoringCSA
        >>> predictor = GeneralCensoringCSA(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset, train_dataset)  # doctest: +SKIP
        >>> predictor(**batch)["y_lower"]  # doctest: +SKIP
    """

    def __init__(
        self,
        model: torch.nn.Module,
        alpha: float = 0.1,
        calibration: str = "fused",
        grid_points: int = 100,
        selection_levels: int = 20,
        time_grid: Sequence[float] | None = None,
        random_state: int = 0,
        debug: bool = False,
        **kwargs,
    ):
        super().__init__(model, **kwargs)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}, got {calibration!r}")
        if int(grid_points) != grid_points or grid_points < 2:
            raise ValueError("grid_points must be an integer of at least 2")
        if int(selection_levels) != selection_levels or selection_levels < 1:
            raise ValueError("selection_levels must be a positive integer")

        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        self.device = model.device
        self.alpha = float(alpha)
        self.calibration = calibration
        self.levels = np.arange(int(grid_points)) / int(grid_points)
        self.selection_levels = min(int(selection_levels), int(grid_points))
        self.time_grid = _grid(time_grid, model)
        self.random_state = random_state
        self.debug = debug
        self.calibrated = False

    def _curves(self, dataset):
        data = prepare_numpy_dataset(self.model, dataset, ["y_prob", "y_true"], debug=self.debug)
        survival = np.asarray(data["y_prob"], dtype=np.float64)
        truth = np.asarray(data["y_true"], dtype=np.float64)
        if truth.ndim != 2 or truth.shape[1] != 2 or not len(truth):
            raise ValueError("y_true must hold (duration, event) for a nonempty dataset")
        durations, events = truth[:, 0], truth[:, 1]
        if not np.isfinite(durations).all() or (durations < 0).any():
            raise ValueError("durations must be finite and nonnegative")
        if not np.isin(events, (0.0, 1.0)).all():
            raise ValueError("event indicators must be 0 or 1")
        return survival, durations, events.astype(bool)

    def calibrate(self, cal_dataset, train_dataset=None):
        """Tune the quantile level.

        Args:
            cal_dataset: Right-censored data used to train neither the model nor the
                classifiers.
            train_dataset: The data the classifiers of ``"focused"`` and ``"fused"``
                are fitted on (not needed for ``"naive"``).
        """
        survival, durations, events = self._curves(cal_dataset)
        bounds = _percentile_times(survival, self.time_grid, self.levels)
        n = len(durations)

        if self.calibration == "naive":
            selected, weights = np.ones((n, 1), bool), np.ones((n, 1))
        else:
            if train_dataset is None:
                raise ValueError(
                    f"{self.calibration} calibration fits classifiers on training data: "
                    "pass train_dataset"
                )
            train_survival, train_durations, train_events = self._curves(train_dataset)
            seen = _fit_probability(train_survival, train_events, self.random_state)
            inverse = 1.0 / np.clip(seen(survival), _MIN_PROBABILITY, 1.0)
            if self.calibration == "focused":
                selected, weights = events[:, None], inverse[:, None]
            else:
                chosen = _fit_selection(
                    train_survival, train_events, train_durations,
                    _percentile_times(train_survival, self.time_grid, self.levels),
                    self.levels, self.selection_levels, self.random_state,
                )
                flag = chosen(survival, self.levels)              # (n, levels): s_tau(x)
                selected = flag | events[:, None]
                weights = np.where(flag, 1.0, inverse[:, None])

        self.miscoverage_estimate = _miscoverage_rates(bounds, durations, selected, weights)
        index = _last_level(self.miscoverage_estimate, self.alpha)
        self.level = float(self.levels[index])
        self.calibrated = True

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_lower``, the lower bound for each patient."""
        if not self.calibrated:
            raise RuntimeError("GeneralCensoringCSA must be calibrated before forward")
        pred = self.model(**kwargs)
        survival = pred["y_prob"].detach().cpu().numpy().astype(np.float64)
        lower = _percentile_times(survival, self.time_grid, np.array([self.level]))[:, 0]
        pred["y_lower"] = torch.as_tensor(np.clip(lower, 0.0, None), device=pred["y_prob"].device)
        return pred


def _miscoverage_rates(bounds, durations, selected, weights):
    """Weighted share, among the selected calibration patients, whose observed time is below the bound.

    ``bounds`` is (patients, levels); ``selected`` and ``weights`` broadcast to it. A
    level nobody is selected for has no evidence and counts as 1.
    """
    shape = bounds.shape
    keep = np.broadcast_to(selected, shape)
    weight = np.where(keep, np.broadcast_to(weights, shape), 0.0)
    missed = durations[:, None] < bounds
    total = weight.sum(axis=0)
    rate = np.ones(shape[1])
    np.divide((weight * missed).sum(axis=0), total, out=rate, where=total > 0)
    return rate


def _last_level(rate, alpha):
    """Index of the largest level whose running-maximum miscoverage estimate is at most alpha."""
    within = np.flatnonzero(np.maximum.accumulate(rate) <= alpha + _TOLERANCE)
    return int(within[-1]) if len(within) else 0


class _Constant:
    def __init__(self, value):
        self.value = float(value)

    def predict_proba(self, features):
        return np.column_stack([np.full(len(features), 1 - self.value), np.full(len(features), self.value)])


def _classifier(features, labels, seed):
    """A fitted binary classifier, or a constant when the labels are all one class."""
    labels = np.asarray(labels, bool)
    if labels.all() or not labels.any():
        return _Constant(labels.mean())
    from sklearn.ensemble import HistGradientBoostingClassifier

    model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.1, min_samples_leaf=20, l2_regularization=1.0, random_state=seed
    )
    return model.fit(features, labels)


def _fit_probability(features, events, seed):
    """``x -> P(e = 1 | x)`` from the training patients."""
    fitted = _classifier(features, events, seed)
    return lambda new: fitted.predict_proba(new)[:, 1]


def _fit_selection(features, events, durations, bounds, levels, count, seed):
    """One classifier of ``1{observed time < q(x; tau)}`` given (x, e, tau); returns ``s``.

    ``s(features, levels)`` is a boolean (patients, levels): the estimated chance is
    lower for a censored patient (``e = 0``) than for one with the event (``e = 1``).
    """
    chosen = np.unique(np.linspace(0, len(levels) - 1, count).round().astype(int))
    rows, labels = [], []
    for column in chosen:
        rows.append(np.column_stack([features, events, np.full(len(events), levels[column])]))
        labels.append(durations < bounds[:, column])
    fitted = _classifier(np.concatenate(rows), np.concatenate(labels), seed)

    def selection(new, grid):
        flag = np.zeros((len(new), len(grid)), bool)
        for column, level in enumerate(grid):
            censored = fitted.predict_proba(np.column_stack([new, np.zeros(len(new)), np.full(len(new), level)]))[:, 1]
            observed = fitted.predict_proba(np.column_stack([new, np.ones(len(new)), np.full(len(new), level)]))[:, 1]
            flag[:, column] = censored < observed
        return flag

    return selection
