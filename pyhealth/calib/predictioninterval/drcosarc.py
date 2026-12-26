"""
DR-COSARC: doubly robust conformalized survival analysis under right censoring.

Paper:

    Sesia, Matteo, and Vladimir Svetnik. "Doubly Robust Conformalized Survival
    Analysis with Right-Censored Data." https://arxiv.org/abs/2412.09729

It builds on Candès, Lei and Ren, "Conformalized Survival Analysis" (fixed cutoff),
and Gui, Hore, Ren and Barber, "Conformalized Survival Analysis with Adaptive
Cutoffs", which need every patient's censoring time.
"""

from collections.abc import Sequence

import numpy as np
import torch

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset

from .survival import _percentile_times

__all__ = ["DRCOSARC"]

_MIN_PROBABILITY = 1e-6  # keeps inverse-probability weights finite
_TOLERANCE = 1e-9


class DRCOSARC(SetPredictor):
    """Lower prediction bounds for survival times from right-censored data.

    A censoring model, a survival model of the *censoring* time (trained with the
    event indicator flipped), draws the censoring time each patient who had the event
    would have had, beyond the event time (Algorithm 1). The completed data are then
    calibrated, weighting patients by the inverse of the probability of being
    followed long enough:

    * ``cutoff="adaptive"`` (default, Algorithm A5): the bound is the model's
      ``a``-quantile of the event time, with the largest level ``a`` whose estimated
      miscoverage stays at most ``alpha``, as in Gui et al. Levels are searched on a
      grid of ``grid_points`` values.
    * ``cutoff="fixed"`` (Algorithm A4): the model's ``alpha``-quantile is shifted by
      a weighted conformal quantile of the scores of patients followed past ``c0``,
      and the bound is at most ``c0``.

    Either way the bound never exceeds the model's own ``alpha``-quantile, so
    coverage approaches ``1 - alpha`` as data grow when *either* model is accurate
    (Theorems 3.3 and 3.6), assuming censoring is independent of the event time given
    the features. This is an asymptotic property, not a finite-sample guarantee.

    The paper's appendix also writes the adaptive candidates as a shifted
    ``alpha``-quantile; the quantile levels used here are Gui et al.'s own choice and
    the one its search formula applies to.

    Both models must return ``y_prob``, survival probabilities of shape
    ``(batch, len(time_grid))``, and ``y_true`` of shape ``(batch, 2)`` with duration
    and event indicator, as :class:`~pyhealth.models.SurvivalMDN` does.

    Args:
        model: A trained survival model of the event time.
        censoring_model: A trained survival model of the censoring time.
        alpha: Target miscoverage in (0, 1).
        cutoff: ``"adaptive"`` or ``"fixed"``.
        c0: Fixed cutoff. Default: the median observed censoring time of the data
            given to :meth:`calibrate` as ``train_dataset`` (else of the calibration
            data), as in the paper.
        grid_points: Number of quantile levels searched by the adaptive cutoff.
        time_grid: Times of ``model``'s ``y_prob``. Default ``model.time_grid``.
        censoring_time_grid: The same for ``censoring_model``.
        random_state: Seed of the imputed censoring times.

    Examples:
        >>> from pyhealth.calib.predictioninterval import DRCOSARC
        >>> predictor = DRCOSARC(model, censoring_model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset)  # doctest: +SKIP
        >>> predictor(**batch)["y_lower"]  # doctest: +SKIP
    """

    needs_censoring_model = True

    def __init__(
        self,
        model: torch.nn.Module,
        censoring_model: torch.nn.Module,
        alpha: float = 0.1,
        cutoff: str = "adaptive",
        c0: float | None = None,
        grid_points: int = 1000,
        time_grid: Sequence[float] | None = None,
        censoring_time_grid: Sequence[float] | None = None,
        random_state: int = 0,
        debug: bool = False,
        **kwargs,
    ):
        super().__init__(model, **kwargs)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if cutoff not in ("adaptive", "fixed"):
            raise ValueError(f"cutoff must be 'adaptive' or 'fixed', got {cutoff!r}")
        if c0 is not None and not c0 > 0:
            raise ValueError("c0 must be positive")
        if int(grid_points) != grid_points or grid_points < 2:
            raise ValueError("grid_points must be an integer of at least 2")

        self.censoring_model = censoring_model
        for module in (model, censoring_model):
            for param in module.parameters():
                param.requires_grad = False
            module.eval()
        self.device = model.device
        self.alpha = float(alpha)
        self.cutoff = cutoff
        self.c0 = c0
        self.levels = np.arange(int(grid_points)) / int(grid_points)
        self.time_grid = _grid(time_grid, model)
        self.censoring_time_grid = _grid(censoring_time_grid, censoring_model)
        self.random_state = random_state
        self.debug = debug
        self.calibrated = False

    def _curves(self, model, dataset):
        data = prepare_numpy_dataset(model, dataset, ["y_prob", "y_true"], debug=self.debug)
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
        """Impute censoring times and calibrate.

        Args:
            cal_dataset: Right-censored data used to train neither model.
            train_dataset: Only for the default ``c0`` of the fixed cutoff.
        """
        survival, durations, events = self._curves(self.model, cal_dataset)
        censoring, _, _ = self._curves(self.censoring_model, cal_dataset)
        censor_times = _impute_censoring(
            censoring, self.censoring_time_grid, durations, events,
            np.random.default_rng(self.random_state),
        )

        if self.cutoff == "adaptive":
            bounds = _percentile_times(survival, self.time_grid, self.levels)
            followed = _probability_beyond(censoring, self.censoring_time_grid, bounds)
            column = _adaptive_level(
                bounds, durations, censor_times, 1.0 / followed, self.alpha
            )
            self.level = float(self.levels[column])
        else:
            if self.c0 is None:
                if train_dataset is None:
                    times, seen = durations, events
                else:
                    _, times, seen = self._curves(self.model, train_dataset)
                if seen.all():
                    raise ValueError("no censored patients to set c0 from; pass c0")
                self.cutoff_time = float(np.median(times[~seen]))
            else:
                self.cutoff_time = float(self.c0)
            keep = censor_times >= self.cutoff_time
            quantile = _percentile_times(survival, self.time_grid, np.array([self.alpha]))[:, 0]
            self._scores = (quantile - np.minimum(durations, self.cutoff_time))[keep]
            self._weights = self._cutoff_weights(censoring)[keep]
        self.calibrated = True

    def _cutoff_weights(self, censoring):
        at = np.full((len(censoring), 1), self.cutoff_time)
        return 1.0 / _probability_beyond(censoring, self.censoring_time_grid, at)[:, 0]

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_lower``, the lower bound for each patient."""
        if not self.calibrated:
            raise RuntimeError("DRCOSARC must be calibrated before forward")
        pred = self.model(**kwargs)
        survival = pred["y_prob"].detach().cpu().numpy().astype(np.float64)
        plain = _percentile_times(survival, self.time_grid, np.array([self.alpha]))[:, 0]

        if self.cutoff == "adaptive":
            lower = _percentile_times(survival, self.time_grid, np.array([self.level]))[:, 0]
        else:
            censoring = self.censoring_model(**kwargs)["y_prob"]
            weights = self._cutoff_weights(censoring.detach().cpu().numpy().astype(np.float64))
            shift = _weighted_shift(self._scores, self._weights, weights, self.alpha)
            lower = np.minimum(plain - shift, self.cutoff_time)

        # never above the model's own quantile (the doubly robust adjustment)
        lower = np.clip(np.minimum(lower, plain), 0.0, None)
        pred["y_lower"] = torch.as_tensor(lower, device=pred["y_prob"].device)
        return pred


def _grid(time_grid, model):
    if time_grid is None:
        time_grid = getattr(model, "time_grid", None)
    if time_grid is None:
        raise ValueError("pass the time grid: the model has no time_grid attribute")
    grid = np.asarray(torch.as_tensor(time_grid).cpu(), dtype=np.float64).reshape(-1)
    if grid.size < 1 or grid[0] < 0 or not (np.diff(grid) > 0).all():
        raise ValueError("time grids must be nonnegative and increasing")
    return grid


def _from_zero(survival, grid):
    """Curves with the point S(0) = 1 added."""
    if grid[0] == 0:
        return survival, grid
    ones = np.ones((len(survival), 1))
    return np.concatenate([ones, survival], axis=1), np.concatenate([[0.0], grid])


def _probability_beyond(survival, grid, times):
    """P(C >= t) per patient at that patient's times (n, k), held flat past the grid."""
    survival, grid = _from_zero(survival, grid)
    out = np.stack([np.interp(t, grid, row) for t, row in zip(times, survival)])
    return np.clip(out, _MIN_PROBABILITY, 1.0)


def _impute_censoring(survival, grid, durations, events, rng):
    """Algorithm 1: for events, a censoring time drawn beyond the event time.

    Past the curve's last point the draw follows the line from (0, 1) through it;
    a curve that never drops means the patient is never censored.
    """
    survival, grid = _from_zero(survival, grid)
    out = durations.copy()
    for i in np.flatnonzero(events):
        row = np.minimum.accumulate(np.clip(survival[i], 0.0, 1.0))
        level = np.interp(durations[i], grid, row) * rng.random()
        if level >= row[-1]:
            # invert the falling curve: np.interp needs increasing x
            values, first = np.unique(1.0 - row, return_index=True)
            drawn = np.interp(1.0 - level, values, grid[first])
        elif row[-1] < 1.0:
            drawn = (1.0 - level) * grid[-1] / (1.0 - row[-1])
        else:
            drawn = np.inf
        out[i] = max(drawn, durations[i])
    return out


def _adaptive_level(bounds, durations, censor_times, weights, alpha):
    """Column of the largest level whose miscoverage estimate stays at most alpha.

    ``bounds`` and ``weights`` are (patients, levels) with levels increasing. The
    estimate at a level is the weighted share, among patients followed at least up to
    their bound, of those whose observed time is below it (Eq. A5).
    """
    followed = bounds <= censor_times[:, None]
    missed = followed & (durations[:, None] < bounds)
    total = (weights * followed).sum(axis=0)
    rate = np.ones(bounds.shape[1])  # nobody followed that far: no evidence
    np.divide((weights * missed).sum(axis=0), total, out=rate, where=total > 0)
    over = np.flatnonzero(rate > alpha + _TOLERANCE)
    if not len(over):
        return bounds.shape[1] - 1
    return max(int(over[0]) - 1, 0)


def _weighted_shift(scores, weights, test_weights, alpha):
    """Weighted conformal (1 - alpha) quantile of the scores, per test patient."""
    order = np.argsort(scores, kind="stable")
    scores, cumulative = scores[order], np.cumsum(weights[order])
    total = cumulative[-1] if len(cumulative) else 0.0
    needed = (1 - alpha) * (total + test_weights)
    index = np.searchsorted(cumulative, needed * (1 - _TOLERANCE), side="left")
    return np.concatenate([scores, [np.inf]])[index]
