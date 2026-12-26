"""
Conformalized Survival Distributions (CSD) for right-censored time-to-event models.

Paper:

    Qi, Shi-ang, Yakun Yu, and Russell Greiner. "Conformalized Survival
    Distributions: A Generic Post-Process to Increase Calibration." ICML 2024.
    https://arxiv.org/abs/2405.07374
"""

from collections.abc import Sequence

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset

__all__ = ["ConformalizedSurvivalDistribution"]


class ConformalizedSurvivalDistribution(SetPredictor):
    """Conformalized survival distribution with KM-sampling (Qi et al., Algorithm 1).

    For each level ``tau`` of the event-time distribution, the model's percentile
    time ``q(tau | x)`` (the first time its curve says the event has happened with
    probability ``tau``) is shifted by one conformal quantile of
    ``q(tau | x_i) - t_i`` over the calibration set. A censored patient has no
    ``t_i``, so it is drawn ``repeats`` times from the Kaplan-Meier curve beyond the
    censoring time, and an event is repeated as often. The shifted times are clipped
    at 0 and sorted, so the curve stays monotone (Chernozhukov et al., 2010).

    ``y_lower`` is the shifted time at ``tau = alpha``, a lower prediction bound:
    ``P(T >= y_lower) >= 1 - alpha`` when calibration and test patients are
    exchangeable. The guarantee is exact without censoring. With censoring it also
    rests on censoring being independent of the event time and on the
    Kaplan-Meier curve describing the censored patients' event times.

    The model must return ``y_prob``, survival probabilities of shape
    ``(batch, len(time_grid))``, and ``y_true`` of shape ``(batch, 2)`` holding
    duration and event indicator, as :class:`~pyhealth.models.SurvivalMDN` does.

    Choices the paper leaves open follow the authors' code: percentile times
    interpolate the inverse curve with PCHIP and extrapolate along the line from
    ``(0, 1)`` to the curve's last point, and the Kaplan-Meier curve's remaining
    mass is spread uniformly up to where that line reaches 0.

    Args:
        model: A trained survival model.
        alpha: Target miscoverage of the lower bound, in (0, 1).
        levels: Levels ``tau`` to conformalize. Default 0.1, 0.2, ..., 0.9.
            ``alpha`` is always added.
        repeats: Draws per patient (the paper's ``R``).
            Memory grows with calibration patients times ``repeats`` (at least
            800 MB for 100,000 patients at the default). A patient censored past
            the point where the extrapolated line reaches 0 keeps the censoring
            time.
        time_grid: Times of the model's ``y_prob``. Default ``model.time_grid``.
        random_state: Seed of the Kaplan-Meier draws.

    Examples:
        >>> from pyhealth.calib.predictioninterval import ConformalizedSurvivalDistribution
        >>> predictor = ConformalizedSurvivalDistribution(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset, train_dataset)  # doctest: +SKIP
        >>> predictor(**batch)["y_lower"]  # doctest: +SKIP
    """

    def __init__(
        self,
        model: torch.nn.Module,
        alpha: float = 0.1,
        levels: Sequence[float] | None = None,
        repeats: int = 1000,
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
        levels = np.arange(1, 10) / 10 if levels is None else np.asarray(levels, float)
        if levels.ndim != 1 or not ((levels > 0) & (levels < 1)).all():
            raise ValueError("levels must be a list of values in (0, 1)")
        if int(repeats) != repeats or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if time_grid is None:
            time_grid = getattr(model, "time_grid", None)
        if time_grid is None:
            raise ValueError("pass time_grid: the model has no time_grid attribute")
        grid = np.asarray(torch.as_tensor(time_grid).cpu(), dtype=np.float64).reshape(-1)
        if grid.size < 1 or grid[0] < 0 or not (np.diff(grid) > 0).all():
            raise ValueError("time_grid must be nonnegative and increasing")

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.alpha = float(alpha)
        self.levels = np.unique(np.append(levels, self.alpha).round(12))
        self._alpha_index = int(np.argmin(np.abs(self.levels - self.alpha)))
        self.repeats = int(repeats)
        self.time_grid = grid
        self.random_state = random_state
        self.debug = debug
        self.shifts = None

    def _collect(self, dataset):
        data = prepare_numpy_dataset(
            self.model, dataset, ["y_prob", "y_true"], debug=self.debug
        )
        survival = np.asarray(data["y_prob"], dtype=np.float64)
        truth = np.asarray(data["y_true"], dtype=np.float64)
        if truth.ndim != 2 or truth.shape[1] != 2:
            raise ValueError("y_true must hold (duration, event) per sample")
        durations, events = truth[:, 0], truth[:, 1]
        if len(durations) == 0:
            raise ValueError("dataset is empty")
        if not np.isfinite(durations).all() or (durations < 0).any():
            raise ValueError("durations must be finite and nonnegative")
        if not np.isin(events, (0.0, 1.0)).all():
            raise ValueError("event indicators must be 0 or 1")
        return survival, durations, events.astype(bool)

    def calibrate(self, cal_dataset, train_dataset=None):
        """Compute one shift per level.

        Args:
            cal_dataset: Right-censored data not used to train the model.
            train_dataset: Data for the Kaplan-Meier curve that censored
                calibration patients are drawn from, as in the authors' code.
                Default: the calibration set itself, as in the paper's Algorithm 1.
        """
        survival, durations, events = self._collect(cal_dataset)
        percentiles = _percentile_times(survival, self.time_grid, self.levels)

        draws = np.repeat(durations[:, None], self.repeats, axis=1)
        censored = np.flatnonzero(~events)
        if censored.size:
            if train_dataset is None:
                km_durations, km_events = durations, events
            else:
                _, km_durations, km_events = self._collect(train_dataset)
            draws[censored] = _sample_beyond(
                durations[censored],
                *_kaplan_meier(km_durations, km_events),
                self.repeats,
                np.random.default_rng(self.random_state),
            )

        n = len(durations)
        shifts = np.full(len(self.levels), np.inf)
        for j, level in enumerate(self.levels):
            # the split conformal rank over patients, not over their copies
            rank = int(np.ceil(round((1 - level) * (n + 1), 8)))
            if rank <= n:
                scores = (percentiles[:, j, None] - draws).ravel()
                index = rank * self.repeats - 1
                shifts[j] = np.partition(scores, index)[index]
        self.shifts = shifts

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation with the calibrated distribution.

        Returns:
            The model's outputs, with ``y_prob`` replaced by the calibrated survival
            curve on ``time_grid``, ``y_quantiles`` the calibrated percentile times
            at ``self.levels`` and ``y_lower`` the one at ``alpha``.
        """
        if self.shifts is None:
            raise RuntimeError(f"{type(self).__name__} must be calibrated before forward")
        pred = self.model(**kwargs)
        survival = pred["y_prob"].detach().cpu().numpy().astype(np.float64)
        percentiles = _percentile_times(survival, self.time_grid, self.levels)
        # too few calibration patients for a level: the shift is infinite, the time 0
        adjusted = np.sort(np.clip(percentiles - self.shifts, 0.0, None), axis=1)
        curves = _curves(adjusted, self.levels, self.time_grid)

        like = pred["y_prob"]
        pred["y_prob"] = torch.as_tensor(curves, dtype=like.dtype, device=like.device)
        pred["y_quantiles"] = torch.as_tensor(adjusted, device=like.device)
        pred["y_lower"] = pred["y_quantiles"][:, self._alpha_index]
        return pred


def _percentile_times(survival, grid, levels):
    """First time each predicted event probability reaches each level, (n, levels).

    A curve that never leaves 1 (event probability 0 on the whole grid) has no
    finite percentile time; its percentile times are the end of the grid. This
    only changes that degenerate case, which used to raise; every other curve
    is computed exactly as before.
    """
    if survival.ndim != 2 or survival.shape[1] != grid.size:
        raise ValueError("y_prob must have one survival probability per time_grid point")
    cdf = np.maximum.accumulate(1.0 - np.clip(survival, 0.0, 1.0), axis=1)
    times = np.concatenate([[0.0], grid])
    out = np.empty((len(cdf), len(levels)))
    for i, row in enumerate(cdf):
        values, first = np.unique(np.concatenate([[0.0], row]), return_index=True)
        if not values[-1] > 0:
            out[i] = times[-1]
            continue
        out[i] = PchipInterpolator(values, times[first])(np.minimum(levels, values[-1]))
        beyond = levels > values[-1]
        out[i, beyond] = levels[beyond] * grid[-1] / values[-1]
    return out


def _kaplan_meier(durations, events):
    """Distinct times and the Kaplan-Meier survival probability just after each."""
    times, index, counts = np.unique(durations, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(counts[::-1])[::-1]
    deaths = np.bincount(index, weights=events.astype(float), minlength=times.size)
    return times, np.cumprod(1.0 - deaths / at_risk)


def _sample_beyond(censor_times, times, survival, repeats, rng):
    """Event times drawn from the Kaplan-Meier curve conditional on T > c."""
    last, floor = times[-1], survival[-1]
    if floor >= 1.0:
        raise ValueError("the Kaplan-Meier curve needs at least one observed event")
    # where the line from (0, 1) through the curve's last point reaches 0
    end = last / (1.0 - floor)
    out = np.empty((len(censor_times), repeats))
    for i, c in enumerate(censor_times):
        passed = np.searchsorted(times, c, side="right")
        at_c = survival[passed - 1] if passed else 1.0
        if at_c <= 0:
            out[i] = c
            continue
        level = at_c * rng.random(repeats)  # uniform on [0, S(c))
        index = np.searchsorted(-survival, -level, side="left")
        tail = index == len(times)
        out[i, ~tail] = times[index[~tail]]
        low = max(c, last)
        out[i, tail] = rng.uniform(low, max(c, end), tail.sum())
    return out


def _curves(quantiles, levels, grid):
    """Survival curves on the grid through the points (quantile, 1 - level)."""
    out = np.empty((len(quantiles), grid.size))
    for i, row in enumerate(quantiles):
        times = np.concatenate([[0.0], row])
        cdf = np.concatenate([[0.0], levels])
        # several levels at one time: the distribution function takes the largest
        unique, reverse_first = np.unique(times[::-1], return_index=True)
        cdf = cdf[::-1][reverse_first]
        values = np.interp(grid, unique, cdf)
        beyond = grid > unique[-1]
        if unique[-1] > 0:  # extrapolate along the line from the origin
            values[beyond] = np.minimum(1.0, grid[beyond] * cdf[-1] / unique[-1])
        out[i] = 1.0 - values
    return out
