"""Conformal prediction intervals for multi-step, multichannel forecasts.

A forecast window gives ``horizon x channels`` numbers, each with its own error. This module turns a point forecast into intervals
``forecast +- width`` in four ways, all calibrated on held-out windows whose forecasts and true values are known:

* ``"step"``: split conformal per horizon step and channel: the width of step ``h`` of channel ``c`` is the conformal quantile of the
  absolute errors of that step and channel over the calibration windows (``ceil((n + 1)(1 - alpha)) / n``). Marginal coverage of every
  single forecast value is at least ``1 - alpha``; the coverage of a whole window is lower.
* ``"joint"``: the score of a window is its largest absolute error over all steps and channels; one width ``q`` is the conformal
  quantile of these scores and every interval is ``forecast +- q``. The whole window (every step and channel) is covered with
  probability at least ``1 - alpha``, at the price of wider intervals; a window-level guarantee.
* ``"normalized"``: as ``"step"`` with errors divided by the standard deviation of the window's context for that channel, so intervals
  widen where the series was volatile (the locally weighted split conformal idea of Lei et al. 2018, with the context volatility as
  the scale).
* ``"aci"``: adaptive conformal inference along the test windows in the order given, per step and channel (Gibbs and Candes,
  "Adaptive conformal inference under distribution shift", NeurIPS 2021): the level is moved by ``gamma`` after every window in the
  direction that corrects the observed miscoverage, and the width is the calibration quantile at the moving level. It tracks a changing
  error distribution; its guarantee is on the long-run miscoverage frequency.

Two baselines carry no coverage guarantee and show what the conformal correction buys:

* ``"gaussian"``: ``forecast + mean error +/- z * std`` per step and channel, with ``z`` the ``1 - alpha / 2`` normal quantile of the calibration
  errors (right only if the errors are Gaussian).
* ``"uncorrected"``: as ``"step"`` with the plain empirical ``1 - alpha`` quantile of the absolute errors, without the ``(n + 1)`` rank correction.

Split conformal prediction: Vovk et al. 2005; Lei, G'Sell, Rinaldo, Tibshirani and Wasserman, "Distribution-free predictive inference for
regression", JASA 2018. Multi-step coverage of a window: joint calibration on the maximum error, as in the conformal treatment of
multi-output regression of Messoudi, Destercke and Rousseau, "Copula-based conformal prediction for multi-target regression", 2021
(the ``"joint"`` mode here uses the max-norm score, not their copula).
"""

from __future__ import annotations

import numpy as np

__all__ = ["MODES", "ConformalForecastIntervals", "conformal_quantile"]

MODES = ("step", "joint", "normalized", "aci", "gaussian", "uncorrected")


def conformal_quantile(scores, alpha, axis=0):
    """The ``ceil((n + 1)(1 - alpha))``-th smallest of ``n`` scores along ``axis`` (infinite when that rank exceeds ``n``).

    Examples:
        >>> conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.25)
        4.0
        >>> conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.1)
        inf
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[axis]
    rank = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    if rank > n:
        return np.full(np.delete(scores.shape, axis), np.inf) if scores.ndim > 1 else float("inf")
    value = np.sort(scores, axis=axis).take(rank - 1, axis=axis)
    return float(value) if np.ndim(value) == 0 else value


class ConformalForecastIntervals:
    """Intervals around point forecasts of shape ``[windows, horizon, channels]`` (see the module description).

    Args:
        alpha: Target miscoverage in (0, 1).
        mode: ``"step"``, ``"joint"``, ``"normalized"``, ``"aci"``, or the non-conformal baselines ``"gaussian"`` and ``"uncorrected"``.
        gamma: Step size of ``"aci"``. Default 0.005.
        scale_floor: Smallest context standard deviation used by ``"normalized"``. Default 1e-3.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> forecast, truth = rng.normal(size=(200, 4, 2)), rng.normal(size=(200, 4, 2))
        >>> model = ConformalForecastIntervals(alpha=0.1, mode="joint").calibrate(forecast, truth)
        >>> lower, upper = model.intervals(forecast[:5])
        >>> lower.shape
        (5, 4, 2)
    """

    def __init__(self, alpha: float = 0.1, mode: str = "step", gamma: float = 0.005, scale_floor: float = 1e-3) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not 0.0 < float(gamma) < 1.0:
            raise ValueError("gamma must be in (0, 1)")
        if float(scale_floor) <= 0:
            raise ValueError("scale_floor must be positive")
        self.alpha, self.mode, self.gamma, self.scale_floor = float(alpha), mode, float(gamma), float(scale_floor)
        self.errors = None

    def _scale(self, context):
        if context is None:
            raise ValueError("the 'normalized' mode needs the context windows")
        scale = np.asarray(context, dtype=np.float64)
        scale = np.nanstd(scale, axis=1)                       # [windows, channels]
        return np.maximum(scale, self.scale_floor)[:, None, :]

    def calibrate(self, forecast, truth, context=None):
        """Store the calibration errors.

        Args:
            forecast: Point forecasts ``[windows, horizon, channels]``.
            truth: Observed values in the same shape; NaN where nothing was observed.
            context: The observed series before each forecast, ``[windows, length, channels]``.
                Only the ``"normalized"`` mode reads it.

        Returns:
            The instance, calibrated.
        """
        forecast, truth = np.asarray(forecast, dtype=np.float64), np.asarray(truth, dtype=np.float64)
        if forecast.shape != truth.shape or forecast.ndim != 3:
            raise ValueError("forecast and truth must both have shape [windows, horizon, channels]")
        if len(forecast) == 0:
            raise ValueError("calibration data is empty")
        errors = np.abs(forecast - truth)
        errors = np.where(np.isfinite(errors), errors, np.nan)
        if self.mode == "normalized":
            errors = errors / self._scale(context)
        self.errors = errors
        self.bias = np.zeros(errors.shape[1:])
        if self.mode == "gaussian":
            from scipy.stats import norm

            signed = np.where(np.isfinite(truth - forecast), truth - forecast, np.nan)
            count = np.sum(np.isfinite(signed), axis=0)
            self.bias = np.where(count > 0, np.nanmean(signed, axis=0), 0.0)
            spread = np.where(count > 1, np.nanstd(signed, axis=0, ddof=1), 0.0)
            self.width = float(norm.ppf(1.0 - self.alpha / 2.0)) * spread
        elif self.mode == "uncorrected":
            self.width = np.stack(
                [[float(np.nanquantile(errors[:, h, c], 1.0 - self.alpha)) if np.isfinite(errors[:, h, c]).any() else 0.0 for c in range(errors.shape[2])] for h in range(errors.shape[1])]
            )
        elif self.mode == "joint":
            worst = np.nanmax(errors.reshape(len(errors), -1), axis=1)
            self.width = conformal_quantile(worst[np.isfinite(worst)], self.alpha)
        else:
            self.width = np.stack(
                [[conformal_quantile(errors[:, h, c][np.isfinite(errors[:, h, c])], self.alpha) for c in range(errors.shape[2])] for h in range(errors.shape[1])]
            )
        return self

    def intervals(self, forecast, context=None, truth=None):
        """Lower and upper bounds, shaped like ``forecast``.

        Args:
            forecast: Point forecasts ``[windows, horizon, channels]``; for ``"aci"`` in time order.
            context: As in :meth:`calibrate`; only the ``"normalized"`` mode reads it.
            truth: Observed values in the shape of ``forecast``. ``"aci"`` needs it (revealed
                window by window, in order; a NaN entry leaves that level unchanged), the
                other modes ignore it.

        Returns:
            ``(lower, upper)``.
        """
        if self.errors is None:
            raise RuntimeError("ConformalForecastIntervals must be calibrated before intervals")
        forecast = np.asarray(forecast, dtype=np.float64)
        if forecast.ndim != 3 or forecast.shape[1:] != self.errors.shape[1:]:
            raise ValueError("forecast must have shape [windows, horizon, channels] like the calibration data")
        if self.mode == "joint":
            half = np.full(forecast.shape, self.width)
        elif self.mode in ("step", "gaussian", "uncorrected"):
            half = np.broadcast_to(self.width[None], forecast.shape)
        elif self.mode == "normalized":
            half = self.width[None] * self._scale(context)
        else:
            half = self._aci(forecast, truth)
        centre = forecast + self.bias[None] if self.mode == "gaussian" else forecast
        return centre - half, centre + half

    def _aci(self, forecast, truth):
        if truth is None:
            raise ValueError("the 'aci' mode needs the truth, revealed in order")
        truth = np.asarray(truth, dtype=np.float64)
        if truth.shape != forecast.shape:
            raise ValueError("truth must have the shape of the forecast")
        windows, horizon, channels = forecast.shape
        half = np.empty(forecast.shape)
        level = np.full((horizon, channels), self.alpha)
        for step in range(windows):
            for h in range(horizon):
                for c in range(channels):
                    column = self.errors[:, h, c]
                    column = column[np.isfinite(column)]
                    a = min(max(level[h, c], 0.0), 1.0)
                    if a >= 1.0:
                        width = 0.0
                    elif a <= 0.0:
                        width = np.inf
                    else:
                        width = conformal_quantile(column, a)
                    half[step, h, c] = width
                    error = abs(truth[step, h, c] - forecast[step, h, c])
                    if np.isfinite(error):  # a missing value says nothing about coverage
                        level[h, c] += self.gamma * (self.alpha - float(error > width))
        return half
