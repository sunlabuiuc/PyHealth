"""Regression interval baselines that carry no coverage guarantee.

They give the conformal methods something to be compared with: what a practitioner gets from the same calibration residuals without the
finite-sample conformal correction. Both work in the units of the model's outputs, like the conformal regressors. They wrap a PyHealth
regression model; :class:`~pyhealth.calib.predictioninterval.ConformalForecastIntervals` has the same two formulas for arrays of forecasts.

- :class:`GaussianResidualInterval`: ``prediction + mean residual +/- z * std`` with ``z`` the ``1 - alpha / 2`` normal quantile. The interval is
  right only if the residuals are Gaussian.
- :class:`UncorrectedResidualQuantile`: ``prediction +/- q`` with ``q`` the plain empirical ``1 - alpha`` quantile of the absolute residuals,
  i.e. split conformal without the ``(n + 1)`` finite-sample rank correction; it undercovers by about ``1 / n``.
"""

import numpy as np
from scipy.stats import norm

from . import _IntervalPredictor

__all__ = ["GaussianResidualInterval", "UncorrectedResidualQuantile"]


class GaussianResidualInterval(_IntervalPredictor):
    """Gaussian intervals from the calibration residuals (no coverage guarantee).

    Args:
        model: A trained regression model.
        alpha: Target miscoverage in (0, 1).

    Examples:
        >>> from pyhealth.calib.predictioninterval import GaussianResidualInterval
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
        >>> dataset = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"})
        >>> predictor = GaussianResidualInterval(MLP(dataset), alpha=0.2)
        >>> predictor.calibrate(dataset)
        >>> predictor.q > 0
        True
    """

    def __init__(self, model, alpha, debug=False, **kwargs):
        super().__init__(model, alpha, debug=debug, **kwargs)
        self.mean_residual = 0.0

    def calibrate(self, cal_dataset):
        prediction, truth, _ = self._collect(cal_dataset)
        residual = truth - prediction
        self.mean_residual = float(residual.mean())
        spread = float(residual.std(ddof=1)) if len(residual) > 1 else np.inf  # one residual says nothing about the spread
        self.q = float(norm.ppf(1.0 - self.alpha / 2.0)) * spread

    def _interval(self, prediction, embeddings):
        centre = prediction + self.mean_residual
        return centre - self.q, centre + self.q


class UncorrectedResidualQuantile(_IntervalPredictor):
    """Split conformal intervals without the finite-sample correction (no coverage guarantee).

    Args:
        model: A trained regression model.
        alpha: Target miscoverage in (0, 1).

    Examples:
        >>> from pyhealth.calib.predictioninterval import UncorrectedResidualQuantile
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
        >>> dataset = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"})
        >>> predictor = UncorrectedResidualQuantile(MLP(dataset), alpha=0.2)
        >>> predictor.calibrate(dataset)
        >>> predictor.q >= 0
        True
    """

    def calibrate(self, cal_dataset):
        prediction, truth, _ = self._collect(cal_dataset)
        self.q = float(np.quantile(np.abs(truth - prediction), 1.0 - self.alpha))

    def _interval(self, prediction, embeddings):
        return prediction - self.q, prediction + self.q
