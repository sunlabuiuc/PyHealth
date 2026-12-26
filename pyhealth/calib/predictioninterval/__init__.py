"""
Conformal prediction intervals for regression.

Papers:

    Lei, Jing, Max G'Sell, Alessandro Rinaldo, Ryan J. Tibshirani, and Larry
    Wasserman. "Distribution-Free Predictive Inference for Regression." JASA 2018.
    https://arxiv.org/abs/1604.04173  (split conformal and locally weighted split)

    Romano, Yaniv, Evan Patterson, and Emmanuel J. Candes. "Conformalized Quantile
    Regression." NeurIPS 2019. https://arxiv.org/abs/1905.03222

Methods work in the units of the model's outputs: for a label processor with
normalization, ``y_prob``, ``y_true`` and the intervals are all normalized.
"""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor

# Shared on purpose: intervals and prediction sets must use the same finite-sample split conformal quantile.
from pyhealth.calib.predictionset.base_conformal import _query_quantile
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = [
    "CVPlus",
    "ConformalForecastIntervals",
    "ConformalizedQuantileRegressor",
    "MCDropoutInterval",
    "EnbPI",
    "DRCOSARC",
    "GeneralCensoringCSA",
    "GaussianResidualInterval",
    "JackknifePlusAfterBootstrap",
    "ConformalizedSurvivalDistribution",
    "NormalizedResidualRegressor",
    "SplitConformalRegressor",
    "UncorrectedResidualQuantile",
    "bootstrap_indices",
]


class _IntervalPredictor(SetPredictor):
    """Shared machinery: calibrate a score quantile, then widen predictions by it."""

    needs_embeddings = False
    needs_fit = False
    # constructor arguments that change what fit learns, and what fit sets
    fit_params: tuple = ()
    fit_attributes: tuple = ()

    def __init__(self, model: BaseModel, alpha: float, debug: bool = False, **kwargs):
        super().__init__(model, **kwargs)
        if model.mode != "regression":
            raise NotImplementedError(f"{type(self).__name__} supports regression models")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.q = None
        self.fitted = False

    def _collect(self, dataset):
        keys = ["y_prob", "y_true"] + (["embed"] if self.needs_embeddings else [])
        data = prepare_numpy_dataset(
            self.model,
            dataset,
            keys,
            forward_kwargs={"embed": True} if self.needs_embeddings else None,
            debug=self.debug,
        )
        if len(data["y_true"]) == 0:
            raise ValueError("dataset is empty")
        prediction = np.asarray(data["y_prob"], dtype=np.float64).reshape(-1)
        truth = np.asarray(data["y_true"], dtype=np.float64).reshape(-1)
        if len(prediction) != len(truth):
            raise ValueError("the model must predict one value per sample")
        embeddings = data.get("embed") if self.needs_embeddings else None
        return prediction, truth, embeddings

    def fit(self, train_dataset: IterableDataset):
        """Fit the helper model on the base model's training data, if the method has one."""
        if not self.needs_fit:
            return
        prediction, truth, embeddings = self._collect(train_dataset)
        self._fit(prediction, truth, embeddings)
        self.fitted = True

    def fit_state(self) -> dict:
        """What :meth:`fit` learned, to reuse with the same model and ``fit_params``."""
        if not self.fitted:
            raise RuntimeError(f"{type(self).__name__} is not fitted")
        return {name: getattr(self, name) for name in self.fit_attributes}

    def load_fit_state(self, state: dict) -> None:
        """Take over another instance's :meth:`fit_state` instead of fitting."""
        if set(state) != set(self.fit_attributes):
            raise ValueError(f"expected {list(self.fit_attributes)}, got {sorted(state)}")
        for name, value in state.items():
            setattr(self, name, value)
        self.fitted = True

    def calibrate(self, cal_dataset: IterableDataset):
        """Calibrate the margin on data not used to train the model or to ``fit``.

        With too few samples for ``alpha`` the margin is infinite.

        Args:
            cal_dataset: Calibration set.
        """
        if self.needs_fit and not self.fitted:
            raise RuntimeError(f"call fit(train_dataset) before calibrating {type(self).__name__}")
        prediction, truth, embeddings = self._collect(cal_dataset)
        scores = self._scores(prediction, truth, embeddings)
        self.q = _query_quantile(scores, self.alpha)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_interval`` of shape (N, 2): lower, upper."""
        if self.q is None:
            raise RuntimeError(f"{type(self).__name__} must be calibrated before forward")
        arguments = {**kwargs, "embed": True} if self.needs_embeddings else kwargs
        pred = self.model(**arguments)
        prediction = pred["y_prob"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        embeddings = pred["embed"].detach().cpu().numpy() if self.needs_embeddings else None
        lower, upper = self._interval(prediction, embeddings)
        pred["y_interval"] = torch.as_tensor(
            np.stack([lower, upper], axis=1), device=pred["y_prob"].device
        )
        if self.needs_embeddings and not kwargs.get("embed", False):
            pred.pop("embed", None)
        return pred


class SplitConformalRegressor(_IntervalPredictor):
    """Split conformal intervals ``prediction +/- q`` (Lei et al., Algorithm 2).

    The score is ``|y - prediction|``; coverage at least ``1 - alpha`` holds for
    exchangeable calibration and test samples. Every interval has the same width.

    Args:
        model: A trained regression model.
        alpha: Target miscoverage in (0, 1).

    Examples:
        >>> from pyhealth.calib.predictioninterval import SplitConformalRegressor
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
        >>> dataset = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"})
        >>> predictor = SplitConformalRegressor(MLP(dataset), alpha=0.2)
        >>> predictor.calibrate(dataset)
        >>> predictor.q > 0
        True
    """

    def _scores(self, prediction, truth, embeddings):
        return np.abs(truth - prediction)

    def _interval(self, prediction, embeddings):
        return prediction - self.q, prediction + self.q


class NormalizedResidualRegressor(_IntervalPredictor):
    """Locally weighted split conformal intervals (Lei et al., Section 5.2).

    A random forest fitted on the training embeddings predicts the size of the
    model's error, ``rho(x)``. The score is ``|y - prediction| / rho(x)`` and the
    interval is ``prediction +/- q * rho(x)``, so harder inputs get wider intervals.

    Call :meth:`fit` on the training data, then :meth:`calibrate`.

    Args:
        model: A trained regression model that returns embeddings.
        alpha: Target miscoverage in (0, 1).
        floor: Added to ``rho(x)``, as a share of the mean training error, so a
            point predicted to be very easy still gets a nonzero width.
        random_state: Seed of the forest.
        n_jobs: Threads that fit the forest (scikit-learn's ``n_jobs``); the forest
            is the same for any number.

    Examples:
        >>> import math
        >>> from pyhealth.calib.predictioninterval import NormalizedResidualRegressor
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
        >>> dataset = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"})
        >>> predictor = NormalizedResidualRegressor(MLP(dataset), alpha=0.2)
        >>> predictor.fit(dataset)
        >>> predictor.calibrate(dataset)
        >>> bool(predictor.q > 0)
        True
    """

    needs_embeddings = True
    needs_fit = True

    fit_params = ("random_state",)
    fit_attributes = ("difficulty", "mean_error")

    def __init__(self, model, alpha, floor: float = 0.1, random_state: int = 0,
                 n_jobs: int | None = None, **kwargs):
        super().__init__(model, alpha, **kwargs)
        if floor <= 0:
            raise ValueError("floor must be positive")
        self.floor = float(floor)
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _fit(self, prediction, truth, embeddings):
        errors = np.abs(truth - prediction)
        self.difficulty = RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(embeddings, errors)
        self.mean_error = max(float(errors.mean()), 1e-12)

    @property
    def offset(self) -> float:
        """``floor`` as a share of the mean training error."""
        return self.floor * self.mean_error

    def _rho(self, embeddings):
        return self.difficulty.predict(embeddings) + self.offset

    def _scores(self, prediction, truth, embeddings):
        return np.abs(truth - prediction) / self._rho(embeddings)

    def _interval(self, prediction, embeddings):
        margin = self.q * self._rho(embeddings)
        return prediction - margin, prediction + margin


class ConformalizedQuantileRegressor(_IntervalPredictor):
    """Conformalized quantile regression (Romano, Patterson, and Candes).

    Two gradient-boosted quantile regressors fitted on the training embeddings
    estimate the ``alpha/2`` and ``1 - alpha/2`` conditional quantiles. The score is
    ``max(lower - y, y - upper)`` and the interval is
    ``[lower - q, upper + q]``; ``q`` may be negative, which shrinks the quantile
    band. The paper trains the quantile model itself; here it is fitted on the base
    model's embeddings, which leaves the base model unchanged and keeps the
    paper's guarantee.

    Call :meth:`fit` on the training data, then :meth:`calibrate`.

    Args:
        model: A trained regression model that returns embeddings.
        alpha: Target miscoverage in (0, 1).
        random_state: Seed of the quantile regressors.

    Examples:
        >>> import math
        >>> from pyhealth.calib.predictioninterval import ConformalizedQuantileRegressor
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
        >>> dataset = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"})
        >>> predictor = ConformalizedQuantileRegressor(MLP(dataset), alpha=0.2)
        >>> predictor.fit(dataset)
        >>> predictor.calibrate(dataset)
        >>> math.isfinite(predictor.q)
        True
    """

    needs_embeddings = True
    needs_fit = True
    fit_params = ("alpha", "random_state")
    fit_attributes = ("quantiles",)

    def __init__(self, model, alpha, random_state: int = 0, **kwargs):
        super().__init__(model, alpha, **kwargs)
        self.random_state = random_state

    def _fit(self, prediction, truth, embeddings):
        self.quantiles = tuple(
            HistGradientBoostingRegressor(
                loss="quantile", quantile=level, random_state=self.random_state
            ).fit(embeddings, truth)
            for level in (self.alpha / 2, 1 - self.alpha / 2)
        )

    def _band(self, embeddings):
        low, high = (model.predict(embeddings) for model in self.quantiles)
        return np.minimum(low, high), np.maximum(low, high)

    def _scores(self, prediction, truth, embeddings):
        low, high = self._band(embeddings)
        return np.maximum(low - truth, truth - high)

    def _interval(self, prediction, embeddings):
        low, high = self._band(embeddings)
        return low - self.q, high + self.q


from .forecast import ConformalForecastIntervals  # imports this package
from .jackknife_plus import CVPlus, JackknifePlusAfterBootstrap  # imports this package
from .mc_dropout import MCDropoutInterval  # imports this package
from .survival import ConformalizedSurvivalDistribution  # last: imports this package
from .drcosarc import DRCOSARC  # imports this package
from .general_censoring import GeneralCensoringCSA  # imports this package
from .enbpi import EnbPI, bootstrap_indices  # imports this package
from .baselines import (  # imports this package
    GaussianResidualInterval,
    UncorrectedResidualQuantile,
)
