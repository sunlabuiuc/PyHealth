"""Streaming prediction intervals for regression that use the order of the residuals.

* :class:`NexCP`: nonexchangeable split conformal prediction, Barber, Candes, Ramdas and Tibshirani, "Conformal prediction beyond
  exchangeability", Annals of Statistics 2023, https://arxiv.org/abs/2202.13415, Eq. 11: the interval is the prediction plus or minus the
  ``1 - alpha`` quantile of the past absolute residuals under fixed weights ``w_i`` with mass ``1 / (1 + sum w)`` placed at infinity.
  Weights decay with age, ``w_i = rho ** (n + 1 - i)``; the paper's experiments use ``rho = 0.99``.
* :class:`SPCI`: sequential predictive conformal inference, Xu and Xie, ICML 2023, https://arxiv.org/abs/2212.03463, Algorithm 1: a quantile random
  forest predicts the quantiles of the next residual from the ``w`` residuals before it, and the interval uses the quantile pair of shortest width.

Both predict one row at a time in the order given and use the true value of a row only after it has been predicted (pass the label key to
``forward``). The residuals of the calibration set, in the order of that set, start the history.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..utils import prepare_numpy_dataset
from .aci import AdaptiveConformalInference

__all__ = ["SPCI", "NexCP", "weighted_quantile"]


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float, infinite_weight: float = 0.0) -> float:
    """Smallest value whose cumulative weight reaches ``probability``; ``infinite_weight`` is extra mass at +infinity.

    Weights are normalised by ``sum(weights) + infinite_weight``.

    Examples:
        >>> weighted_quantile(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0]), 0.5)
        2.0
        >>> weighted_quantile(np.array([1.0, 2.0]), np.array([1.0, 1.0]), 0.9, infinite_weight=1.0)
        inf
    """
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(np.asarray(weights, dtype=np.float64)[order]) / (float(np.sum(weights)) + infinite_weight)
    index = int(np.searchsorted(cumulative, probability - 1e-12, side="left"))
    return float(np.asarray(values)[order][index]) if index < len(cumulative) else math.inf


class _SequentialIntervals(AdaptiveConformalInference):
    """Shared streaming loop: predict a row, then learn its residual."""

    def __init__(self, model, alpha: float, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, gamma=0.005, window=None, debug=debug, **kwargs)
        if self.task_mode != "regression":
            raise NotImplementedError(f"{type(self).__name__} produces intervals and supports regression models only")
        self._signed = None
        self._history = None

    def calibrate(self, cal_dataset):
        data = prepare_numpy_dataset(self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug)
        if len(data["y_true"]) == 0:
            raise ValueError("calibration dataset is empty")
        self._signed = np.asarray(data["y_true"], dtype=np.float64).reshape(-1) - np.asarray(data["y_prob"], dtype=np.float64).reshape(-1)
        self._calibration_scores = np.abs(self._signed)
        self._check_calibration(len(self._signed))
        self.reset()

    def _check_calibration(self, n: int) -> None:
        pass

    def reset(self):
        if self._signed is None:
            raise RuntimeError("calibrate() first")
        self._history = list(self._signed)
        self.alpha_t = self.alpha
        self._restart()

    def _restart(self) -> None:
        pass

    def _offsets(self) -> tuple[float, float]:           # (lower, upper) offsets from the point prediction for the next row
        raise NotImplementedError

    def _observe(self, residual: float) -> None:
        self._history.append(float(residual))

    def forward(self, **kwargs):
        """``y_prob`` and ``y_interval`` for every row, in order.

        A label in ``kwargs`` is used as feedback only and is not passed to the model.
        The output then holds it as ``y_true``, with ``loss``, the mean squared error.
        """
        if self._history is None:
            raise RuntimeError(f"{type(self).__name__} must be calibrated before forward")
        labels = kwargs.pop(self.label_key, None)
        pred = self.model(**kwargs)
        device = pred["y_prob"].device
        point = pred["y_prob"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        target = None
        if labels is not None:
            target = torch.as_tensor(labels).detach().to(device)
            labels = target.cpu().numpy().astype(np.float64).reshape(-1)
            if len(labels) != len(point):
                raise ValueError("one label per row is needed for feedback")
        intervals = []
        for i in range(len(point)):
            low, high = self._offsets()
            intervals.append([point[i] + low, point[i] + high])
            if labels is not None:
                self._observe(labels[i] - point[i])
        pred["y_interval"] = torch.as_tensor(np.asarray(intervals), device=device)
        pred["alpha_t"] = torch.full((len(point),), self.alpha, device=device, dtype=torch.float64)
        if target is not None:
            pred["y_true"] = target
            errors = pred["y_prob"].reshape(-1) - target.reshape(-1).to(pred["y_prob"].dtype)
            pred["loss"] = torch.mean(errors**2)  # Trainer.inference needs a loss
        return pred


class NexCP(_SequentialIntervals):
    """Nonexchangeable split conformal prediction with recency weights (Barber et al. 2023, Eq. 11), see the module description.

    With ``n`` residuals in the history (the calibration residuals, then every residual observed so far) the next interval is the prediction
    plus or minus the ``1 - alpha`` quantile of ``sum_i w_i / (1 + sum w) * delta_{|R_i|} + 1 / (1 + sum w) * delta_{+inf}`` with
    ``w_i = rho ** (n + 1 - i)``. ``rho = 1`` is split conformal. Residuals older than ``ceil(log(tolerance) / log(rho))`` steps carry weight
    below ``tolerance`` and are left out of the sort (default tolerance 1e-12, which changes no quantile in practice).

    Args:
        model: A trained regression model.
        alpha: Target miscoverage in (0, 1).
        rho: Decay in (0, 1], 0.99 as in the paper's experiments.
        tolerance: Weight below which old residuals are dropped; 0 keeps all.

    Examples:
        >>> from pyhealth.calib.predictionset import NexCP
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(60)]
        >>> data = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True)
        >>> predictor = NexCP(MLP(data), alpha=0.2)
        >>> predictor.calibrate(data)
        >>> batch = next(iter(get_dataloader(data, batch_size=4)))
        >>> tuple(predictor(**batch)["y_interval"].shape)
        (4, 2)
    """

    def __init__(self, model, alpha: float, rho: float = 0.99, tolerance: float = 1e-12, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, debug=debug, **kwargs)
        if not 0.0 < float(rho) <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        if not 0.0 <= float(tolerance) < 1.0:
            raise ValueError("tolerance must be in [0, 1)")
        self.rho = float(rho)
        self.tolerance = float(tolerance)
        self._keep = None if self.rho == 1.0 or self.tolerance == 0.0 else math.ceil(math.log(self.tolerance) / math.log(self.rho))

    def _offsets(self):
        recent = np.abs(np.asarray(self._history[-self._keep:] if self._keep else self._history))
        n = len(recent)
        # the history has length n_total; only the last n are used, their weights are rho ** (n_total + 1 - i) = rho ** (age) with age 1 for the newest
        weights = self.rho ** np.arange(n, 0, -1, dtype=np.float64)
        threshold = weighted_quantile(recent, weights, 1.0 - self.alpha, infinite_weight=1.0)
        return -threshold, threshold


class SPCI(_SequentialIntervals):
    """Sequential predictive conformal inference (Xu and Xie 2023, Algorithm 1), see the module description.

    A quantile random forest (Meinshausen 2006) is trained on pairs (the ``lags`` residuals before a residual, that residual) taken from the
    most recent ``history`` residuals. Its conditional quantiles ``Q(p)`` for the lags before the new row give the interval
    ``[prediction + Q(b), prediction + Q(1 - alpha + b)]`` where ``b`` in ``[0, alpha]`` minimises the width. After the row's label is observed
    the new residual enters and the oldest leaves (a window of constant size). The paper refits the forest at every step (``stride = 1``). A larger
    ``stride`` refits it only every ``stride`` rows to save time; the lags of every row are still the newest residuals, so only the forest's training data
    are up to ``stride - 1`` rows old.

    The paper does not fix the number of lags, the forest size, the leaf size or the grid for ``b``; the defaults here are ours. The choice of the narrowest
    pair among noisy quantile estimates makes finite-sample coverage slightly below nominal, and the paper reports undercoverage when the residual scale changes abruptly.

    Args:
        model: A trained regression model.
        alpha: Target miscoverage in (0, 1).
        lags: Number of past residuals used as features (default 10).
        history: Residuals kept for training the forest; ``None`` keeps as many as the calibration set has.
        stride: Rows between refits of the forest (default 1, as published); features always use the newest residuals.
        n_trees: Trees in the forest (default 50).
        min_samples_leaf: Smallest leaf of the forest, default 50, capped at a quarter of the training pairs. On independent normal residuals
            at the 90 percent target a leaf of 5 gave 85 percent coverage, 20 gave 87.5 and 50 gave 88.6; the default follows that check.
        beta_grid: Number of values of ``b`` searched in ``[0, alpha]`` (default 21).
        seed: Seed of the forest.

    Examples:
        >>> from pyhealth.calib.predictionset import SPCI
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MLP
        >>> samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(60)]
        >>> data = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True)
        >>> predictor = SPCI(MLP(data), alpha=0.2, n_trees=5)
        >>> predictor.calibrate(data)
        >>> batch = next(iter(get_dataloader(data, batch_size=4)))
        >>> tuple(predictor(**batch)["y_interval"].shape)
        (4, 2)
    """

    def __init__(self, model, alpha: float, lags: int = 10, history: int | None = None, stride: int = 1, n_trees: int = 50,
                 min_samples_leaf: int = 50, beta_grid: int = 21, seed: int = 0, debug: bool = False, **kwargs) -> None:
        super().__init__(model, alpha, debug=debug, **kwargs)
        for name, value in (("lags", lags), ("stride", stride), ("n_trees", n_trees), ("min_samples_leaf", min_samples_leaf), ("beta_grid", beta_grid)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if history is not None and (not isinstance(history, int) or history < lags + 10):
            raise ValueError("history must be an integer of at least lags + 10, or None")
        self.lags, self.stride, self.n_trees, self.min_samples_leaf, self.beta_grid, self.seed = lags, stride, n_trees, min_samples_leaf, beta_grid, seed
        self.history = history
        self._forest = None

    def _check_calibration(self, n: int) -> None:
        if n < self.lags + 30:
            raise ValueError(f"SPCI needs at least lags + 30 = {self.lags + 30} calibration residuals, got {n}")

    def _restart(self) -> None:
        self._window = self.history or len(self._signed)
        self._history = self._history[-(self._window + self.lags):]
        self._forest = None
        self._since_refit = 0
        self._refits = 0

    def _refit(self) -> None:
        from sklearn.ensemble import RandomForestRegressor

        e = np.asarray(self._history, dtype=np.float64)
        w = self.lags
        features = np.stack([e[j:j + w] for j in range(len(e) - w)])     # pairs: features e[j : j + w], target e[j + w]
        targets = e[w:]
        forest = RandomForestRegressor(n_estimators=self.n_trees, min_samples_leaf=max(1, min(self.min_samples_leaf, len(targets) // 4)),
                                       random_state=self.seed + self._refits, n_jobs=1)
        forest.fit(features, targets)
        self._refits += 1
        order = np.argsort(targets, kind="stable")
        self._forest = forest
        self._train_leaves = forest.apply(features)                      # [pairs, trees]
        self._train_targets = targets
        self._sorted_targets = targets[order]
        self._order = order
        self._since_refit = 0

    def _offsets(self):
        if self._forest is None or self._since_refit >= self.stride:
            self._refit()
        self._since_refit += 1
        query = self._forest.apply(np.asarray(self._history[-self.lags:], dtype=np.float64)[None, :])[0]      # leaves of the newest lags
        leaves = self._train_leaves
        weights = np.zeros(len(self._train_targets))
        for tree in range(leaves.shape[1]):
            same = leaves[:, tree] == query[tree]
            weights[same] += 1.0 / same.sum()
        weights /= leaves.shape[1]
        sorted_targets, cumulative = self._sorted_targets, np.cumsum(weights[self._order])

        def quantile(p: float) -> float:
            return float(sorted_targets[min(int(np.searchsorted(cumulative, p - 1e-12, side="left")), len(sorted_targets) - 1)])

        betas = np.linspace(0.0, self.alpha, self.beta_grid)
        widths = [quantile(1.0 - self.alpha + b) - quantile(b) for b in betas]
        best = betas[int(np.argmin(widths))]
        return quantile(best), quantile(1.0 - self.alpha + best)

    def _observe(self, residual: float) -> None:
        self._history.append(float(residual))
        self._history = self._history[-(self._window + self.lags):]
