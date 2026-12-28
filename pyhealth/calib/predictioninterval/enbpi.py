"""
EnbPI: conformal prediction intervals from a bootstrap ensemble, without a data split.

Paper:

    Xu, Chen, and Yao Xie. "Conformal Prediction Interval for Dynamic Time-Series."
    ICML 2021. https://arxiv.org/abs/2010.09107
"""

from collections.abc import Sequence

import numpy as np
import torch

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.datasets import get_dataloader

__all__ = ["EnbPI", "bootstrap_indices"]


def bootstrap_indices(
    n_samples: int, n_models: int = 30, block_size: int = 1, random_state: int = 0
) -> np.ndarray:
    """Training rows of each ensemble member, drawn with replacement.

    With ``block_size`` above 1, runs of consecutive rows are drawn together,
    starting at any row (a moving block bootstrap, for dependent data), so every
    row can be drawn; 1 is the ordinary bootstrap.

    Returns:
        An integer array of shape ``(n_models, n_samples)``.

    Examples:
        >>> from pyhealth.calib.predictioninterval import bootstrap_indices
        >>> bootstrap_indices(6, n_models=2, block_size=3).shape
        (2, 6)
    """
    if n_samples < 1 or n_models < 2 or not 1 <= block_size <= n_samples:
        raise ValueError("need n_samples >= 1, n_models >= 2 and 1 <= block_size <= n_samples")
    rng = np.random.default_rng(random_state)
    starts = np.arange(n_samples - block_size + 1)
    needed = int(np.ceil(n_samples / block_size))
    chosen = rng.choice(starts, size=(n_models, needed), replace=True)
    rows = chosen[:, :, None] + np.arange(block_size)

    return rows.reshape(n_models, -1)[:, :n_samples]


def _sorted_quantiles(values: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``np.quantile`` (linear) of an array that is already sorted."""
    if np.isnan(values[-1]):  # NaN sorts last, and np.quantile then returns NaN
        return np.full(len(q), np.nan)
    at = (len(values) - 1) * q
    below = np.floor(at).astype(np.intp)
    low, high = values[below], values[np.minimum(below + 1, len(values) - 1)]
    share, step = at - below, high - low
    return np.where(share >= 0.5, high - step * (1 - share), low + step * share)


def _replace_sorted(values: np.ndarray, old: float, new: float) -> None:
    """Take ``old`` out of a sorted array and put ``new`` in, in place."""
    i, j = np.searchsorted(values, (old, new))
    if j > i:
        values[i : j - 1] = values[i + 1 : j]
        values[j - 1] = new
    else:
        values[j + 1 : i + 1] = values[j:i]
        values[j] = new


class EnbPI(SetPredictor):
    """Ensemble batch prediction intervals (Xu and Xie, Algorithm 1) for regression.

    ``models[b]`` must have been trained on rows ``indices[b]`` of the training data
    (see :func:`bootstrap_indices`). :meth:`fit` gives every training row a
    leave-one-out prediction, the mean of the models that did not train on it, and
    keeps the signed errors. A new input is predicted by the mean of those
    leave-one-out predictors, and its interval is the prediction plus the ``beta`` and
    ``1 - alpha + beta`` quantiles of the errors, with ``beta`` in ``[0, alpha]``
    chosen for the shortest interval. After every ``update_every`` predictions their
    true values are used: the new errors enter and the oldest leave, so the window
    keeps the training size. No data is set aside, and the models are never refit.

    :meth:`calibrate` is optional. It runs held-out data through the same online
    update before testing, which the algorithm treats like any earlier part of the
    stream.

    The coverage guarantee is approximate: it holds as the data grow, for stationary
    errors and a consistent base learner, not for finite samples.

    Args:
        models: The trained regression models, one per bootstrap sample.
        indices: Their training rows, shape ``(len(models), n_train)``.
        alpha: Target miscoverage in (0, 1).
        update_every: The paper's batch size ``s``.
        n_beta: Number of values of ``beta`` searched.
        debug: Read only every tenth batch of 32 rows, for a quick run.

    Examples:
        >>> from pyhealth.calib.predictioninterval import EnbPI, bootstrap_indices
        >>> rows = bootstrap_indices(len(train_dataset), n_models=30)  # doctest: +SKIP
        >>> models = [train(train_dataset.subset(list(r))) for r in rows]  # doctest: +SKIP
        >>> predictor = EnbPI(models, rows, alpha=0.1)  # doctest: +SKIP
        >>> predictor.fit(train_dataset)  # doctest: +SKIP
        >>> predictor(**batch)["y_interval"]  # doctest: +SKIP
    """

    requires_feedback = True
    fit_params: tuple = ()  # what is fitted depends on the models and their rows only

    def __init__(
        self,
        models: Sequence[torch.nn.Module],
        indices: np.ndarray,
        alpha: float = 0.1,
        update_every: int = 1,
        n_beta: int = 101,
        debug: bool = False,
        **kwargs,
    ):
        models = list(models)
        super().__init__(models[0] if models else None, **kwargs)
        indices = np.asarray(indices)
        if len(models) < 2 or indices.ndim != 2 or len(indices) != len(models):
            raise ValueError("pass at least two models and one row of training indices each")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a float in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if int(update_every) != update_every or update_every < 1 or n_beta < 1:
            raise ValueError("update_every and n_beta must be positive integers")
        if any(m.mode != "regression" for m in models):
            raise NotImplementedError("EnbPI supports regression models")
        for module in models:
            for param in module.parameters():
                param.requires_grad = False
            module.eval()

        self.members = torch.nn.ModuleList(models)
        self.indices = indices
        self.device = models[0].device
        self.alpha = float(alpha)
        self.update_every = int(update_every)
        self.betas = np.linspace(0.0, self.alpha, int(n_beta))
        self.debug = debug
        self.weights = None
        self._sorted, self._sorted_of = None, None  # the window in order of size

    def _predict_all(self, dataset):
        """Every member's predictions (models, rows), the true values and the rows read.

        The data is read once and every member sees each batch: reading it once per
        member makes loading, not the models, most of the work.
        """
        predictions, truth, rows = [], [], []
        with torch.no_grad():
            for index, batch in enumerate(get_dataloader(dataset, 32, shuffle=False)):
                if self.debug and index % 10 != 0:
                    continue
                outputs = [member(**batch) for member in self.members]
                size = len(outputs[-1]["y_true"])
                rows.append(np.arange(index * 32, index * 32 + size))
                predictions.append(np.stack([o["y_prob"].cpu().numpy().reshape(-1) for o in outputs]))
                truth.append(outputs[-1]["y_true"].cpu().numpy().reshape(-1))
        return (
            np.concatenate(predictions, axis=1).astype(np.float64),
            np.concatenate(truth).astype(np.float64),
            np.concatenate(rows),
        )

    def fit(self, train_dataset):
        """Compute the leave-one-out errors on the data the ensemble was drawn from.

        Args:
            train_dataset: The training data, in the order ``indices`` refers to.
        """
        n = len(train_dataset)
        if self.indices.shape[1] != n or self.indices.max() >= n or self.indices.min() < 0:
            raise ValueError("indices do not refer to this training data")
        predictions, truth, seen = self._predict_all(train_dataset)
        left_out = np.ones((n, len(self.members)), dtype=bool)
        for b, rows in enumerate(self.indices):
            left_out[rows, b] = False
        left_out = left_out[seen]  # debug reads only every tenth batch
        count = left_out.sum(axis=1)
        usable = count > 0  # a row in every sample has no leave-one-out prediction
        if not usable.any():
            raise ValueError("every training row is in every sample; use more models")
        share = left_out[usable] / count[usable, None]
        # the mean over rows i of the mean of the members that left i out
        self.weights = share.mean(axis=0)
        errors = truth[usable] - (share * predictions.T[usable]).sum(axis=1)
        self._fitted_errors = errors
        self._window = errors.copy()
        self._start = errors.copy()
        self._pending = []

    def fit_state(self) -> dict:
        """What :meth:`fit` learned, to reuse with the same models and rows."""
        self._require_fit()
        return {"weights": self.weights, "errors": self._fitted_errors}

    def load_fit_state(self, state: dict) -> None:
        """Take over another instance's :meth:`fit_state` instead of fitting."""
        if set(state) != {"weights", "errors"} or len(state["weights"]) != len(self.members):
            raise ValueError("not the fit of this ensemble")
        self.weights = state["weights"]
        self._fitted_errors = state["errors"]
        self._window = self._fitted_errors.copy()
        self._start = self._fitted_errors.copy()
        self._pending = []

    def calibrate(self, cal_dataset):
        """Run held-out data through the online update (optional).

        Args:
            cal_dataset: Data used to train no member, in time order if there is one.
        """
        self._require_fit()
        predictions, truth, _ = self._predict_all(cal_dataset)
        self._window = self._fitted_errors.copy()
        self._pending = []
        for center, value in zip(self.weights @ predictions, truth):
            self._observe(value - center)
        self._start = self._window.copy()
        self._pending = []

    def reset(self):
        """Forget the test outcomes seen so far."""
        self._require_fit()
        self._window = self._start.copy()
        self._pending = []

    def _require_fit(self):
        if self.weights is None:
            raise RuntimeError("EnbPI must be fitted on the training data first")

    def _observe(self, error):
        self._pending.append(error)
        if len(self._pending) == self.update_every:
            size, new = len(self._window), len(self._pending)
            joined = np.concatenate([self._window, self._pending])
            if self._sorted_of is self._window and new < size:
                # keep the order up to date instead of sorting again for every row
                for old, value in zip(joined[:new], joined[size:]):
                    _replace_sorted(self._sorted, old, value)
                self._window = self._sorted_of = joined[-size:]
            else:
                self._window = joined[-size:]
            self._pending = []

    def _bounds(self):
        if self._sorted_of is not self._window:
            self._sorted, self._sorted_of = np.sort(self._window), self._window
        low = _sorted_quantiles(self._sorted, self.betas)
        high = _sorted_quantiles(self._sorted, np.minimum(1 - self.alpha + self.betas, 1.0))
        best = int(np.argmin(high - low))
        return low[best], high[best]

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Predict intervals row by row.

        With the label in ``kwargs``, each outcome is used after its own prediction.

        Returns:
            ``y_prob`` (the ensemble prediction), ``y_interval`` of shape (N, 2) and,
            when labels are given, ``y_true`` and ``loss`` (the mean squared error).
        """
        self._require_fit()
        label_key = self.members[0].label_keys[0]
        label = kwargs.pop(label_key, None)
        outputs = [member(**kwargs)["y_prob"].detach().cpu().numpy().reshape(-1) for member in self.members]
        centers = self.weights @ np.stack(outputs).astype(np.float64)
        truth = None if label is None else np.asarray(torch.as_tensor(label).cpu(), np.float64).reshape(-1)

        intervals = np.empty((len(centers), 2))
        for row, center in enumerate(centers):
            low, high = self._bounds()
            intervals[row] = center + low, center + high
            if truth is not None:
                self._observe(truth[row] - center)

        out = {
            "y_prob": torch.as_tensor(centers, device=self.device)[:, None],
            "y_interval": torch.as_tensor(intervals, device=self.device),
        }
        if label is not None:
            out["y_true"] = torch.as_tensor(label, device=self.device)
            errors = out["y_prob"].reshape(-1) - out["y_true"].reshape(-1).to(out["y_prob"].dtype)
            out["loss"] = torch.mean(errors**2)  # Trainer.inference needs a loss
        return out
