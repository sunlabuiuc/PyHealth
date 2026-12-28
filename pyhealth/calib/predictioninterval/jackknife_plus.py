"""Distribution-free regression intervals from resampled models: CV+, CV-minmax and the jackknife+-after-bootstrap.

Papers:

    Barber, Rina Foygel, Emmanuel J. Candes, Aaditya Ramdas, and Ryan J. Tibshirani. "Predictive inference with the jackknife+." Annals of Statistics 2021.
    https://arxiv.org/abs/1905.02928  (CV+, eq. 11; the jackknife+ is CV+ with K = n; jackknife-minmax, eq. 10)

    Kim, Byol, Chen Xu, and Rina Foygel Barber. "Predictive inference is free with the jackknife+-after-bootstrap." NeurIPS 2020.
    https://arxiv.org/abs/2002.09025  (Algorithm 2)

Both build the interval from the training data only (no calibration split): every training point gets a prediction from models that did not see it, its absolute
residual ``R_i`` is kept, and a test point's interval is ``[q^-{mu_{-i}(x) - R_i}, q^+{mu_{-i}(x) + R_i}]`` where ``q^+`` is the ``ceil((1 - alpha)(n + 1))``-th smallest
value (``+inf`` if that exceeds ``n``) and ``q^-`` the ``floor(alpha (n + 1))``-th smallest (``-inf`` if it is 0). The worst-case guarantee is ``1 - 2 alpha`` (Theorem 4 of
the first paper for CV+, Theorem 1 of the second for the jackknife+-after-bootstrap with a Binomial number of models, which the fixed number used in practice approximates).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.datasets import get_dataloader

__all__ = ["CVPlus", "JackknifePlusAfterBootstrap", "conformal_ranks"]


def conformal_ranks(n: int, alpha: float) -> tuple[int, int]:
    """``(floor(alpha (n + 1)), ceil((1 - alpha)(n + 1)))``: the ranks of the lower and upper quantiles of ``n`` values (rounded against float noise).

    Examples:
        >>> conformal_ranks(9, 0.1), conformal_ranks(99, 0.05), conformal_ranks(10, 0.01)
        ((1, 9), (5, 95), (0, 11))
    """
    return int(np.floor(round(alpha * (n + 1), 8))), int(np.ceil(round((1.0 - alpha) * (n + 1), 8)))


def _bounds(lower: np.ndarray, upper: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Per test column: the low-rank value of ``lower`` and the high-rank value of ``upper`` (each ``(n, batch)``), infinite when the rank is out of range."""
    n = lower.shape[0]
    low_rank, high_rank = conformal_ranks(n, alpha)
    low = np.full(lower.shape[1], -np.inf) if low_rank < 1 else np.partition(lower, low_rank - 1, axis=0)[low_rank - 1]
    high = np.full(upper.shape[1], np.inf) if high_rank > n else np.partition(upper, high_rank - 1, axis=0)[high_rank - 1]
    return low, high


def _bounds_many(lower: np.ndarray, upper: np.ndarray, alphas) -> np.ndarray:
    """:func:`_bounds` for several levels at once, ``(len(alphas), batch, 2)``; one partition per side serves every level.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> lower, upper = rng.normal(size=(50, 3)) - 1, rng.normal(size=(50, 3)) + 1
        >>> many = _bounds_many(lower, upper, [0.1, 0.3])
        >>> all(np.allclose(many[i].T, _bounds(lower, upper, a)) for i, a in enumerate([0.1, 0.3]))
        True
    """
    n = lower.shape[0]
    ranks = [conformal_ranks(n, alpha) for alpha in alphas]
    low_at = sorted({low - 1 for low, _ in ranks if low >= 1})
    high_at = sorted({high - 1 for _, high in ranks if high <= n})
    low_part = np.partition(lower, low_at, axis=0) if low_at else None
    high_part = np.partition(upper, high_at, axis=0) if high_at else None
    out = np.empty((len(alphas), lower.shape[1], 2))
    for i, (low, high) in enumerate(ranks):
        out[i, :, 0] = -np.inf if low < 1 else low_part[low - 1]
        out[i, :, 1] = np.inf if high > n else high_part[high - 1]
    return out


def _predict_members(members, dataset, debug: bool = False):
    """Every member's predictions ``(models, rows)``, the true values and the positions of the rows read; the data is read once for all members.

    ``debug`` reads only every tenth batch.
    """
    predictions, truth, rows = [], [], []
    with torch.no_grad():
        for index, batch in enumerate(get_dataloader(dataset, 32, shuffle=False)):
            if debug and index % 10 != 0:
                continue
            outputs = [member(**batch) for member in members]
            predictions.append(np.stack([o["y_prob"].cpu().numpy().reshape(-1) for o in outputs]))
            truth.append(outputs[-1]["y_true"].cpu().numpy().reshape(-1))
            rows.append(32 * index + np.arange(len(truth[-1])))
    return np.concatenate(predictions, axis=1).astype(np.float64), np.concatenate(truth).astype(np.float64), np.concatenate(rows)


class _ResidualEnsemble(SetPredictor):
    """Shared checks, member handling and output of the two methods."""

    fit_params: tuple = ()  # what is fitted depends on the models and their training rows only

    def __init__(self, models: Sequence[torch.nn.Module], alpha: float, debug: bool, **kwargs):
        models = list(models)
        super().__init__(models[0] if models else None, **kwargs)
        if len(models) < 2:
            raise ValueError("pass at least two models")
        self._check_alpha(alpha)
        if any(m.mode != "regression" for m in models):
            raise NotImplementedError(f"{type(self).__name__} supports regression models")
        for module in models:
            for param in module.parameters():
                param.requires_grad = False
            module.eval()
        self.members = torch.nn.ModuleList(models)
        self.device = models[0].device
        self.alpha = float(alpha)
        self.debug = debug
        self.errors = None

    @staticmethod
    def _check_alpha(alpha):
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")

    def _require_fit(self):
        if self.errors is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted on the training data first")

    def calibrate(self, cal_dataset=None):
        """Nothing to do: the intervals use the training data only (a calibration split is not used)."""
        self._require_fit()

    def _centers(self, predictions: np.ndarray) -> np.ndarray:  # (models, batch) -> (n, batch)
        raise NotImplementedError

    def _interval_many(self, predictions: np.ndarray, alphas) -> np.ndarray:  # (models, batch) -> (len(alphas), batch, 2)
        centers = self._centers(predictions)
        return _bounds_many(centers - self.errors[:, None], centers + self.errors[:, None], alphas)

    def _interval(self, predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        both = self._interval_many(predictions, [self.alpha])[0]
        return both[:, 0], both[:, 1]

    def forward_many(self, alphas, **kwargs) -> dict:
        """The outputs of :meth:`forward` for several levels in one pass, as NumPy arrays.

        Returns ``y_prob``, ``y_true`` (when labelled) and ``y_intervals`` of shape ``(N, len(alphas), 2)``.
        """
        self._require_fit()
        alphas = list(alphas)
        for alpha in alphas:
            self._check_alpha(alpha)
        outputs = [member(**kwargs) for member in self.members]
        predictions = np.stack([o["y_prob"].detach().cpu().numpy().reshape(-1) for o in outputs]).astype(np.float64)
        out = {"y_prob": predictions.mean(axis=0), "y_intervals": self._interval_many(predictions, alphas).transpose(1, 0, 2)}
        if "y_true" in outputs[-1]:
            out["y_true"] = outputs[-1]["y_true"].detach().cpu().numpy().reshape(-1)
        return out

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Intervals for a batch.

        Returns:
            ``y_prob`` (the mean of the members), ``y_interval`` of shape ``(N, 2)`` and, when the label is in ``kwargs``, ``y_true`` and ``loss`` (the mean squared error).
        """
        self._require_fit()
        outputs = [member(**kwargs) for member in self.members]
        predictions = np.stack([o["y_prob"].detach().cpu().numpy().reshape(-1) for o in outputs]).astype(np.float64)
        low, high = self._interval(predictions)
        like = outputs[0]["y_prob"]
        out = {
            "y_prob": torch.as_tensor(predictions.mean(axis=0), dtype=like.dtype, device=like.device),
            "y_interval": torch.as_tensor(np.stack([low, high], axis=1), dtype=like.dtype, device=like.device),
        }
        if "y_true" in outputs[-1]:
            out["y_true"] = outputs[-1]["y_true"]
            errors = out["y_prob"] - out["y_true"].reshape(-1).to(like.dtype)
            out["loss"] = torch.mean(errors**2)  # Trainer.inference needs a loss
        return out


class CVPlus(_ResidualEnsemble):
    """K-fold CV+ (Barber et al., eq. 11) and CV-minmax for regression.

    ``models[k]`` must have been trained on the training rows outside fold ``k``; ``fold_of_row[i]`` is the fold of training row ``i`` (put all rows of
    a patient in the same fold, so that no model has seen a patient it is scored on). :meth:`fit` gives every training row the
    prediction of the model that did not train on it and keeps the absolute residuals. With ``variant="plus"`` the interval is
    ``[q^-{mu_{-k(i)}(x) - R_i}, q^+{mu_{-k(i)}(x) + R_i}]``; with ``"minmax"`` it is ``[min_k mu_{-k}(x) - q^+{R_i}, max_k mu_{-k}(x) + q^+{R_i}]``, which is
    conservative (the K-fold analogue of the jackknife-minmax, eq. 10; the paper's guarantee of ``1 - alpha``, Theorem 3, is stated for ``K = n``).

    Args:
        models: The trained regression models, one per fold.
        fold_of_row: Integer fold of each training row, in ``0 .. len(models) - 1``, every fold used.
        alpha: Target miscoverage in (0, 1).
        variant: ``"plus"`` or ``"minmax"``.
        debug: :meth:`fit` reads only every tenth batch. A quick check of a pipeline: the intervals then rest on those rows only.

    Examples:
        >>> predictor = CVPlus(models, fold_of_row, alpha=0.1)  # doctest: +SKIP
        >>> predictor.fit(train_dataset)  # doctest: +SKIP
        >>> predictor(**batch)["y_interval"]  # doctest: +SKIP
    """

    def __init__(self, models: Sequence[torch.nn.Module], fold_of_row, alpha: float = 0.1, variant: str = "plus", debug: bool = False, **kwargs):
        super().__init__(models, alpha, debug, **kwargs)
        if variant not in ("plus", "minmax"):
            raise ValueError("variant must be 'plus' or 'minmax'")
        folds = np.asarray(fold_of_row)
        if folds.ndim != 1 or not np.issubdtype(folds.dtype, np.integer) or folds.min() < 0 or folds.max() >= len(models) or len(np.unique(folds)) != len(models):
            raise ValueError("fold_of_row must give each training row a fold in 0..len(models)-1, every fold used")
        self.variant = variant
        self.fold_of_row = folds

    def fit(self, train_dataset):
        """Absolute out-of-fold residuals of the training data (``train_dataset`` in the order ``fold_of_row`` refers to)."""
        n = len(train_dataset)
        if len(self.fold_of_row) != n:
            raise ValueError("fold_of_row does not refer to this training data")
        predictions, truth, self.rows = _predict_members(self.members, train_dataset, self.debug)
        self.errors = np.abs(truth - predictions[self.fold_of_row[self.rows], np.arange(len(self.rows))])

    def fit_state(self) -> dict:
        """What :meth:`fit` learned, to reuse with the same models and folds."""
        self._require_fit()
        return {"errors": self.errors, "rows": self.rows}

    def load_fit_state(self, state: dict) -> None:
        """Take over another instance's :meth:`fit_state` instead of fitting."""
        if set(state) != {"errors", "rows"} or len(state["errors"]) != len(state["rows"]) or np.max(state["rows"]) >= len(self.fold_of_row):
            raise ValueError("not the fit of these folds")
        self.errors, self.rows = state["errors"], state["rows"]

    def _centers(self, predictions):
        return predictions[self.fold_of_row[self.rows]]

    def _interval_many(self, predictions, alphas):
        if self.variant == "plus":
            return super()._interval_many(predictions, alphas)
        n = len(self.errors)
        ordered = np.sort(self.errors)
        out = np.empty((len(alphas), predictions.shape[1], 2))
        for i, alpha in enumerate(alphas):
            _, high_rank = conformal_ranks(n, alpha)
            spread = np.inf if high_rank > n else ordered[high_rank - 1]
            out[i, :, 0], out[i, :, 1] = predictions.min(axis=0) - spread, predictions.max(axis=0) + spread
        return out


class JackknifePlusAfterBootstrap(_ResidualEnsemble):
    """Jackknife+-after-bootstrap (Kim, Xu and Barber, Algorithm 2) for regression, with the mean as the aggregation.

    ``models[b]`` must have been trained on the training rows ``indices[b]`` (see :func:`~pyhealth.calib.predictioninterval.bootstrap_indices`). Training row ``i``'s
    leave-one-out predictor is the mean of the models whose sample does not contain ``i``; its residual ``R_i`` and the interval follow the module description. Rows in
    every sample have no such predictor and are left out (about ``0.63^B`` of them). ``groups`` (a group id per training row, e.g. the patient) makes a model count as
    out of bag for a row only if it saw no row of the same group, which keeps a patient's other rows from helping predict it; the paper's rows are independent. For time series, where residuals should follow
    the newest outcomes, see :class:`~pyhealth.calib.predictioninterval.EnbPI`.

    Args:
        models: The trained regression models, one per bootstrap sample.
        indices: Their training rows, shape ``(len(models), n_train)``.
        alpha: Target miscoverage in (0, 1).
        groups: Optional integer group of each training row. The cited theorem assumes independent rows: the guarantee is not established for
            grouped ones.
        debug: :meth:`fit` reads only every tenth batch. A quick check of a pipeline: the intervals then rest on those rows only.

    Examples:
        >>> predictor = JackknifePlusAfterBootstrap(models, indices, alpha=0.1)  # doctest: +SKIP
        >>> predictor.fit(train_dataset)  # doctest: +SKIP
    """

    def __init__(self, models: Sequence[torch.nn.Module], indices: np.ndarray, alpha: float = 0.1, groups=None, debug: bool = False, **kwargs):
        super().__init__(models, alpha, debug, **kwargs)
        indices = np.asarray(indices)
        if indices.ndim != 2 or len(indices) != len(models):
            raise ValueError("pass one row of training indices per model")
        self.indices = indices
        self.groups = None if groups is None else np.asarray(groups)
        if self.groups is not None and self.groups.shape != (indices.shape[1],):
            raise ValueError("groups must give one id per training row")
        self.share = None

    def fit(self, train_dataset):
        """Leave-one-out (out-of-bag) predictions and absolute residuals of the training data, in the order ``indices`` refers to."""
        n = len(train_dataset)
        if self.indices.shape[1] != n or self.indices.max() >= n or self.indices.min() < 0:
            raise ValueError("indices do not refer to this training data")
        predictions, truth, seen = _predict_members(self.members, train_dataset, self.debug)
        if self.groups is None:
            out_of_bag = np.ones((n, len(self.members)), dtype=bool)
            for b, rows in enumerate(self.indices):
                out_of_bag[rows, b] = False
        else:
            _, codes = np.unique(self.groups, return_inverse=True)
            in_bag = np.zeros((codes.max() + 1, len(self.members)), dtype=bool)
            for b, rows in enumerate(self.indices):
                in_bag[codes[rows], b] = True
            out_of_bag = ~in_bag[codes]
        out_of_bag = out_of_bag[seen]  # debug reads only some rows
        count = out_of_bag.sum(axis=1)
        usable = count > 0
        if not usable.any():
            raise ValueError("every training row is in every sample; use more models")
        self.share = out_of_bag[usable] / count[usable, None]
        self.errors = np.abs(truth[usable] - (self.share * predictions.T[usable]).sum(axis=1))

    def fit_state(self) -> dict:
        """What :meth:`fit` learned, to reuse with the same models and rows."""
        self._require_fit()
        return {"share": self.share, "errors": self.errors}

    def load_fit_state(self, state: dict) -> None:
        """Take over another instance's :meth:`fit_state` instead of fitting."""
        if set(state) != {"share", "errors"} or state["share"].shape[1] != len(self.members):
            raise ValueError("not the fit of this ensemble")
        self.share, self.errors = state["share"], state["errors"]

    def _centers(self, predictions):
        return self.share @ predictions
