"""DeepCoxPH: deep proportional hazards survival analysis with Breslow ties.

Contributor: Shujie Chen, Sheng Cheng

Paper:
    C. Nagpal, W. Potosnak, A. Dubrawski.
    "auton-survival: an Open-Source Package for Regression, Counterfactual
    Estimation, Evaluation and Phenotyping with Censored Time-to-Event Data."
    MLHC 2022 (PMLR 182), pp. 585-608.
    https://arxiv.org/abs/2204.07276

DeepCoxPH parameterizes the log-hazard ratio of a Cox proportional hazards
model with a multilayer perceptron (without a final bias) trained by minimizing
the negative Cox partial log-likelihood with Breslow tie handling. After
training, a non-parametric Breslow baseline cumulative hazard estimator
recovers individual right-continuous step-function survival curves.
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ..datasets import SampleDataset
from ..processors import LabelProcessor
from .base_model import BaseModel


def cox_partial_llk_loss(
    log_risk: Tensor, times: Tensor, events: Tensor
) -> Tensor:
    """Negative Cox partial log-likelihood with Breslow tie handling.

    Sorts observations by descending follow-up time and groups tied failure
    times so all tied events share the exact same risk-set denominator.

    Args:
        log_risk: Predicted scalar log-hazard ratios of shape ``[batch]``.
        times: Positive observed follow-up times of shape ``[batch]``.
        events: Binary event indicators of shape ``[batch]`` (``1`` for
            observed event, ``0`` for right-censored).

    Returns:
        Scalar negative partial log-likelihood normalized by observed event
        count (returns ``0`` with valid zero gradients when no events occur).

    Examples:
        >>> import torch
        >>> from pyhealth.models.deepcoxph import cox_partial_llk_loss
        >>> loss = cox_partial_llk_loss(
        ...     torch.tensor([0.2, -0.1, 0.5]),
        ...     torch.tensor([10.0, 20.0, 30.0]),
        ...     torch.tensor([1.0, 0.0, 1.0]),
        ... )
        >>> loss.ndim
        0
    """
    order = torch.argsort(times, descending=True)
    log_risk = log_risk[order]
    times = times[order]
    events = events[order]

    log_cumhaz = torch.logcumsumexp(log_risk, dim=0)
    _, counts = torch.unique_consecutive(times, return_counts=True)
    group_end_indices = torch.cumsum(counts, dim=0) - 1
    risk_set_indices = torch.repeat_interleave(group_end_indices, counts)
    log_risk_set = log_cumhaz[risk_set_indices]

    uncensored_llk = (log_risk - log_risk_set) * events
    return -uncensored_llk.sum() / events.sum().clamp_min(1)


class DeepCoxPH(BaseModel):
    """Deep Cox Proportional Hazards model with Breslow baseline estimation.

    Maps tabular clinical covariates ``[batch, input_dim]`` to scalar log-risk
    scores :math:`h_\\theta(x)` via an MLP without a final bias term. Trains
    under the negative Cox partial log-likelihood with Breslow tie handling,
    and estimates the Breslow baseline cumulative hazard :math:`\\hat{H}_0(t)`
    on training data to produce survival curves
    :math:`\\hat{S}(t \\mid x) = \\exp(-\\hat{H}_0(t)\\exp(h_\\theta(x)))`.

    The model opts out of dataset label processors so :class:`~pyhealth.trainer.Trainer`
    optimizes and monitors the Cox partial log-likelihood loss directly.

    Args:
        dataset: PyHealth :class:`~pyhealth.datasets.SampleDataset`, or ``None``
            when calling directly with tensors.
        input_dim: Number of input features; must be positive.
        hidden_layers: Hidden layer widths for the MLP. Default is ``(100,)``.
        dropout: Dropout probability in ``[0, 1)``. Default is ``0.1``.

    Examples:
        >>> import torch
        >>> from pyhealth.models import DeepCoxPH
        >>> model = DeepCoxPH(None, input_dim=3, hidden_layers=(16,), dropout=0.0)
        >>> x = torch.randn(4, 3)
        >>> out = model(features=x, time=[10., 20., 30., 40.], event=[1., 0., 1., 1.])
        >>> tuple(out["log_risk"].shape)
        (4,)
        >>> _ = model.fit_baseline_hazard(x, [10., 20., 30., 40.], [1., 0., 1., 1.])
        >>> tuple(model.predict_survival(x, [15., 35.]).shape)
        (4, 2)
    """

    def __init__(
        self,
        dataset: SampleDataset | None,
        input_dim: int,
        hidden_layers: Sequence[int] = (100,),
        dropout: float = 0.1,
    ) -> None:
        super().__init__(dataset)
        if (
            not isinstance(input_dim, int)
            or isinstance(input_dim, bool)
            or input_dim < 1
        ):
            raise ValueError("input_dim must be a positive integer")
        if any(
            not isinstance(width, int) or isinstance(width, bool) or width < 1
            for width in hidden_layers
        ):
            raise ValueError("All hidden_layers widths must be positive integers")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")

        self.input_dim = input_dim
        self.hidden_layers = tuple(hidden_layers)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in self.hidden_layers:
            layers.extend(
                [nn.Linear(prev_dim, hidden_dim), nn.ReLU(), nn.Dropout(self.dropout)]
            )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1, bias=False))
        self.net = nn.Sequential(*layers)

        self.baseline_times_: np.ndarray | None = None
        self.baseline_cumhaz_: np.ndarray | None = None

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """Use Cox partial log-likelihood rather than classification metrics."""
        return {}

    def _validate_features(self, features: Any) -> Tensor:
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if (
            x.ndim != 2
            or x.shape[0] == 0
            or x.shape[1] != self.input_dim
            or not torch.isfinite(x).all()
        ):
            raise ValueError(
                "features must be finite, nonempty [batch, input_dim]"
            )
        return x

    def forward(
        self,
        features: Any,
        time: Any = None,
        event: Any = None,
        **kwargs: Any,
    ) -> dict[str, Tensor]:
        """Compute log-risk scores and optional Cox partial log-likelihood loss.

        Args:
            features: Imputed/scaled feature tensor or array-like of shape
                ``[batch, input_dim]``.
            time: Positive follow-up times of shape ``[batch]``, or ``None``
                during unlabeled risk inference.
            event: Binary event indicators (``1`` = event, ``0`` = censored)
                of shape ``[batch]``, or ``None``.
            **kwargs: Unused PyHealth sample metadata.

        Returns:
            Dictionary containing ``log_risk`` (``[batch]``), ``risk_score``
            (``exp(log_risk)``), ``y_prob`` (``risk_score``), and when both
            ``time`` and ``event`` are supplied, scalar ``loss`` and
            ``y_true`` (``[batch, 2]`` stacking time and event).
        """
        x = self._validate_features(features)
        log_risk = self.net(x).squeeze(-1)
        risk_score = torch.exp(log_risk)
        result: dict[str, Tensor] = {
            "log_risk": log_risk,
            "risk_score": risk_score,
            "y_prob": risk_score,
        }

        if time is not None and event is not None:
            times = torch.as_tensor(
                time, dtype=torch.float32, device=self.device
            ).reshape(-1)
            events = torch.as_tensor(
                event, dtype=torch.float32, device=self.device
            ).reshape(-1)
            if (
                len(times) != len(x)
                or len(events) != len(x)
                or not torch.isfinite(times).all()
                or not torch.isfinite(events).all()
                or (times <= 0).any()
                or not ((events == 0) | (events == 1)).all()
            ):
                raise ValueError(
                    "time must be positive and event must be binary matching batch"
                )
            loss = cox_partial_llk_loss(log_risk, times, events)
            result["loss"] = loss
            result["y_true"] = torch.stack((times, events), dim=1)

        return result

    @torch.no_grad()
    def fit_baseline_hazard(
        self,
        features: Any,
        time: Any = None,
        event: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate the non-parametric Breslow baseline cumulative hazard.

        Accepts either tensors/arrays ``(features, time, event)`` or a PyHealth
        :class:`~torch.utils.data.DataLoader` yielding batches with ``features``,
        ``time``, and ``event`` keys.

        Args:
            features: Training feature matrix ``[N, input_dim]`` or a
                ``DataLoader``.
            time: Training follow-up times ``[N]`` (required if ``features`` is
                not a ``DataLoader``).
            event: Training binary event indicators ``[N]`` (required if
                ``features`` is not a ``DataLoader``).

        Returns:
            Tuple ``(unique_event_times, baseline_cumhaz)`` of 1-D NumPy arrays.
        """
        self.eval()
        if isinstance(features, DataLoader):
            risk_list, time_list, event_list = [], [], []
            for batch in features:
                x_b = self._validate_features(batch["features"])
                risk_list.append(torch.exp(self.net(x_b).squeeze(-1)).cpu().numpy())
                time_list.append(
                    torch.as_tensor(batch["time"], dtype=torch.float32)
                    .reshape(-1)
                    .cpu()
                    .numpy()
                )
                event_list.append(
                    torch.as_tensor(batch["event"], dtype=torch.float32)
                    .reshape(-1)
                    .cpu()
                    .numpy()
                )
            risk_scores = np.concatenate(risk_list, axis=0)
            times = np.concatenate(time_list, axis=0)
            events = np.concatenate(event_list, axis=0)
        else:
            if time is None or event is None:
                raise ValueError(
                    "time and event are required when features is not a DataLoader"
                )
            x = self._validate_features(features)
            risk_scores = torch.exp(self.net(x).squeeze(-1)).cpu().numpy()
            times = (
                torch.as_tensor(time, dtype=torch.float32)
                .reshape(-1)
                .cpu()
                .numpy()
            )
            events = (
                torch.as_tensor(event, dtype=torch.float32)
                .reshape(-1)
                .cpu()
                .numpy()
            )

        uniq_etime = np.sort(np.unique(times[events == 1]))
        baseline_cumhaz = []
        cum_h = 0.0
        for t in uniq_etime:
            d_t = np.sum((times == t) & (events == 1))
            risk_set_sum = np.sum(risk_scores[times >= t])
            cum_h += d_t / risk_set_sum
            baseline_cumhaz.append(cum_h)

        self.baseline_times_ = uniq_etime
        self.baseline_cumhaz_ = np.asarray(baseline_cumhaz, dtype=np.float64)
        return self.baseline_times_, self.baseline_cumhaz_

    @torch.no_grad()
    def predict_survival(
        self,
        features: Any,
        eval_times: Any,
        baseline_times: np.ndarray | None = None,
        baseline_cumhaz: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict right-continuous step-function survival probabilities.

        Evaluates :math:`\\hat{S}(t \\mid x_i) = \\exp(-\\hat{H}_0(t)\\exp(h_\\theta(x_i)))`.

        Args:
            features: Feature matrix ``[batch, input_dim]``.
            eval_times: 1-D array-like of nonnegative evaluation horizons.
            baseline_times: Optional sorted unique event times from
                :meth:`fit_baseline_hazard`; defaults to stored ``baseline_times_``.
            baseline_cumhaz: Optional cumulative hazard values; defaults to
                stored ``baseline_cumhaz_``.

        Returns:
            Survival probability matrix of shape ``[batch, len(eval_times)]``.
        """
        base_t = (
            self.baseline_times_ if baseline_times is None else baseline_times
        )
        base_h = (
            self.baseline_cumhaz_ if baseline_cumhaz is None else baseline_cumhaz
        )
        if base_t is None or base_h is None:
            raise RuntimeError(
                "Baseline hazard not fitted. Call fit_baseline_hazard first."
            )

        self.eval()
        x = self._validate_features(features)
        risk_scores = torch.exp(self.net(x).squeeze(-1)).cpu().numpy()

        horizons = np.asarray(eval_times, dtype=np.float64).reshape(-1)
        if not np.isfinite(horizons).all() or (horizons < 0).any():
            raise ValueError("eval_times must be finite and nonnegative")

        indices = np.searchsorted(base_t, horizons, side="right") - 1
        h0_t = np.zeros(len(horizons), dtype=np.float64)
        valid = indices >= 0
        h0_t[valid] = base_h[indices[valid]]
        return np.exp(-np.outer(risk_scores, h0_t))