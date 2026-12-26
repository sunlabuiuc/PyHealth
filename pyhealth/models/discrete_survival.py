"""Discrete-time neural survival models with right censoring: logistic hazard and DeepHit (single risk).

Both discretise time into ``K`` intervals ending at ``cuts`` (``K`` right edges, the last at or beyond the longest observed
time) and predict a distribution over the interval of the event. Both return the survival curve on ``time_grid`` as
``y_prob``, with ``loss``, ``logit`` and ``y_true`` like :class:`~pyhealth.models.SurvivalMDN`, so code written for that
model's outputs runs on these unchanged. The cuts come from the training event times; a duration beyond the last one, which
a validation or test batch can hold, is scored in the last interval.

``LogisticHazard``
    The interval hazards ``h_k = sigmoid(f_k(x))`` come from a feed-forward network; with no hidden layer it is the linear
    discrete-time hazard model (a logistic regression per interval). An event in interval ``k`` contributes
    ``log h_k + sum_{j<k} log(1 - h_j)``, a censoring in interval ``k`` contributes ``sum_{j<k} log(1 - h_j)`` (the
    patient is only known to have survived the intervals before the one it is censored in).
    Gensheimer and Narasimhan, "A scalable discrete-time survival model for neural networks", PeerJ 2019; Kvamme and
    Borgan, "Continuous and discrete-time survival prediction with neural networks", Lifetime Data Analysis 2021.

``DeepHitSingleRisk``
    A softmax over the ``K`` intervals and one more outcome, survival beyond the last cut, with the loss of Lee, Zame,
    Yoon and van der Schaar, "DeepHit: a deep learning approach to survival analysis with competing risks", AAAI 2018, for
    one risk: the negative log-likelihood (the event interval's probability for an event, the probability of a later
    interval for a censoring) weighted by ``alpha``, plus ``1 - alpha`` times the ranking loss
    ``sum_{i, j} A_ij exp(-(F(t_i | x_i) - F(t_i | x_j)) / sigma)`` over pairs with an event for ``i`` before ``j``'s time,
    averaged over the batch, ``F`` being the predicted cumulative incidence. The paper's hyper-parameters are ``alpha`` and
    ``sigma``; the defaults here are 0.2 and 0.1.

The inputs are standardised by a batch-normalisation layer (statistics from the training batches), so raw clinical covariates can be
given as they are. The survival curve on ``time_grid`` interpolates the cumulative hazard linearly between the cuts (starting from 0 at time 0
and ending flat after the last cut), so it is continuous and non-increasing.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel

# Shared with SurvivalMDN on purpose: these models follow its input and output contract, so they read batches the same way.
from pyhealth.models.survival_mdn import (
    _infer_input_dim,
    _validate_positive_time,
    _value_tensor,
)
from pyhealth.processors import LabelProcessor

__all__ = ["DeepHitSingleRisk", "LogisticHazard"]


def _training_durations(dataset: SampleDataset, duration_key: str, event_key: str) -> tuple[Tensor, Tensor]:
    durations, events = [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        durations.append(float(torch.as_tensor(_value_tensor(sample[duration_key])).reshape(-1)[0]))
        events.append(float(torch.as_tensor(_value_tensor(sample[event_key])).reshape(-1)[0]))
    return torch.tensor(durations), torch.tensor(events)


def make_cuts(dataset: SampleDataset, duration_key: str, event_key: str, num_intervals: int) -> Tensor:
    """Interval right edges at the quantiles of the observed event times (all times when there are few events).

    The last edge is the longest observed time, so no training time falls past the last interval.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "features": [float(i)], "duration": [1.0 + i], "event": [1.0]} for i in range(4)]
        >>> data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        >>> make_cuts(data, "duration", "event", 2).tolist()
        [2.5, 4.0]
    """
    durations, events = _training_durations(dataset, duration_key, event_key)
    pool = durations[events > 0.5]
    if len(pool) < num_intervals:
        pool = durations
    levels = torch.linspace(0.0, 1.0, num_intervals + 1)[1:]
    cuts = torch.unique(torch.quantile(pool, levels))
    cuts = torch.clamp(cuts, min=1e-6)
    if cuts[-1] < durations.max():
        cuts = torch.cat([cuts[:-1], durations.max().reshape(1)])
    return torch.unique(cuts)


class _BatchNorm(nn.BatchNorm1d):
    """Batch normalisation that uses the running statistics for a training batch of one, which has no variance."""

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.shape[0] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


class _DiscreteSurvival(BaseModel):
    """Shared discretisation, network and curve code."""

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """None: the survival outputs are scored by the model, not as a label."""
        return {}

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str = "features",
        duration_key: str = "duration",
        event_key: str = "event",
        input_dim: int | None = None,
        hidden_dims: Sequence[int] = (64, 64),
        dropout: float = 0.1,
        num_intervals: int = 20,
        time_grid: Tensor | Sequence[float] | None = None,
        outputs_per_interval: int = 1,
        extra_outputs: int = 0,
    ) -> None:
        super().__init__(dataset)
        for key in (duration_key, event_key):
            if key not in dataset.output_schema:
                raise ValueError(f"output key {key!r} is not in dataset.output_schema")
        if feature_key not in dataset.input_schema:
            raise ValueError(f"feature_key {feature_key!r} is not in dataset.input_schema")
        if int(num_intervals) < 2:
            raise ValueError("num_intervals must be at least 2")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.feature_key, self.duration_key, self.event_key = feature_key, duration_key, event_key
        self.input_dim = int(input_dim) if input_dim is not None else int(_infer_input_dim(dataset, feature_key))
        cuts = make_cuts(dataset, duration_key, event_key, int(num_intervals))
        self.register_buffer("cuts", cuts)
        self.num_cuts = len(cuts)
        if time_grid is None:
            time_grid = torch.linspace(float(cuts[-1]) / 128.0, float(cuts[-1]), 128)
        time_grid = torch.as_tensor(time_grid, dtype=torch.float32).reshape(-1)
        _validate_positive_time(time_grid)
        self.register_buffer("time_grid", time_grid)
        self.input_norm = _BatchNorm(self.input_dim)      # standardises the features with training-batch statistics
        layers, width = [], self.input_dim
        for hidden in hidden_dims:
            layers += [nn.Linear(width, int(hidden)), _BatchNorm(int(hidden)), nn.ReLU(), nn.Dropout(float(dropout))]
            width = int(hidden)
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, self.num_cuts * outputs_per_interval + extra_outputs)

    # --- inputs ---

    def _tensors(self, kwargs):
        missing = [k for k in (self.feature_key, self.duration_key, self.event_key) if k not in kwargs]
        if missing:
            raise KeyError(f"Missing required batch fields: {missing}")
        features = torch.as_tensor(_value_tensor(kwargs[self.feature_key]), dtype=torch.float32, device=self.device)
        duration = torch.as_tensor(_value_tensor(kwargs[self.duration_key]), dtype=torch.float32, device=self.device).reshape(-1)
        event = torch.as_tensor(_value_tensor(kwargs[self.event_key]), dtype=torch.float32, device=self.device).reshape(-1)
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"features must have shape [batch, {self.input_dim}]; received {tuple(features.shape)}")
        if features.shape[0] == 0 or not torch.isfinite(features).all():
            raise ValueError("features must be nonempty and finite")
        return features, duration, event

    def _interval(self, duration: Tensor) -> Tensor:
        """Index of the interval a time falls in: the first cut at or after it (the last interval for later times)."""
        index = torch.searchsorted(self.cuts, duration.contiguous(), right=False)
        return torch.clamp(index, max=self.num_cuts - 1)

    def _curve(self, cumulative_hazard: Tensor) -> Tensor:
        """Survival on ``time_grid`` from the cumulative hazard at the cuts, linear in between, 0 at time 0."""
        edges = torch.cat([self.cuts.new_zeros(1), self.cuts])
        values = torch.cat([cumulative_hazard.new_zeros(cumulative_hazard.shape[0], 1), cumulative_hazard], dim=1)
        grid = self.time_grid
        position = torch.clamp(torch.searchsorted(edges, grid.contiguous(), right=True) - 1, 0, self.num_cuts - 1)
        left, right = edges[position], edges[position + 1]
        weight = ((grid - left) / (right - left).clamp_min(1e-12)).clamp(0.0, 1.0)
        low, high = values[:, position], values[:, position + 1]
        return torch.exp(-(low + weight * (high - low)))

    def forward_from_embedding(self, embeddings: Tensor, **kwargs):
        """Run ``forward`` with dense features supplied directly."""
        kwargs[self.feature_key] = embeddings
        return self.forward(**kwargs)


class LogisticHazard(_DiscreteSurvival):
    """Discrete-time logistic hazard network.

    The network predicts the hazard ``h_k = sigmoid(f_k(x))`` of each interval. An event in interval ``k`` contributes
    ``log h_k + sum_{j<k} log(1 - h_j)`` to the log-likelihood, a censoring ``sum_{j<k} log(1 - h_j)`` (Gensheimer and
    Narasimhan, PeerJ 2019). ``y_prob`` is the survival curve on ``time_grid``: the cumulative hazard is linear between
    the cuts, starts at 0 at time 0 and is flat after the last cut. A duration beyond the last cut (the cuts come from
    the training event times) is scored in the last interval.

    Args:
        dataset: A fitted training ``SampleDataset`` with one dense feature vector and the outputs ``duration`` and ``event``.
            The interval cuts are the quantiles of its observed event times.
        feature_key, duration_key, event_key: Field names.
        input_dim: Feature width (inferred from the first sample when omitted).
        hidden_dims: Hidden layer widths; ``()`` gives the linear discrete-time hazard model.
        dropout: Dropout after each hidden layer.
        num_intervals: Number of intervals (the quantile levels of the event times).
        time_grid: Times at which ``y_prob`` returns the survival curve; 128 points up to the last cut by default.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "features": [float(i), 1.0], "duration": [1.0 + i], "event": [float(i % 2)]} for i in range(12)]
        >>> data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        >>> LogisticHazard(data, hidden_dims=(4,), num_intervals=4).num_cuts
        4
    """

    def forward(self, **kwargs) -> dict[str, Tensor]:
        """Returns ``loss``, ``logit`` (interval hazard logits), ``y_prob`` (survival on ``time_grid``) and ``y_true``."""
        features, duration, event = self._tensors(kwargs)
        logit = self.head(self.body(self.input_norm(features)))
        log_survive = F.logsigmoid(-logit)                # log(1 - h_k)
        log_event = F.logsigmoid(logit)                   # log h_k
        interval = self._interval(duration)
        before = torch.cumsum(log_survive, dim=1) - log_survive      # sum over j < k
        rows = torch.arange(len(duration), device=self.device)
        likelihood = before[rows, interval] + event * log_event[rows, interval]
        loss = -likelihood.mean()
        cumulative_hazard = -torch.cumsum(log_survive, dim=1)
        return {
            "loss": loss,
            "logit": logit,
            "y_prob": self._curve(cumulative_hazard),
            "y_true": torch.stack([duration, event], dim=-1),
        }


class DeepHitSingleRisk(_DiscreteSurvival):
    """DeepHit for one risk with right censoring.

    A softmax over the intervals and one more outcome, survival beyond the last cut. The loss is ``alpha`` times the
    censored negative log-likelihood plus ``1 - alpha`` times DeepHit's ranking loss (Lee et al., AAAI 2018). A duration
    beyond the last cut is scored in the last interval, as in :class:`LogisticHazard`.

    :class:`~pyhealth.models.DeepHit` is the competing-risks model: it reads ``features``, ``time`` in preprocessed
    units and an integer ``event``, needs ``input_dim``, ``num_bins`` and a time horizon, and returns cumulative
    incidence. This class instead follows the single-event contract of :class:`~pyhealth.models.SurvivalMDN`
    (``duration`` and ``event`` in, a survival curve on ``time_grid`` as ``y_prob`` out, intervals taken from the
    training event times), so code written for that contract can use DeepHit's objective unchanged.

    Args:
        dataset, feature_key, duration_key, event_key, input_dim, hidden_dims, dropout, num_intervals, time_grid: As for
            :class:`LogisticHazard`.
        alpha: Weight of the likelihood term; the ranking term has weight ``1 - alpha``. Default 0.2.
        sigma: Scale of the ranking loss. Default 0.1.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "features": [float(i), 1.0], "duration": [1.0 + i], "event": [float(i % 2)]} for i in range(12)]
        >>> data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        >>> DeepHitSingleRisk(data, hidden_dims=(4,), num_intervals=4).num_cuts
        4
    """

    def __init__(self, dataset: SampleDataset, alpha: float = 0.2, sigma: float = 0.1, **kwargs) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if float(sigma) <= 0:
            raise ValueError("sigma must be positive")
        super().__init__(dataset, extra_outputs=1, **kwargs)
        self.alpha, self.sigma = float(alpha), float(sigma)

    def forward(self, **kwargs) -> dict[str, Tensor]:
        """Returns ``loss``, ``logit``, ``y_prob`` and ``y_true``.

        ``logit`` holds the network's raw outputs, before the softmax, for the intervals and for survival beyond the
        last cut.
        """
        features, duration, event = self._tensors(kwargs)
        logit = self.head(self.body(self.input_norm(features)))                       # K intervals + survival beyond the last cut
        log_pmf = F.log_softmax(logit, dim=1)
        pmf = log_pmf.exp()
        cif = torch.cumsum(pmf[:, : self.num_cuts], dim=1)           # P(event by the end of interval k)
        interval = self._interval(duration)
        rows = torch.arange(len(duration), device=self.device)
        # event: the probability of its interval; censored in interval k: the probability of any later outcome
        later = torch.logsumexp(
            torch.where(torch.arange(pmf.shape[1], device=self.device)[None, :] > interval[:, None], log_pmf, log_pmf.new_full((), -1e30)),
            dim=1,
        )
        likelihood = torch.where(event > 0.5, log_pmf[rows, interval], later)
        nll = -likelihood.mean()
        # ranking: i has an event, j is still at risk at i's time (its time is later); F_i(t_i) should exceed F_j(t_i)
        f_at = cif[:, :][:, interval]                                  # f_at[j, i] = F(t_i | x_j)
        own = f_at.diagonal()
        comparable = (event[:, None] > 0.5) & (duration[:, None] < duration[None, :])
        difference = own[:, None] - f_at.t()                           # F(t_i | x_i) - F(t_i | x_j), rows i, columns j
        rank = (comparable * torch.exp(-difference / self.sigma)).sum() / max(len(duration), 1)
        loss = self.alpha * nll + (1.0 - self.alpha) * rank
        cumulative_hazard = -torch.log((1.0 - cif).clamp_min(1e-12))
        return {
            "loss": loss,
            "logit": logit,
            "y_prob": self._curve(cumulative_hazard),
            "y_true": torch.stack([duration, event], dim=-1),
        }
