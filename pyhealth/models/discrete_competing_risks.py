"""Discrete-time neural competing-risks models: multinomial cause-specific hazards and DeepHit with several risks.

Both discretise time into ``C`` intervals ending at ``cuts`` (see :mod:`pyhealth.models.discrete_survival`) and learn the first event of ``K`` causes; the event
field is ``0`` for a censored patient and ``1..K`` for the cause of the first event. Both return, as ``y_prob``, the probabilities at a fixed ``horizon``
``[P(no event by horizon), P(cause 1 by horizon), ..., P(cause K by horizon)]`` (the cumulative incidences, linear between the cuts), with ``loss`` and ``y_true`` as
for the survival models, so a prediction set over the causes can be built from ``y_prob``.

``MultinomialHazardCR``
    In every interval a softmax over ``K + 1`` outcomes (no event, or an event of cause ``l``) gives ``pi_{k,l}``. An event of cause ``l`` in interval ``j`` contributes
    ``sum_{k<j} log pi_{k,0} + log pi_{j,l}`` and a censoring in interval ``j`` contributes ``sum_{k<j} log pi_{k,0}``. With no hidden layer it is the linear
    discrete-time competing-risks model (a multinomial logistic regression per interval); Tutz and Schmid, "Modeling Discrete Time-to-Event Data", Springer 2016.
``DeepHitCR``
    One softmax over the ``K * C`` cause-time cells and survival beyond the last cut, with the loss of Lee, Zame, Yoon and van der Schaar, "DeepHit: a deep learning
    approach to survival analysis with competing risks", AAAI 2018: ``alpha`` times the negative log-likelihood plus the ranking loss summed over causes,
    ``sum_l sum_{i, j} A_{l,i,j} exp(-(F_l(t_i | x_i) - F_l(t_i | x_j)) / sigma)`` over pairs where ``i`` has an event of cause ``l`` before ``j``'s time, averaged over
    the batch. The paper's hyper-parameters are ``alpha`` and ``sigma`` (defaults 0.2 and 0.1 here, as in ``DeepHitSingleRisk``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.discrete_survival import _BatchNorm, _DiscreteSurvival
from pyhealth.models.neural_fine_gray import NeuralFineGray
from pyhealth.models.survival_mdn import _infer_input_dim, _value_tensor

__all__ = ["DeepHitCR", "MultinomialHazardCR", "NeuralFineGrayCR"]


class _CompetingRisks(_DiscreteSurvival):
    """Shared checks and the probabilities at the horizon."""

    def __init__(self, dataset: SampleDataset, num_causes: int = 2, horizon: float = 5.0, outputs_per_interval: int = 1, extra_outputs: int = 0, **kwargs) -> None:
        if int(num_causes) < 2:
            raise ValueError("num_causes must be at least 2 (use a survival model for one)")
        if not float(horizon) > 0:
            raise ValueError("horizon must be positive")
        super().__init__(dataset, outputs_per_interval=outputs_per_interval, extra_outputs=extra_outputs, **kwargs)
        self.num_causes, self.horizon = int(num_causes), float(horizon)

    def _tensors(self, kwargs):
        features, duration, event = super()._tensors(kwargs)
        if ((event != event.round()) | (event < 0) | (event > self.num_causes)).any():
            raise ValueError(f"event must be 0 (censored) or a cause in 1..{self.num_causes}")
        return features, duration, event

    def _at_horizon(self, cif: Tensor) -> Tensor:
        """``[P(no event), P(cause 1), ...]`` at the horizon from cumulative incidences at the cuts ``cif`` [batch, cuts, causes], linear between the cuts."""
        edges = torch.cat([self.cuts.new_zeros(1), self.cuts])
        values = torch.cat([cif.new_zeros(cif.shape[0], 1, cif.shape[2]), cif], dim=1)
        at = torch.as_tensor(min(self.horizon, float(self.cuts[-1])), dtype=edges.dtype, device=edges.device)
        position = int(torch.clamp(torch.searchsorted(edges, at.reshape(1), right=True) - 1, 0, self.num_cuts - 1))
        left, right = edges[position], edges[position + 1]
        weight = ((at - left) / (right - left).clamp_min(1e-12)).clamp(0.0, 1.0)
        causes = (values[:, position] + weight * (values[:, position + 1] - values[:, position])).clamp(0.0, 1.0)
        none = (1.0 - causes.sum(dim=1, keepdim=True)).clamp_min(0.0)
        return torch.cat([none, causes], dim=1) / (none + causes.sum(dim=1, keepdim=True)).clamp_min(1e-12)


class MultinomialHazardCR(_CompetingRisks):
    """Multinomial cause-specific hazard network: in every interval, a softmax over no event and the causes.

    Args:
        dataset: A fitted training ``SampleDataset`` with one dense feature vector and the outputs ``duration`` and ``event`` (0 or a cause in ``1..num_causes``).
        num_causes: Number of competing causes (at least 2).
        horizon: The time of ``y_prob``, in the units of ``duration``. The last time cut is the longest training time; a later horizon is treated as that cut, and a later duration
            is treated as falling in the last interval.
        feature_key, duration_key, event_key, input_dim, hidden_dims, dropout, num_intervals: As for ``LogisticHazard``; ``hidden_dims=()`` is the linear model.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "features": [float(i), 1.0], "duration": [1.0 + i], "event": [float(i % 3)]} for i in range(12)]
        >>> data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        >>> MultinomialHazardCR(data, num_causes=2, horizon=4.0, hidden_dims=(4,), num_intervals=4).num_causes
        2
    """

    def __init__(self, dataset: SampleDataset, num_causes: int = 2, horizon: float = 5.0, **kwargs) -> None:
        super().__init__(dataset, num_causes=num_causes, horizon=horizon, outputs_per_interval=int(num_causes) + 1, **kwargs)

    def forward(self, **kwargs) -> dict[str, Tensor]:
        """Returns ``loss``, ``logit`` [batch, cuts, causes + 1], ``y_prob`` (outcome probabilities at the horizon) and ``y_true``."""
        features, duration, event = self._tensors(kwargs)
        raw = self.head(self.body(self.input_norm(features)))
        logit = raw.reshape(len(features), self.num_cuts, self.num_causes + 1)
        log_pi = F.log_softmax(logit, dim=2)                                     # index 0: no event in the interval
        log_stay = log_pi[:, :, 0]
        before = torch.cumsum(log_stay, dim=1) - log_stay                       # sum over earlier intervals
        interval = self._interval(duration)
        rows = torch.arange(len(duration), device=self.device)
        cause = event.long()
        own = log_pi[rows, interval, cause]                                      # the interval's outcome of an event; for a censoring this is the no-event term
        likelihood = before[rows, interval] + torch.where(event > 0.5, own, torch.zeros_like(own))
        survive_before = before.exp()                                            # P(no event before interval k)
        cif = torch.cumsum(survive_before[:, :, None] * log_pi[:, :, 1:].exp(), dim=1)        # [batch, cuts, causes]
        return {"loss": -likelihood.mean(), "logit": logit, "y_prob": self._at_horizon(cif), "y_true": torch.stack([duration, event], dim=-1)}


class DeepHitCR(_CompetingRisks):
    """DeepHit with several competing risks: one softmax over all cause-time cells and survival past the last cut.

    Args:
        dataset, num_causes, horizon, feature_key, duration_key, event_key, input_dim, hidden_dims, dropout, num_intervals: As for :class:`MultinomialHazardCR`.
        alpha: Weight of the likelihood term; the ranking term has weight ``1 - alpha``. Default 0.2.
        sigma: Scale of the ranking loss. Default 0.1.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "features": [float(i), 1.0], "duration": [1.0 + i], "event": [float(i % 3)]} for i in range(12)]
        >>> data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        >>> DeepHitCR(data, num_causes=2, horizon=4.0, hidden_dims=(4,), num_intervals=4).num_causes
        2
    """

    def __init__(self, dataset: SampleDataset, num_causes: int = 2, horizon: float = 5.0, alpha: float = 0.2, sigma: float = 0.1, **kwargs) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if float(sigma) <= 0:
            raise ValueError("sigma must be positive")
        super().__init__(dataset, num_causes=num_causes, horizon=horizon, outputs_per_interval=int(num_causes), extra_outputs=1, **kwargs)
        self.alpha, self.sigma = float(alpha), float(sigma)

    def forward(self, **kwargs) -> dict[str, Tensor]:
        """Returns ``loss``, ``logit`` (log of the cell and tail probabilities), ``y_prob`` (outcome probabilities at the horizon) and ``y_true``."""
        features, duration, event = self._tensors(kwargs)
        raw = self.head(self.body(self.input_norm(features)))
        cells = self.num_cuts * self.num_causes
        log_pmf = F.log_softmax(raw, dim=1)                                      # K * C cells (cause-major) and survival beyond the last cut
        log_cells = log_pmf[:, :cells].reshape(len(features), self.num_causes, self.num_cuts)
        pmf_cells = log_cells.exp()
        cif_causes = torch.cumsum(pmf_cells, dim=2)                              # [batch, causes, cuts]
        interval = self._interval(duration)
        rows = torch.arange(len(duration), device=self.device)
        cause = (event.long() - 1).clamp_min(0)
        event_term = log_cells[rows, cause, interval]
        later_cells = torch.arange(self.num_cuts, device=self.device)[None, None, :] > interval[:, None, None]
        later = torch.logsumexp(torch.cat([torch.where(later_cells, log_cells, log_cells.new_full((), -1e30)).reshape(len(features), -1), log_pmf[:, cells:]], dim=1), dim=1)
        nll = -torch.where(event > 0.5, event_term, later).mean()
        rank = log_pmf.new_zeros(())
        for l in range(self.num_causes):
            f_at = cif_causes[:, l, :][:, interval]                              # f_at[j, i] = F_l(t_i | x_j)
            comparable = (event[:, None] == l + 1) & (duration[:, None] < duration[None, :])
            difference = f_at.diagonal()[:, None] - f_at.t()
            rank = rank + (comparable * torch.exp(-difference / self.sigma)).sum() / max(len(duration), 1)
        loss = self.alpha * nll + (1.0 - self.alpha) * rank
        return {"loss": loss, "logit": log_pmf, "y_prob": self._at_horizon(cif_causes.transpose(1, 2)), "y_true": torch.stack([duration, event], dim=-1)}


class NeuralFineGrayCR(BaseModel):
    """Neural Fine-Gray (Jeanselme et al., AISTATS 2023) as a cause-probability model at a horizon.

    Wraps :class:`~pyhealth.models.NeuralFineGray` (cumulative incidences ``b_l (1 - exp(-t m_l(t)))`` with a softmax over causes and monotonic positive heads, trained
    with its exact competing-risks likelihood) for the benchmark's tasks: the field names are ``duration`` and ``event`` (0 or a cause in ``1..num_causes``), the
    inputs are standardised by a batch-normalisation layer, and ``y_prob`` is ``[P(no event), P(cause 1), ..., P(cause K)]`` at ``horizon`` from the model's
    cumulative incidences there, with ``loss`` and ``y_true`` as for the other competing-risks models.

    Args:
        dataset: A fitted training ``SampleDataset`` with one dense feature vector and the outputs ``duration`` and ``event``.
        num_causes: Number of competing causes (at least 2).
        horizon: The time of ``y_prob``, in the units of ``duration``. The model is continuous in time, so a horizon past the longest training time is
            extrapolated, not clipped as in the two discrete models.
        feature_key, duration_key, event_key, input_dim: As for ``LogisticHazard``.
        hidden_dims, survival_dims, dropout: Passed to ``NeuralFineGray`` (encoder/balance widths, monotonic-head widths, encoder dropout).

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "features": [float(i), 1.0], "duration": [1.0 + i], "event": [float(i % 3)]} for i in range(12)]
        >>> data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        >>> NeuralFineGrayCR(data, num_causes=2, horizon=4.0, hidden_dims=(4,), survival_dims=(4,)).horizon
        4.0
    """

    def __init__(self, dataset: SampleDataset, num_causes: int = 2, horizon: float = 5.0, feature_key: str = "features", duration_key: str = "duration",
                 event_key: str = "event", input_dim: int | None = None, hidden_dims=(25,), survival_dims=(25,), dropout: float = 0.0) -> None:
        super().__init__(dataset)
        if int(num_causes) < 2:
            raise ValueError("num_causes must be at least 2 (use a survival model for one)")
        if not float(horizon) > 0:
            raise ValueError("horizon must be positive")
        for key in (duration_key, event_key):
            if key not in dataset.output_schema:
                raise ValueError(f"output key {key!r} is not in dataset.output_schema")
        if feature_key not in dataset.input_schema:
            raise ValueError(f"feature_key {feature_key!r} is not in dataset.input_schema")
        self.feature_key, self.duration_key, self.event_key = feature_key, duration_key, event_key
        self.num_causes, self.horizon = int(num_causes), float(horizon)
        self.input_dim = int(input_dim) if input_dim is not None else int(_infer_input_dim(dataset, feature_key))
        self.input_norm = _BatchNorm(self.input_dim)  # a last batch of one row has no variance
        self.inner = NeuralFineGray(None, self.input_dim, num_risks=self.num_causes, hidden_dims=tuple(hidden_dims), survival_dims=tuple(survival_dims), dropout=float(dropout))

    @property
    def label_processors(self) -> dict:
        """None: the outputs are scored by the model, not as a label."""
        return {}

    def forward(self, **kwargs) -> dict[str, Tensor]:
        """Returns ``loss``, ``logit`` (the cumulative incidences at the horizon), ``y_prob`` (outcome probabilities at the horizon) and ``y_true``."""
        missing = [k for k in (self.feature_key, self.duration_key, self.event_key) if k not in kwargs]
        if missing:
            raise KeyError(f"Missing required batch fields: {missing}")
        features = torch.as_tensor(_value_tensor(kwargs[self.feature_key]), dtype=torch.float32, device=self.device)
        duration = torch.as_tensor(_value_tensor(kwargs[self.duration_key]), dtype=torch.float32, device=self.device).reshape(-1)
        event = torch.as_tensor(_value_tensor(kwargs[self.event_key]), dtype=torch.float32, device=self.device).reshape(-1)
        if features.ndim != 2 or features.shape[1] != self.input_dim or features.shape[0] == 0 or not torch.isfinite(features).all():
            raise ValueError(f"features must be finite with shape [batch, {self.input_dim}]; received {tuple(features.shape)}")
        if ((event != event.round()) | (event < 0) | (event > self.num_causes)).any():
            raise ValueError(f"event must be 0 (censored) or a cause in 1..{self.num_causes}")
        inputs = self.input_norm(features)
        labelled = self.inner(inputs, time=duration, event=event)
        cif = self.inner(inputs, time=torch.full_like(duration, self.horizon))["cif"].to(features.dtype).clamp(0.0, 1.0)
        none = (1.0 - cif.sum(dim=1, keepdim=True)).clamp_min(0.0)
        prob = torch.cat([none, cif], dim=1)
        return {
            "loss": labelled["loss"].to(features.dtype),
            "logit": cif,
            "y_prob": prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-12),
            "y_true": torch.stack([duration, event], dim=-1),
        }

    def forward_from_embedding(self, embeddings: Tensor, **kwargs):
        """Run ``forward`` with dense features supplied directly."""
        kwargs[self.feature_key] = embeddings
        return self.forward(**kwargs)
