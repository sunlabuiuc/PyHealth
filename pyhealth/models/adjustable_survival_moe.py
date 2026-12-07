"""Author: Trustan Price (NetID: tpric5).

Adjustable (time-warped) mixture-of-experts head for discrete-time survival.

Paper: Let the Experts Speak: Improving Survival Prediction & Calibration via
Mixture-of-Experts Heads, Morrill et al., ML4H 2025.
https://proceedings.mlr.press/v297/morrill26a.html
Reference code: https://github.com/ToddMorrill/survival-moe

The paper compares three MoE heads that differ only in how expressive their
experts are: Fixed (one shared distribution per expert), Adjustable (a
prototype per expert whose time axis is warped per patient) and Personalized
(a patient-specific distribution per expert). The Personalized head is
:class:`~pyhealth.models.PersonalizedSurvivalMoE`. This module adds the
Adjustable head, the only one that needs a differentiable inverse warp, with
the same inputs, labels and outputs as the Personalized head so the two can
be compared on one pipeline.
"""

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.processors import LabelProcessor

_INIT_TEMPERATURE = 2.0


def _inverse_softplus(value: float) -> float:
    """Return ``z`` with ``softplus(z) == value`` for a positive ``value``."""
    return value + math.log(-math.expm1(-value))


def increments_to_log_pmf(increments: Tensor) -> Tensor:
    """Map MTLR increment logits to a normalized log PMF over time bins.

    Category ``k`` gets the score ``sum_{j >= k} increments[j]`` (the MTLR
    parameterization of Yu et al., 2011), and a softmax over categories
    normalizes the scores.

    Args:
        increments: Logits of shape ``(..., categories)``.

    Returns:
        Log probabilities with the same shape, summing to one in probability
        space over the last dimension.

    Examples:
        >>> import torch
        >>> increments_to_log_pmf(torch.zeros(1, 4)).exp().tolist()
        [[0.25, 0.25, 0.25, 0.25]]
    """
    scores = increments.flip(-1).cumsum(-1).flip(-1)
    return F.log_softmax(scores, dim=-1)


def censored_nll(log_pmf: Tensor, time_bin: Tensor, event: Tensor) -> Tensor:
    """Mean negative log-likelihood of discrete-time survival labels.

    An observed event in category ``k`` contributes ``-log p[k]``; a patient
    censored in category ``k`` survived at least to ``k`` and contributes
    ``-log sum(p[k:])`` (inclusive tail). This is the same convention as
    :meth:`~pyhealth.models.PersonalizedSurvivalMoE.negative_log_likelihood`,
    so the heads are trained on identical objectives; it is defined here so
    this module does not depend on another model's internals, and a unit test
    checks that the two agree.

    Args:
        log_pmf: Normalized log probabilities, shape ``(batch, categories)``.
        time_bin: Integer categories, shape ``(batch,)`` or ``(batch, 1)``.
        event: Event flags (1 death, 0 censored), same number of rows.

    Returns:
        Scalar mean negative log-likelihood.

    Raises:
        ValueError: For invalid shapes, categories or event flags.

    Examples:
        >>> import torch
        >>> log_pmf = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
        >>> round(censored_nll(log_pmf, [1], [1]).item(), 4)  # -log 0.3
        1.204
        >>> round(censored_nll(log_pmf, [1], [0]).item(), 4)  # -log 0.5
        0.6931
    """
    if log_pmf.ndim != 2 or not log_pmf.shape[0]:
        raise ValueError("log_pmf must be a nonempty matrix")
    n, categories = log_pmf.shape
    time_bin = torch.as_tensor(time_bin, device=log_pmf.device)
    event = torch.as_tensor(event, device=log_pmf.device)
    if time_bin.shape not in [(n,), (n, 1)] or event.shape not in [(n,), (n, 1)]:
        raise ValueError("labels must have shape (batch,) or (batch, 1)")
    time_bin, event = time_bin.reshape(-1), event.reshape(-1)
    if not torch.isfinite(time_bin).all() or not torch.all(time_bin == time_bin.long()):
        raise ValueError("time_bin must contain finite integers")
    if torch.any((time_bin < 0) | (time_bin >= categories)):
        raise ValueError("time_bin is outside the modeled categories")
    if not torch.all((event == 0) | (event == 1)):
        raise ValueError("event must contain only 0 or 1")
    idx = time_bin.long().unsqueeze(1)
    log_tail = log_pmf.flip(-1).logcumsumexp(-1).flip(-1)
    log_likelihood = torch.where(
        event.bool(),
        log_pmf.gather(1, idx).squeeze(1),
        log_tail.gather(1, idx).squeeze(1),
    )
    return -log_likelihood.mean()


class _SurvivalMoEBase(BaseModel):
    """Shared encoder, validation, loss and outputs for a survival MoE head.

    Subclasses implement :meth:`_mixture` to turn the encoded patient state
    into a mixture log PMF, per-expert log PMFs and untempered router logits.
    Kept separate from the warp so other discrete-time MoE heads can reuse it.
    """

    def __init__(
        self,
        dataset: SampleDataset | None,
        input_dim: int,
        num_time_bins: int,
        hidden_dim: int,
        num_experts: int,
        dropout: float,
        num_hidden_layers: int,
        categorical_cardinalities: tuple[int, ...],
        embedding_dim: int,
        load_balance_weight: float,
        feature_key: str,
        categories_key: str,
        time_bin_key: str,
        event_key: str,
    ) -> None:
        super().__init__(dataset)
        self.feature_key = feature_key
        self.categories_key = categories_key
        self.time_bin_key = time_bin_key
        self.event_key = event_key
        if dataset is not None:
            inputs = [feature_key]
            if categorical_cardinalities:
                inputs.append(categories_key)
            for key in inputs:
                if key not in dataset.input_schema:
                    raise ValueError(
                        f"input key {key!r} is not in dataset.input_schema"
                    )
            for key in (time_bin_key, event_key):
                if key not in dataset.output_schema:
                    raise ValueError(
                        f"output key {key!r} is not in dataset.output_schema"
                    )
        positive_ints = {
            "input_dim": input_dim,
            "num_time_bins": num_time_bins,
            "hidden_dim": hidden_dim,
            "num_experts": num_experts,
            "num_hidden_layers": num_hidden_layers,
            "embedding_dim": embedding_dim,
            **{f"cardinality_{i}": n for i, n in enumerate(categorical_cardinalities)},
        }
        for name, value in positive_ints.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if num_time_bins < 2:
            raise ValueError("num_time_bins must include a finite and overflow bin")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not math.isfinite(load_balance_weight) or load_balance_weight < 0:
            raise ValueError("load_balance_weight must be finite and non-negative")
        self.input_dim = input_dim
        self.num_time_bins = num_time_bins
        self.num_experts = num_experts
        self.load_balance_weight = float(load_balance_weight)
        self.embeddings = nn.ModuleList(
            [nn.Embedding(n, embedding_dim) for n in categorical_cardinalities]
        )
        encoder_dim = input_dim + len(self.embeddings) * embedding_dim
        layers: list[nn.Module] = []
        for i in range(num_hidden_layers):
            layers.extend(
                [
                    nn.Dropout(dropout),
                    nn.Linear(encoder_dim if i == 0 else hidden_dim, hidden_dim),
                    nn.ReLU(),
                ]
            )
        self.encoder = nn.Sequential(*layers)
        # Router over experts: alpha(x) = softmax(x W^T / temperature).
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.raw_temperature = nn.Parameter(
            torch.tensor(_inverse_softplus(_INIT_TEMPERATURE))
        )

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """Keep survival outputs out of the Trainer's classification scoring."""
        return {}

    def _mixture(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return mixture log PMF, expert log PMFs and router logits."""
        raise NotImplementedError

    def _encode(self, kwargs: dict[str, Any]) -> Tensor:
        """Validate inputs, embed categoricals and run the encoder."""
        if self.feature_key not in kwargs:
            raise ValueError(f"Missing required input {self.feature_key!r}")
        x = torch.as_tensor(
            kwargs[self.feature_key],
            device=self.device,
            dtype=self.gate.weight.dtype,
        )
        if x.ndim != 2 or x.shape[1] != self.input_dim or not x.shape[0]:
            raise ValueError("features must have shape (nonempty batch, input_dim)")
        if not torch.isfinite(x).all():
            raise ValueError("features must be finite; impute missing values first")
        if self.embeddings:
            if self.categories_key not in kwargs:
                raise ValueError(
                    f"{self.categories_key} are required for categorical embeddings"
                )
            categories = torch.as_tensor(
                kwargs[self.categories_key], device=self.device
            )
            if categories.shape != (len(x), len(self.embeddings)):
                raise ValueError("categories must have one column per embedding")
            if not torch.all(categories == categories.long()):
                raise ValueError("categories must contain integers")
            embedded = []
            for i, embedding in enumerate(self.embeddings):
                col = categories[:, i].long()
                if torch.any((col < 0) | (col >= embedding.num_embeddings)):
                    raise ValueError("category is outside its vocabulary")
                embedded.append(embedding(col))
            x = torch.cat([x, *embedded], dim=-1)
        return self.encoder(x)

    def _log_router_weights(self, router_logits: Tensor) -> Tensor:
        """Apply the learned routing temperature and normalize in log space."""
        temperature = F.softplus(self.raw_temperature).clamp_min(
            torch.finfo(router_logits.dtype).eps
        )
        return F.log_softmax(router_logits / temperature, dim=-1)

    def forward(self, **kwargs: Any) -> dict[str, Tensor]:
        """Predict PMFs, survival and routing weights; optionally compute loss.

        Args:
            **kwargs: ``feature_key`` features of shape (batch, input_dim);
                ``categories_key`` indices when embeddings are enabled; and
                optionally both ``time_bin_key`` and ``event_key`` labels of
                shape (batch,) or (batch, 1). Other sample fields are ignored.

        Returns:
            ``logit`` (mixture log PMF), ``pmf``, ``survival`` and ``y_prob``
            (``P(category > j)`` for each finite bin ``j``), ``expert_pmf``,
            ``mixture_weights`` and ``router_logits``. With labels, also
            ``nll``, ``load_balance``, ``loss`` and ``y_true``.

        Raises:
            ValueError: For missing or malformed inputs or labels.
        """
        h = self._encode(kwargs)
        log_pmf, log_experts, router_logits = self._mixture(h)
        survival = log_pmf.flip(-1).logcumsumexp(-1).flip(-1)[:, 1:].exp().clamp(max=1)
        result = {
            "logit": log_pmf,
            "pmf": log_pmf.exp(),
            "survival": survival,
            "y_prob": survival,
            "expert_pmf": log_experts.exp(),
            "mixture_weights": self._log_router_weights(router_logits).exp(),
            "router_logits": router_logits,
        }
        labeled = [key in kwargs for key in (self.time_bin_key, self.event_key)]
        if any(labeled) and not all(labeled):
            raise ValueError(
                f"{self.time_bin_key} and {self.event_key} must be provided together"
            )
        if all(labeled):
            time = torch.as_tensor(kwargs[self.time_bin_key], device=self.device)
            event = torch.as_tensor(kwargs[self.event_key], device=self.device)
            nll = censored_nll(log_pmf, time, event)
            # Load balancing on untempered routing, as in the reference code;
            # minimized (value 1) when experts are used uniformly on average.
            avg = router_logits.softmax(-1).mean(0)
            balance = self.num_experts * avg.square().sum()
            result.update(
                nll=nll,
                load_balance=balance,
                loss=nll + self.load_balance_weight * balance,
                y_true=torch.stack([time.reshape(-1), event.reshape(-1)], -1),
            )
        return result


def two_logistic_cdf(u: Tensor, w: Tensor, a: Tensor, c: Tensor) -> Tensor:
    """Evaluate ``sum_r w_r * sigmoid(a_r * (u - c_r))`` for two components.

    Args:
        u: Points of shape ``(B, K, T)``.
        w: Positive weights summing to one, shape ``(B, K, 2)``.
        a: Positive slopes, shape ``(B, K, 2)``.
        c: Centers, shape ``(B, K, 2)``.

    Returns:
        Values with the shape of ``u``.

    Examples:
        >>> import torch
        >>> w = torch.tensor([[[0.5, 0.5]]])
        >>> a = torch.tensor([[[10.0, 10.0]]])
        >>> c = torch.tensor([[[0.3, 0.7]]])
        >>> u = torch.tensor([[[0.0, 0.5, 1.0]]])
        >>> [round(v, 3) for v in two_logistic_cdf(u, w, a, c)[0, 0].tolist()]
        [0.024, 0.5, 0.976]
    """
    w, a, c = (p.unsqueeze(-2) for p in (w, a, c))
    return (w * torch.sigmoid(a * (u.unsqueeze(-1) - c))).sum(-1)


def normalized_warp(u: Tensor, w: Tensor, a: Tensor, c: Tensor) -> Tensor:
    """Endpoint-normalized warp ``(F(u) - F(0)) / (F(1) - F(0))`` on [0, 1].

    Args:
        u: Points of shape ``(B, K, T)``.
        w: Positive weights summing to one, shape ``(B, K, 2)``.
        a: Positive slopes, shape ``(B, K, 2)``.
        c: Centers, shape ``(B, K, 2)``.

    Returns:
        Values with the shape of ``u``; 0 at ``u = 0`` and 1 at ``u = 1``.

    Examples:
        >>> import torch
        >>> w = torch.tensor([[[0.5, 0.5]]])
        >>> a = torch.tensor([[[10.0, 10.0]]])
        >>> c = torch.tensor([[[0.3, 0.7]]])
        >>> u = torch.tensor([[[0.0, 0.5, 1.0]]])
        >>> [round(v, 3) for v in normalized_warp(u, w, a, c)[0, 0].tolist()]
        [0.0, 0.5, 1.0]
    """
    zeros = torch.zeros_like(u[..., :1])
    f0 = two_logistic_cdf(zeros, w, a, c)
    f1 = two_logistic_cdf(zeros + 1, w, a, c)
    return (two_logistic_cdf(u, w, a, c) - f0) / (f1 - f0).clamp_min(1e-8)


def invert_warp(
    t: Tensor, w: Tensor, a: Tensor, c: Tensor, iterations: int = 20
) -> Tensor:
    """Differentiably solve ``normalized_warp(tau) = t`` for ``tau`` in [0, 1].

    The root is found by bisection without gradients (20 steps give about
    1e-6 precision, as in the paper) and is returned unchanged as the value.
    A zero-valued term ``-(r - r.detach()) / (dF/du).detach()``, where ``r``
    is the residual at the root, then attaches exactly the
    implicit-function-theorem gradient
    ``d tau / d theta = -(dF/d theta) / (dF/d u)``. This replaces the
    reference code's hand-written backward pass with the same gradient while
    leaving the forward value untouched, which matters in float32 where the
    warp can be nearly flat. The endpoints ``t = 0`` and ``t = 1`` map to 0
    and 1 exactly, by construction of the normalized warp.

    Args:
        t: Target values in [0, 1], shape ``(B, K, T)``.
        w: Logistic weights, shape ``(B, K, 2)``.
        a: Logistic slopes, shape ``(B, K, 2)``.
        c: Logistic centers, shape ``(B, K, 2)``.
        iterations: Bisection steps.

    Returns:
        ``tau`` with the shape of ``t``, in [0, 1].

    Examples:
        >>> import torch
        >>> w = torch.tensor([[[0.5, 0.5]]])
        >>> a = torch.tensor([[[10.0, 10.0]]])
        >>> c = torch.tensor([[[0.3, 0.7]]])
        >>> t = torch.tensor([[[0.0, 0.25, 1.0]]])
        >>> tau = invert_warp(t, w, a, c)
        >>> torch.allclose(normalized_warp(tau, w, a, c), t, atol=1e-5)
        True
    """
    with torch.no_grad():
        lo, hi = torch.zeros_like(t), torch.ones_like(t)
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            below = normalized_warp(mid, w, a, c) < t
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        tau0 = 0.5 * (lo + hi)
    tau0 = tau0.detach().requires_grad_(True)
    with torch.enable_grad():
        residual = normalized_warp(tau0, w, a, c) - t
        (slope,) = torch.autograd.grad(
            residual.sum(), tau0, create_graph=False, retain_graph=True
        )
    root = tau0.detach()
    tau = root - (residual - residual.detach()) / slope.detach().clamp_min(1e-8)
    tau = torch.where(t <= 0, torch.zeros_like(tau), tau)
    return torch.where(t >= 1, torch.ones_like(tau), tau)


class AdjustableSurvivalMoE(_SurvivalMoEBase):
    """Mixture of per-patient time-warped expert prototypes for survival.

    The middle head in Morrill et al. Each expert ``k`` keeps a prototype
    increment-logit curve over a canonical time grid ``t_j = j / (m - 1)``.
    For each patient, a linear head predicts a monotone warp
    ``F(u) = sum_r w_r sigmoid(a_r (u - c_r))`` (two logistic components,
    weights summing to one, positive slopes, ordered centers in (0, 1)),
    normalized so ``F(0) = 0`` and ``F(1) = 1``. The prototype is resampled at
    ``tau_j = F^{-1}(t_j)`` by linear interpolation, so the expert keeps its
    shape but can shift and stretch in time for that patient. A router mixes
    the warped experts with weights ``softmax(h W^T / T)``, where the
    temperature ``T`` is learned from 2.0.

    The warp inverse uses bisection plus an implicit-function-theorem
    gradient (see :func:`invert_warp`). Slopes are mapped into
    ``[slope_min, slope_max]`` with a sigmoid; the defaults 0.01 and 40 match
    the reference code (the paper text reports clipping to [0.1, 35]).

    Labels follow :class:`~pyhealth.models.PersonalizedSurvivalMoE`:
    zero-based time categories whose last value is an overflow bin, and
    event flags (1 death, 0 censored). An event contributes ``-log p[k]``,
    censoring ``-log sum(p[k:])``. The loss adds
    ``load_balance_weight * num_experts * sum(mean routing ** 2)``.
    Use :class:`~pyhealth.tasks.DiscreteTimeSurvivalSupport2` to produce the
    labels, and fit preprocessing and bin edges on training patients only.
    ``mode`` is ``None``: train with a custom loop and censoring-aware
    metrics.

    Args:
        dataset: Optional PyHealth dataset used to check schema keys.
        input_dim: Number of dense input features.
        num_time_bins: Number of output categories, including overflow.
        hidden_dim: Encoder width. Default 186, the paper's SUPPORT2 setting.
        num_experts: Number of experts. Default 10.
        dropout: Dropout before each encoder layer. Default 0.
        num_hidden_layers: Encoder depth. Default 2.
        categorical_cardinalities: Vocabulary sizes for optional embeddings.
        embedding_dim: Width of each categorical embedding. Default 4.
        load_balance_weight: Weight of the balancing penalty. Default 0.01.
        slope_min: Smallest logistic slope. Default 0.01.
        slope_max: Largest logistic slope. Default 40.
        bisection_steps: Iterations used to invert the warp. Default 20.
        feature_key: Input schema key for dense features.
        categories_key: Input schema key for categorical indices.
        time_bin_key: Output schema key for time categories.
        event_key: Output schema key for event flags.

    Examples:
        >>> import torch
        >>> from pyhealth.models import AdjustableSurvivalMoE
        >>> model = AdjustableSurvivalMoE(None, input_dim=3, num_time_bins=5)
        >>> out = model(features=torch.zeros(2, 3))
        >>> out["expert_pmf"].shape
        torch.Size([2, 10, 5])
    """

    def __init__(
        self,
        dataset: SampleDataset | None,
        input_dim: int,
        num_time_bins: int,
        hidden_dim: int = 186,
        num_experts: int = 10,
        dropout: float = 0.0,
        num_hidden_layers: int = 2,
        categorical_cardinalities: tuple[int, ...] = (),
        embedding_dim: int = 4,
        load_balance_weight: float = 0.01,
        slope_min: float = 0.01,
        slope_max: float = 40.0,
        bisection_steps: int = 20,
        feature_key: str = "features",
        categories_key: str = "categories",
        time_bin_key: str = "time_bin",
        event_key: str = "event",
    ) -> None:
        super().__init__(
            dataset,
            input_dim,
            num_time_bins,
            hidden_dim,
            num_experts,
            dropout,
            num_hidden_layers,
            categorical_cardinalities,
            embedding_dim,
            load_balance_weight,
            feature_key,
            categories_key,
            time_bin_key,
            event_key,
        )
        if not (math.isfinite(slope_min) and math.isfinite(slope_max)):
            raise ValueError("slope_min and slope_max must be finite")
        if not 0 < slope_min < slope_max:
            raise ValueError("slopes must satisfy 0 < slope_min < slope_max")
        if (
            isinstance(bisection_steps, bool)
            or not isinstance(bisection_steps, int)
            or bisection_steps < 1
        ):
            raise ValueError("bisection_steps must be a positive integer")
        self.slope_min, self.slope_max = float(slope_min), float(slope_max)
        self.bisection_steps = bisection_steps
        self.prototypes = nn.Parameter(torch.empty(num_experts, num_time_bins))
        nn.init.uniform_(self.prototypes, -0.1, 0.1)
        # Per expert: 2 weights, 2 slopes and 2 centers.
        self.warp_head = nn.Linear(hidden_dim, num_experts * 6)
        self.register_buffer(
            "time_grid", torch.linspace(0.0, 1.0, num_time_bins), persistent=False
        )

    def warp_parameters(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Decode per-patient, per-expert warp weights, slopes and centers.

        Args:
            h: Encoded patients, shape ``(B, hidden_dim)``.

        Returns:
            ``w`` (softmax weights), ``a`` (slopes in the configured range)
            and ``c`` (centers with ``0 < c_1 < c_2 < 1``), each ``(B, K, 2)``.
        """
        raw = self.warp_head(h).view(len(h), self.num_experts, 6)
        w = raw[..., :2].softmax(-1)
        a = self.slope_min + (self.slope_max - self.slope_min) * torch.sigmoid(
            raw[..., 2:4]
        )
        c1 = torch.sigmoid(raw[..., 4])
        c2 = c1 + (1 - c1) * torch.sigmoid(raw[..., 5])
        return w, a, torch.stack([c1, c2], -1)

    def _resample_prototypes(self, tau: Tensor) -> Tensor:
        """Linearly interpolate each expert prototype at warped positions."""
        steps = self.num_time_bins - 1
        position = tau * steps
        left = position.floor().clamp(max=steps - 1).long()
        frac = position - left.to(position.dtype)
        protos = self.prototypes.unsqueeze(0).expand(len(tau), -1, -1)
        p_left = protos.gather(2, left)
        p_right = protos.gather(2, left + 1)
        return (1 - frac) * p_left + frac * p_right

    def _mixture(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Warp each prototype per patient, then mix with router weights."""
        router_logits = self.gate(h)
        log_weights = self._log_router_weights(router_logits)
        w, a, c = self.warp_parameters(h)
        t = self.time_grid.view(1, 1, -1).expand(len(h), self.num_experts, -1)
        tau = invert_warp(t, w, a, c, self.bisection_steps)
        log_experts = increments_to_log_pmf(self._resample_prototypes(tau))
        log_pmf = torch.logsumexp(log_weights.unsqueeze(-1) + log_experts, dim=1)
        return log_pmf, log_experts, router_logits
