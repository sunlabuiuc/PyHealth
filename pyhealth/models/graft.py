"""GRAFT ranking model and training-only local Kaplan--Meier imputation.

Paper: https://arxiv.org/abs/2602.07884
Architecture and sampling follow the MIT-licensed authors' implementation:
https://github.com/anonymous-785-u/GRAFT (copyright 2026 anonymous-785-u).
This PyHealth adaptation supplies explicit training targets, independent RNGs,
validation and an L2 isotonic soft rank without a compiled torchsort dependency.
The rank projection follows Blondel et al., https://arxiv.org/abs/2002.08871.
Scores increase with predicted survival time; they are not probabilities.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch import Tensor, nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel


def soft_rank(values: Tensor, strength: float = 0.1) -> Tensor:
    """Project a vector onto the rank permutahedron using L2 isotonic PAVA.

    Args:
        values: One floating point score per subject.
        strength: Positive regularization strength (as in torchsort L2 rank).

    Returns:
        Differentiable ascending soft ranks, with ties treated symmetrically.
        Pool boundaries are discrete; within each region autograd differentiates
        the exact block means. Work is O(n log n), with O(n) storage.

    Examples:
        >>> soft_rank(torch.tensor([3., 1., 2.]), strength=0.01)
        tensor([3., 1., 2.])
    """
    if values.ndim != 1 or not values.is_floating_point():
        raise ValueError("values must be a floating point vector")
    if not math.isfinite(strength) or strength <= 0 or not len(values):
        raise ValueError("strength and vector length must be positive")
    ordered, order = torch.sort(values / strength, descending=True, stable=True)
    residual = ordered - torch.arange(
        len(values), 0, -1, dtype=values.dtype, device=values.device
    )
    # Non-increasing isotonic regression of residual. Identify blocks once on
    # CPU, then compute their means from the original tensors for autograd.
    blocks: list[list[float | int]] = []
    for value in residual.detach().cpu().tolist():
        blocks.append([value, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            right, left = blocks.pop(), blocks.pop()
            count = int(left[1] + right[1])
            blocks.append([(left[0] * left[1] + right[0] * right[1]) / count, count])
    pieces, start = [], 0
    for _, count in blocks:
        count = int(count)
        pieces.append(residual[start : start + count].mean().expand(count))
        start += count
    ranks = ordered - torch.cat(pieces)
    return ranks[torch.argsort(order)]


class LocalKMImputer:
    """Fit per-training-subject conditional KM distributions, excluding self.

    Args:
        min_events: Required observed events in the nearest-neighbor cohort.
        min_neighbors: Minimum neighborhood size (authors' code uses 30).
        max_neighbors: Neighborhood search cap (authors' code uses 200).

    Only pass training-fold covariates and outcomes to :meth:`fit`. KM mass
    beyond censoring is renormalized over finite observed event times, matching
    the reference. Unidentified tails fall back to 1.1 times censoring time.
    ``fallback_fraction`` records how often this convention is necessary.

    Examples:
        >>> imputer = LocalKMImputer(min_events=1, min_neighbors=2)
        >>> _ = imputer.fit(np.zeros((3, 2)), np.array([1., 2., 3.]),
        ...                 np.array([1, 0, 1]))
        >>> imputer.sample(np.arange(3), 2, np.random.default_rng(0)).shape
        torch.Size([2, 3])
    """

    def __init__(
        self, min_events: int = 10, min_neighbors: int = 30, max_neighbors: int = 200
    ) -> None:
        if min(min_events, min_neighbors, max_neighbors) < 1:
            raise ValueError("neighborhood parameters must be positive")
        if max_neighbors < min_neighbors:
            raise ValueError("max_neighbors must be >= min_neighbors")
        self.min_events = min_events
        self.min_neighbors = min_neighbors
        self.max_neighbors = max_neighbors
        self.distributions: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def fit(
        self, features: np.ndarray, duration: np.ndarray, event: np.ndarray
    ) -> LocalKMImputer:
        """Fit conditional distributions on the training fold.

        Args:
            features: Finite training covariates, shape (subjects, features).
            duration: Positive observed follow-up times.
            event: Binary indicators: 1 observed event, 0 right-censored.

        Returns:
            This fitted imputer, including its fallback_fraction diagnostic.
        """
        features = np.asarray(features, dtype=float)
        duration, event = (
            np.asarray(duration).reshape(-1),
            np.asarray(event).reshape(-1),
        )
        if (
            features.ndim != 2
            or len(features) < 2
            or len(duration) != len(features)
            or len(event) != len(features)
            or not np.isfinite(features).all()
            or not np.isfinite(duration).all()
            or (duration <= 0).any()
            or not np.isin(event, [0, 1]).all()
        ):
            raise ValueError(
                "Expected finite features, positive times and binary events"
            )
        self.duration = duration.astype(float).copy()
        self.event = event.copy()
        self.distributions.clear()
        censored = np.flatnonzero(event == 0)
        neighbors = NearestNeighbors(
            n_neighbors=min(len(features), self.max_neighbors + 1)
        ).fit(features)
        indices = (
            neighbors.kneighbors(features[censored], return_distance=False)
            if len(censored)
            else []
        )
        fallbacks = 0
        for subject, candidates in zip(censored, indices):
            cohort, observed = [], 0
            for candidate in candidates:
                if candidate == subject:
                    continue
                cohort.append(candidate)
                observed += int(event[candidate])
                if len(cohort) >= self.min_neighbors and observed >= self.min_events:
                    break
            times = duration[cohort]
            labels = event[cohort]
            grid, counts = np.unique(times, return_counts=True)
            at_risk = len(times) - np.r_[0, np.cumsum(counts)[:-1]]
            deaths = np.array([labels[times == t].sum() for t in grid])
            survival = np.cumprod(1 - deaths / at_risk)
            mass = np.r_[1.0, survival[:-1]] - survival
            mask = (grid > duration[subject]) & (mass > 0)
            support, mass = grid[mask], mass[mask]
            if not len(support):
                support, mass = np.array([duration[subject] * 1.1]), np.ones(1)
                fallbacks += 1
            cdf = np.cumsum(mass / mass.sum())
            cdf[-1] = 1.0
            self.distributions[int(subject)] = support, cdf
        self.fallback_fraction = fallbacks / max(len(censored), 1)
        return self

    def sample(
        self, indices: np.ndarray, num_imputations: int, rng: np.random.Generator
    ) -> Tensor:
        """Return independent log-time draws of shape (M, batch), on CPU."""
        if not hasattr(self, "duration"):
            raise RuntimeError("Call fit on training data before sampling")
        indices = np.asarray(indices)
        if (
            num_imputations < 1
            or indices.ndim != 1
            or not np.issubdtype(indices.dtype, np.integer)
            or (indices < 0).any()
            or (indices >= len(self.duration)).any()
        ):
            raise ValueError("Invalid training indices or imputation count")
        targets = np.tile(self.duration[indices], (num_imputations, 1))
        for column, subject in enumerate(indices):
            if self.event[subject] == 0:
                support, cdf = self.distributions[int(subject)]
                targets[:, column] = support[
                    np.searchsorted(cdf, rng.random(num_imputations))
                ]
        return torch.tensor(np.log(targets), dtype=torch.float32)


class GRAFT(BaseModel):
    """Gated residual AFT score model with Monte Carlo soft-Spearman loss.

    Args:
        dataset: Processed PyHealth dataset, or None with explicit input_dim.
        input_dim: Number of numerical features.
        hidden_dim: Width of the Tanh residual network.
        num_imputations: Monte Carlo count M, averaged in the ranking objective.
        dropout: Residual network dropout probability.
        gate_sigma: Standard deviation of shared Gaussian stochastic gates.
        gate_penalty: Coefficient on expected active-feature count.
        rank_strength: L2 soft-rank regularization strength.

    Forward accepts ``features`` of shape (batch, input_dim), optional duration
    and event labels, and training ``imputed_log_times`` of shape (M, batch).
    Censored training labels require explicit imputed targets from a training-
    only LocalKMImputer. Inference needs features only and is deterministic in
    eval mode. ``score``/``logit`` increase with survival, ``risk`` is negative
    score, and ``loss`` is returned only when targets are supplied. CoxPH
    calibration is deliberately example-side; scores are not survival curves.

    Examples:
        >>> model = GRAFT(None, input_dim=3, num_imputations=1)
        >>> model.eval()  # doctest: +ELLIPSIS
        GRAFT(...
        >>> model(features=torch.zeros(4, 3))["score"].shape
        torch.Size([4])
    """

    def __init__(
        self,
        dataset: SampleDataset | None,
        input_dim: int,
        hidden_dim: int = 32,
        num_imputations: int = 5,
        dropout: float = 0.2,
        gate_sigma: float = 0.5,
        gate_penalty: float = 0.01,
        rank_strength: float = 0.1,
    ) -> None:
        super().__init__(dataset)
        if any(
            not isinstance(x, int) or isinstance(x, bool) or x < 1
            for x in (input_dim, hidden_dim, num_imputations)
        ):
            raise ValueError("dimensions and num_imputations must be positive integers")
        if not 0 <= dropout < 1 or not math.isfinite(gate_penalty) or gate_penalty < 0:
            raise ValueError("Invalid dropout or gate penalty")
        if any(not math.isfinite(x) or x <= 0 for x in (gate_sigma, rank_strength)):
            raise ValueError("gate_sigma and rank_strength must be finite and positive")
        self.input_dim, self.num_imputations = input_dim, num_imputations
        self.gate_sigma, self.gate_penalty = gate_sigma, gate_penalty
        self.rank_strength = rank_strength
        self.gate_location = nn.Parameter(torch.full((input_dim,), 0.5))
        self.residual = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )
        self.beta = nn.Parameter(torch.randn(input_dim) * 0.1)
        self.intercept = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        features: Tensor,
        duration: Tensor | None = None,
        event: Tensor | None = None,
        imputed_log_times: Tensor | None = None,
        **kwargs: object,
    ) -> dict[str, Tensor]:
        """Compute scores and, when provided, the averaged ranking objective."""
        x = torch.as_tensor(features, dtype=self.beta.dtype, device=self.device)
        if x.ndim != 2 or x.shape[1] != self.input_dim or not torch.isfinite(x).all():
            raise ValueError("features must be finite with shape (batch, input_dim)")
        gates = self.gate_location
        if self.training:
            gates = gates + torch.randn_like(gates) * self.gate_sigma
        gated = x * gates.clamp(0, 1)
        score = (self.beta * (gated + self.residual(gated))).sum(-1) + self.intercept
        output = {"score": score, "logit": score[:, None], "risk": -score}
        if (duration is None) != (event is None):
            raise ValueError("Supply both duration and event or neither")
        if duration is not None:
            duration = torch.as_tensor(duration, device=self.device).reshape(-1)
            event = torch.as_tensor(event, device=self.device).reshape(-1)
            if (
                len(duration) != len(x)
                or len(event) != len(x)
                or not torch.isfinite(duration).all()
                or (duration <= 0).any()
                or not ((event == 0) | (event == 1)).all()
            ):
                raise ValueError(
                    "Expected positive duration and binary event per subject"
                )
            output["y_true"] = torch.stack((duration, event), dim=1)
            if imputed_log_times is None and (event == 0).any():
                raise ValueError(
                    "Censored labels require training-only imputed_log_times"
                )
            if imputed_log_times is None:
                imputed_log_times = duration.log().expand(self.num_imputations, -1)
        if imputed_log_times is not None:
            targets = torch.as_tensor(
                imputed_log_times, dtype=score.dtype, device=self.device
            ).detach()
            if (
                targets.shape != (self.num_imputations, len(x))
                or not torch.isfinite(targets).all()
            ):
                raise ValueError(
                    "imputed_log_times must be finite with shape (M, batch)"
                )
            if duration is not None:
                observed = event == 1
                if not torch.allclose(
                    targets[:, observed],
                    duration[observed].log().expand(self.num_imputations, -1),
                    atol=1e-5,
                ):
                    raise ValueError("Observed event times must remain unchanged")
                if not (targets[:, ~observed] > duration[~observed].log()).all():
                    raise ValueError("Imputed event times must exceed censoring times")
            ranks = soft_rank(score, self.rank_strength)
            centered = ranks - ranks.mean()
            target_ranks = (
                targets.argsort(dim=1, stable=True)
                .argsort(dim=1, stable=True)
                .to(score.dtype)
                + 1
            )
            target_ranks = target_ranks - target_ranks.mean(dim=1, keepdim=True)
            correlations = (target_ranks * centered).sum(1) / (
                target_ranks.norm(dim=1) * centered.norm() + 1e-8
            )
            sparsity = (
                0.5
                * (1 + torch.erf(self.gate_location / (self.gate_sigma * math.sqrt(2))))
            ).sum()
            output["ranking_loss"] = -correlations.mean()
            output["loss"] = output["ranking_loss"] + self.gate_penalty * sparsity
        return output
