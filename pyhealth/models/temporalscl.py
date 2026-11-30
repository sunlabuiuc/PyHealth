"""Temporal supervised contrastive learning for patient trajectories.

Contributors: Cindy Du Xiao (GT username cxiao71) and Haifeng Yang
(GT username hyang752).

Paper: Noroozizadeh, Weiss, and Chen. Temporal Supervised Contrastive
Learning for Modeling Patient Risk Progression. ML4H, 2023.
https://proceedings.mlr.press/v225/noroozizadeh23a.html

The model learns unit-sphere embeddings of patient observations that keep
clinically different states apart even when they share an outcome. The
implementation is native to PyHealth and exposes the paper's three training
phases separately: encoder pretraining, joint encoder/temporal training, and
predictor training with a frozen encoder. PyHealth's ``Trainer`` calls only
``forward``, so it trains the predictor end to end on the supervised loss; run
the contrastive and temporal phases with your own loops, as in
``examples/synthetic_risk_progression_temporalscl.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel


def _activation(name: str) -> nn.Module:
    """Return an activation module by name."""

    activations: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
    }
    try:
        return activations[name.lower()]()
    except KeyError as error:
        expected = ", ".join(sorted(activations))
        raise ValueError(
            f"Unsupported activation {name!r}; expected one of {expected}."
        ) from error


def _mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    activation: str,
) -> nn.Sequential:
    """Build a multilayer perceptron with no final activation."""

    dimensions = [input_dim, *hidden_dims, output_dim]
    layers: list[nn.Module] = []
    for index, (in_features, out_features) in enumerate(pairwise(dimensions)):
        layers.append(nn.Linear(in_features, out_features))
        if index < len(dimensions) - 2:
            layers.append(_activation(activation))
    return nn.Sequential(*layers)


def nearest_neighbor_pairs(
    features: torch.Tensor,
    labels: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Pair each randomly selected anchor with its within-label neighbor.

    This follows the pairing procedure in Section 3.3 of the paper. Within
    each label, an anchor is sampled, paired with its nearest remaining point
    in raw input space, and both are removed. Each point therefore occurs in
    at most one pair. Features should be standardized before calling this
    function when their dimensions have different scales.

    Args:
        features: Raw input features with shape ``(num_points, num_features)``.
        labels: One class label per point, with shape ``(num_points,)`` or
            ``(num_points, 1)``.
        generator: Optional PyTorch generator controlling anchor sampling. It
            may live on any device; anchors are drawn on the generator's
            device, so a CPU generator works with CUDA or MPS features.

    Returns:
        Long tensor with shape ``(num_pairs, 2)``. The first column contains
        anchors and the second column their nearest neighbors.

    Raises:
        ValueError: If inputs have invalid shapes, contain non-finite values,
            or no within-label pair can be formed.

    Examples:
        >>> features = torch.tensor([[0.0], [0.1], [1.0], [1.1]])
        >>> labels = torch.tensor([0, 0, 1, 1])
        >>> nearest_neighbor_pairs(features, labels).shape
        torch.Size([2, 2])
    """

    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("features must have shape (num_points, num_features).")
    labels = labels.reshape(-1)
    if labels.shape[0] != features.shape[0]:
        raise ValueError("features and labels must contain the same points.")
    if not torch.isfinite(features).all():
        raise ValueError("features must contain only finite values.")

    pairs: list[torch.Tensor] = []
    for label in torch.unique(labels, sorted=True):
        remaining = torch.nonzero(labels == label, as_tuple=False).flatten()
        while remaining.numel() >= 2:
            # Draw on the generator's own device: a CPU generator cannot sample
            # on CUDA or MPS, so features on an accelerator would otherwise fail.
            anchor_position = int(
                torch.randint(
                    remaining.numel(),
                    (),
                    generator=generator,
                    device=generator.device if generator is not None else None,
                )
            )
            anchor = remaining[anchor_position]
            keep = torch.arange(remaining.numel(), device=remaining.device)
            candidates = remaining[keep != anchor_position]
            distances = torch.sum(
                (features[candidates] - features[anchor]) ** 2,
                dim=1,
            )
            neighbor = candidates[torch.argmin(distances)]
            pairs.append(torch.stack((anchor, neighbor)))
            remaining = remaining[(remaining != anchor) & (remaining != neighbor)]

    if not pairs:
        raise ValueError("At least one label must occur twice to form a pair.")
    return torch.stack(pairs).long()


def nearest_neighbor_groups(
    features: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Group every point with its nearest same-label point over a dataset.

    This mirrors the exact nearest-neighbor grouping in the authors' released
    code, which is computed once over all training snapshots rather than
    within a mini-batch. Points are visited in order; each point not yet
    placed in a group forms a group with its nearest other point of the same
    label. That neighbor may already belong to an earlier group, so groups can
    share points. Points whose label occurs only once are left ungrouped.

    Batches of whole groups can then be scored with
    :func:`supervised_contrastive_loss` by passing each group in both
    directions as ``pair_indices``.

    Args:
        features: Raw input features with shape ``(num_points, num_features)``.
        labels: One class label per point, with shape ``(num_points,)`` or
            ``(num_points, 1)``.
        chunk_size: Number of points whose distances to all points are
            computed at once. Memory grows with ``chunk_size * num_points``.

    Returns:
        Long tensor with shape ``(num_groups, 2)`` holding each group's first
        point and its nearest same-label neighbor.

    Raises:
        ValueError: If inputs have invalid shapes, contain non-finite values,
            ``chunk_size`` is not positive, or no label occurs twice.

    Examples:
        >>> features = torch.tensor([[0.0], [0.1], [1.0], [1.2], [0.3]])
        >>> labels = torch.tensor([0, 0, 1, 1, 0])
        >>> nearest_neighbor_groups(features, labels).tolist()
        [[0, 1], [2, 3], [4, 1]]
    """

    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("features must have shape (num_points, num_features).")
    labels = labels.reshape(-1)
    if labels.shape[0] != features.shape[0]:
        raise ValueError("features and labels must contain the same points.")
    if not torch.isfinite(features).all():
        raise ValueError("features must contain only finite values.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    # Rows are processed in chunks so memory grows with chunk_size * num_points
    # rather than num_points ** 2.
    num_points = features.shape[0]
    # Double precision keeps near-ties stable; MPS has no float64 support.
    dtype = torch.float32 if features.device.type == "mps" else torch.float64
    points = features.to(dtype)
    nearest = torch.empty(num_points, dtype=torch.long)
    has_neighbor = torch.empty(num_points, dtype=torch.bool)
    for start in range(0, num_points, chunk_size):
        stop = min(start + chunk_size, num_points)
        distances = torch.cdist(points[start:stop], points)
        same_label = labels[start:stop, None] == labels[None, :]
        distances = distances.masked_fill(~same_label, float("inf"))
        rows = torch.arange(stop - start, device=distances.device)
        distances[rows, rows + start] = float("inf")
        nearest[start:stop] = torch.argmin(distances, dim=1).cpu()
        has_neighbor[start:stop] = torch.isfinite(distances.min(dim=1).values).cpu()

    grouped = torch.zeros(num_points, dtype=torch.bool)
    groups: list[tuple[int, int]] = []
    for index in range(num_points):
        if grouped[index] or not has_neighbor[index]:
            continue
        neighbor = int(nearest[index])
        groups.append((index, neighbor))
        grouped[index] = True
        grouped[neighbor] = True
    if not groups:
        raise ValueError("At least one label must occur twice to form a group.")
    return torch.tensor(groups, dtype=torch.long, device=features.device)


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    temperature: float = 0.1,
    labels: torch.Tensor | None = None,
    pair_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Simple-SCL or Temporal-SCL's paired contrastive loss.

    Exactly one of ``labels`` and ``pair_indices`` must be provided. With
    labels, this is Equation (3): every other point with the same label is a
    positive. With pair indices, this is the nearest-neighbor objective in
    Section 3.3: the first point in each pair is the anchor and the second is
    its sole positive. All other batch points remain in the denominator.

    Args:
        embeddings: Embeddings with shape ``(num_points, embedding_dim)``.
        temperature: Positive softmax temperature.
        labels: Optional class label for every point.
        pair_indices: Optional integer tensor with shape ``(num_pairs, 2)``.

    Returns:
        Scalar mean negative log likelihood over valid anchors.

    Raises:
        ValueError: If arguments or shapes are invalid, or there are no valid
            positive pairs.

    Examples:
        >>> embeddings = torch.tensor([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0]])
        >>> labels = torch.tensor([0, 0, 1])
        >>> supervised_contrastive_loss(embeddings, labels=labels).ndim
        0
    """

    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("embeddings must have shape (num_points, dimension).")
    if not torch.isfinite(embeddings).all():
        raise ValueError("embeddings must contain only finite values.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if (labels is None) == (pair_indices is None):
        raise ValueError("Provide exactly one of labels or pair_indices.")

    normalized = nn.functional.normalize(embeddings, p=2, dim=1)
    logits = normalized @ normalized.T / temperature
    diagonal = torch.eye(
        embeddings.shape[0], dtype=torch.bool, device=embeddings.device
    )
    logits = logits.masked_fill(diagonal, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    if pair_indices is not None:
        if pair_indices.ndim != 2 or pair_indices.shape[1] != 2:
            raise ValueError("pair_indices must have shape (num_pairs, 2).")
        pair_indices = pair_indices.to(device=embeddings.device, dtype=torch.long)
        if pair_indices.numel() == 0:
            raise ValueError("pair_indices must not be empty.")
        if pair_indices.min() < 0 or pair_indices.max() >= embeddings.shape[0]:
            raise ValueError("pair_indices contains an out-of-range index.")
        if torch.any(pair_indices[:, 0] == pair_indices[:, 1]):
            raise ValueError("A contrastive pair cannot contain the same point twice.")
        return -log_prob[pair_indices[:, 0], pair_indices[:, 1]].mean()

    labels = labels.reshape(-1).to(embeddings.device)
    if labels.shape[0] != embeddings.shape[0]:
        raise ValueError("embeddings and labels must contain the same points.")
    positive_mask = labels[:, None].eq(labels[None, :]) & ~diagonal
    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0
    if not valid.any():
        raise ValueError("At least one label must occur twice to define a positive.")
    positive_log_prob = torch.where(positive_mask, log_prob, 0.0).sum(dim=1)
    return -(positive_log_prob[valid] / positive_count[valid]).mean()


class TemporalSCL(BaseModel):
    """Temporal supervised contrastive learning (Temporal-SCL).

    Temporal-SCL learns a unit-norm embedding for every observation. Input-
    space nearest-neighbor pairs preserve raw-feature heterogeneity, while an
    LSTM predicts the next embedding from prior embeddings and elapsed times.
    A predictor maps a single observation's embedding to an outcome.

    Training follows three phases from the paper:

    1. Call :meth:`pretrain_forward` and optimize ``encoder``.
    2. Call :meth:`joint_forward` and optimize ``encoder`` and
       ``temporal_network``.
    3. Freeze ``encoder`` and optimize ``predictor`` through :meth:`forward`.

    PyHealth's ``Trainer`` calls only :meth:`forward`, so on its own it trains
    every module on the supervised loss and skips phases one and two. Write
    those two phases as explicit loops, as the synthetic example does, then
    use the ``Trainer`` or a loop for phase three.

    The normal :meth:`forward` method predicts from the final valid observation
    of each trajectory. Passing a two-dimensional feature tensor treats every
    row as an independent, single-observation trajectory, which is convenient
    for the paper's third training phase.

    Args:
        dataset: PyHealth sample dataset with one binary or multiclass label.
        feature_key: Input field containing a dense tensor of shape
            ``(time, features)`` per sample.
        time_key: Optional input field containing observation times. Unit time
            intervals are used by :meth:`joint_forward` when omitted.
        length_key: Optional input field containing unpadded sequence lengths.
            It should be provided for variable-length, padded batches.
        input_dim: Number of raw features. By default this is inferred from
            the fitted tensor processor for ``feature_key``.
        hidden_dims: Encoder hidden dimensions. Defaults to ``(16,)``.
        embedding_dim: Unit-sphere embedding dimension. Defaults to 3.
        predictor_hidden_dims: Predictor hidden dimensions. An empty tuple is
            a linear predictor. Defaults to ``()``.
        temporal_hidden_dim: LSTM hidden dimension. Defaults to
            ``embedding_dim``.
        temporal_layers: Number of LSTM layers. Defaults to 1.
        temperature: Contrastive softmax temperature. Defaults to 0.1.
        temporal_weight: Weight multiplying temporal MSE (mean over
            embedding dimensions) in joint training.
            Defaults to 10.0.
        activation: Encoder and predictor hidden activation. Defaults to
            ``"relu"``.
        detach_temporal_target: Stop gradients through the next-step target
            embedding in the temporal loss, so the encoder is trained only
            through the LSTM's inputs. Defaults to False, which matches the
            paper and the authors' released code. In the synthetic example,
            the default lets the temporal loss pull the two outcomes' states
            together at the step after their shared start; detaching removes
            that effect.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import TemporalSCL
        >>> samples = [
        ...     {"patient_id": "p0", "trajectory": [[1., 0.], [0.8, 0.2]],
        ...      "times": [0., 1.], "length": 2., "label": 0},
        ...     {"patient_id": "p1", "trajectory": [[-1., 0.], [-0.8, -0.2]],
        ...      "times": [0., 1.], "length": 2., "label": 1},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"trajectory": "tensor", "times": "tensor",
        ...               "length": "tensor"}, {"label": "binary"}
        ... )
        >>> model = TemporalSCL(
        ...     dataset, "trajectory", time_key="times", length_key="length"
        ... )
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> model(**batch)["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str,
        time_key: str | None = None,
        length_key: str | None = None,
        input_dim: int | None = None,
        hidden_dims: Sequence[int] = (16,),
        embedding_dim: int = 3,
        predictor_hidden_dims: Sequence[int] = (),
        temporal_hidden_dim: int | None = None,
        temporal_layers: int = 1,
        temperature: float = 0.1,
        temporal_weight: float = 10.0,
        activation: str = "relu",
        detach_temporal_target: bool = False,
    ) -> None:
        super().__init__(dataset)
        if feature_key not in dataset.input_processors:
            raise ValueError(f"Unknown feature_key {feature_key!r}.")
        if time_key is not None and time_key not in dataset.input_processors:
            raise ValueError(f"Unknown time_key {time_key!r}.")
        if length_key is not None and length_key not in dataset.input_processors:
            raise ValueError(f"Unknown length_key {length_key!r}.")
        if len(self.label_processors) != 1:
            raise ValueError("TemporalSCL requires exactly one label processor.")
        if self.mode not in {"binary", "multiclass"}:
            raise ValueError("TemporalSCL supports binary or multiclass labels only.")

        inferred_dim = dataset.input_processors[feature_key].size()
        input_dim = inferred_dim if input_dim is None else input_dim
        if input_dim is None or input_dim <= 0:
            raise ValueError(
                "input_dim must be positive or inferable from the dataset."
            )
        if inferred_dim is not None and input_dim != inferred_dim:
            raise ValueError(
                f"input_dim={input_dim} does not match {feature_key!r} width "
                f"{inferred_dim}."
            )
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if any(dimension <= 0 for dimension in hidden_dims):
            raise ValueError("All hidden_dims must be positive.")
        if any(dimension <= 0 for dimension in predictor_hidden_dims):
            raise ValueError("All predictor_hidden_dims must be positive.")
        if temporal_layers <= 0:
            raise ValueError("temporal_layers must be positive.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if temporal_weight < 0:
            raise ValueError("temporal_weight must be nonnegative.")

        if temporal_hidden_dim is None:
            temporal_hidden_dim = embedding_dim
        if temporal_hidden_dim <= 0:
            raise ValueError("temporal_hidden_dim must be positive.")

        self.feature_key = feature_key
        self.time_key = time_key
        self.length_key = length_key
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.temperature = float(temperature)
        self.temporal_weight = float(temporal_weight)
        self.detach_temporal_target = bool(detach_temporal_target)
        self.label_key = next(iter(self.label_processors))

        self.encoder = _mlp(input_dim, hidden_dims, embedding_dim, activation)
        self.temporal_network = nn.LSTM(
            input_size=embedding_dim + 1,
            hidden_size=temporal_hidden_dim,
            num_layers=temporal_layers,
            batch_first=True,
        )
        self.temporal_output = nn.Linear(temporal_hidden_dim, embedding_dim)
        self.predictor = _mlp(
            embedding_dim,
            predictor_hidden_dims,
            self.label_processor.output_size(),
            activation,
        )

    def _sequence(self, features: torch.Tensor) -> torch.Tensor:
        """Validate and convert a batch to ``(batch, time, features)``."""

        features = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if features.ndim == 2:
            features = features.unsqueeze(1)
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError(
                "features must have shape (batch, time, input_dim) or "
                "(batch, input_dim)."
            )
        if not torch.isfinite(features).all():
            raise ValueError("features must contain only finite values.")
        return features

    def _lengths(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None,
    ) -> torch.Tensor:
        """Validate sequence lengths or create full lengths."""

        if lengths is None:
            return torch.full(
                (features.shape[0],),
                features.shape[1],
                dtype=torch.long,
                device=features.device,
            )
        lengths = torch.as_tensor(lengths, device=features.device).reshape(-1).long()
        if lengths.shape[0] != features.shape[0]:
            raise ValueError("Expected one sequence length per trajectory.")
        if torch.any(lengths < 1) or torch.any(lengths > features.shape[1]):
            raise ValueError("Sequence lengths must be between 1 and time size.")
        return lengths

    def _times(
        self,
        features: torch.Tensor,
        times: torch.Tensor | None,
    ) -> torch.Tensor:
        """Validate observation times or create unit-spaced times."""

        if times is None:
            return torch.arange(
                features.shape[1], dtype=features.dtype, device=features.device
            ).expand(features.shape[0], -1)
        times = torch.as_tensor(times, dtype=features.dtype, device=features.device)
        if times.ndim == 3 and times.shape[-1] == 1:
            times = times.squeeze(-1)
        if times.shape != features.shape[:2]:
            raise ValueError("times must have shape (batch, time).")
        if not torch.isfinite(times).all():
            raise ValueError("times must contain only finite values.")
        return times

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Encode observations as unit-norm hyperspherical embeddings.

        Args:
            features: Tensor shaped ``(batch, time, input_dim)`` or
                ``(num_points, input_dim)``.

        Returns:
            Unit-norm embeddings with the same leading dimensions and final
            width ``embedding_dim``.
        """

        is_point_batch = features.ndim == 2
        sequence = self._sequence(features)
        flat = sequence.reshape(-1, self.input_dim)
        embeddings = nn.functional.normalize(self.encoder(flat), p=2, dim=-1)
        embeddings = embeddings.reshape(
            sequence.shape[0], sequence.shape[1], self.embedding_dim
        )
        return embeddings[:, 0] if is_point_batch else embeddings

    def temporal_loss(
        self,
        embeddings: torch.Tensor,
        times: torch.Tensor | None = None,
        lengths: torch.Tensor | Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict each next embedding and compute length-normalized MSE.

        The squared error is averaged over embedding dimensions, matching
        ``torch.nn.MSELoss`` in the authors' released code, then over each
        trajectory's valid transitions and over trajectories. Summing over
        dimensions instead would scale ``temporal_weight`` by
        ``embedding_dim``.

        Args:
            embeddings: Encoded trajectories shaped
                ``(batch, time, embedding_dim)``.
            times: Optional observation times shaped ``(batch, time)``.
            lengths: Optional unpadded trajectory lengths.

        Returns:
            Tuple of scalar temporal loss and next-embedding predictions with
            shape ``(batch, time - 1, embedding_dim)``.
        """

        if embeddings.ndim != 3 or embeddings.shape[-1] != self.embedding_dim:
            raise ValueError("embeddings must have shape (batch, time, embedding_dim).")
        lengths = self._lengths(embeddings, lengths)
        times = self._times(embeddings, times)
        if embeddings.shape[1] < 2 or torch.all(lengths == 1):
            predictions = torch.zeros_like(embeddings[:, :-1])
            return embeddings.sum() * 0.0, predictions

        deltas = (times[:, 1:] - times[:, :-1]).unsqueeze(-1)
        mask = (
            torch.arange(deltas.shape[1], device=embeddings.device)[None, :]
            < (lengths - 1)[:, None]
        )
        if torch.any((deltas.squeeze(-1) <= 0) & mask):
            raise ValueError("Valid observation times must be strictly increasing.")
        temporal_input = torch.cat((embeddings[:, :-1], deltas), dim=-1)
        hidden, _ = self.temporal_network(temporal_input)
        predictions = self.temporal_output(hidden)
        targets = embeddings[:, 1:]
        if self.detach_temporal_target:
            targets = targets.detach()
        squared_error = torch.mean((predictions - targets) ** 2, dim=-1)
        per_trajectory = (squared_error * mask).sum(dim=1) / (lengths - 1).clamp_min(1)
        valid = lengths > 1
        return per_trajectory[valid].mean(), predictions

    def pretrain_forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        use_nn_pairing: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the phase-one encoder pretraining objective.

        For the paper's static-outcome setting, pass only the final observation
        from each trajectory. For dynamic outcomes, pass all labeled snapshots.

        Args:
            features: Snapshot features shaped ``(num_points, input_dim)``.
            labels: Snapshot labels shaped ``(num_points,)``.
            use_nn_pairing: Use input-space nearest-neighbor pairs. If False,
                compute Simple-SCL using every same-label positive.
            generator: Optional generator for deterministic pair sampling.

        Returns:
            Dictionary containing ``loss``, ``embedding``, and, when enabled,
            ``pair_indices``.
        """

        features = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if features.ndim != 2 or features.shape[-1] != self.input_dim:
            raise ValueError("features must have shape (num_points, input_dim).")
        labels = torch.as_tensor(labels, device=self.device).reshape(-1)
        embeddings = self.encode(features)
        result = {"embedding": embeddings}
        if use_nn_pairing:
            pair_indices = nearest_neighbor_pairs(features, labels, generator)
            loss = supervised_contrastive_loss(
                embeddings,
                temperature=self.temperature,
                pair_indices=pair_indices,
            )
            result["pair_indices"] = pair_indices
        else:
            loss = supervised_contrastive_loss(
                embeddings,
                temperature=self.temperature,
                labels=labels,
            )
        result["loss"] = loss
        return result

    def joint_forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        times: torch.Tensor | None = None,
        lengths: torch.Tensor | Sequence[int] | None = None,
        use_nn_pairing: bool = True,
        static_outcome: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute phase-two contrastive and temporal objectives.

        Args:
            features: Padded trajectory tensor shaped
                ``(batch, time, input_dim)``.
            labels: With ``static_outcome=True``, one outcome per trajectory.
                Otherwise, one label per time step shaped ``(batch, time)``.
            times: Optional observation times. Unit intervals are used when
                omitted.
            lengths: Optional unpadded trajectory lengths.
            use_nn_pairing: Use raw-space nearest-neighbor pairing. If False,
                use the Simple-SCL same-label objective.
            static_outcome: Mark non-final snapshots as the paper's unknown
                class. Set False for time-varying outcomes. All unknown
                snapshots share one label, so nearest-neighbor pairs can join
                unknown snapshots from different trajectories. The authors'
                released code does the same with its extra "external" class.
            generator: Optional generator for deterministic pair sampling.

        Returns:
            Dictionary containing total ``loss``, ``contrastive_loss``,
            ``temporal_loss``, ``embedding``, and optional ``pair_indices``.
        """

        features = self._sequence(features)
        lengths = self._lengths(features, lengths)
        times = self._times(features, times)
        embeddings = self.encode(features)
        valid_mask = (
            torch.arange(features.shape[1], device=features.device)[None, :]
            < lengths[:, None]
        )
        flat_features = features[valid_mask]
        flat_embeddings = embeddings[valid_mask]

        labels = torch.as_tensor(labels, device=features.device)
        if static_outcome:
            labels = labels.reshape(-1)
            if labels.shape[0] != features.shape[0]:
                raise ValueError("Expected one static outcome per trajectory.")
            snapshot_labels = torch.full(
                features.shape[:2], -1, dtype=labels.dtype, device=features.device
            )
            snapshot_labels[
                torch.arange(features.shape[0], device=features.device), lengths - 1
            ] = labels
        else:
            if labels.shape != features.shape[:2]:
                raise ValueError("Dynamic labels must have shape (batch, time).")
            snapshot_labels = labels
        flat_labels = snapshot_labels[valid_mask]

        result: dict[str, torch.Tensor] = {"embedding": embeddings}
        if use_nn_pairing:
            pair_indices = nearest_neighbor_pairs(flat_features, flat_labels, generator)
            contrastive = supervised_contrastive_loss(
                flat_embeddings,
                temperature=self.temperature,
                pair_indices=pair_indices,
            )
            result["pair_indices"] = pair_indices
        else:
            contrastive = supervised_contrastive_loss(
                flat_embeddings,
                temperature=self.temperature,
                labels=flat_labels,
            )
        temporal, predictions = self.temporal_loss(embeddings, times, lengths)
        result.update(
            {
                "loss": contrastive + self.temporal_weight * temporal,
                "contrastive_loss": contrastive,
                "temporal_loss": temporal,
                "temporal_prediction": predictions,
            }
        )
        return result

    def forward_from_embedding(
        self,
        embedding: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict outcomes from precomputed embeddings.

        Args:
            embedding: Tensor shaped ``(batch, embedding_dim)``.
            labels: Optional processed labels.

        Returns:
            Standard PyHealth output dictionary.
        """

        embedding = torch.as_tensor(embedding, dtype=torch.float32, device=self.device)
        if embedding.ndim != 2 or embedding.shape[-1] != self.embedding_dim:
            raise ValueError("embedding must have shape (batch, embedding_dim).")
        logits = self.predictor(embedding)
        result = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
            "embedding": embedding,
        }
        if labels is not None:
            y_true = torch.as_tensor(labels, device=logits.device)
            result["y_true"] = y_true
            result["loss"] = self.label_processor.loss(logits, y_true)
        return result

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Predict the outcome from each trajectory's final observation.

        Args:
            **kwargs: PyHealth batch containing ``feature_key`` and optional
                ``time_key``, ``length_key``, and label fields.

        Returns:
            Dictionary with ``logit``, ``y_prob``, and ``embedding``. If the
            label is present, also contains scalar ``loss`` and ``y_true``.
        """

        features = self._sequence(kwargs[self.feature_key])
        raw_lengths = kwargs.get(self.length_key) if self.length_key else None
        lengths = self._lengths(features, raw_lengths)
        embeddings = self.encode(features)
        final_embedding = embeddings[
            torch.arange(features.shape[0], device=features.device), lengths - 1
        ]
        return self.forward_from_embedding(
            final_embedding,
            kwargs.get(self.label_key),
        )
