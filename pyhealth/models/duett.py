"""DuETT: Dual Event Time Transformer for Electronic Health Records.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: Labach et al., ML4H 2023.
https://proceedings.mlr.press/v219/labach23a.html

Independent PyTorch implementation of the paper and the architecture audited
at layer6ai-labs/DuETT revision a99282ce1bd6bae289905d6dfad3c40b1a9256a5.
No Lightning or x-transformers dependency is required. Preprocessing departures
and implementation details are documented in the DuETT API page.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..datasets import SampleDataset
from ..processors import LabelProcessor
from .base_model import BaseModel


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _probability(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


class _LastBatchNorm(nn.BatchNorm1d):
    """Batch normalization over all axes except the last feature axis.

    A singleton training sample uses running statistics rather than raising
    BatchNorm's one-value-per-channel error. Other batches use normal BN.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if self.training and flat.shape[0] == 1:
            output = F.batch_norm(
                flat,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=self.momentum,
                eps=self.eps,
            )
        else:
            output = super().forward(flat)
        return output.reshape(shape)


def _mlp(input_dim: int, output_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        _LastBatchNorm(hidden_dim),
        nn.Linear(hidden_dim, output_dim),
    )


class _ScaleNorm(nn.Module):
    """ScaleNorm as implemented in the reference's pinned x-transformers 1.5.3."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.full((1,), width**-0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return x / norm.clamp_min(1e-5) * self.gain


class _Transformer(nn.Module):
    """Pre-ScaleNorm attention with projections independent of token width."""

    def __init__(
        self,
        width: int,
        num_heads: int,
        head_dim: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_heads, self.head_dim, self.dropout = num_heads, head_dim, dropout
        self.attention_norm = _ScaleNorm(width)
        self.qkv = nn.Linear(width, 3 * num_heads * head_dim, bias=False)
        self.attention_out = nn.Linear(num_heads * head_dim, width, bias=False)
        self.feedforward_norm = _ScaleNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        qkv = self.qkv(self.attention_norm(x))
        qkv = qkv.reshape(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attention = attention.transpose(1, 2).reshape(batch, length, -1)
        x = x + self.attention_out(attention)
        x = x + self.feedforward(self.feedforward_norm(x))
        return x


class DuETTLayer(nn.Module):
    """Alternate event and time attention on a (B, T+1, E+1, D) tensor.

    Event tokens flatten time/embedding axes, then time tokens flatten
    event/embedding axes. These are full flattened representations, not
    separate attention operations at each time or event. Positional embeddings
    are supplied by the encoder and reinjected before each sublayer.

    Args:
        n_bins: Number of data time bins (excluding the REP row).
        num_variables: Number of dynamic variables (excluding the static column).
        embedding_dim: Embedding width per event/time cell.
        num_heads: Attention heads.
        head_dim: Width of each Q/K/V head, independent of flattened token width.
        feedforward_dim: Hidden width of each feed-forward network.
        dropout: Attention-probability and feed-forward dropout probability.

    Examples:
        >>> layer = DuETTLayer(4, 3, embedding_dim=4, feedforward_dim=16)
        >>> x = torch.zeros(2, 5, 4, 4)
        >>> layer(x, torch.zeros(1, 4, 20), torch.zeros(2, 5, 16)).shape
        torch.Size([2, 5, 4, 4])
    """

    def __init__(
        self,
        n_bins: int,
        num_variables: int,
        embedding_dim: int = 24,
        num_heads: int = 2,
        head_dim: int | None = None,
        feedforward_dim: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("n_bins", n_bins),
            ("num_variables", num_variables),
            ("embedding_dim", embedding_dim),
            ("num_heads", num_heads),
            ("feedforward_dim", feedforward_dim),
        ):
            _positive_int(name, value)
        if head_dim is None:
            if embedding_dim % num_heads:
                raise ValueError("embedding_dim must divide evenly into num_heads")
            head_dim = embedding_dim // num_heads
        _positive_int("head_dim", head_dim)
        _probability("dropout", dropout)
        self.shape = (n_bins + 1, num_variables + 1, embedding_dim)
        self.event_attention = _Transformer(
            (n_bins + 1) * embedding_dim,
            num_heads,
            head_dim,
            feedforward_dim,
            dropout,
        )
        self.time_attention = _Transformer(
            (num_variables + 1) * embedding_dim,
            num_heads,
            head_dim,
            feedforward_dim,
            dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        event_embeddings: torch.Tensor,
        time_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Process event tokens and time tokens, restoring the cell axes.

        Args:
            x: Cell tensor of shape ``(B, n_bins + 1, num_variables + 1, D)``.
            event_embeddings: Event positions added to each event token,
                broadcastable to ``(B, num_variables + 1, (n_bins + 1) * D)``.
            time_embeddings: Time positions added to each time token,
                broadcastable to ``(B, n_bins + 1, (num_variables + 1) * D)``.

        Returns:
            Updated cell tensor with the same shape as ``x``.

        Raises:
            ValueError: If ``x`` does not match the configured cell shape.
        """
        if x.ndim != 4 or tuple(x.shape[1:]) != self.shape:
            raise ValueError("Input must have shape (B, n_bins+1, variables+1, D)")
        batch, times, events, dim = x.shape
        event_tokens = x.transpose(1, 2).flatten(2) + event_embeddings
        x = self.event_attention(event_tokens).reshape(batch, events, times, dim)
        x = x.transpose(1, 2)
        time_tokens = x.flatten(2) + time_embeddings
        return self.time_attention(time_tokens).reshape(batch, times, events, dim)


class DuETTEncoder(nn.Module):
    """Embed numeric values/counts and static data, then apply DuETT layers.

    Input fields match PhysioNet2012DuETTMortality after DuETTPreprocessor.
    Counts remain raw observation multiplicities. ``count_mode='presence'``
    derives binary encoder inputs internally without changing those counts.
    ``count_mode='none'`` supplies a constant zero instead of a count embedding;
    raw counts still identify missing values and define SSL targets.
    Masks distinguish SSL targets from ordinary missingness. Masked raw inputs
    are zeroed before embedding/BN; learned MASK tokens replace their embeddings.

    Args:
        n_bins: Number of data bins, usually 32 or 16.
        num_variables: Dynamic variables, usually 36.
        num_static: Static descriptors, usually 8.
        embedding_dim: Per-cell embedding width (reference: 24).
        num_heads: Attention heads (reference: 2).
        num_layers: DuETT layers (reference: 2).
        head_dim: Per-head Q/K/V width; defaults to embedding_dim / num_heads.
        feedforward_dim: Transformer feed-forward width (reference: 512).
        dropout: Attention/feed-forward dropout.
        count_mode: 'counts', 'presence', or 'none' (no input indicator).
            Counts saturate at bucket 15 in counts mode.

    Examples:
        >>> encoder = DuETTEncoder(4, 3, 2, embedding_dim=4, feedforward_dim=16)
        >>> encoder.eval()  # doctest: +ELLIPSIS
        DuETTEncoder(...)
        >>> encoder(torch.zeros(2, 4, 3), torch.ones(2, 4, 3),
        ...         torch.ones(2, 4), torch.zeros(2, 2)).shape
        torch.Size([2, 5, 4, 4])
    """

    def __init__(
        self,
        n_bins: int,
        num_variables: int,
        num_static: int,
        embedding_dim: int = 24,
        num_heads: int = 2,
        num_layers: int = 2,
        head_dim: int | None = None,
        feedforward_dim: int = 512,
        dropout: float = 0.0,
        count_mode: str = "counts",
    ) -> None:
        super().__init__()
        _positive_int("num_static", num_static)
        _positive_int("num_layers", num_layers)
        if count_mode not in ("counts", "presence", "none"):
            raise ValueError("count_mode must be 'counts', 'presence', or 'none'")
        self.n_bins, self.num_variables, self.num_static = (
            n_bins,
            num_variables,
            num_static,
        )
        self.embedding_dim, self.count_mode = embedding_dim, count_mode
        self.layers = nn.ModuleList(
            [
                DuETTLayer(
                    n_bins,
                    num_variables,
                    embedding_dim,
                    num_heads,
                    head_dim,
                    feedforward_dim,
                    dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.count_embedding = nn.Embedding(16, 1)
        self.value_embeddings = nn.ModuleList(
            [_mlp(2, embedding_dim, 64) for _ in range(num_variables)]
        )
        self.static_embedding = _mlp(num_static, embedding_dim, 128)
        event_width, time_width = (
            (n_bins + 1) * embedding_dim,
            (num_variables + 1) * embedding_dim,
        )
        self.event_embedding = nn.Parameter(
            torch.randn(1, num_variables + 1, event_width)
        )
        time_hidden = max(1, int(math.sqrt(time_width)))
        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_hidden),
            nn.Tanh(),
            _LastBatchNorm(time_hidden),
            nn.Linear(time_hidden, time_width),
        )
        self.representation_token = nn.Parameter(torch.randn(embedding_dim))
        self.representation_position = nn.Parameter(torch.randn(1, 1, time_width))
        self.mask_token = nn.Parameter(torch.randn(embedding_dim))

    def _inputs(
        self,
        values: torch.Tensor,
        counts: torch.Tensor,
        bin_times: torch.Tensor,
        static: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        weight = self.count_embedding.weight
        values, counts, bin_times, static = (
            torch.as_tensor(x, device=weight.device, dtype=weight.dtype)
            for x in (values, counts, bin_times, static)
        )
        if (
            values.ndim != 3
            or values.shape[0] == 0
            or tuple(values.shape[1:])
            != (
                self.n_bins,
                self.num_variables,
            )
        ):
            raise ValueError("values must have shape (B, n_bins, num_variables), B > 0")
        if counts.shape != values.shape:
            raise ValueError("counts must have the same shape as values")
        batch = values.shape[0]
        if bin_times.shape != (batch, self.n_bins) or static.shape != (
            batch,
            self.num_static,
        ):
            raise ValueError(
                "bin_times/static shape does not match encoder configuration"
            )
        if (
            not torch.isfinite(counts).all()
            or (counts < 0).any()
            or (counts != counts.floor()).any()
        ):
            raise ValueError("counts must be finite nonnegative integers")
        if not torch.isfinite(values[counts > 0]).all():
            raise ValueError("Observed values must be finite")
        if not torch.isfinite(bin_times).all() or not torch.isfinite(static).all():
            raise ValueError(
                "Times and static inputs must be finite; apply preprocessing first"
            )
        return torch.where(counts > 0, values, 0.0), counts, bin_times, static

    @staticmethod
    def _mask(
        mask: torch.Tensor | None, shape: tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        if mask is None:
            return torch.zeros(shape, dtype=torch.bool, device=device)
        mask = torch.as_tensor(mask, device=device)
        if mask.dtype != torch.bool or tuple(mask.shape) != shape:
            raise ValueError(f"Masks must be boolean tensors of shape {shape}")
        return mask

    def forward(
        self,
        values: torch.Tensor,
        counts: torch.Tensor,
        bin_times: torch.Tensor,
        static: torch.Tensor,
        time_mask: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed a batch and apply the DuETT layers.

        Args:
            values: Normalized values of shape ``(B, n_bins, num_variables)``.
                Cells with a zero count are treated as missing.
            counts: Raw nonnegative integer observation counts, with the same
                shape as ``values``.
            bin_times: Bin end times in days, of shape ``(B, n_bins)``.
            static: Static descriptors, of shape ``(B, num_static)``.
            time_mask: Optional boolean ``(B, n_bins)`` mask. Masked time bins,
                including their static cells, are replaced by the MASK token.
            event_mask: Optional boolean ``(B, num_variables)`` mask. Masked
                events, including their REP cells, are replaced by the MASK
                token.
            drop_mask: Optional boolean ``(B, num_variables)`` mask of events
                whose inputs are hidden as unobserved, without a MASK token.

        Returns:
            Cell states of shape ``(B, n_bins + 1, num_variables + 1, D)``. The
            last time row is the REP row; the last event column holds static
            descriptors.

        Raises:
            ValueError: If input shapes, counts, values or masks are invalid.
        """
        values, counts, bin_times, static = self._inputs(
            values, counts, bin_times, static
        )
        batch, times, events = values.shape
        time_mask = self._mask(time_mask, (batch, times), values.device)
        event_mask = self._mask(event_mask, (batch, events), values.device)
        drop_mask = self._mask(drop_mask, (batch, events), values.device)
        hidden = time_mask.unsqueeze(-1) | (event_mask | drop_mask).unsqueeze(1)
        masked_values = torch.where(hidden, 0.0, values)
        masked_counts = torch.where(hidden, 0.0, counts)
        if self.count_mode == "none":
            # Keep the MLP shapes and initialization shared across modes, but
            # bypass the count table entirely. Do not erase the raw counts:
            # missing-value cleanup and all SSL targets still depend on them.
            indicator = torch.zeros_like(masked_values)
        else:
            buckets = (
                (masked_counts > 0).long()
                if self.count_mode == "presence"
                else masked_counts.clamp(max=15).long()
            )
            indicator = self.count_embedding(buckets).squeeze(-1)
        pairs = torch.stack((masked_values, indicator), -1)
        dynamic = torch.stack(
            [
                embed(pairs[:, :, col])
                for col, embed in enumerate(self.value_embeddings)
            ],
            dim=2,
        )
        static_tokens = self.static_embedding(static)[:, None, None].expand(
            -1, times, 1, -1
        )
        cells = torch.cat((dynamic, static_tokens), dim=2)
        rep = self.representation_token.expand(batch, 1, events + 1, -1)
        cells = torch.cat((cells, rep), dim=1)
        # A masked time hides static cells too; a masked event hides its REP cell.
        time_special = F.pad(time_mask, (0, 1)).unsqueeze(-1)
        event_special = F.pad(event_mask, (0, 1)).unsqueeze(1)
        cells = torch.where(
            (time_special | event_special).unsqueeze(-1), self.mask_token, cells
        )
        times_embedded = self.time_embedding(bin_times.unsqueeze(-1))
        times_embedded = torch.cat(
            (times_embedded, self.representation_position.expand(batch, -1, -1)), dim=1
        )
        for layer in self.layers:
            cells = layer(cells, self.event_embedding, times_embedded)
        return cells


def _slice_losses(
    prediction: torch.Tensor,
    presence_logits: torch.Tensor,
    target: torch.Tensor,
    present: torch.Tensor,
    selected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference reduction: missing residuals zero, denominator all selected cells."""
    target = torch.where(present, target, 0.0)
    residual = torch.where(present, prediction - target, 0.0).square()
    denominator = selected.sum().clamp_min(1)
    value_loss = (residual * selected).sum() / denominator
    presence_error = F.binary_cross_entropy_with_logits(
        presence_logits,
        present.to(prediction.dtype),
        reduction="none",
    )
    return value_loss, (presence_error * selected).sum() / denominator


class DuETT(BaseModel):
    """DuETT self-supervised pretraining and binary mortality fine-tuning.

    Dimensions are inferred from a training SampleDataset with tensor fields
    values/counts (T,E), bin_times (T), static (S), and binary mortality. SSL
    ignores mortality and reports loss only to Trainer; supervised forward
    returns logit/y_prob and loss/y_true when mortality is supplied. Training
    and validation share the same four-head SSL objective.

    Args:
        dataset: Processed training samples; fit preprocessing on training only.
        pretrain: Select SSL instead of supervised classification.
        embedding_dim: Cell width (24).
        num_heads: Attention heads (2).
        num_layers: Dual event/time layers (2).
        head_dim: Per-head projection width, default embedding_dim / num_heads.
        feedforward_dim: Transformer feed-forward width (512).
        dropout: Transformer dropout (0 for reference pretraining; 0.5 for fine-tuning).
        count_mode: 'counts', 'presence', or 'none', preserving raw counts.
            'none' removes the explicit observation indicator from embeddings.
        mask_time_bins: Number of distinct masked time bins per patient (1).
        presence_weight: Weight of each presence loss relative to its value loss (0.2).
        pretrain_dropout: Feature-drop probability for features observed in masked
            time bins (0.5).
        supervised_time_dropout: Mask time slices during supervised training only
            (0 by default).
        positive_fraction: Optional training-only positive fraction for the reference's
            balanced per-example BCE weights. None uses the dataset label processor.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [{"patient_id": str(i), "values": [[0., 1.]] * 4,
        ...             "counts": [[1., 2.]] * 4, "bin_times": [.5, 1., 1.5, 2.],
        ...             "static": [0., 1.], "mortality": i % 2} for i in range(4)]
        >>> keys = ("values", "counts", "bin_times", "static")
        >>> schema = {key: "tensor" for key in keys}
        >>> data = create_sample_dataset(samples, schema, {"mortality": "binary"})
        >>> model = DuETT(data, embedding_dim=4, num_layers=1, feedforward_dim=16)
        >>> model(**next(iter(get_dataloader(data, batch_size=4))))["y_prob"].shape
        torch.Size([4, 1])
    """

    architecture_version = "duett-reference-1.5.3-v1"

    def __init__(
        self,
        dataset: SampleDataset,
        pretrain: bool = False,
        embedding_dim: int = 24,
        num_heads: int = 2,
        num_layers: int = 2,
        head_dim: int | None = None,
        feedforward_dim: int = 512,
        dropout: float = 0.0,
        count_mode: str = "counts",
        mask_time_bins: int = 1,
        presence_weight: float = 0.2,
        pretrain_dropout: float = 0.5,
        supervised_time_dropout: float = 0.0,
        positive_fraction: float | None = None,
    ) -> None:
        super().__init__(dataset)
        processors = super().label_processors
        if set(processors) != {"mortality"} or processors["mortality"].mode != "binary":
            raise ValueError("DuETT requires one binary mortality label processor")
        required = {"values", "counts", "bin_times", "static"}
        if not required.issubset(dataset.input_schema):
            raise ValueError(f"DuETT requires input fields {sorted(required)}")
        sample = dataset[0]
        shape = torch.as_tensor(sample["values"]).shape
        if len(shape) != 2 or torch.as_tensor(sample["static"]).ndim != 1:
            raise ValueError("Each sample needs values (T,E) and static (S)")
        n_bins, variables = shape
        _positive_int("mask_time_bins", mask_time_bins)
        if mask_time_bins > n_bins:
            raise ValueError("mask_time_bins cannot exceed n_bins")
        _probability("pretrain_dropout", pretrain_dropout)
        _probability("supervised_time_dropout", supervised_time_dropout)
        if not math.isfinite(presence_weight) or presence_weight < 0:
            raise ValueError("presence_weight must be finite and nonnegative")
        if positive_fraction is not None:
            if not math.isfinite(positive_fraction) or not 0 < positive_fraction < 1:
                raise ValueError("positive_fraction must be in (0, 1)")
            if getattr(processors["mortality"], "pos_weight", None) is not None:
                raise ValueError(
                    "Use positive_fraction or label-processor weighting, not both"
                )
        self.pretrain = pretrain
        self.mask_time_bins, self.presence_weight = mask_time_bins, presence_weight
        self.pretrain_dropout = pretrain_dropout
        self.supervised_time_dropout = supervised_time_dropout
        self.positive_fraction = positive_fraction
        self.config = {
            "pretrain": pretrain,
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "head_dim": head_dim,
            "feedforward_dim": feedforward_dim,
            "dropout": dropout,
            "count_mode": count_mode,
            "mask_time_bins": mask_time_bins,
            "presence_weight": presence_weight,
            "pretrain_dropout": pretrain_dropout,
            "supervised_time_dropout": supervised_time_dropout,
            "positive_fraction": positive_fraction,
        }
        self.encoder = DuETTEncoder(
            n_bins,
            variables,
            len(sample["static"]),
            embedding_dim,
            num_heads,
            num_layers,
            head_dim,
            feedforward_dim,
            dropout,
            count_mode,
        )
        time_width, event_width = (
            (variables + 1) * embedding_dim,
            (n_bins + 1) * embedding_dim,
        )
        self.classifier = _mlp(time_width, 1, 64)
        self.time_value_head, self.time_presence_head = (
            nn.Linear(time_width, variables),
            nn.Linear(time_width, variables),
        )
        self.event_value_head, self.event_presence_head = (
            nn.Linear(event_width, n_bins),
            nn.Linear(event_width, n_bins),
        )

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """SSL is evaluated as loss only; fine-tuning uses binary metrics."""
        return {} if self.pretrain else super().label_processors

    def forward(
        self,
        values: torch.Tensor,
        counts: torch.Tensor,
        bin_times: torch.Tensor,
        static: torch.Tensor,
        mortality: torch.Tensor | None = None,
        time_mask: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute SSL reconstruction or supervised PyHealth prediction outputs.

        Explicit boolean masks can fix the SSL task for deterministic validation.
        Otherwise each patient gets mask_time_bins distinct times and one event.
        A supplied generator must use the model's device; its state can be saved
        with torch.Generator.get_state for checkpointed or fixed-mask evaluation.

        Args:
            values: Normalized values of shape ``(B, T, E)``.
            counts: Raw observation counts of shape ``(B, T, E)``.
            bin_times: Bin end times in days, of shape ``(B, T)``.
            static: Normalized static descriptors, of shape ``(B, S)``.
            mortality: Optional binary labels of shape ``(B,)`` or ``(B, 1)``.
                Supervised mode then adds ``loss`` and ``y_true``; SSL mode
                ignores labels.
            time_mask: Optional boolean ``(B, T)`` mask: the time bins to
                reconstruct in SSL mode, or time bins to hide in supervised
                mode.
            event_mask: Optional boolean ``(B, E)`` mask: the events to
                reconstruct in SSL mode, or events to hide in supervised mode.
            generator: Optional random generator for SSL masks, feature drop
                and supervised time dropout.
            **kwargs: Other batch fields, such as ``patient_id``; ignored.

        Returns:
            In SSL mode (``pretrain=True``): ``loss``; the component losses
            ``time_value_loss``, ``time_presence_loss``, ``event_value_loss``
            and ``event_presence_loss``; the head outputs ``time_values``,
            ``time_presence_logits``, ``event_values`` and
            ``event_presence_logits``; and the ``time_mask``/``event_mask``
            used. In supervised mode: ``logit`` and ``y_prob`` of shape
            ``(B, 1)``, the ``representation`` of shape ``(B, (E + 1) * D)``,
            and ``loss``/``y_true`` when ``mortality`` is given.

        Raises:
            ValueError: If inputs, masks or labels are invalid.
        """
        values, counts, bin_times, static = self.encoder._inputs(
            values, counts, bin_times, static
        )
        batch, times, events = values.shape
        if self.pretrain:
            if time_mask is None:
                order = torch.rand(
                    batch, times, device=self.device, generator=generator
                ).argsort(dim=1)
                time_mask = torch.zeros(
                    batch, times, device=self.device, dtype=torch.bool
                )
                time_mask.scatter_(1, order[:, : self.mask_time_bins], True)
            if event_mask is None:
                index = torch.randint(
                    events, (batch, 1), device=self.device, generator=generator
                )
                event_mask = torch.zeros(
                    batch, events, device=self.device, dtype=torch.bool
                )
                event_mask.scatter_(1, index, True)
            time_mask = self.encoder._mask(time_mask, (batch, times), self.device)
            event_mask = self.encoder._mask(event_mask, (batch, events), self.device)
            eligible = ((counts > 0) & time_mask.unsqueeze(-1)).any(dim=1)
            drop_mask = (
                torch.rand(batch, events, device=self.device, generator=generator)
                < self.pretrain_dropout
            ) & eligible
            states = self.encoder(
                values, counts, bin_times, static, time_mask, event_mask, drop_mask
            )
            time_states = states[:, :-1].flatten(2)
            event_states = states[:, :, :-1].transpose(1, 2).flatten(2)
            time_values = self.time_value_head(time_states)
            time_presence = self.time_presence_head(time_states)
            event_values = self.event_value_head(event_states).transpose(1, 2)
            event_presence = self.event_presence_head(event_states).transpose(1, 2)
            target, present = values.detach(), counts > 0
            time_loss, time_presence_loss = _slice_losses(
                time_values,
                time_presence,
                target,
                present,
                time_mask.unsqueeze(-1).expand_as(present),
            )
            event_loss, event_presence_loss = _slice_losses(
                event_values,
                event_presence,
                target,
                present,
                event_mask.unsqueeze(1).expand_as(present),
            )
            loss = (
                time_loss
                + event_loss
                + self.presence_weight * (time_presence_loss + event_presence_loss)
            )
            return {
                "loss": loss,
                "time_value_loss": time_loss,
                "time_presence_loss": time_presence_loss,
                "event_value_loss": event_loss,
                "event_presence_loss": event_presence_loss,
                "time_values": time_values,
                "time_presence_logits": time_presence,
                "event_values": event_values,
                "event_presence_logits": event_presence,
                "time_mask": time_mask,
                "event_mask": event_mask,
            }
        if time_mask is None and self.training and self.supervised_time_dropout:
            time_mask = (
                torch.rand(batch, times, device=self.device, generator=generator)
                < self.supervised_time_dropout
            )
        states = self.encoder(values, counts, bin_times, static, time_mask, event_mask)
        representation = states[:, -1].flatten(1)
        logits = self.classifier(representation)
        result = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
            "representation": representation,
        }
        if mortality is not None:
            labels = torch.as_tensor(mortality, device=self.device, dtype=logits.dtype)
            if labels.shape == (batch,):
                labels = labels.unsqueeze(-1)
            if (
                labels.shape != logits.shape
                or not ((labels == 0) | (labels == 1)).all()
            ):
                raise ValueError(
                    "mortality must contain binary labels with shape (B,) or (B,1)"
                )
            if self.positive_fraction is None:
                loss = self.label_processor.loss(logits, labels)
            else:
                fraction = self.positive_fraction
                weights = torch.where(
                    labels > 0, 1 / (2 * fraction), 1 / (2 * (1 - fraction))
                )
                loss = F.binary_cross_entropy_with_logits(
                    logits, labels, weight=weights
                )
            result.update(loss=loss, y_true=labels)
        return result
