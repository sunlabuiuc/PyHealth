# Author: Haoyang Su
# Description: Convolution Over Medical Entities (AI in Medicine 2021) for PyHealth 2.0.

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel
from pyhealth.models.utils import get_step_mask


class MultiScaleEntityCNN(nn.Module):
    """Multi-scale 1D CNN over embedded medical named-entity sequences.

    Applies parallel 1D convolutions with multiple kernel widths followed by
    masked max-pooling across valid sequence positions, matching the medical
    entity convolutional branch in Yang et al. (AI in Medicine 2021).

    Args:
        embedding_dim: Input entity embedding dimension.
        num_filters: Number of output channels per kernel size.
        kernel_sizes: Sequence of convolutional kernel widths.
        dropout: Dropout rate applied after filter concatenation.

    Examples:
        >>> import torch
        >>> cnn = MultiScaleEntityCNN(embedding_dim=16, num_filters=8, kernel_sizes=(1, 3))
        >>> x = torch.randn(2, 5, 16)
        >>> cnn(x).shape
        torch.Size([2, 16])
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        num_filters: int = 64,
        kernel_sizes: Sequence[int] = (2, 3, 4),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(embedding_dim, num_filters, kernel_size=k, padding=k // 2)
                for k in kernel_sizes
            ]
        )
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.out_dim = num_filters * len(kernel_sizes)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode entity embeddings ``[B, L, D]`` (or ``[B, D]``) to ``[B, out_dim]``."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(1)
        seq_len = x.size(1)
        if mask is None:
            mask = x.abs().sum(dim=-1) > 0
        else:
            mask = mask.to(device=x.device, dtype=torch.bool)
        x_masked = x * mask.unsqueeze(-1).to(x.dtype)
        xt = x_masked.transpose(1, 2)  # [B, D, L]
        has_valid = mask.any(dim=1)
        pooled = []
        for conv in self.convs:
            h = self.act(conv(xt))[:, :, :seq_len]
            if mask.all():
                pooled.append(h.max(dim=-1).values)
            else:
                h_masked = h.masked_fill(~mask.unsqueeze(1), float("-inf"))
                vals = h_masked.max(dim=-1).values
                vals = torch.where(has_valid.unsqueeze(-1), vals, torch.zeros_like(vals))
                pooled.append(vals)
        return self.dropout(torch.cat(pooled, dim=-1))


class TemporalConvEncoder(nn.Module):
    """Residual 1D temporal convolution encoder for clinical vital/lab time series.

    Note:
        For single-element feature maps where ``batch_size * seq_len == 1``,
        BatchNorm1d cannot compute non-zero batch variance during training and
        is bypassed when ``self.training`` is enabled; during evaluation, the
        learned running statistics are applied normally.

    Args:
        input_dim: Input feature dimension per timestep.
        hidden_dim: Hidden channel width.
        dropout: Dropout probability.

    Examples:
        >>> import torch
        >>> enc = TemporalConvEncoder(input_dim=16, hidden_dim=16)
        >>> x = torch.randn(2, 5, 16)
        >>> enc(x).shape
        torch.Size([2, 16])
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.act2 = nn.ReLU()
        self.proj = (
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_dim

    def _masked_batch_norm(
        self,
        bn: nn.BatchNorm1d,
        h: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply BatchNorm1d strictly over valid timesteps and zero padded steps."""
        if mask.all():
            use_bn = (not self.training) or (h.size(0) * h.size(2) > 1)
            return bn(h) if use_bn else h
        h_t = h.transpose(1, 2)  # [B, T, C]
        valid_vals = h_t[mask]  # [N_valid, C]
        out_t = torch.zeros_like(h_t)
        if valid_vals.size(0) > 0:
            if (not self.training) or (valid_vals.size(0) > 1):
                out_t[mask] = bn(valid_vals)
            else:
                out_t[mask] = valid_vals
        return out_t.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode time-series tensor ``[B, T, D]`` (or ``[B, D]``) into ``[B, hidden_dim]``."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(1)
        if mask is None:
            mask = x.abs().sum(dim=-1) > 0
        else:
            mask = mask.to(device=x.device, dtype=torch.bool)
            if mask.dim() == x.dim():
                mask = mask.any(dim=-1)
        m_in = mask.unsqueeze(-1).to(x.dtype)
        m_ch = mask.unsqueeze(1).to(x.dtype)
        x_masked = x * m_in
        xt = x_masked.transpose(1, 2)
        h = self.conv1(xt)
        h = self.act1(self._masked_batch_norm(self.bn1, h, mask)) * m_ch
        h = self.conv2(h)
        h = self._masked_batch_norm(self.bn2, h, mask)
        proj = self.proj(xt) * m_ch
        h = self.act2(h + proj) * m_ch
        if mask.all():
            out = h.mean(dim=-1)
        else:
            denom = m_ch.sum(dim=-1).clamp(min=1.0)
            out = (h * m_ch).sum(dim=-1) / denom
        return self.dropout(out)


class ConvolutionMedicalNer(BaseModel):
    """Multimodal CNN over extracted medical entities fused with clinical time series.

    Supports 2-D ``[B, D]``, 3-D ``[B, L, D]``, and 4-D nested ``[B, V, C, D]``
    feature embeddings with masked pooling over padded positions, graceful
    zero-vector fallback when a modality is absent from a batch, and
    keyword-based ``forward_from_embedding(**kwargs)`` compatible with PyHealth
    interpretability methods.

    Paper:
        Yang, X., et al. (2021). Convolution over medical entities for ICU
        mortality and length-of-stay prediction. *Artificial Intelligence in Medicine*.

    Args:
        dataset: PyHealth 2.0 ``SampleDataset``.
        embedding_dim: Embedding dimension for sequence/entity features.
        num_filters: Number of CNN filters per kernel width in the entity branch.
        kernel_sizes: Kernel sizes for ``MultiScaleEntityCNN``.
        ts_hidden_dim: Hidden channels for the clinical time-series branch.
        dropout: Dropout rate.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": "p0", "visit_id": "v0", "entities": ["sepsis", "fever"], "vitals": [[1.0, 2.0], [1.2, 2.1]], "label": 1},
        ...     {"patient_id": "p1", "visit_id": "v1", "entities": ["stable"], "vitals": [[0.2, 0.3], [0.1, 0.2]], "label": 0},
        ... ]
        >>> ds = create_sample_dataset(samples, {"entities": "sequence", "vitals": "tensor"}, {"label": "binary"}, dataset_name="ex")
        >>> model = ConvolutionMedicalNer(dataset=ds, embedding_dim=16, num_filters=8, ts_hidden_dim=16)
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> out = model(**batch)
        >>> tuple(out["y_prob"].shape)
        (2, 1)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        num_filters: int = 64,
        kernel_sizes: tuple[int, ...] = (2, 3, 4),
        ts_hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.num_filters = num_filters
        self.kernel_sizes = tuple(kernel_sizes)
        self.ts_hidden_dim = ts_hidden_dim
        self.dropout_rate = dropout

        if len(self.label_keys) != 1:
            raise ValueError("ConvolutionMedicalNer supports single-label tasks.")
        self.label_key = self.label_keys[0]
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        self.encoders = nn.ModuleDict()
        fused_dim = 0
        for key in self.feature_keys:
            proc = dataset.input_processors[key]
            proc_name = proc.__class__.__name__.lower()
            if "sequence" in proc_name or "nested" in proc_name or "text" in proc_name:
                enc: nn.Module = MultiScaleEntityCNN(
                    embedding_dim, num_filters, self.kernel_sizes, dropout
                )
            else:
                enc = TemporalConvEncoder(embedding_dim, ts_hidden_dim, dropout)
            self.encoders[key] = enc
            fused_dim += enc.out_dim

        self.fusion_mlp = nn.Sequential(
            nn.Linear(fused_dim, ts_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ts_hidden_dim, self.label_processor.output_size()),
        )

    def _unpack_feature(
        self,
        feature_key: str,
        feature: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Extract ``(value, mask)`` from a raw embedding tensor or processor tuple."""
        if isinstance(feature, torch.Tensor):
            return feature, None
        processor = self.dataset.input_processors[feature_key]
        schema = processor.schema()
        value = feature[schema.index("value")] if "value" in schema else feature[0]
        mask = feature[schema.index("mask")] if "mask" in schema else None
        if len(feature) == len(schema) + 1 and mask is None:
            mask = feature[-1]
        return value, mask

    def _reduce_nested_embedding(
        self,
        emb: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Collapse 4-D nested embeddings ``[B, V, C, D]`` via masked mean over ``C``."""
        if emb.dim() == 4:
            if mask is not None and mask.dim() == 3:
                code_mask = mask.to(device=emb.device, dtype=torch.bool)
            else:
                code_mask = emb.abs().sum(dim=-1) > 0
            valid_counts = code_mask.sum(dim=2)  # [B, V]
            visit_mask = valid_counts > 0
            weighted = emb * code_mask.unsqueeze(-1).to(emb.dtype)
            pooled = weighted.sum(dim=2) / valid_counts.clamp(min=1).unsqueeze(-1).to(emb.dtype)
            return pooled, visit_mask
        if emb.dim() > 4:
            raise ValueError(
                f"ConvolutionMedicalNer supports 2-D, 3-D, or 4-D embeddings, got {emb.dim()}-D."
            )
        return emb, mask

    def forward_from_embedding(
        self,
        **kwargs: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> dict[str, torch.Tensor]:
        """Forward pass consuming pre-computed per-feature embeddings as keywords.

        Args:
            **kwargs: Embedded feature tensors (or ``(value, mask)`` tuples) keyed
                by ``self.feature_keys``, optional label tensor under
                ``self.label_key``, and optional ``embed=True`` flag. Any omitted
                or ``None`` feature modality falls back to a zero representation.

        Returns:
            Dictionary with ``logit``, ``y_prob``, optional ``y_true`` and ``loss``,
            and optional ``embed``.
        """
        batch_size: int | None = None
        ref_device = self.device
        ref_dtype = next(self.parameters()).dtype

        unpacked: dict[str, tuple[torch.Tensor, torch.Tensor | None] | None] = {}
        for key in self.feature_keys:
            raw = kwargs.get(key)
            if raw is None:
                unpacked[key] = None
                continue
            val, mask = self._unpack_feature(key, raw)
            unpacked[key] = (val, mask)
            if batch_size is None:
                batch_size = val.size(0)
                ref_device = val.device
                ref_dtype = val.dtype

        if batch_size is None:
            if self.label_key in kwargs and kwargs[self.label_key] is not None:
                batch_size = kwargs[self.label_key].size(0)
            else:
                raise ValueError("At least one feature modality must be provided.")

        reps = []
        for key in self.feature_keys:
            item = unpacked[key]
            if item is None:
                reps.append(
                    torch.zeros(
                        batch_size,
                        self.encoders[key].out_dim,
                        device=ref_device,
                        dtype=ref_dtype,
                    )
                )
                continue
            emb, mask = self._reduce_nested_embedding(*item)
            reps.append(self.encoders[key](emb, mask=mask))

        patient_emb = torch.cat(reps, dim=-1)
        logits = self.fusion_mlp(patient_emb)
        y_prob = self.label_processor.activation(logits)

        out: dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["y_true"] = y_true
            out["loss"] = self.label_processor.loss(logits, y_true)
        if kwargs.get("embed", False):
            out["embed"] = patient_emb
        return out

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation over a PyHealth batch dictionary."""
        present = {
            k: kwargs[k]
            for k in self.feature_keys
            if k in kwargs and kwargs[k] is not None
        }
        layers = self.embedding_model.embedding_layers
        step_masks: dict[str, torch.Tensor] = {}
        for key, raw_feat in present.items():
            raw_val, raw_mask = self._unpack_feature(key, raw_feat)
            if (
                raw_mask is None
                and raw_val.dim() == 3
                and key in layers
                and isinstance(layers[key], nn.Linear)
            ):
                step_masks[key] = get_step_mask(raw_val.to(self.device))

        embedded = self.embedding_model(present) if present else {}
        forward_kwargs = dict(kwargs)
        for key in self.feature_keys:
            emb = embedded.get(key)
            if emb is not None and key in step_masks:
                if isinstance(emb, torch.Tensor):
                    forward_kwargs[key] = (emb, step_masks[key])
                else:
                    forward_kwargs[key] = (*emb, step_masks[key])
            else:
                forward_kwargs[key] = emb
        return self.forward_from_embedding(**forward_kwargs)
