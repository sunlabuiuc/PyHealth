# Author: Haoyang Su
# Description: Convolution Over Medical Entities (AI in Medicine 2021) for PyHealth 2.0.

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel


class MultiScaleEntityCNN(nn.Module):
    """Multi-scale 1D CNN over embedded medical named-entity sequences.

    Applies parallel 1D convolutions with multiple kernel widths followed by
    adaptive max-pooling across sequence length, matching the medical-entity
    convolutional branch in Yang et al. (AI in Medicine 2021).

    Args:
        embedding_dim: Input entity embedding dimension.
        num_filters: Number of output channels per kernel size.
        kernel_sizes: Sequence of convolutional kernel widths.
        dropout: Dropout rate applied after filter concatenation.
    
    Examples:
        >>> import torch
        >>> cnn = MultiScaleEntityCNN(in_dim=16, num_filters=8, kernel_sizes=(1, 3))
        >>> x = torch.randn(2, 5, 16)
        >>> cnn(x).shape
        torch.Size([2, 5, 16])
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode entity embeddings of shape ``[B, L, D]`` to ``[B, out_dim]``."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        xt = x.transpose(1, 2)  # [B, D, L]
        pooled = []
        for conv in self.convs:
            h = self.act(conv(xt))
            pooled.append(h.max(dim=-1).values)
        return self.dropout(torch.cat(pooled, dim=-1))


class TemporalConvEncoder(nn.Module):
    """Residual 1D temporal convolution encoder for clinical vital/lab time series.

    Args:
        input_dim: Input feature dimension per timestep.
        hidden_dim: Hidden channel width.
        dropout: Dropout probability.
    
    Examples:
        >>> import torch
        >>> enc = TemporalConvEncoder(in_dim=16, hidden_dim=16)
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
        self.proj = nn.Conv1d(input_dim, hidden_dim, kernel_size=1) if input_dim != hidden_dim else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode time-series tensor ``[B, T, D]`` (or ``[B, D]``) into ``[B, hidden_dim]``."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        xt = x.transpose(1, 2)
        h = self.act1(self.bn1(self.conv1(xt)) if xt.size(0) * xt.size(2) > 1 else self.conv1(xt))
        h = self.bn2(self.conv2(h)) if h.size(0) * h.size(2) > 1 else self.conv2(h)
        h = self.act2(h + self.proj(xt))
        return self.dropout(h.mean(dim=-1))


class ConvolutionMedicalNer(BaseModel):
    """Multimodal CNN over extracted medical entities fused with clinical time series.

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
        >>> # Instantiate with a PyHealth SampleDataset defining feature_keys and label_keys:
        >>> # model = ConvolutionMedicalNer(dataset=dataset, embedding_dim=64)
        >>> # output = model(**batch)
        >>> ConvolutionMedicalNer.__name__
        'ConvolutionMedicalNer'
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        num_filters: int = 64,
        kernel_sizes: Tuple[int, ...] = (2, 3, 4),
        ts_hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.num_filters = num_filters
        self.kernel_sizes = tuple(kernel_sizes)
        self.ts_hidden_dim = ts_hidden_dim
        self.dropout_rate = dropout

        assert len(self.label_keys) == 1, "ConvolutionMedicalNer supports single-label tasks."
        self.label_key = self.label_keys[0]
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        self.encoders = nn.ModuleDict()
        fused_dim = 0
        for key in self.feature_keys:
            proc = dataset.input_processors[key]
            proc_name = proc.__class__.__name__.lower()
            if "sequence" in proc_name or "nested" in proc_name or "text" in proc_name:
                enc = MultiScaleEntityCNN(embedding_dim, num_filters, self.kernel_sizes, dropout)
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

    def forward_from_embedding(
        self,
        feature_embeddings: Dict[str, torch.Tensor],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass consuming pre-computed per-feature embeddings."""
        reps = []
        for key in self.feature_keys:
            emb = feature_embeddings[key]
            if emb.dim() == 4:
                emb = emb.mean(dim=2)
            reps.append(self.encoders[key](emb))

        patient_emb = torch.cat(reps, dim=-1)
        logits = self.fusion_mlp(patient_emb)
        y_prob = self.label_processor.activation(logits)

        out: Dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["y_true"] = y_true
            out["loss"] = self.label_processor.loss(logits, y_true)
        if kwargs.get("embed", False):
            out["embed"] = patient_emb
        return out

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Forward propagation over a PyHealth batch dictionary."""
        feature_embeddings = self.embedding_model({k: kwargs[k] for k in self.feature_keys})
        return self.forward_from_embedding(feature_embeddings, **kwargs)
