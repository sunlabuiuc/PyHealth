# Author: Haoyang Su
# Description: Clinical Fusion (Structured + Unstructured Notes Baselines, BMC MIDM 2020) for PyHealth 2.0.

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel


class GatedModalityFusion(nn.Module):
    """Learned sigmoid gate weighting per-modality representations.

    Args:
        num_modalities: Number of input feature modalities.
        hidden_dim: Shared projection dimension per modality.
    
    Examples:
        >>> import torch
        >>> fusion = GatedModalityFusion(embedding_dim=16)
        >>> fusion(torch.randn(2, 16), torch.randn(2, 16)).shape
        torch.Size([2, 16])
    """

    def __init__(self, num_modalities: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(num_modalities * hidden_dim, num_modalities),
            nn.Softmax(dim=-1),
        )

    def forward(self, reps: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(reps, dim=1)  # [B, M, H]
        concat = torch.cat(reps, dim=-1)    # [B, M*H]
        weights = self.gate(concat).unsqueeze(-1)  # [B, M, 1]
        return (stacked * weights).sum(dim=1)


class ClinicalFusion(BaseModel):
    """Structured EHR + unstructured clinical notes multimodal fusion baseline.

    Supports three fusion strategies from Zhang et al. (BMC MIDM 2020):
      - ``early``: concatenates per-modality encoded vectors before a joint MLP classifier.
      - ``late``: averages modality-specific classifier logits.
      - ``gated``: learns adaptive softmax attention weights over modality representations.

    Paper:
        Zhang, D., Yin, C., Zeng, J., Yuan, X., & Zhang, P. (2020).
        Combining structured and unstructured data for predictive models: a deep
        learning approach. *BMC Medical Informatics and Decision Making*.

    Args:
        dataset: PyHealth 2.0 ``SampleDataset``.
        embedding_dim: Input embedding dimension.
        hidden_dim: Per-modality encoder hidden dimension.
        fusion_mode: One of ``"early"``, ``"late"``, or ``"gated"``.
        dropout: Dropout probability.
    
    Examples:
        >>> # Instantiate with a PyHealth SampleDataset containing structured and clinical-note features:
        >>> # model = ClinicalFusion(dataset=dataset, embedding_dim=64, fusion_type="gated")
        >>> ClinicalFusion.__name__
        'ClinicalFusion'
    """

    VALID_MODES = ("early", "late", "gated")

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        fusion_mode: str = "early",
        dropout: float = 0.3,
    ) -> None:
        super().__init__(dataset=dataset)
        if fusion_mode not in self.VALID_MODES:
            raise ValueError(f"fusion_mode must be one of {self.VALID_MODES}, got {fusion_mode!r}.")
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.fusion_mode = fusion_mode

        assert len(self.label_keys) == 1, "ClinicalFusion supports single-label tasks."
        self.label_key = self.label_keys[0]
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        self.encoders = nn.ModuleDict()
        self.modality_heads = nn.ModuleDict()
        out_size = self.label_processor.output_size()

        for key in self.feature_keys:
            self.encoders[key] = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )
            self.modality_heads[key] = nn.Linear(hidden_dim, out_size)

        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()
        if fusion_mode == "early":
            self.joint_head = nn.Sequential(
                nn.Linear(hidden_dim * len(self.feature_keys), hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_size),
            )
        elif fusion_mode == "gated":
            self.gating = GatedModalityFusion(len(self.feature_keys), hidden_dim)
            self.joint_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_size),
            )
        else:
            self.joint_head = nn.Identity()

    def _encode_modality(self, key: str, emb: torch.Tensor) -> torch.Tensor:
        if emb.dim() == 2:
            emb = emb.unsqueeze(1)
        elif emb.dim() == 4:
            emb = emb.mean(dim=2)
        _, h_n = self.encoders[key](emb)
        return self.dropout(self.act(h_n[-1]))

    def forward_from_embedding(
        self,
        feature_embeddings: Dict[str, torch.Tensor],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        reps = [self._encode_modality(k, feature_embeddings[k]) for k in self.feature_keys]

        if self.fusion_mode == "early":
            fused = torch.cat(reps, dim=-1)
            logits = self.joint_head(fused)
        elif self.fusion_mode == "gated":
            fused = self.gating(reps)
            logits = self.joint_head(fused)
        else:
            fused = torch.stack(reps, dim=0).mean(dim=0)
            mod_logits = [self.modality_heads[k](r) for k, r in zip(self.feature_keys, reps)]
            logits = torch.stack(mod_logits, dim=0).mean(dim=0)

        y_prob = self.label_processor.activation(logits)
        out: Dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["y_true"] = y_true
            out["loss"] = self.label_processor.loss(logits, y_true)
        if kwargs.get("embed", False):
            out["embed"] = fused
        return out

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        feature_embeddings = self.embedding_model({k: kwargs[k] for k in self.feature_keys})
        return self.forward_from_embedding(feature_embeddings, **kwargs)
