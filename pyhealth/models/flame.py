# Author: Haoyang Su
# Description: FLAME fine-grained listwise medication recommendation model (NeurIPS 2025) for PyHealth 2.0.

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel


class ListwiseDrugScorer(nn.Module):
    """Cross-attention scorer between patient state and learnable drug prototypes.
    Examples:
        >>> import torch
        >>> scorer = ListwiseDrugScorer(hidden_dim=16, num_drugs=10)
        >>> scorer(torch.randn(2, 16)).shape
        torch.Size([2, 10])
    """

    def __init__(self, hidden_dim: int, num_drugs: int, num_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.drug_embeddings = nn.Parameter(torch.randn(num_drugs, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.score_head = nn.Linear(hidden_dim, 1)

    def forward(self, patient_seq: torch.Tensor) -> torch.Tensor:
        """Score all ``num_drugs`` candidates given patient history ``[B, L, H]`` -> ``[B, num_drugs]``."""
        bsz = patient_seq.size(0)
        q = self.drug_embeddings.unsqueeze(0).expand(bsz, -1, -1)
        attn_out, _ = self.cross_attn(query=q, key=patient_seq, value=patient_seq)
        h = self.norm(q + attn_out)
        return self.score_head(h).squeeze(-1)


class FLAME(BaseModel):
    """Fine-grained Listwise Medication Recommendation (FLAME, NeurIPS 2025).

    Encodes longitudinal clinical features (diagnoses, procedures, prior medications)
    into a unified patient trajectory, scores each candidate medication via drug-query
    cross-attention, and combines standard multi-label BCE loss with a listwise
    cross-entropy ranking objective (ListNet) over positive medications.

    Paper:
        FLAME: Fine-Grained List-Wise Medication Recommendation (NeurIPS 2025).

    Args:
        dataset: PyHealth 2.0 ``SampleDataset``.
        embedding_dim: Feature embedding dimension.
        hidden_dim: Transformer/attention hidden width.
        num_heads: Number of attention heads (must divide ``hidden_dim``).
        listwise_weight: Weight on the listwise ListNet ranking loss term.
        dropout: Dropout rate.
    
    Examples:
        >>> # Instantiate with a PyHealth SampleDataset for medication recommendation:
        >>> # model = FLAME(dataset=dataset, embedding_dim=64)
        >>> FLAME.__name__
        'FLAME'
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        listwise_weight: float = 0.3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.listwise_weight = float(listwise_weight)

        assert len(self.label_keys) == 1, "FLAME supports single multi-label/binary medication output."
        self.label_key = self.label_keys[0]
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        self.in_proj = nn.Linear(embedding_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.patient_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.num_drugs = self.label_processor.output_size()
        self.scorer = ListwiseDrugScorer(hidden_dim, self.num_drugs, num_heads=num_heads, dropout=dropout)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def _listwise_loss(self, logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if self.num_drugs <= 1:
            return torch.tensor(0.0, device=logits.device)
        targets = y_true.float()
        pos_sum = targets.sum(dim=-1, keepdim=True)
        valid = pos_sum.squeeze(-1) > 0
        if not valid.any():
            return torch.tensor(0.0, device=logits.device)
        p_true = targets[valid] / pos_sum[valid]
        log_p_pred = self.log_softmax(logits[valid])
        return -(p_true * log_p_pred).sum(dim=-1).mean()

    def forward_from_embedding(
        self,
        feature_embeddings: Dict[str, torch.Tensor],
        ddi_adj: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        tokens = []
        for k in self.feature_keys:
            e = feature_embeddings[k]
            if e.dim() == 2:
                e = e.unsqueeze(1)
            elif e.dim() == 4:
                e = e.mean(dim=2)
            tokens.append(self.in_proj(e))
        seq = self.patient_encoder(torch.cat(tokens, dim=1))
        logits = self.scorer(seq)
        y_prob = self.label_processor.activation(logits)

        out: Dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            base_loss = self.label_processor.loss(logits, y_true)
            lw_loss = self._listwise_loss(logits, y_true)
            loss = base_loss + self.listwise_weight * lw_loss
            if ddi_adj is not None and self.num_drugs > 1:
                adj = ddi_adj.to(self.device).float()
                ddi_rate = torch.einsum("bi,ij,bj->b", y_prob, adj, y_prob).mean() / max(self.num_drugs, 1)
                out["ddi_loss"] = ddi_rate
                loss = loss + 0.05 * ddi_rate
            out["y_true"] = y_true
            out["listwise_loss"] = lw_loss
            out["loss"] = loss
        if kwargs.get("embed", False):
            out["embed"] = seq.mean(dim=1)
        return out

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        feature_embeddings = self.embedding_model({k: kwargs[k] for k in self.feature_keys})
        return self.forward_from_embedding(feature_embeddings, **kwargs)
