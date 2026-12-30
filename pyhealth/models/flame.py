# Author: Haoyang Su
# Description: FLAME fine-grained listwise medication recommendation model (NeurIPS 2025) for PyHealth 2.0.

from __future__ import annotations

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel


class ListwiseDrugScorer(nn.Module):
    """Cross-attention scorer between patient trajectory tokens and learnable drug prototypes.

    Args:
        hidden_dim: Embedding width of patient trajectory tokens and drug prototypes.
        num_drugs: Number of candidate medications to score.
        num_heads: Number of attention heads (must divide ``hidden_dim``).
        dropout: Attention dropout probability.

    Examples:
        >>> import torch
        >>> scorer = ListwiseDrugScorer(hidden_dim=16, num_drugs=10)
        >>> scorer(torch.randn(2, 4, 16)).shape
        torch.Size([2, 10])
    """

    def __init__(
        self,
        hidden_dim: int,
        num_drugs: int,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.drug_embeddings = nn.Parameter(torch.randn(num_drugs, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.score_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        patient_seq: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score all ``num_drugs`` candidates given patient history ``[B, L, H]`` -> ``[B, num_drugs]``."""
        if patient_seq.dim() == 2:
            patient_seq = patient_seq.unsqueeze(1)
        bsz = patient_seq.size(0)
        q = self.drug_embeddings.unsqueeze(0).expand(bsz, -1, -1)
        attn_out, _ = self.cross_attn(
            query=q,
            key=patient_seq,
            value=patient_seq,
            key_padding_mask=key_padding_mask,
        )
        h = self.norm(q + attn_out)
        return self.score_head(h).squeeze(-1)


class FLAME(BaseModel):
    """Fine-grained Listwise Medication Recommendation (FLAME, NeurIPS 2025).

    Encodes all configured input feature sequences into a unified patient
    trajectory via a padding-masked Transformer encoder, scores candidate
    medications via padding-masked drug-query cross-attention, and optimizes
    standard label-processor loss combined with a listwise cross-entropy
    ranking objective (ListNet) and an optional drug-drug interaction (DDI)
    regularization term.

    Paper:
        FLAME: Fine-Grained List-Wise Medication Recommendation. NeurIPS 2025.

    Args:
        dataset: PyHealth 2.0 ``SampleDataset``.
        embedding_dim: Feature embedding dimension.
        hidden_dim: Transformer and cross-attention hidden width.
        num_heads: Number of attention heads (must divide ``hidden_dim``).
        listwise_weight: Weight on the listwise ListNet ranking loss term.
        ddi_adj: Optional ``[num_drugs, num_drugs]`` symmetric DDI adjacency
            matrix registered as a model buffer for DDI regularization. Can
            also be supplied or overridden per call via the ``ddi_adj``
            keyword argument to ``forward`` / ``forward_from_embedding``.
        ddi_weight: Weight on the optional DDI regularization loss term.
        dropout: Dropout rate.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": "p0", "visit_id": "v0", "conditions": ["I10", "E11"], "drugs": ["metformin", "lisinopril"]},
        ...     {"patient_id": "p1", "visit_id": "v1", "conditions": ["I50"], "drugs": ["furosemide"]},
        ... ]
        >>> ds = create_sample_dataset(samples, {"conditions": "sequence"}, {"drugs": "multilabel"}, dataset_name="ex_flame")
        >>> model = FLAME(dataset=ds, embedding_dim=16, hidden_dim=16, num_heads=4)
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> tuple(model(**batch)["y_prob"].shape)
        (2, 3)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        listwise_weight: float = 0.3,
        ddi_adj: torch.Tensor | None = None,
        ddi_weight: float = 0.05,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.listwise_weight = float(listwise_weight)
        self.ddi_weight = float(ddi_weight)

        if len(self.label_keys) != 1:
            raise ValueError("FLAME supports single multi-label/binary medication output.")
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
        self.scorer = ListwiseDrugScorer(
            hidden_dim, self.num_drugs, num_heads=num_heads, dropout=dropout
        )
        self.log_softmax = nn.LogSoftmax(dim=-1)

        if ddi_adj is not None:
            self.register_buffer("ddi_adj", torch.as_tensor(ddi_adj, dtype=torch.float32))
        else:
            self.ddi_adj: torch.Tensor | None = None

    def _unpack_feature(
        self,
        feature_key: str,
        feature: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Extract ``(value, mask)`` from an embedding tensor or processor tuple."""
        if isinstance(feature, torch.Tensor):
            return feature, None
        processor = self.dataset.input_processors[feature_key]
        schema = processor.schema()
        value = feature[schema.index("value")] if "value" in schema else feature[0]
        mask = feature[schema.index("mask")] if "mask" in schema else None
        if len(feature) == len(schema) + 1 and mask is None:
            mask = feature[-1]
        return value, mask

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
        ddi_adj: torch.Tensor | None = None,
        **kwargs: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> dict[str, torch.Tensor]:
        """Forward pass consuming pre-computed per-feature embeddings as keywords.

        Args:
            ddi_adj: Optional per-call ``[num_drugs, num_drugs]`` DDI adjacency
                matrix overriding ``self.ddi_adj``.
            **kwargs: Embedded feature tensors (or ``(value, mask)`` tuples) keyed
                by ``self.feature_keys``, optional label tensor under
                ``self.label_key``, and optional ``embed=True`` flag.
        """
        tokens = []
        valid_masks = []
        for k in self.feature_keys:
            e, mask = self._unpack_feature(k, kwargs[k])
            if e.dim() == 2:
                e = e.unsqueeze(1)
                if mask is not None and mask.dim() == 1:
                    mask = mask.unsqueeze(1)
            elif e.dim() == 4:
                code_mask = (
                    mask.to(device=e.device, dtype=torch.bool)
                    if (mask is not None and mask.dim() == 3)
                    else (e.abs().sum(dim=-1) > 0)
                )
                counts = code_mask.sum(dim=2)
                e = (e * code_mask.unsqueeze(-1).to(e.dtype)).sum(dim=2) / counts.clamp(
                    min=1
                ).unsqueeze(-1).to(e.dtype)
                mask = counts > 0

            valid = (
                mask.to(device=e.device, dtype=torch.bool)
                if mask is not None
                else (e.abs().sum(dim=-1) > 0)
            )
            tokens.append(self.in_proj(e))
            valid_masks.append(valid)

        cat_tokens = torch.cat(tokens, dim=1)  # [B, L, H]
        valid_mask = torch.cat(valid_masks, dim=1)  # [B, L] bool (True = valid)
        attn_valid = valid_mask.clone()
        empty_rows = ~attn_valid.any(dim=1)
        if empty_rows.any():
            attn_valid[empty_rows, 0] = True
        padding_mask = ~attn_valid  # True = padded position to ignore

        seq = self.patient_encoder(cat_tokens, src_key_padding_mask=padding_mask)
        logits = self.scorer(seq, key_padding_mask=padding_mask)
        y_prob = self.label_processor.activation(logits)

        out: dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        active_ddi = ddi_adj if ddi_adj is not None else self.ddi_adj
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            base_loss = self.label_processor.loss(logits, y_true)
            lw_loss = self._listwise_loss(logits, y_true)
            loss = base_loss + self.listwise_weight * lw_loss
            if active_ddi is not None and self.num_drugs > 1:
                adj = active_ddi.to(self.device).float()
                ddi_rate = torch.einsum("bi,ij,bj->b", y_prob, adj, y_prob).mean() / max(
                    self.num_drugs, 1
                )
                out["ddi_loss"] = ddi_rate
                loss = loss + self.ddi_weight * ddi_rate
            out["y_true"] = y_true
            out["listwise_loss"] = lw_loss
            out["loss"] = loss
        if kwargs.get("embed", False):
            m = valid_mask.unsqueeze(-1).to(seq.dtype)
            out["embed"] = (seq * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return out

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation over a PyHealth batch dictionary."""
        embedded = self.embedding_model({k: kwargs[k] for k in self.feature_keys})
        forward_kwargs = dict(kwargs)
        forward_kwargs.update(embedded)
        return self.forward_from_embedding(**forward_kwargs)
