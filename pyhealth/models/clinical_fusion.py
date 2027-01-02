# Author: Haoyang Su
# Description: Clinical Fusion (Structured + Unstructured Notes Baselines, BMC MIDM 2020) for PyHealth 2.0.

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel
from pyhealth.models.utils import get_step_mask


class GatedModalityFusion(nn.Module):
    """Learned softmax gate weighting per-modality representations.

    Args:
        num_modalities: Number of input feature modalities.
        hidden_dim: Shared projection dimension per modality.

    Examples:
        >>> import torch
        >>> fusion = GatedModalityFusion(num_modalities=2, hidden_dim=16)
        >>> fusion([torch.randn(2, 16), torch.randn(2, 16)]).shape
        torch.Size([2, 16])
    """

    def __init__(self, num_modalities: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(num_modalities * hidden_dim, num_modalities),
            nn.Softmax(dim=-1),
        )

    def forward(self, reps: list[torch.Tensor]) -> torch.Tensor:
        """Compute softmax-weighted sum over a list of ``[B, hidden_dim]`` modality vectors."""
        stacked = torch.stack(reps, dim=1)  # [B, M, H]
        concat = torch.cat(reps, dim=-1)  # [B, M*H]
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
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": "p0", "visit_id": "v0", "codes": ["I50", "E11"], "notes": ["edema"], "label": 1},
        ...     {"patient_id": "p1", "visit_id": "v1", "codes": ["J06"], "notes": ["stable"], "label": 0},
        ... ]
        >>> ds = create_sample_dataset(samples, {"codes": "sequence", "notes": "sequence"}, {"label": "binary"}, dataset_name="ex_cf")
        >>> model = ClinicalFusion(dataset=ds, embedding_dim=16, hidden_dim=16, fusion_mode="gated")
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> tuple(model(**batch)["y_prob"].shape)
        (2, 1)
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

        if len(self.label_keys) != 1:
            raise ValueError("ClinicalFusion supports single-label tasks.")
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
            if fusion_mode == "late":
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

    def _encode_modality(
        self,
        key: str,
        emb: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a single modality with padding-aware packed GRU execution."""
        if emb.dim() == 2:
            emb = emb.unsqueeze(1)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(1)
        elif emb.dim() == 4:
            code_mask = (
                mask.to(device=emb.device, dtype=torch.bool)
                if (mask is not None and mask.dim() == 3)
                else (emb.abs().sum(dim=-1) > 0)
            )
            counts = code_mask.sum(dim=2)
            emb = (emb * code_mask.unsqueeze(-1).to(emb.dtype)).sum(dim=2) / counts.clamp(
                min=1
            ).unsqueeze(-1).to(emb.dtype)
            mask = counts > 0

        if mask is None:
            valid = emb.abs().sum(dim=-1) > 0  # [B, T]
            layers = self.embedding_model.embedding_layers
            if key in layers:
                layer = layers[key]
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    bias = layer.bias.to(device=emb.device, dtype=emb.dtype)
                    valid = valid & ((emb - bias).abs().sum(dim=-1) > 1e-6)
        else:
            valid = mask.to(device=emb.device, dtype=torch.bool)

        lengths = valid.long().sum(dim=1)  # [B]
        has_valid = lengths > 0

        if valid.all():
            _, h_n = self.encoders[key](emb)
            last_h = h_n[-1]
        else:
            max_len = int(lengths.max().item())
            if max_len == 0:
                last_h = torch.zeros(
                    emb.size(0), self.hidden_dim, device=emb.device, dtype=emb.dtype
                )
            else:
                # Compact valid timesteps to the left via stable sort so both
                # trailing padding and interior gaps are skipped by the GRU.
                order = (~valid).long().argsort(dim=1, stable=True)[:, :max_len]
                compact = torch.gather(
                    emb, 1, order.unsqueeze(-1).expand(-1, -1, emb.size(-1))
                )
                packed = pack_padded_sequence(
                    compact,
                    lengths.clamp(min=1).cpu(),
                    batch_first=True,
                    enforce_sorted=False,
                )
                _, h_n = self.encoders[key](packed)
                last_h = torch.where(
                    has_valid.unsqueeze(-1), h_n[-1], torch.zeros_like(h_n[-1])
                )

        return self.dropout(self.act(last_h))

    def forward_from_embedding(
        self,
        **kwargs: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> dict[str, torch.Tensor]:
        """Forward pass consuming pre-computed per-feature embeddings as keywords.

        Compatible with PyHealth interpretability methods that invoke
        ``model.forward_from_embedding(**inputs)``. In ``late`` fusion mode,
        ``logit`` is the mean of per-modality classifier logits, while
        ``embed=True`` returns the mean of per-modality hidden representations.
        """
        reps = []
        for key in self.feature_keys:
            val, mask = self._unpack_feature(key, kwargs[key])
            reps.append(self._encode_modality(key, val, mask=mask))

        if self.fusion_mode == "early":
            fused = torch.cat(reps, dim=-1)
            logits = self.joint_head(fused)
        elif self.fusion_mode == "gated":
            fused = self.gating(reps)
            logits = self.joint_head(fused)
        else:
            # Late fusion averages per-modality logits; mean of reps is kept for optional embed=True.
            fused = torch.stack(reps, dim=0).mean(dim=0)
            mod_logits = [self.modality_heads[k](r) for k, r in zip(self.feature_keys, reps)]
            logits = torch.stack(mod_logits, dim=0).mean(dim=0)

        y_prob = self.label_processor.activation(logits)
        out: dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["y_true"] = y_true
            out["loss"] = self.label_processor.loss(logits, y_true)
        if kwargs.get("embed", False):
            out["embed"] = fused
        return out

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation over a PyHealth batch dictionary."""
        raw_feats = {k: kwargs[k] for k in self.feature_keys}
        layers = self.embedding_model.embedding_layers
        step_masks: dict[str, torch.Tensor] = {}
        for key, raw_feat in raw_feats.items():
            raw_val, raw_mask = self._unpack_feature(key, raw_feat)
            if (
                raw_mask is None
                and raw_val.dim() == 3
                and key in layers
                and isinstance(layers[key], nn.Linear)
            ):
                step_masks[key] = get_step_mask(raw_val.to(self.device))

        embedded = self.embedding_model(raw_feats)
        forward_kwargs = dict(kwargs)
        for key in self.feature_keys:
            emb = embedded[key]
            if key in step_masks:
                if isinstance(emb, torch.Tensor):
                    forward_kwargs[key] = (emb, step_masks[key])
                else:
                    forward_kwargs[key] = (*emb, step_masks[key])
            else:
                forward_kwargs[key] = emb
        return self.forward_from_embedding(**forward_kwargs)
