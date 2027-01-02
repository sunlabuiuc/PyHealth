# Author: Haoyang Su
# Description: RePrompT recurrent prompt tuning for structured EHR encoders (ACL 2026) for PyHealth 2.0.

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel
from pyhealth.models.utils import get_step_mask


class RecurrentPromptGenerator(nn.Module):
    """Generates visit-conditioned soft prompt tokens via recurrent state updates.

    Args:
        input_dim: Dimension of structured EHR sequence tokens.
        prompt_dim: Dimension of generated soft prompt embeddings.
        num_prompts: Number of soft prompt tokens produced per patient.

    Examples:
        >>> import torch
        >>> gen = RecurrentPromptGenerator(input_dim=16, prompt_dim=16, num_prompts=4)
        >>> gen(torch.randn(2, 5, 16)).shape
        torch.Size([2, 4, 16])
    """

    def __init__(self, input_dim: int, prompt_dim: int, num_prompts: int = 8) -> None:
        super().__init__()
        self.num_prompts = num_prompts
        self.base_prompts = nn.Parameter(torch.randn(num_prompts, prompt_dim) * 0.02)
        self.gru = nn.GRU(input_size=input_dim, hidden_size=prompt_dim, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(prompt_dim * 2, prompt_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(prompt_dim)

    def forward(
        self,
        ehr_seq: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Update prompt tokens using structured EHR sequence ``[B, T, D]`` -> ``[B, P, prompt_dim]``.

        Args:
            ehr_seq: Structured EHR token sequence of shape ``[B, T, input_dim]``.
            mask: Optional boolean validity mask of shape ``[B, T]`` where ``True``
                marks valid (non-padded) positions. When provided, padded steps are
                skipped via packed sequence execution.
        """
        bsz, _, feat_dim = ehr_seq.shape
        if mask is None or mask.all():
            _, h_last = self.gru(ehr_seq)  # [1, B, prompt_dim]
            last_ctx = h_last[-1]
        else:
            valid = mask.to(device=ehr_seq.device, dtype=torch.bool)
            lengths = valid.long().sum(dim=1)  # [B]
            max_len = int(lengths.max().item())
            if max_len == 0:
                last_ctx = torch.zeros(
                    bsz,
                    self.gru.hidden_size,
                    device=ehr_seq.device,
                    dtype=ehr_seq.dtype,
                )
            else:
                # Compact valid tokens to the left via vectorized stable sort so
                # interior padding between concatenated feature blocks is skipped.
                order = (~valid).long().argsort(dim=1, stable=True)[:, :max_len]
                compact = torch.gather(
                    ehr_seq, 1, order.unsqueeze(-1).expand(-1, -1, feat_dim)
                )
                packed = pack_padded_sequence(
                    compact,
                    lengths.clamp(min=1).cpu(),
                    batch_first=True,
                    enforce_sorted=False,
                )
                _, h_last = self.gru(packed)
                has_valid = lengths > 0
                last_ctx = torch.where(
                    has_valid.unsqueeze(-1), h_last[-1], torch.zeros_like(h_last[-1])
                )

        ctx = last_ctx.unsqueeze(1).expand(bsz, self.num_prompts, -1)
        base = self.base_prompts.unsqueeze(0).expand(bsz, -1, -1)
        g = self.gate(torch.cat([base, ctx], dim=-1))
        return self.norm(base + g * ctx)


class RePrompT(BaseModel):
    """Simplified recurrent soft-prompt Transformer variant inspired by RePrompT.

    Note:
        This is a self-contained PyHealth variant that replaces the pretrained
        language model in the ACL 2026 paper with a small, randomly initialized
        ``nn.TransformerEncoder`` backbone. No pretrained LLM weights are loaded
        by default, so setting ``freeze_backbone=True`` freezes the randomly
        initialized Transformer weights unless custom weights are loaded into
        ``self.backbone`` via ``load_state_dict``.

    Each input modality in ``dataset.feature_keys`` is projected to ``hidden_dim``
    and concatenated along a single sequence axis in ``feature_keys`` order while
    preserving per-token padding masks. Supports 2-D static features ``[B, D]``,
    3-D sequences ``[B, T, D]``, 4-D nested sequences/floats ``[B, V, C, D]``,
    and 5-D deep nested sequences ``[B, V, G, C, D]`` (reduced to ``[B, V, D]``
    via masked mean pooling). ``RecurrentPromptGenerator`` runs a GRU across the
    concatenated valid EHR tokens (so generated prompts depend on
    ``feature_keys`` order) to produce ``num_prompts`` soft prompt tokens
    prepended before the EHR sequence, which are jointly attended over by the
    Transformer encoder backbone.

    Paper:
        RePrompT: Recurrent Prompt Tuning Integrating Structured EHR Encoders
        with Language Models (ACL 2026, arXiv:2604.17725).

    Args:
        dataset: PyHealth 2.0 ``SampleDataset``.
        embedding_dim: Embedding dimension for structured EHR features.
        hidden_dim: Backbone hidden dimension.
        num_prompts: Number of recurrent soft prompt tokens prepended to the backbone.
        num_heads: Attention heads in the reasoning Transformer backbone.
        num_layers: Number of Transformer layers in the reasoning backbone.
        freeze_backbone: If ``True``, freeze the Transformer backbone parameters
            (randomly initialized unless loaded via ``load_state_dict``) so only
            embeddings, projection, recurrent prompt generator, and classifier
            are updated during prompt tuning.
        dropout: Dropout rate.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": "p0", "visit_id": "v0", "conditions": ["I50", "E11"], "label": 1},
        ...     {"patient_id": "p1", "visit_id": "v1", "conditions": ["J06"], "label": 0},
        ... ]
        >>> ds = create_sample_dataset(samples, {"conditions": "sequence"}, {"label": "binary"}, dataset_name="ex_rp")
        >>> model = RePrompT(dataset=ds, embedding_dim=16, hidden_dim=16, num_prompts=4, num_heads=4)
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> tuple(model(**batch)["y_prob"].shape)
        (2, 1)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_prompts: int = 8,
        num_heads: int = 4,
        num_layers: int = 2,
        freeze_backbone: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_prompts = num_prompts
        self.freeze_backbone = bool(freeze_backbone)

        if len(self.label_keys) != 1:
            raise ValueError("RePrompT supports single-label tasks.")
        self.label_key = self.label_keys[0]
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        self.in_proj = nn.Linear(embedding_dim, hidden_dim)
        self.prompt_gen = RecurrentPromptGenerator(
            input_dim=hidden_dim, prompt_dim=hidden_dim, num_prompts=num_prompts
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.backbone = nn.TransformerEncoder(layer, num_layers=num_layers)
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.label_processor.output_size()),
        )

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

    def _infer_valid_mask(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        """Infer non-padding positions, handling Linear bias on zero-padded steps."""
        valid = tensor.abs().sum(dim=-1) > 0
        layers = self.embedding_model.embedding_layers
        if key in layers:
            layer = layers[key]
            if isinstance(layer, nn.Linear) and layer.bias is not None:
                bias = layer.bias.to(device=tensor.device, dtype=tensor.dtype)
                valid = valid & ((tensor - bias).abs().sum(dim=-1) > 1e-6)
        return valid

    def forward_from_embedding(
        self,
        **kwargs: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> dict[str, torch.Tensor]:
        """Forward pass consuming pre-computed per-feature embeddings as keywords."""
        ehr_tokens = []
        valid_masks = []
        for k in self.feature_keys:
            e, mask = self._unpack_feature(k, kwargs[k])
            if e.dim() < 2:
                raise ValueError(
                    f"RePrompT expects feature '{k}' embeddings with rank >= 2, got shape {tuple(e.shape)}."
                )
            if e.dim() == 2:
                e = e.unsqueeze(1)
                if mask is not None and mask.dim() == 1:
                    mask = mask.unsqueeze(1)
            while e.dim() > 3:
                if mask is not None and mask.dim() == e.dim() - 1:
                    item_mask = mask.to(device=e.device, dtype=torch.bool)
                else:
                    item_mask = self._infer_valid_mask(k, e)
                counts = item_mask.sum(dim=-1)
                e = (e * item_mask.unsqueeze(-1).to(e.dtype)).sum(dim=-2) / counts.clamp(
                    min=1
                ).unsqueeze(-1).to(e.dtype)
                mask = counts > 0

            if mask is not None:
                valid = mask.to(device=e.device, dtype=torch.bool)
                if valid.dim() == e.dim():
                    valid = valid.any(dim=-1)
            else:
                valid = self._infer_valid_mask(k, e)
            ehr_tokens.append(self.in_proj(e))
            valid_masks.append(valid)

        # Feature blocks are concatenated along the sequence axis; masks track valid steps.
        ehr_seq = torch.cat(ehr_tokens, dim=1)
        valid_mask = torch.cat(valid_masks, dim=1)  # [B, T] True = valid

        prompts = self.prompt_gen(ehr_seq, mask=valid_mask)
        combined = torch.cat([prompts, ehr_seq], dim=1)

        prompt_padding = torch.zeros(
            ehr_seq.size(0), self.num_prompts, device=ehr_seq.device, dtype=torch.bool
        )
        full_padding_mask = torch.cat([prompt_padding, ~valid_mask], dim=1)

        encoded = self.backbone(combined, src_key_padding_mask=full_padding_mask)
        prompt_summary = encoded[:, : self.num_prompts, :].mean(dim=1)
        logits = self.classifier(prompt_summary)
        y_prob = self.label_processor.activation(logits)

        out: dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["y_true"] = y_true
            out["loss"] = self.label_processor.loss(logits, y_true)
        if kwargs.get("embed", False):
            out["embed"] = prompt_summary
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
                and raw_val.dim() >= 3
                and key in layers
                and isinstance(layers[key], nn.Linear)
            ):
                raw_dev = raw_val.to(self.device)
                step_masks[key] = (
                    get_step_mask(raw_dev)
                    if raw_dev.dim() == 3
                    else (raw_dev.abs().sum(dim=-1) > 0)
                )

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
