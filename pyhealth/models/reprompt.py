# Author: Haoyang Su
# Description: RePrompT recurrent prompt tuning for structured EHR encoders (ACL 2026) for PyHealth 2.0.

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.embedding import EmbeddingModel


class RecurrentPromptGenerator(nn.Module):
    """Generates visit-conditioned soft prompt tokens via recurrent state updates.

    Args:
        input_dim: Dimension of structured EHR summary tokens.
        prompt_dim: Dimension of generated soft prompt embeddings.
        num_prompts: Number of soft prompt tokens produced per patient.
    
    Examples:
        >>> import torch
        >>> gen = RecurrentPromptGenerator(embedding_dim=16, num_prompts=4)
        >>> gen(torch.randn(2, 16)).shape
        torch.Size([2, 4, 16])
    """

    def __init__(self, input_dim: int, prompt_dim: int, num_prompts: int = 8) -> None:
        super().__init__()
        self.num_prompts = num_prompts
        self.base_prompts = nn.Parameter(torch.randn(num_prompts, prompt_dim) * 0.02)
        self.gru = nn.GRU(input_size=input_dim, hidden_size=prompt_dim, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(prompt_dim * 2, prompt_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(prompt_dim)

    def forward(self, ehr_seq: torch.Tensor) -> torch.Tensor:
        """Update prompt tokens using structured EHR sequence ``[B, T, D]`` -> ``[B, P, prompt_dim]``."""
        bsz = ehr_seq.size(0)
        _, h_last = self.gru(ehr_seq)  # [1, B, prompt_dim]
        ctx = h_last[-1].unsqueeze(1).expand(bsz, self.num_prompts, -1)
        base = self.base_prompts.unsqueeze(0).expand(bsz, -1, -1)
        g = self.gate(torch.cat([base, ctx], dim=-1))
        return self.norm(base + g * ctx)


class RePrompT(BaseModel):
    """Recurrent Prompt Tuning integrating structured EHR encoders with a Transformer backbone.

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
        dropout: Dropout rate.
    
    Examples:
        >>> # Instantiate with a PyHealth SampleDataset for recurrent prompt tuning:
        >>> # model = RePrompT(dataset=dataset, embedding_dim=64, num_prompts=4)
        >>> RePrompT.__name__
        'RePrompT'
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_prompts: int = 8,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_prompts = num_prompts

        assert len(self.label_keys) == 1, "RePrompT supports single-label tasks."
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
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.label_processor.output_size()),
        )

    def forward_from_embedding(
        self,
        feature_embeddings: Dict[str, torch.Tensor],
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        ehr_tokens = []
        for k in self.feature_keys:
            e = feature_embeddings[k]
            if e.dim() == 2:
                e = e.unsqueeze(1)
            elif e.dim() == 4:
                e = e.mean(dim=2)
            ehr_tokens.append(self.in_proj(e))
        ehr_seq = torch.cat(ehr_tokens, dim=1)

        prompts = self.prompt_gen(ehr_seq)
        combined = torch.cat([prompts, ehr_seq], dim=1)
        encoded = self.backbone(combined)
        prompt_summary = encoded[:, : self.num_prompts, :].mean(dim=1)
        logits = self.classifier(prompt_summary)
        y_prob = self.label_processor.activation(logits)

        out: Dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            out["y_true"] = y_true
            out["loss"] = self.label_processor.loss(logits, y_true)
        if kwargs.get("embed", False):
            out["embed"] = prompt_summary
        return out

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        feature_embeddings = self.embedding_model({k: kwargs[k] for k in self.feature_keys})
        return self.forward_from_embedding(feature_embeddings, **kwargs)
