"""Embedding-based candidate retrieval for laboratory terminology mapping.

Contributor: Deepa Mondal
Paper: Automated LOINC Standardization Using Pre-trained Large Language Models
https://proceedings.mlr.press/v193/tu22a.html
"""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from pyhealth.datasets import SampleDataset

from .base_model import BaseModel


class LOINCRetriever(BaseModel):
    """Rank candidate LOINC concepts by cosine similarity.

    This implements the inference ranking step in Tu et al. (2022). Supply
    source and candidate vectors produced by the same encoder. Candidate rows
    are ordered by the caller, and label indices refer to that same order.

    Args:
        candidate_embeddings: Floating-point matrix of nonzero candidate
            vectors with shape (num_candidates, embedding_dim).
        dataset: Optional PyHealth sample dataset that provides batch fields.
        temperature: Positive scale for softmax and cross-entropy.
            Temperature does not affect the cosine ranking.

    Examples:
        >>> model = LOINCRetriever(torch.eye(2))
        >>> model(source_embedding=torch.tensor([[0., 1.]]))["ranking"]
        tensor([[1, 0]])
    """

    def __init__(
        self,
        candidate_embeddings: Tensor,
        dataset: SampleDataset | None = None,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(dataset)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        self._validate_embeddings(candidate_embeddings, "candidate_embeddings")
        self.temperature = temperature
        self.register_buffer(
            "candidate_embeddings",
            self._normalize(candidate_embeddings.detach()),
        )

    @staticmethod
    def _validate_embeddings(embeddings: Tensor, name: str) -> None:
        """Validate the dimensions and values of an embedding matrix."""
        if embeddings.ndim != 2 or not all(embeddings.shape):
            raise ValueError(f"{name} must be a nonempty matrix.")
        if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
            raise ValueError(f"{name} must contain finite floating-point values.")
        if (embeddings == 0).all(dim=-1).any():
            raise ValueError(f"{name} must contain only nonzero rows.")

    @staticmethod
    def _normalize(embeddings: Tensor) -> Tensor:
        """Normalize nonzero rows without underflow or overflow in the norm."""
        scaled = embeddings / embeddings.abs().amax(dim=-1, keepdim=True)
        return F.normalize(scaled, dim=-1)

    def forward(
        self, source_embedding: Tensor, label: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Score source descriptions against the shared candidate catalog.

        Args:
            source_embedding: Source matrix of shape (batch_size, embedding_dim).
            label: Optional integer candidate indices of shape (batch_size,).

        Returns:
            Cosine scores, temperature-scaled logits, probabilities, and
            candidate indices in descending score order. Ties keep catalog
            order. If labels are supplied, also returns loss and y_true.
        """
        self._validate_embeddings(source_embedding, "source_embedding")
        candidates = self.candidate_embeddings
        if source_embedding.shape[1] != candidates.shape[1]:
            raise ValueError("Source and candidate embedding dimensions must match.")
        dtype = torch.promote_types(source_embedding.dtype, candidates.dtype)
        source = source_embedding.to(device=candidates.device, dtype=dtype)
        scores = self._normalize(source) @ candidates.to(dtype=dtype).T
        logits = scores / self.temperature
        result = {
            "cosine_similarity": scores,
            "logit": logits,
            "y_prob": logits.softmax(dim=-1),
            "ranking": scores.argsort(dim=-1, descending=True, stable=True),
        }
        if label is not None:
            if label.shape != (source.shape[0],) or label.dtype != torch.long:
                raise ValueError(
                    "label must be a torch.long vector with one index per row."
                )
            label = label.to(logits.device)
            if ((label < 0) | (label >= candidates.shape[0])).any():
                raise ValueError("label indices must be within the candidate catalog.")
            result.update(loss=F.cross_entropy(logits, label), y_true=label)
        return result

    def forward_from_embedding(
        self, source_embedding: Tensor, label: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Score already-embedded source descriptions."""
        return self(source_embedding=source_embedding, label=label)
