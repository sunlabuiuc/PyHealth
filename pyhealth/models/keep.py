"""Sparse GloVe/KEEP embedding pretraining core.

Authors: Stanislav Sheludko and Kalindu Madduma Hewage.
Reference: Elhussein et al., KEEP, CHIL 2025.
https://arxiv.org/abs/2510.05049

KEEP is an embedding pretraining module rather than a supervised prediction
model. It inherits from torch.nn.Module and consumes sparse co-occurrence
triplets directly. No patient data are required to test it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class KEEPConfig:
    """Configuration for GloVe and ontology-informed embedding pretraining.

    Attributes:
        embedding_dim: Number of dimensions in each code vector.
        learning_rate: Adagrad learning rate.
        epochs: Number of training epochs.
        batch_size: Number of co-occurrence pairs per batch.
        x_max: Saturation threshold for the GloVe weighting function.
        alpha: Exponent in the GloVe weighting function.
        lambda_reg: Weight of the ontology penalty.
        regularization: Ontology penalty type, or none to disable it.
        seed: Random seed for initialization and sparse training.
        regularization_scope: Apply the penalty to all codes or batch indices.
        random_init: Distribution for initialization without reference vectors.

    Examples:
        >>> from pyhealth.models import KEEPConfig
        >>> config = KEEPConfig(embedding_dim=100, epochs=300)
        >>> config.embedding_dim
        100
    """

    embedding_dim: int = 100
    learning_rate: float = 0.05
    epochs: int = 50
    batch_size: int = 1024
    x_max: float = 50.0
    alpha: float = 0.75
    lambda_reg: float = 1e-5
    regularization: Literal["cosine", "l2", "none"] = "cosine"
    seed: int = 42
    regularization_scope: Literal["full", "batch"] = "full"
    random_init: Literal["normal", "uniform"] = "normal"


class KEEP(nn.Module):
    """GloVe embeddings with optional Node2Vec initialization and anchoring.

    The GloVe term uses separate target/context vectors and biases. The
    ontology penalty anchors the mean of the two tables to fixed Node2Vec
    vectors. The cosine variant follows the released-code behavior described
    in the project review; L2 is an alternative matching the paper's formula.

    Args:
        vocab_size: Number of codes in the vocabulary.
        config: Training and regularization settings. Defaults to KEEPConfig.
        initial_embeddings: Optional ontology vectors of shape
            (vocab_size, embedding_dim), aligned with vocabulary indices.
            All-zero rows indicate missing references; these rows receive
            random trainable vectors and are excluded from ontology penalties.
    Examples:
        >>> from pyhealth.models import KEEP, KEEPConfig
        >>> config = KEEPConfig(embedding_dim=8)
        >>> model = KEEP(vocab_size=3, config=config)
        >>> model.export_embeddings().shape
        (3, 8)
    """

    def __init__(
        self,
        vocab_size: int,
        config: KEEPConfig | None = None,
        initial_embeddings: Tensor | np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.config = config or KEEPConfig()
        if vocab_size < 1 or self.config.embedding_dim < 1:
            raise ValueError("vocab_size and embedding_dim must be positive")
        d = self.config.embedding_dim
        # Supply weights explicitly so nn.Embedding does not consume global RNG.
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed)

        def random_weights():
            weights = torch.empty((vocab_size, d), device="cpu", dtype=torch.float32)
            if self.config.random_init == "uniform":
                return weights.uniform_(-0.5, 0.5, generator=generator)
            return weights.normal_(std=0.01, generator=generator)

        target, context = random_weights(), random_weights()
        if initial_embeddings is None:
            self.register_buffer("initial", None)
            self.register_buffer("ontology_mask", None)
        else:
            initial = torch.as_tensor(initial_embeddings, dtype=torch.float32).detach().cpu().clone()
            if initial.shape != (vocab_size, d):
                raise ValueError(f"Expected initial_embeddings shape {(vocab_size, d)}")
            if not torch.isfinite(initial).all():
                raise ValueError("initial_embeddings must be finite")
            # All-zero rows denote missing ontology references, not anchors.
            matched = initial.ne(0).any(dim=1)
            target[matched] = initial[matched]
            context[matched] = initial[matched]
            self.register_buffer("initial", initial)
            self.register_buffer("ontology_mask", matched)
        self.target = nn.Embedding(vocab_size, d, _weight=target)
        self.context = nn.Embedding(vocab_size, d, _weight=context)
        self.target_bias = nn.Embedding(vocab_size, 1, _weight=torch.zeros(vocab_size, 1, device="cpu"))
        self.context_bias = nn.Embedding(vocab_size, 1, _weight=torch.zeros(vocab_size, 1, device="cpu"))
        if self.config.lambda_reg < 0:
            raise ValueError("lambda_reg cannot be negative")

    def forward(self, rows: Tensor, cols: Tensor, counts: Tensor) -> Tensor:
        """Compute the weighted GloVe loss and optional ontology penalty.

        Args:
            rows: Target code indices.
            cols: Context code indices, with the same shape as rows.
            counts: Positive co-occurrence counts, matching the index shape.

        Returns:
            Scalar loss tensor for the batch.
        """
        if rows.numel() == 0:
            raise ValueError("At least one nonzero pair is required")
        if not (rows.shape == cols.shape == counts.shape):
            raise ValueError("rows, cols and counts must have matching shapes")
        if torch.any(counts <= 0):
            raise ValueError("All co-occurrence counts must be positive")
        counts = counts.float()
        u = self.target(rows)
        v = self.context(cols)
        prediction = (
            (u * v).sum(dim=-1)
            + self.target_bias(rows).squeeze(-1)
            + self.context_bias(cols).squeeze(-1)
        )
        weights = torch.clamp(
            (counts / self.config.x_max) ** self.config.alpha, max=1.0
        )
        glove = (weights * (prediction - torch.log(counts)).square()).mean()
        if self.initial is None or self.config.regularization == "none":
            return glove
        if self.config.lambda_reg == 0:
            return glove
        if self.config.regularization_scope == "batch":
            indices = torch.cat((rows, cols))
            vectors = (self.target(indices) + self.context(indices)) / 2
            reference = self.initial[indices]
            matched = self.ontology_mask[indices]
        elif self.config.regularization_scope == "full":
            vectors = self.embeddings()
            reference = self.initial
            matched = self.ontology_mask
        else:
            raise ValueError("Unknown regularization scope")
        vectors, reference = vectors[matched], reference[matched]
        if self.config.regularization == "cosine":
            penalty = (
                1 - nn.functional.cosine_similarity(vectors, reference, dim=-1)
            ).sum()
        elif self.config.regularization == "l2":
            penalty = (vectors - reference).square().sum()
        else:
            raise ValueError(f"Unknown regularization: {self.config.regularization}")
        return glove + self.config.lambda_reg * penalty

    def embeddings(self) -> Tensor:
        """Return the mean target/context embedding table."""
        return (self.target.weight + self.context.weight) / 2

    @torch.no_grad()
    def export_embeddings(self) -> np.ndarray:
        """Return a detached float32 numpy embedding matrix."""
        return self.embeddings().detach().cpu().numpy().copy()


def fit_keep(
    model: KEEP,
    rows: np.ndarray,
    cols: np.ndarray,
    counts: np.ndarray,
    *,
    device: str | torch.device = "cpu",
) -> list[float]:
    """Train on sparse COO triplets, returning mean epoch losses.

    Inputs must contain positive nonzero counts. The same pair should be
    aggregated before calling this function. No dense matrix is constructed.

    Args:
        model: KEEP instance to optimize.
        rows: One-dimensional target code indices.
        cols: One-dimensional context code indices.
        counts: One-dimensional positive co-occurrence counts.
        device: Device on which to train the model.

    Returns:
        Mean training loss for each epoch, weighted by batch size.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.models import KEEP, KEEPConfig, fit_keep
        >>> config = KEEPConfig(embedding_dim=8, epochs=2)
        >>> model = KEEP(vocab_size=3, config=config)
        >>> rows = np.array([0, 1, 2])
        >>> cols = np.array([1, 2, 0])
        >>> counts = np.array([10.0, 5.0, 3.0])
        >>> losses = fit_keep(model, rows, cols, counts)
        >>> len(losses)
        2
    """
    r = torch.as_tensor(np.asarray(rows), dtype=torch.long)
    c = torch.as_tensor(np.asarray(cols), dtype=torch.long)
    x = torch.as_tensor(np.asarray(counts), dtype=torch.float32)
    if not (r.ndim == c.ndim == x.ndim == 1 and len(r) == len(c) == len(x)):
        raise ValueError("rows, cols, counts must be equally sized 1D arrays")
    if len(x) == 0 or torch.any(x <= 0) or not torch.isfinite(x).all():
        raise ValueError("Provide finite, positive co-occurrence counts")
    if (
        r.min() < 0
        or c.min() < 0
        or r.max() >= model.target.num_embeddings
        or c.max() >= model.target.num_embeddings
    ):
        raise ValueError("Code index out of vocabulary range")
    model.to(device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=model.config.learning_rate)
    loader = DataLoader(
        TensorDataset(r, c, x),
        batch_size=model.config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(model.config.seed),
    )
    history = []
    for _ in range(model.config.epochs):
        model.train()
        total, n = 0.0, 0
        for rb, cb, xb in loader:
            rb, cb, xb = rb.to(device), cb.to(device), xb.to(device)
            optimizer.zero_grad()
            loss = model(rb, cb, xb)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(xb)
            n += len(xb)
        history.append(total / n)
    return history
