"""Sparse GloVe/KEEP embedding pretraining core.

This module is deliberately independent of PyHealth's BaseModel until its
installed interface is verified. No patient data are required to test it.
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
        torch.manual_seed(self.config.seed)
        d = self.config.embedding_dim
        self.target = nn.Embedding(vocab_size, d)
        self.context = nn.Embedding(vocab_size, d)
        self.target_bias = nn.Embedding(vocab_size, 1)
        self.context_bias = nn.Embedding(vocab_size, 1)
        if self.config.random_init == "uniform":
            nn.init.uniform_(self.target.weight, -0.5, 0.5)
            nn.init.uniform_(self.context.weight, -0.5, 0.5)
        else:
            nn.init.normal_(self.target.weight, std=0.01)
            nn.init.normal_(self.context.weight, std=0.01)
        nn.init.zeros_(self.target_bias.weight)
        nn.init.zeros_(self.context_bias.weight)
        if initial_embeddings is None:
            self.register_buffer("initial", None)
        else:
            initial = torch.as_tensor(initial_embeddings, dtype=torch.float32).clone()
            if initial.shape != (vocab_size, d):
                raise ValueError(f"Expected initial_embeddings shape {(vocab_size, d)}")
            self.register_buffer("initial", initial)
            with torch.no_grad():
                self.target.weight.copy_(initial)
                self.context.weight.copy_(initial)
        if self.config.lambda_reg < 0:
            raise ValueError("lambda_reg cannot be negative")

    def forward(self, rows: Tensor, cols: Tensor, counts: Tensor) -> Tensor:
        """Return mean weighted GloVe loss plus one ontology penalty."""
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
        weights = torch.clamp((counts / self.config.x_max) ** self.config.alpha, max=1.0)
        glove = (weights * (prediction - torch.log(counts)).square()).mean()
        if self.initial is None or self.config.regularization == "none":
            return glove
        if self.config.lambda_reg == 0:
            return glove
        if self.config.regularization_scope == "batch":
            indices = torch.cat((rows, cols))
            vectors = (self.target(indices) + self.context(indices)) / 2
            reference = self.initial[indices]
        elif self.config.regularization_scope == "full":
            vectors = self.embeddings()
            reference = self.initial
        else:
            raise ValueError("Unknown regularization scope")
        if self.config.regularization == "cosine":
            penalty = (1 - nn.functional.cosine_similarity(vectors, reference, dim=-1)).sum()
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
    """
    r = torch.as_tensor(np.asarray(rows), dtype=torch.long)
    c = torch.as_tensor(np.asarray(cols), dtype=torch.long)
    x = torch.as_tensor(np.asarray(counts), dtype=torch.float32)
    if not (r.ndim == c.ndim == x.ndim == 1 and len(r) == len(c) == len(x)):
        raise ValueError("rows, cols, counts must be equally sized 1D arrays")
    if len(x) == 0 or torch.any(x <= 0) or not torch.isfinite(x).all():
        raise ValueError("Provide finite, positive co-occurrence counts")
    if r.min() < 0 or c.min() < 0 or r.max() >= model.target.num_embeddings or c.max() >= model.target.num_embeddings:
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
