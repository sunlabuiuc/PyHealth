"""Small synthetic GloVe vs KEEP demonstration; no clinical data needed."""
import numpy as np
from pyhealth.models.keep import KEEP, KEEPConfig, fit_keep

rows = np.array([0, 0, 1, 1, 2, 2])
cols = np.array([1, 2, 0, 2, 0, 1])
counts = np.array([10, 2, 10, 5, 2, 5], dtype=float)
initial = np.random.default_rng(42).normal(size=(3, 8)).astype("float32")
for method in ("none", "cosine", "l2"):
    config = KEEPConfig(embedding_dim=8, epochs=10, regularization=method)
    model = KEEP(3, config, initial if method != "none" else None)
    history = fit_keep(model, rows, cols, counts)
    print(method, "final loss:", round(history[-1], 5), "shape:", model.export_embeddings().shape)
