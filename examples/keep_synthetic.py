"""Synthetic GloVe vs KEEP training, plus a clinical count-result adapter.

The history examples reuse ``fit_cooccurrence`` with synthetic reference vectors.
These vectors exercise concept alignment; they do not validate ontology learning.

Run ``python -m examples.keep_synthetic`` to execute the comparison through
``main()``. Importing this module exposes the helpers without starting training.

Direct consumers of the training adapter:

- ``examples/_keep_mimic_example.py``
- ``tests/core/test_keep_preprocessing_training.py``
- ``tests/core/test_keep_mimic_examples.py``
"""

import numpy as np

from pyhealth.models.keep import KEEP, KEEPConfig, fit_keep


def prepare_cooccurrence(result, reference_by_code, *, embedding_dim=8):
    """Derive off-diagonal training triplets without changing raw counts or axes.

    ``reference_by_code`` may include graph-only nodes. Missing concept vectors
    become zero rows, the trainer's convention for unmatched ontology references.
    """
    raw = result.matrix.coalesce()
    rows, cols = raw.indices()
    selected = (raw.values() > 0) & (rows != cols)
    initial = np.zeros((len(result.concept_ids), embedding_dim), dtype=np.float32)
    for index, code in enumerate(result.concept_ids):
        if code in reference_by_code:
            vector = np.asarray(reference_by_code[code], dtype=np.float32)
            if vector.shape != (embedding_dim,):
                raise ValueError(f"Reference vector for {code!r} has the wrong shape")
            initial[index] = vector
    return (
        rows[selected].cpu().numpy(),
        cols[selected].cpu().numpy(),
        raw.values()[selected].cpu().numpy().astype(np.float64),
        initial,
    )


def fit_cooccurrence(result, reference_by_code, *, embedding_dim=8, epochs=2):
    """Train with the full retained vocabulary and export vectors by concept ID.

    Returns ``(model, losses, vectors_by_code)``, or None if no training pairs
    exist. Raw matrices containing only prevalence diagonals are valid inputs
    to preprocessing, but the trainer requires positive off-diagonal pairs.
    """
    rows, cols, counts, initial = prepare_cooccurrence(
        result, reference_by_code, embedding_dim=embedding_dim
    )
    if counts.size == 0:
        print("Training unavailable: no positive off-diagonal pairs.")
        return None
    model = KEEP(
        len(result.concept_ids),
        KEEPConfig(embedding_dim=embedding_dim, epochs=epochs),
        initial,
    )
    losses = fit_keep(model, rows, cols, counts, device="cpu")
    vectors = model.export_embeddings()
    vectors_by_code = dict(zip(result.concept_ids, vectors, strict=True))
    print("KEEP final loss:", round(losses[-1], 5), "shape:", vectors.shape)
    print("Export order:", tuple(vectors_by_code))
    return model, losses, vectors_by_code


def main():
    """Run the original small GloVe/KEEP comparison without clinical readers."""
    rows = np.array([0, 0, 1, 1, 2, 2])
    cols = np.array([1, 2, 0, 2, 0, 1])
    counts = np.array([10, 2, 10, 5, 2, 5], dtype=float)
    initial = np.random.default_rng(42).normal(size=(3, 8)).astype("float32")
    for method in ("none", "cosine", "l2"):
        config = KEEPConfig(embedding_dim=8, epochs=10, regularization=method)
        model = KEEP(3, config, initial if method != "none" else None)
        history = fit_keep(model, rows, cols, counts)
        print(
            method, "final loss:", round(history[-1], 5),
            "shape:", model.export_embeddings().shape,
        )


if __name__ == "__main__":
    main()
