"""Synthetic MIMIC example entry points through KEEP training or its skip path."""

import numpy as np
import pytest

from examples import (
    _keep_mimic_example,
    mimic3_keep_cooccurrence_matrix,
    mimic4_keep_cooccurrence_matrix,
)
from examples.keep_synthetic import fit_cooccurrence


@pytest.fixture
def training_results(monkeypatch):
    """Record real adapter outputs while exercising each public entry point."""
    results = []

    def record_training(*args, **kwargs):
        result = fit_cooccurrence(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(_keep_mimic_example, "fit_cooccurrence", record_training)
    return results


def test_mimic4_train_entrypoint_exports_finite_embeddings(training_results, capsys):
    result = mimic4_keep_cooccurrence_matrix.main(["--train"])

    assert len(training_results) == 1
    model, losses, vectors = training_results[0]
    assert len(losses) == 2
    assert np.isfinite(losses).all()
    assert tuple(vectors) == result.concept_ids
    assert model.export_embeddings().shape[0] == len(result.concept_ids)
    assert all(np.isfinite(vector).all() for vector in vectors.values())
    assert "KEEP final loss:" in capsys.readouterr().out


def test_mimic3_train_entrypoint_reports_no_training_pairs(training_results, capsys):
    mimic3_keep_cooccurrence_matrix.main(["--train"])

    assert training_results == [None]
    output = capsys.readouterr().out
    assert "Training unavailable: no positive off-diagonal pairs." in output
    assert "KEEP final loss:" not in output
