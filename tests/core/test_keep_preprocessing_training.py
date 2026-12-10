"""Hand-derived raw count, trainer-coordinate and empty-input integration checks."""

import numpy as np
import pytest
import torch

from examples.keep_synthetic import fit_cooccurrence, prepare_cooccurrence
from pyhealth.tasks import build_keep_cooccurrence
from tests.core.keep_test_utils import make_mapper, make_patient, make_processor


def _result(patients):
    return build_keep_cooccurrence(
        patients, rollup=make_processor(), icd_mapper=make_mapper(),
        concept_ids=("11", "12", "10"),
    )


def _paired_result():
    # K1 maps through two paths to A, and to B. Two distinct diagnoses give
    # one patient pair. Two additional A diagnoses give prevalence A=2, B=1.
    return _result([
        make_patient("paired", [
            {"dx": "1", "source": "ICD10CM:K1"},
            {"dx": "2", "concept": "802"},
        ]),
        make_patient("only-a", [
            {"dx": "3", "concept": "801"},
            {"dx": "4", "concept": "801"},
        ]),
    ])


def test_training_view_keeps_count_one_pairs_axes_and_reference_identity():
    result = _paired_result()
    raw = result.matrix.to_dense().clone()
    references = {"1": [99, 99], "10": [1, 3], "801": [88, 88], "11": [2, 4]}
    rows, cols, counts, initial = prepare_cooccurrence(
        result, references, embedding_dim=2
    )
    decoded = {
        (result.concept_ids[row], result.concept_ids[col]): count
        for row, col, count in zip(rows, cols, counts, strict=True)
    }
    assert decoded == {("11", "10"): 1, ("10", "11"): 1}
    assert initial.tolist() == [[2, 4], [0, 0], [1, 3]]
    assert result.concept_ids == ("11", "12", "10")
    assert raw.tolist() == [[1, 0, 1], [0, 0, 0], [1, 0, 2]]
    assert torch.equal(result.matrix.to_dense(), raw)
    assert result.matrix.dtype == torch.int64
    # Graph-only nodes need not occupy any matrix coordinate.
    graph = make_processor().knowledge_graph
    matrix_to_graph = [graph.entity2id[code] for code in result.concept_ids]
    assert len(set(matrix_to_graph)) == 3
    assert "1" not in result.concept_ids
    assert "801" not in result.concept_ids


def test_cpu_training_exports_complete_vocabulary_in_matrix_order():
    result = _paired_result()
    model, losses, vectors = fit_cooccurrence(
        result, {"10": [1, 3], "11": [2, 4]}, embedding_dim=2, epochs=2
    )
    assert len(losses) == 2
    assert np.isfinite(losses).all()
    assert tuple(vectors) == ("11", "12", "10")
    assert model.export_embeddings().shape == (3, 2)
    assert model.ontology_mask.tolist() == [True, False, True]
    for index, code in enumerate(result.concept_ids):
        np.testing.assert_array_equal(vectors[code], model.export_embeddings()[index])
        assert np.isfinite(vectors[code]).all()
    assert result.matrix.to_dense().tolist() == [[1, 0, 1], [0, 0, 0], [1, 0, 2]]


def test_training_view_rejects_wrong_shape_reference_vector():
    result = _paired_result()
    with pytest.raises(ValueError, match="Reference vector for '10' has the wrong shape"):
        prepare_cooccurrence(result, {"10": [1, 2, 3]}, embedding_dim=2)


@pytest.mark.parametrize("with_prevalence", [False, True])
def test_valid_raw_matrix_without_training_pairs_skips_fit(
    with_prevalence, monkeypatch, capsys
):
    patients = [] if not with_prevalence else [make_patient("only-a", [
        {"dx": "1", "concept": "801"}, {"dx": "2", "concept": "801"},
    ])]
    result = _result(patients)
    raw = result.matrix.to_dense().clone()

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("fit_keep must not receive an empty training view")

    monkeypatch.setattr("examples.keep_synthetic.fit_keep", unexpected_fit)
    assert fit_cooccurrence(result, {}, embedding_dim=2) is None
    assert "Training unavailable" in capsys.readouterr().out
    assert torch.equal(result.matrix.to_dense(), raw)
    assert raw.diagonal().sum().item() == int(with_prevalence)
    assert result.concept_ids == ("11", "12", "10")
