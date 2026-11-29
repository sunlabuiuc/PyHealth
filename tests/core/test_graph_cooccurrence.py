"""Counts preselected patient concepts without a task or hierarchy."""

from functools import partial

import pytest
import torch

from pyhealth.graph.cooccurrence import build_cooccurrence


def test_patient_counts_keep_axis_order_and_isolated_concepts():
    matrix = build_cooccurrence(
        iter([{"A", "B"}, {"A"}, set()]), concept_ids=("B", "Z", "A")
    )

    assert matrix.to_dense().tolist() == [[1, 0, 1], [0, 0, 0], [1, 0, 2]]
    assert matrix.layout == torch.sparse_coo
    assert matrix.dtype == torch.int64
    assert matrix.device.type == "cpu"
    assert matrix.is_coalesced()


@pytest.mark.parametrize("concept_ids", [(), ("B", "Z", "A")])
def test_empty_cohort_keeps_the_axis_shape(concept_ids):
    matrix = build_cooccurrence(iter(()), concept_ids=concept_ids)

    assert matrix.shape == (len(concept_ids), len(concept_ids))
    assert matrix._nnz() == 0


def test_rejects_concept_absent_from_axes():
    with pytest.raises(ValueError, match="is not part of concept_ids"):
        build_cooccurrence([{"unknown"}], concept_ids=("A",))


@pytest.mark.parametrize(
    "device",
    [
        torch.device("cpu"),
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("patients", [({"A", "B"}, {"A"}, set()), ()])
def test_configured_builder_places_counts_and_passes_cohort_size(device, patients):
    calls = []

    def normalize(counts, patient_count):
        assert counts.device == torch.device(device)
        assert counts.is_coalesced()
        assert counts.dtype == torch.int64
        calls.append(patient_count)
        return counts.to(torch.float64) / max(patient_count, 1)

    builder = partial(build_cooccurrence, device=device, transform=normalize)
    matrix = builder(iter(patients), concept_ids=("B", "Z", "A"))
    expected = build_cooccurrence(iter(patients), concept_ids=("B", "Z", "A"))

    assert calls == [len(patients)]
    assert matrix.device == torch.device(device)
    assert matrix.layout == torch.sparse_coo
    torch.testing.assert_close(
        matrix.to_dense().cpu(),
        expected.to_dense() / max(len(patients), 1),
        check_dtype=False,
    )


@pytest.mark.parametrize("include_diagonal", [True, False])
def test_diagonal_selection_precedes_transform_and_consumes_generator_once(
    include_diagonal,
):
    visits = []
    calls = []

    def patients():
        for concepts in ({"A", "B"}, {"A"}, set()):
            visits.append(concepts)
            yield concepts

    def transform(counts, patient_count):
        calls.append(patient_count)
        expected = (
            [[1, 0, 1], [0, 0, 0], [1, 0, 2]]
            if include_diagonal
            else [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
        )
        assert counts.to_dense().tolist() == expected
        assert counts.is_coalesced()
        assert counts.dtype == torch.int64
        return counts.to(torch.float64)

    matrix = build_cooccurrence(
        patients(),
        concept_ids=["B", "Z", "A"],
        include_diagonal=include_diagonal,
        transform=transform,
    )
    assert calls == [3]
    assert len(visits) == 3
    assert matrix.dtype == torch.float64


@pytest.mark.parametrize("include_diagonal", [True, False])
@pytest.mark.parametrize("axes, patients", [((), []), ((), [set()]), (("A",), [])])
def test_empty_counts_with_either_diagonal_policy(include_diagonal, axes, patients):
    matrix = build_cooccurrence(
        iter(patients),
        concept_ids=axes,
        include_diagonal=include_diagonal,
    )
    assert matrix.shape == (len(axes), len(axes))
    assert matrix._nnz() == 0
    assert matrix.is_coalesced()


def test_singleton_keeps_zero_row_without_diagonal():
    matrix = build_cooccurrence([{"A"}], concept_ids=["A"], include_diagonal=False)
    assert matrix.shape == (1, 1)
    assert matrix._nnz() == 0


@pytest.mark.parametrize("value", [None, 0, 1, "False"])
def test_rejects_non_boolean_diagonal(value):
    with pytest.raises(TypeError, match="include_diagonal must be a bool"):
        build_cooccurrence([], concept_ids=[], include_diagonal=value)


@pytest.mark.parametrize(
    "axes, error",
    [
        ("A", TypeError),
        (b"A", TypeError),
        ([1], TypeError),
        ([""], ValueError),
        (["A", "A"], ValueError),
    ],
)
def test_rejects_invalid_axes(axes, error):
    with pytest.raises(error, match="concept_ids"):
        build_cooccurrence([], concept_ids=axes)
