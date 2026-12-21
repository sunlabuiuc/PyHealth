"""Counts preselected group concepts without a task or hierarchy."""

from functools import partial

import pytest
import torch

from pyhealth.graph.cooccurrence import build_cooccurrence


def test_group_counts_keep_axis_order_and_isolated_concepts():
    matrix = build_cooccurrence(
        iter([{"A", "B"}, {"A"}, set()]), concept_ids=("B", "Z", "A")
    )

    assert matrix.to_dense().tolist() == [[1, 0, 1], [0, 0, 0], [1, 0, 2]]
    assert matrix.layout == torch.sparse_coo
    assert matrix.dtype == torch.int64
    assert matrix.device.type == "cpu"
    assert matrix.is_coalesced()


@pytest.mark.parametrize("concept_ids", [(), ("B", "Z", "A")])
@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
def test_empty_cohort_keeps_the_axis_shape(concept_ids, count_mode, layout):
    matrix = build_cooccurrence(
        iter(()), concept_ids=concept_ids, count_mode=count_mode, layout=layout
    )

    assert matrix.shape == (len(concept_ids), len(concept_ids))
    assert matrix.to_dense().count_nonzero() == 0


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
@pytest.mark.parametrize("groups", [({"A", "B"}, {"A"}, set()), ()])
@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
def test_configured_builder_places_counts_and_passes_cohort_size(
    device,
    groups,
    count_mode,
    layout,
):
    calls = []

    def normalize(counts, group_count):
        assert counts.device == torch.device(device)
        assert counts.layout == layout
        if layout == torch.sparse_coo:
            assert counts.is_coalesced()
        assert counts.dtype == torch.int64
        calls.append(group_count)
        return counts.to(torch.float64) / max(group_count, 1)

    builder = partial(
        build_cooccurrence,
        device=device,
        transform=normalize,
        count_mode=count_mode,
        layout=layout,
    )
    matrix = builder(iter(groups), concept_ids=("B", "Z", "A"))
    expected = build_cooccurrence(iter(groups), concept_ids=("B", "Z", "A"))

    assert calls == [len(groups)]
    assert matrix.device == torch.device(device)
    assert matrix.layout == layout
    torch.testing.assert_close(
        matrix.to_dense().cpu(),
        expected.to_dense() / max(len(groups), 1),
        check_dtype=False,
    )


@pytest.mark.parametrize("include_diagonal", [True, False])
def test_diagonal_selection_precedes_transform_and_consumes_generator_once(
    include_diagonal,
):
    visits = []
    calls = []

    def groups():
        for concepts in ({"A", "B"}, {"A"}, set()):
            visits.append(concepts)
            yield concepts

    def transform(counts, group_count):
        calls.append(group_count)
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
        groups(),
        concept_ids=["B", "Z", "A"],
        include_diagonal=include_diagonal,
        transform=transform,
    )
    assert calls == [3]
    assert len(visits) == 3
    assert matrix.dtype == torch.float64


@pytest.mark.parametrize("include_diagonal", [True, False])
@pytest.mark.parametrize("axes, groups", [((), []), ((), [set()]), (("A",), [])])
def test_empty_counts_with_either_diagonal_policy(include_diagonal, axes, groups):
    matrix = build_cooccurrence(
        iter(groups),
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
        ({"A", "B"}, TypeError),
        (frozenset({"A"}), TypeError),
        ({"A": 1, "B": 0}, TypeError),
        ([1], TypeError),
        ([""], ValueError),
        (["A", "A"], ValueError),
    ],
)
def test_rejects_invalid_axes(axes, error):
    with pytest.raises(error, match="concept_ids"):
        build_cooccurrence([], concept_ids=axes)


@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
@pytest.mark.parametrize("include_diagonal", [True, False])
@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
def test_counts_match_independent_incidence_matrix(
    count_mode, include_diagonal, layout
):
    axes = ["B", "Z", "A", "C"]
    groups = [["A", "A", "B"], ["A", "C", "C"], []]
    frequencies = torch.tensor([[1, 0, 2, 0], [0, 0, 1, 2], [0, 0, 0, 0]])
    if count_mode == "binary":
        groups = [set(codes) for codes in groups]
        frequencies = (frequencies > 0).to(torch.int64)
    expected = frequencies.T @ frequencies
    if not include_diagonal:
        expected.fill_diagonal_(0)
    matrix = build_cooccurrence(
        (iter(codes) for codes in groups),
        concept_ids=axes,
        count_mode=count_mode,
        include_diagonal=include_diagonal,
        layout=layout,
    )
    torch.testing.assert_close(matrix.to_dense(), expected)
    if layout == torch.sparse_coo:
        assert matrix.is_coalesced()
    assert matrix.dtype == torch.int64


@pytest.mark.parametrize("include_diagonal", [True, False])
@pytest.mark.parametrize("explicit_mode", [True, False])
@pytest.mark.parametrize("container", [list, tuple, iter])
@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
def test_binary_mode_rejects_repetitions(
    container,
    explicit_mode,
    include_diagonal,
    layout,
):
    calls = []
    options = {"count_mode": "binary"} if explicit_mode else {}
    with pytest.raises(ValueError, match=r"entry 2 repeats concept 'A'.*unique"):
        build_cooccurrence(
            [set(), container(["A", "A", "B"])],
            concept_ids=["A", "B"],
            include_diagonal=include_diagonal,
            transform=lambda counts, size: calls.append(size),
            layout=layout,
            **options,
        )
    assert calls == []


@pytest.mark.parametrize("container", [set, frozenset, list, tuple, iter])
@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
def test_unique_concept_iterables_have_identical_counts(container, count_mode):
    matrix = build_cooccurrence(
        [container(["A", "B"]), container(["A"])],
        concept_ids=["B", "A"],
        count_mode=count_mode,
    )
    assert matrix.to_dense().tolist() == [[1, 1], [1, 2]]


@pytest.mark.parametrize("include_diagonal", [True, False])
def test_occurrence_singletons_use_squared_frequencies_per_group(include_diagonal):
    matrix = build_cooccurrence(
        [["A", "A"], ["A", "A"]],
        concept_ids=["A"],
        count_mode="occurrence",
        include_diagonal=include_diagonal,
    )
    assert matrix.to_dense().tolist() == ([[8]] if include_diagonal else [[0]])


@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
@pytest.mark.parametrize("include_diagonal", [True, False])
@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
def test_modes_preserve_single_pass_inputs_and_transform_order(
    count_mode,
    include_diagonal,
    layout,
):
    visits = []
    calls = []
    groups = [["A", "B"], ["A"], []]
    if count_mode == "occurrence":
        groups[0].append("A")
    expected = (
        torch.tensor([[5, 2], [2, 1]])
        if count_mode == "occurrence"
        else torch.tensor([[2, 1], [1, 1]])
    )
    if not include_diagonal:
        expected.fill_diagonal_(0)

    def cohort():
        for codes in groups:
            visits.append(1)
            yield iter(codes)

    def transform(counts, size):
        assert counts.layout == layout
        calls.append(size)
        torch.testing.assert_close(counts.to_dense(), expected)
        return counts.to(torch.float64) / size

    result = build_cooccurrence(
        cohort(),
        concept_ids=["A", "B"],
        count_mode=count_mode,
        include_diagonal=include_diagonal,
        layout=layout,
        transform=transform,
    )
    assert visits == [1, 1, 1] and calls == [3]
    torch.testing.assert_close(result.to_dense(), expected.to(torch.float64) / 3)


@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
@pytest.mark.parametrize("groups", ["", b"", {}, {"id": ["A"]}, {("A",): ["B"]}])
def test_rejects_ambiguous_outer_groups(groups, layout):
    with pytest.raises(TypeError, match="iterable of groups"):
        build_cooccurrence(groups, concept_ids=["A", "B"], layout=layout)


@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
@pytest.mark.parametrize("group", ["A", b"A", {"A": 2}, None, 1])
def test_rejects_ambiguous_or_non_iterable_group_inputs(count_mode, group):
    with pytest.raises(TypeError, match="entry 1 must be an iterable"):
        build_cooccurrence([group], concept_ids=["A"], count_mode=count_mode)


@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
@pytest.mark.parametrize("code", [None, 1, []])
@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
def test_rejects_non_string_group_concepts(count_mode, code, layout):
    message = f"group entry 3.*concepts must be strings.*{type(code).__name__}"
    with pytest.raises(TypeError, match=message):
        build_cooccurrence(
            iter([["A"], [], [code]]),
            concept_ids=["A"],
            count_mode=count_mode,
            layout=layout,
        )


@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
def test_axis_and_unknown_concept_validation_apply_to_both_modes(count_mode):
    visits = []

    def cohort():
        visits.append(1)
        yield {"A"}

    with pytest.raises(ValueError, match="unique, nonempty IDs"):
        build_cooccurrence(cohort(), concept_ids=["A", "A"], count_mode=count_mode)
    assert visits == []
    message = "group entry 2.*'unknown' is not part of concept_ids"
    with pytest.raises(ValueError, match=message):
        build_cooccurrence([[], ["unknown"]], concept_ids=["A"], count_mode=count_mode)


@pytest.mark.parametrize("value", ["frequency", "Binary", "", None, 1, []])
def test_rejects_invalid_count_mode_before_consuming_groups(value):
    visits = []

    def cohort():
        visits.append(1)
        yield {"A"}

    with pytest.raises(ValueError, match="count_mode must be"):
        build_cooccurrence(cohort(), concept_ids=["A"], count_mode=value)
    assert visits == []


@pytest.mark.parametrize("layout", [torch.sparse_coo, torch.strided])
def test_invalid_transform_preserves_single_pass_groups(layout):
    groups = iter([["A"]])
    with pytest.raises(TypeError, match="transform must be callable"):
        build_cooccurrence(groups, concept_ids=["A"], layout=layout, transform=False)
    assert next(groups) == ["A"]


@pytest.mark.parametrize("value", [None, "dense", torch.sparse_csr, torch.sparse_csc])
def test_rejects_invalid_layout_before_consuming_groups(value):
    def groups():
        raise AssertionError("invalid layout must fail before reading input")
        yield set()

    with pytest.raises(ValueError, match="layout must be"):
        build_cooccurrence(groups(), concept_ids=[], layout=value)


@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
def test_dense_accumulation_keeps_cpu_contract_with_another_default_device(count_mode):
    groups = [["A", "B"], [], ["A"]]
    if count_mode == "occurrence":
        groups[0].append("A")
    with torch.device("meta"):
        counts = build_cooccurrence(
            groups,
            concept_ids=["A", "B"],
            count_mode=count_mode,
            layout=torch.strided,
            device="cpu",
        )
    assert counts.device.type == "cpu"
    assert counts.dtype == torch.int64
    assert counts.tolist() == (
        [[5, 2], [2, 1]] if count_mode == "occurrence" else [[2, 1], [1, 1]]
    )


@pytest.mark.parametrize("count_mode", ["binary", "occurrence"])
def test_dense_path_does_not_enumerate_sparse_pairs(count_mode, monkeypatch):
    import pyhealth.graph.cooccurrence as module

    def unexpected_pairs(*args):
        raise AssertionError("dense counting must not enumerate Python pairs")

    monkeypatch.setattr(module, "combinations", unexpected_pairs)
    monkeypatch.setattr(module, "combinations_with_replacement", unexpected_pairs)
    groups = [["A", "B"], ["A"]]
    if count_mode == "occurrence":
        groups[0].append("A")
    counts = build_cooccurrence(
        (iter(codes) for codes in groups),
        concept_ids=["B", "Z", "A"],
        count_mode=count_mode,
        layout=torch.strided,
        include_diagonal=False,
    )
    pair_count = 2 if count_mode == "occurrence" else 1
    assert counts.tolist() == [[0, 0, pair_count], [0, 0, 0], [pair_count, 0, 0]]
