# Author: lee-leonardo (NetID: ll37)
# Description: Binary or frequency-product co-occurrence within input groups.

"""Binary or frequency-product co-occurrence within input groups."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from itertools import combinations, combinations_with_replacement
from typing import Literal

import torch

CountMode = Literal["binary", "occurrence"]


def _group_frequencies(
    concepts: Iterable[str],
    axis_index: dict[str, int],
    count_mode: CountMode,
    group_number: int,
) -> list[tuple[int, int]]:
    """Validate one group's input and resolve per-axis frequencies."""
    if isinstance(concepts, (str, bytes, Mapping)):
        raise TypeError(
            f"group entry {group_number} must be an iterable of "
            "concept IDs, not a string, bytes or mapping"
        )
    try:
        codes = iter(concepts)
    except TypeError:
        raise TypeError(
            f"group entry {group_number} must be an iterable "
            "of concept IDs"
        ) from None
    frequencies: dict[int, int] = {}
    for code in codes:
        if not isinstance(code, str):
            raise TypeError(
                f"group entry {group_number}: concepts must be strings, "
                f"got {type(code).__name__}"
            )
        try:
            position = axis_index[code]
        except KeyError:
            raise ValueError(
                f"group entry {group_number}: concept {code!r} is not part of concept_ids"
            ) from None
        if count_mode == "binary" and position in frequencies:
            raise ValueError(
                f"group entry {group_number} repeats concept {code!r}; "
                "binary mode requires unique concepts. Pass set(codes) or "
                "select count_mode='occurrence'"
            )
        frequencies[position] = frequencies.get(position, 0) + 1
    return sorted(frequencies.items())


def _dense_counts(
    groups: Iterable[Iterable[str]],
    axis_index: dict[str, int],
    count_mode: CountMode,
    include_diagonal: bool,
) -> tuple[torch.Tensor, int]:
    """Accumulate dense CPU counts with vectorized PyTorch updates per group."""
    counts = torch.zeros(
        (len(axis_index), len(axis_index)), dtype=torch.int64, device="cpu"
    )
    group_count = 0
    for group_count, concepts in enumerate(groups, start=1):
        frequencies = _group_frequencies(
            concepts, axis_index, count_mode, group_count
        )
        if not frequencies:
            continue
        indices = torch.tensor(
            [i for i, _ in frequencies], dtype=torch.int64, device="cpu"
        )
        if count_mode == "binary":
            counts[indices[:, None], indices[None, :]] += 1
        else:
            values = torch.tensor(
                [n for _, n in frequencies], dtype=torch.int64, device="cpu"
            )
            counts[indices[:, None], indices[None, :]] += torch.outer(values, values)
    if not include_diagonal:
        counts.fill_diagonal_(0)
    return counts, group_count


def build_cooccurrence(
    patient_concepts: Iterable[Iterable[str]],
    *,
    concept_ids: Sequence[str],
    count_mode: CountMode = "binary",
    include_diagonal: bool = True,
    layout: torch.layout = torch.sparse_coo,
    device: str | torch.device = "cpu",
    transform: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Count concept pairs within groups in the supplied axis order.

    Each input iterable represents one group and may be empty.
    See ``count_mode`` in Args for binary presence, frequency products and
    repeated-code handling. Both modes are symmetric.
    Set ``include_diagonal=False`` to exclude all
    same-concept entries before applying the optional transform.
    The default output is a coalesced int64 COO tensor with both axes of
    length ``len(concept_ids)``. All axis IDs must be unique and nonempty.
    Duplicate axis IDs and group concepts outside the axes are rejected.

    Args:
        patient_concepts: Single-pass iterable of concept iterables, one per
            group. Sets, lists, tuples and generators are supported. Each
            entry is a separate group, even when entries are identical.
            For mappings from IDs to groups, pass ``mapping.values()``. The
            parameter name is historical; groups need not represent patients.
        concept_ids: Ordered labels shared by both axes. Pass an explicit
            sequence of labels instead of a set or mapping.
        count_mode: ``"binary"`` (default) counts group presence and requires
            unique codes per group; repeated codes raise ValueError. Unique-code
            lists are accepted. In binary mode, explicitly use ``set(codes)``
            to discard repetitions when presence is intended. The diagonal
            counts groups containing each concept. ``"occurrence"`` accepts
            repeated codes and sums per-group frequency outer products: a group with
            vector x contributes x x^T, including squared frequencies on the
            diagonal rather than prevalence.
        include_diagonal: Whether to retain same-concept counts on the diagonal.
            Defaults to True. False keeps the same axes with a zero diagonal.
        layout: ``torch.sparse_coo`` (default) uses sparse pair accumulation.
            ``torch.strided`` uses vectorized PyTorch updates to a dense CPU
            int64 matrix, avoiding Python loops over individual pairs. It
            allocates a full vocabulary-by-vocabulary matrix. Both return a
            PyTorch tensor; counting semantics and axis order are identical.
        device: PyTorch device for the output tensor, such as ``"cuda:0"``.
            Defaults to CPU. Pair counting runs on the CPU.
        transform: Optional callable invoked once with the count tensor and
            the total number of groups, including groups with no concepts.
            It receives the requested layout on the requested device, after
            diagonal selection. It returns a tensor with the same shape and
            axis order. Existing COO transforms remain valid with the default
            layout; dense output requires a transform accepting dense tensors.

    Raises:
        TypeError: If a supplied transform is not callable, input entries
            have invalid types, or axis IDs or group
            concepts are not strings (including unmatched non-string codes).
        ValueError: If a mode or axis is invalid, a group concept is outside
            the axes, or a group repeats a concept in binary mode.

    Example:
        >>> from pyhealth.graph.cooccurrence import build_cooccurrence
        >>> matrix = build_cooccurrence(
        ...     [{"A", "B"}, {"A"}, set()], concept_ids=["B", "Z", "A"]
        ... )
        >>> matrix.to_dense().tolist()
        [[1, 0, 1], [0, 0, 0], [1, 0, 2]]
        >>> build_cooccurrence(
        ...     [["A", "A", "B"]], concept_ids=["A", "B"],
        ...     count_mode="occurrence",
        ... ).to_dense().tolist()
        [[4, 2], [2, 1]]
        >>> import torch
        >>> build_cooccurrence(
        ...     [{"A", "B"}, {"A"}], concept_ids=["A", "B"],
        ...     layout=torch.strided,
        ... ).tolist()
        [[2, 1], [1, 1]]
    """
    if count_mode not in ("binary", "occurrence"):
        raise ValueError("count_mode must be 'binary' or 'occurrence'")
    if not isinstance(include_diagonal, bool):
        raise TypeError("include_diagonal must be a bool")
    if layout not in (torch.sparse_coo, torch.strided):
        raise ValueError("layout must be torch.sparse_coo or torch.strided")
    if transform is not None and not callable(transform):
        raise TypeError("transform must be callable or None")
    if isinstance(patient_concepts, (str, bytes, Mapping)):
        raise TypeError(
            "expected an iterable of groups, not a string, bytes or mapping"
        )
    if isinstance(concept_ids, (str, bytes, AbstractSet, Mapping)):
        raise TypeError("concept_ids must be an ordered sequence of strings")
    axis_index: dict[str, int] = {}
    for position, code in enumerate(concept_ids):
        if not isinstance(code, str):
            raise TypeError("concept_ids must contain strings")
        if not code or code in axis_index:
            raise ValueError("concept_ids must contain unique, nonempty IDs")
        axis_index[code] = position

    # Preserve the published keyword while keeping internal grouping generic.
    groups = patient_concepts
    if layout == torch.strided:
        matrix, group_count = _dense_counts(
            groups, axis_index, count_mode, include_diagonal
        )
        matrix = matrix.to(device=device)
        if transform is not None:
            return transform(matrix, group_count)
        return matrix

    pair_iterator = combinations_with_replacement if include_diagonal else combinations
    entries: Counter[tuple[int, int]] = Counter()
    group_count = 0
    for group_count, concepts in enumerate(groups, start=1):
        frequencies = _group_frequencies(
            concepts, axis_index, count_mode, group_count
        )
        for (row, row_count), (column, column_count) in pair_iterator(frequencies, 2):
            count = row_count * column_count
            entries[row, column] += count
            if row != column:
                entries[column, row] += count

    indices = torch.tensor(list(entries), dtype=torch.int64, device=device)
    indices = indices.reshape(-1, 2).T.contiguous()
    values = torch.tensor(list(entries.values()), dtype=torch.int64, device=device)
    size = len(axis_index)
    matrix = torch.sparse_coo_tensor(
        indices, values, (size, size), device=device
    ).coalesce()
    if transform is not None:
        return transform(matrix, group_count)
    return matrix
