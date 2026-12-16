"""Stratified splitting for Hugging Face ``datasets`` objects.

This module mirrors the function-style API of :mod:`pyhealth.datasets.splitter`
(``split_by_*`` free functions, ratio validation, seeded ``numpy`` RNG) but
operates on Hugging Face :class:`datasets.Dataset` objects instead of
``SampleDataset`` views, and returns a :class:`datasets.DatasetDict` with
named splits (the HF-native analogue of ``dataset.subset`` views).

Split names are configured through the ``ratios`` mapping keys (e.g.
``{"train": 0.8, "validate": 0.1, "test": 0.1}``); a plain sequence of
fractions is accepted for brevity and receives the length-matched names
from :data:`SEQUENCE_SPLIT_NAMES` — 2 values become ``("train", "test")``,
3 become ``("train", "val", "test")`` and 4 add ``"cal"``.

``split_by_label`` stratifies single-label datasets on one label column
(``label_key``). ``split_by_multilabel`` stratifies datasets whose label
column holds a *list* of labels per row, with optional rebalancing of
labels that are missing from a preferred split.

The design follows the split-key containers of
``zensols.deeplearn`` (``StratifiedStashSplitKeyContainer`` and
``MultiLabelStratifierSplitKeyContainer``), exposing their configuration as
plain parameters rather than class fields.

Requires the optional Hugging Face ``datasets`` package
(``pip install datasets``).
"""

from __future__ import annotations

import logging
import math
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from .splitter import _validate_ratios

if TYPE_CHECKING:  # pragma: no cover - typing only
    import datasets

__all__ = [
    "split_by_label",
    "split_by_multilabel",
]

logger = logging.getLogger(__name__)

DEFAULT_SPLIT_NAMES = ("train", "val", "test", "cal")
"""Default split names for sequence-style ``ratios`` (4-split layout)."""

SEQUENCE_SPLIT_NAMES = {
    2: ("train", "test"),
    3: ("train", "val", "test"),
    4: DEFAULT_SPLIT_NAMES,
}
"""Default split names keyed by the length of a sequence-style ``ratios``."""

DEFAULT_RATIOS: OrderedDict[str, float] = OrderedDict(
    [("train", 0.8), ("val", 0.1), ("test", 0.1)]
)
"""Default train / val / test split proportions."""


def _require_datasets():
    """Import ``datasets`` lazily with an actionable error message."""
    try:
        import datasets
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "pyhealth.datasets.hf_splitter requires the Hugging Face "
            "`datasets` package; install it with `pip install datasets`."
        ) from exc
    return datasets


def _validate_distribution(
    ratios: Mapping[str, float] | Sequence[float] | None,
) -> OrderedDict[str, float]:
    """Validate ``ratios`` and return an ordered ``{split_name: fraction}``.

    Accepts a mapping of split names to fractions (names must be non-empty
    strings) or a list/tuple/1-D array of fractions that receives the
    length-matched :data:`SEQUENCE_SPLIT_NAMES`. Fraction validation is
    delegated to
    :func:`pyhealth.datasets.splitter._validate_ratios` (real numbers in
    [0, 1], sum 1.0 within 1e-6). Between 2 and 4 splits are allowed.
    """
    if ratios is None:
        return OrderedDict(DEFAULT_RATIOS)
    if isinstance(ratios, Mapping):
        names = list(ratios.keys())
        for name in names:
            if not isinstance(name, str) or not name:
                raise TypeError("ratios keys must be non-empty split names")
        values = list(ratios.values())
        _validate_ratios(values, expected_length=len(values))
        dist: OrderedDict[str, float] = OrderedDict(ratios)
    else:
        values = list(ratios)
        _validate_ratios(values, expected_length=len(values))
        if len(values) not in SEQUENCE_SPLIT_NAMES:
            raise ValueError(
                f"sequence ratios must contain between "
                f"{min(SEQUENCE_SPLIT_NAMES)} and "
                f"{max(SEQUENCE_SPLIT_NAMES)} values; pass a mapping to "
                "name other split counts"
            )
        dist = OrderedDict(zip(SEQUENCE_SPLIT_NAMES[len(values)], values))
    if len(dist) < 2:
        raise ValueError("ratios must define at least 2 splits")
    if len(dist) > len(DEFAULT_SPLIT_NAMES):
        raise ValueError(
            f"ratios supports at most {len(DEFAULT_SPLIT_NAMES)} splits "
            "named by DEFAULT_SPLIT_NAMES; a mapping supports the same"
        )
    return dist


def _stratified_indices(
    groups: Mapping[str, list],
    dist: OrderedDict[str, float],
    rng: np.random.Generator,
    shuffle: bool,
) -> OrderedDict[str, np.ndarray]:
    """Assign one index group per stratum to the named splits.

    For every stratum, every split except the last one with a positive
    fraction takes ``ceil(count * fraction)`` rows of the stratum (slicing a
    moving offset over the stratum's rows) and that split keeps the
    remainder — the allocation rule of ``zensols``'
    ``StratifiedStashSplitKeyContainer``. A split requested with ``0.0``
    never receives the per-stratum remainder.
    """
    names = list(dist.keys())
    positive = [name for name in names if dist[name] > 0]
    remainder_to = positive[-1] if positive else names[-1]
    parts: OrderedDict[str, list] = OrderedDict((name, []) for name in names)
    for key in sorted(groups):
        pool = list(groups[key])
        if shuffle:
            rng.shuffle(pool)
        count = len(pool)
        offset = 0
        for name in names:
            if name == remainder_to:
                parts[name].extend(pool[offset:])
                offset = count
            else:
                take = min(math.ceil(count * dist[name]), count - offset)
                parts[name].extend(pool[offset : offset + take])
                offset += take
    label_by_index = {
        index: key for key, members in groups.items() for index in members
    }
    _fill_empty_splits(parts, dist, label_by_index, rng, shuffle)
    result: OrderedDict[str, np.ndarray] = OrderedDict()
    for name in names:
        indices = np.asarray(parts[name], dtype=np.int64)
        if shuffle:
            rng.shuffle(indices)
        else:
            indices.sort()
        result[name] = indices
    return result


def _split_targets(n_samples: int, dist: OrderedDict[str, float]) -> dict:
    """Global row count per split: ``int(n * fraction)``, remainder to the
    last split with a positive fraction.

    Mirrors the slicing of :func:`_random_indices` so the stratified path
    enforces the same overall split sizes as the non-stratified one. A
    split requested with fraction ``0.0`` stays empty: the rounding
    remainder goes to the last split that asked for rows, never to an
    explicitly zero-sized one.
    """
    names = list(dist)
    positive = [name for name in names if dist[name] > 0]
    remainder_to = positive[-1] if positive else names[-1]
    targets: dict = {}
    for name in names:
        if name == remainder_to:
            targets[name] = n_samples - sum(targets.values())
        else:
            targets[name] = int(n_samples * dist[name])
    return targets


def _fill_empty_splits(
    parts: OrderedDict[str, list],
    dist: OrderedDict[str, float],
    label_by_index: Mapping[int, str],
    rng: np.random.Generator,
    shuffle: bool = True,
) -> None:
    """Move rows into requested splits that per-stratum rounding left empty.

    The per-stratum ``ceil`` rule drains small strata (e.g. two rows per
    label with an 80% training share) entirely into the first split. When
    a split stays empty even though the dataset has rows for it globally
    (``int(n * fraction) >= 1``), rows are moved out of the
    most-over-allocated splits, smallest deficit first, until every empty
    split reaches its global target. Moves prefer rows whose label the
    receiving split does not carry yet, then labels that leave a second
    row behind in the source split, so label coverage is maximised within
    the budget (full label coverage of every split is arithmetically
    impossible when a stratum is smaller than the number of splits).
    """
    n_samples = sum(len(indices) for indices in parts.values())
    names = list(dist)
    targets = _split_targets(n_samples, dist)
    deficits = [
        name for name in names if targets[name] > 0 and len(parts[name]) == 0
    ]
    if not deficits:
        return
    label_count = {
        name: Counter(label_by_index[index] for index in indices)
        for name, indices in parts.items()
    }
    for name in sorted(deficits, key=lambda split: dist[split]):
        need = targets[name]
        while need > 0:
            sources = [split for split in names if len(parts[split]) > targets[split]]
            if not sources:
                break
            source = max(sources, key=lambda split: len(parts[split]) - targets[split])
            have = {label_by_index[index] for index in parts[name]}
            candidates = list(parts[source])
            if shuffle:
                rng.shuffle(candidates)
            candidates.sort(
                key=lambda index: (
                    label_by_index[index] in have,
                    label_count[source][label_by_index[index]] <= 1,
                )
            )
            index = candidates[0]
            parts[source].remove(index)
            parts[name].append(index)
            label_count[source][label_by_index[index]] -= 1
            label_count[name][label_by_index[index]] += 1
            need -= 1
        logger.info(
            "refilled split %r with %d rows moved from over-allocated splits "
            "(per-stratum rounding left it empty)",
            name,
            targets[name],
        )


def _warn_empty_splits(
    parts: Mapping[str, np.ndarray],
    dist: OrderedDict[str, float],
    n_samples: int,
) -> None:
    """Warn when a requested split is returned empty."""
    targets = _split_targets(n_samples, dist)
    for name, indices in parts.items():
        if len(indices) > 0:
            continue
        if dist[name] <= 0:
            continue
        if targets[name] <= 0:
            logger.warning(
                "split %r (fraction %g) of a %d-row dataset claims fewer than "
                "1 row; the requested fraction is too small for this dataset, "
                "so the split is returned empty — increase the dataset size "
                "or the fraction",
                name,
                dist[name],
                n_samples,
            )
        else:
            logger.warning(
                "split %r could not be filled and is returned empty", name
            )


def _random_indices(
    n_samples: int,
    dist: OrderedDict[str, float],
    rng: np.random.Generator,
    shuffle: bool,
) -> OrderedDict[str, np.ndarray]:
    """Slice ``range(n_samples)`` by fraction (the non-stratified variant)."""
    index = np.arange(n_samples, dtype=np.int64)
    if shuffle:
        rng.shuffle(index)
    names = list(dist.keys())
    positive = [name for name in names if dist[name] > 0]
    last = positive[-1] if positive else names[-1]
    parts: OrderedDict[str, np.ndarray] = OrderedDict()
    start = 0
    for name in names:
        if name == last:
            parts[name] = index[start:]
            start = n_samples
        else:
            end = start + int(n_samples * dist[name])
            parts[name] = index[start:end]
            start = end
    return parts


def _label_groups(
    dataset: datasets.Dataset,
    label_key: str,
) -> dict:
    """Group row indices by the scalar label stored at ``label_key``."""
    if label_key not in dataset.column_names:
        raise ValueError(
            f"label_key={label_key!r} is not a column of the dataset; "
            f"available columns: {sorted(dataset.column_names)}"
        )
    groups: dict = defaultdict(list)
    for index, label in enumerate(dataset[label_key]):
        groups[str(label)].append(index)
    return groups


def split_by_label(
    dataset: datasets.Dataset,
    ratios: Mapping[str, float] | Sequence[float] | None = None,
    label_key: str = "label",
    stratify: bool = True,
    shuffle: bool = True,
    seed: int | None = None,
    get_index: bool = False,
) -> datasets.DatasetDict | dict[str, np.ndarray]:
    """Split an HF ``Dataset`` by a single-label column.

    Args:
        dataset: a Hugging Face ``datasets.Dataset``.
        ratios: mapping of split name to fraction (names become the
            ``DatasetDict`` keys), or a list/tuple of fractions using the
            length-matched :data:`SEQUENCE_SPLIT_NAMES` (2 values name
            ``train``/``test``, 3 add ``val``, 4 add ``cal``). Values must
            sum to 1.0 within 1e-6. Defaults to
            ``{"train": 0.8, "val": 0.1, "test": 0.1}``.
        label_key: column holding each row's scalar label (int, string,
            ``ClassLabel`` ...). Defaults to ``"label"``.
        stratify: if True (default), rows are allocated per label value so
            every split mirrors the label distribution; if False, rows are
            shuffled and sliced uniformly.
        shuffle: if True (default), indices are shuffled within strata and
            within splits; if False, splits keep ascending row order.
        seed: random seed for reproducible shuffling.
        get_index: if True, return the ``{split_name: np.ndarray}`` index
            mapping instead of a ``DatasetDict``.

    Returns:
        A ``datasets.DatasetDict`` keyed by split name, or the index
        mapping when ``get_index`` is True.

    Note:
        Stratified allocation rounds each stratum's share of every split up,
        which drains small strata entirely into the first split — e.g. with two
        rows per label and default 80/10/10 ratios, every stratum lands wholly
        in ``train``. When a requested split stays empty even though the dataset
        globally has rows for it (``int(n * fraction) >= 1``), rows are moved
        from the over-allocated splits until it reaches its global size target
        (the same ``int(n * fraction)`` targets the non-stratified path slices),
        preferring label diversity in the receiving split. When the dataset is
        too small for a requested fraction to claim any row, the split cannot
        be filled and is returned empty with a ``logging`` warning. A split
        requested with an explicit ``0.0`` fraction always stays empty: the
        rounding remainder goes to the last split with a positive fraction.
        Per-stratum rounding can also make a mid split larger than the last
        one: with ten labels of 15 rows each and 80/10/10 ratios, every
        stratum gives ``ceil(15 * 0.1) == 2`` rows to ``val`` (20 rows in
        total) and ``test`` keeps the stratum remainder (1 row per
        stratum), so ``val`` (20) is larger than ``test`` (10).

    Raises:
        ImportError: If the Hugging Face ``datasets`` package is missing.
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If ratio totals/lengths are invalid, a split name is
            empty, or ``label_key`` is not a column of ``dataset``.

    Example:
        >>> from collections import Counter
        >>> from datasets import Dataset
        >>> from pyhealth.datasets import split_by_label
        >>> dataset = Dataset.from_dict({
        ...     "text": [f"sentence {i}" for i in range(20)],
        ...     "label": [i % 2 for i in range(20)],
        ... })
        >>> splits = split_by_label(
        ...     dataset, {"train": 0.7, "val": 0.2, "test": 0.1}, seed=42)
        >>> list(splits)
        ['train', 'val', 'test']
        >>> [len(part) for part in splits.values()]
        [14, 4, 2]
        >>> [sorted(Counter(part["label"]).items()) for part in splits.values()]
        [[(0, 7), (1, 7)], [(0, 2), (1, 2)], [(0, 1), (1, 1)]]

    """
    datasets_ = _require_datasets()
    dist = _validate_distribution(ratios)
    rng = np.random.default_rng(seed)

    if stratify:
        groups = _label_groups(dataset, label_key)
        parts = _stratified_indices(groups, dist, rng, shuffle)
    else:
        parts = _random_indices(len(dataset), dist, rng, shuffle)
    _warn_empty_splits(parts, dist, len(dataset))

    if get_index:
        return parts
    return datasets_.DatasetDict(
        {name: dataset.select(indices.tolist()) for name, indices in parts.items()}
    )


def _multilabel_groups(
    dataset: datasets.Dataset,
    label_key: str,
    min_combination: int,
) -> dict:
    """Group rows by label-combination stratum, merging rare combinations.

    The stratification key of a row is the sorted set of its labels (the
    "label powerset" of ``zensols``' multilabel stratifier). Combinations
    occurring fewer than ``min_combination`` times are merged into a shared
    ``__other__`` stratum so that rare classes do not force degenerate
    splits.
    """
    if label_key not in dataset.column_names:
        raise ValueError(
            f"label_key={label_key!r} is not a column of the dataset; "
            f"available columns: {sorted(dataset.column_names)}"
        )
    rows = []
    for labels in dataset[label_key]:
        if isinstance(labels, str) or not isinstance(labels, Sequence):
            raise TypeError(
                "multi-label rows must be sequences of labels "
                f"(e.g. ['fever', 'cough']); got {labels!r}"
            )
        rows.append(tuple(sorted({str(label) for label in labels})))
    counts = Counter(rows)
    groups: dict = defaultdict(list)
    for index, combo in enumerate(rows):
        key = combo if counts[combo] >= min_combination else ("__other__",)
        groups["|".join(key)].append(index)
    return groups


def _iterstrat_parts(
    labels_by_row: list,
    dist: OrderedDict[str, float],
    seed: int | None,
) -> OrderedDict[str, np.ndarray]:
    """Split via ``iterstrat``'s MultilabelStratifiedShuffleSplit, peeling
    the smallest splits first (``zensols``' multilabel algorithm)."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit  # type: ignore[import-not-found]

    vocabulary = sorted({label for labels in labels_by_row for label in labels})
    columns = {label: index for index, label in enumerate(vocabulary)}
    multi_hot = np.zeros((len(labels_by_row), len(vocabulary)), dtype=bool)
    for row, labels in enumerate(labels_by_row):
        for label in labels:
            multi_hot[row, columns[label]] = True

    order = sorted(dist.items(), key=lambda item: item[1])
    parts: OrderedDict[str, np.ndarray] = OrderedDict()
    pool = np.arange(len(labels_by_row))
    for name, fraction in order[:-1]:
        count = int(len(labels_by_row) * fraction)
        if count == 0:
            parts[name] = np.array([], dtype=pool.dtype)
            continue
        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=count, random_state=seed
        )
        remaining, taken = next(splitter.split(pool, multi_hot[pool]))
        parts[name] = pool[taken]
        pool = pool[remaining]
    parts[order[-1][0]] = pool
    return OrderedDict(
        (name, parts[name]) for name in dist if name in parts
    )


def _rebalance_labels(
    parts: OrderedDict[str, list],
    labels_by_row: list,
    split_preference: Sequence[str],
    move_portion: float,
    min_source_occurrences: int,
    rng: np.random.Generator,
) -> None:
    """Move rows so preferred splits cover labels that are missing there.

    For every label whose occurrence count in the preferred (first) split
    is at most ``min_source_occurrences``, take
    ``ceil(move_portion * count)`` rows carrying that label from each
    source split and move them into the preferred split.
    """
    destination, *sources = split_preference
    by_split = {
        name: defaultdict(list)
        for name in parts
    }
    for name, indices in parts.items():
        for index in indices:
            for label in labels_by_row[index]:
                by_split[name][label].append(index)

    moves: list = []
    for label in sorted({label for labels in labels_by_row for label in labels}):
        if len(by_split[destination].get(label, ())) <= min_source_occurrences:
            for source in sources:
                candidates = by_split[source].get(label, ())
                take = math.ceil(move_portion * len(candidates))
                moves.extend(candidates[:take])

    moved = list(dict.fromkeys(moves))
    if moved:
        logger.info(
            "rebalancing %d rows into split %r (labels under-covered)",
            len(moved),
            destination,
        )
    for source in sources:
        for index in moved:
            if index in parts[source]:
                parts[source].remove(index)
    parts[destination].extend(moved)
    rng.shuffle(parts[destination])


def split_by_multilabel(
    dataset: datasets.Dataset,
    ratios: Mapping[str, float] | Sequence[float] | None = None,
    label_key: str = "label",
    shuffle: bool = True,
    seed: int | None = None,
    split_preference: Sequence[str] | None = None,
    move_portion: float = 0.5,
    min_source_occurrences: int = 0,
    min_combination: int = 2,
    engine: str = "powerset",
    get_index: bool = False,
) -> datasets.DatasetDict | dict[str, np.ndarray]:
    """Split an HF ``Dataset`` whose ``label_key`` column lists per-row labels.

    Each row's label is a sequence of labels (e.g. ``["fever", "cough"]``).
    Rows are stratified on their label combination (label powerset);
    combinations seen fewer than ``min_combination`` times are merged into
    an ``__other__`` stratum. The default ``engine="powerset"`` keeps
    results independent of optional installed packages;
    ``iterstrat.MultilabelStratifiedShuffleSplit`` (the stratifier of
    ``zensols.deeplearn``'s multilabel splitter) is used only when
    explicitly requested via ``engine="iterstrat"`` or ``engine="auto"``.

    Args:
        dataset: a Hugging Face ``datasets.Dataset``.
        ratios: as in :func:`split_by_label`; ``split_preference`` entries
            must be split names from this mapping.
        label_key: column holding a sequence of labels per row. Defaults
            to ``"label"``.
        shuffle: shuffle indices within strata and splits (default True).
        seed: random seed for reproducible shuffling.
        split_preference: optional split-name priority, e.g.
            ``("test", "val")``: labels occurring at most
            ``min_source_occurrences`` times in ``"test"`` get rows moved
            into it from ``"val"`` (then any further sources). ``None``
            (default) disables rebalancing. Moved rows shift split sizes
            away from the requested ``ratios``.
        move_portion: fraction (per label, per source split) of rows to
            move while rebalancing. Must be in [0, 1].
        min_source_occurrences: a label triggers moves only when its count
            in the preferred split is at most this value (default 0: fix
            labels missing from the preferred split only).
        min_combination: label combinations seen fewer than this many
            times are merged into one ``__other__`` stratum. Use 1 to
            disable merging. Only honoured by the ``powerset`` engine;
            ``iterstrat`` stratifies the raw combinations.
        engine: ``"powerset"`` (default; no optional dependencies,
            results depend only on ``seed``), ``"iterstrat"`` (require
            the optional ``iterstrat`` module), or ``"auto"`` (iterstrat
            when importable, else powerset — the split then depends on
            which optional packages are installed, so prefer an explicit
            engine for reproducible results).
        get_index: if True, return the ``{split_name: np.ndarray}`` index
            mapping instead of a ``DatasetDict``.

    Returns:
        A ``datasets.DatasetDict`` keyed by split name, or the index
        mapping when ``get_index`` is True.

    Raises:
        ImportError: If ``datasets`` is missing, or ``engine="iterstrat"``
            and ``iterstrat`` is not installed.
        TypeError: If ``ratios`` is an unsupported container, a row label
            is not a sequence, or ``split_preference`` is not a sequence
            of split names.
        ValueError: If ratios are invalid, ``move_portion`` is outside
            [0, 1], ``min_source_occurrences`` is negative,
            ``min_combination`` is below 1, ``engine`` is unknown, or a
            ``split_preference`` name is not a split.

    Example:
        >>> from datasets import Dataset
        >>> from pyhealth.datasets import split_by_multilabel
        >>> labels = [["a"], ["a", "b"], ["b"], ["b"], ["c"], ["a", "c"],
        ...           ["a"], ["b", "c"], ["a", "b"], ["c"], ["a"], ["b"]]
        >>> dataset = Dataset.from_dict({
        ...     "text": [f"sentence {i}" for i in range(len(labels))],
        ...     "label": labels,
        ... })
        >>> splits = split_by_multilabel(
        ...     dataset, {"train": 0.5, "val": 0.25, "test": 0.25},
        ...     split_preference=("test", "val"), seed=7)
        >>> [len(part) for part in splits.values()]
        [6, 3, 3]
        >>> all("c" in {l for row in part["label"] for l in row}
        ...     for part in splits.values())
        True
    """
    datasets_ = _require_datasets()
    dist = _validate_distribution(ratios)

    if isinstance(move_portion, bool) or not 0 <= float(move_portion) <= 1:
        raise ValueError("move_portion must be between 0 and 1")
    if (
        isinstance(min_source_occurrences, bool)
        or not isinstance(min_source_occurrences, int)
        or min_source_occurrences < 0
    ):
        raise ValueError("min_source_occurrences must be a non-negative int")
    if isinstance(min_combination, bool) or not isinstance(min_combination, int) or min_combination < 1:
        raise ValueError("min_combination must be an int >= 1")
    if engine not in ("auto", "iterstrat", "powerset"):
        raise ValueError("engine must be 'auto', 'iterstrat', or 'powerset'")
    if split_preference is not None:
        if isinstance(split_preference, str) or not isinstance(
            split_preference, Sequence
        ):
            raise TypeError(
                "split_preference must be a sequence of split names, "
                f"got {split_preference!r}"
            )
        if len(split_preference) < 2:
            raise ValueError(
                "split_preference needs at least 2 split names, "
                "e.g. ('test', 'val')"
            )
        missing = [name for name in split_preference if name not in dist]
        if missing:
            raise ValueError(
                f"split_preference names {missing} are not splits in ratios "
                f"{list(dist.keys())}"
            )

    rng = np.random.default_rng(seed)
    labels_by_row = [tuple(sorted({str(label) for label in row}))
                     for row in dataset[label_key]]
    # Validate shape via the grouping helper (raises on non-sequence rows).
    groups = _multilabel_groups(dataset, label_key, min_combination)

    use_iterstrat = False
    if engine in ("auto", "iterstrat"):
        try:
            import iterstrat.ml_stratifiers  # noqa: F401  # type: ignore[import-not-found]

            use_iterstrat = True
        except ImportError:
            if engine == "iterstrat":
                raise ImportError(
                    "engine='iterstrat' requires the `iterstrat` module, "
                    "shipped by the PyPI package `iterative-stratification` "
                    "(scikit-multilearn); install it with "
                    "`pip install iterative-stratification` "
                    "or use engine='powerset'."
                )

    if use_iterstrat:
        parts = OrderedDict(
            (name, list(indices))
            for name, indices in _iterstrat_parts(labels_by_row, dist, seed).items()
        )
    else:
        parts = OrderedDict(
            (name, list(indices))
            for name, indices in _stratified_indices(
                groups, dist, rng, shuffle
            ).items()
        )

    if split_preference is not None:
        _rebalance_labels(
            parts,
            labels_by_row,
            tuple(split_preference),
            float(move_portion),
            min_source_occurrences,
            rng,
        )

    if shuffle:
        for indices in parts.values():
            rng.shuffle(indices)
    else:
        for indices in parts.values():
            indices.sort()

    if get_index:
        return OrderedDict((name, np.asarray(indices, dtype=np.int64))
                           for name, indices in parts.items())
    return datasets_.DatasetDict(
        {name: dataset.select(indices) for name, indices in parts.items()}
    )
