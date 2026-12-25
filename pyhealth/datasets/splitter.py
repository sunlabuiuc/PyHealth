import json
import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from numbers import Real
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

from .sample_dataset import SampleDataset

logger = logging.getLogger(__name__)

# TODO: train_dataset.dataset still access the whole dataset which may leak information
# TODO: add more splitting methods


class Split(ABC):
    """Interface for ``BaseDataset.set_task(task, split=...)``.

    ``set_task`` fits every processor on the samples of part 0 and returns one
    ``SampleDataset`` per part, in order, as views over one processed cache.
    It uses the parts exactly as returned: they may overlap or leave samples
    out. :class:`PatientSplit` is the reference implementation.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import Split
        >>> class HoldoutSplit(Split):
        ...     def __init__(self, test_patients):
        ...         self.test_patients = sorted(test_patients)
        ...     def split_indices(self, patient_to_index):
        ...         test = set(self.test_patients)
        ...         parts = ([], [])
        ...         for pid, indices in patient_to_index.items():
        ...             parts[pid in test].extend(indices)
        ...         return [np.array(sorted(p), dtype=np.int64) for p in parts]
        ...     def to_dict(self):
        ...         return {"kind": "holdout", "test_patients": self.test_patients}
        >>> HoldoutSplit(["p2"]).split_indices({"p1": [0, 1], "p2": [2]})
        [array([0, 1]), array([2])]
    """

    @abstractmethod
    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Returns the sample indices of each part.

        Args:
            patient_to_index: Patient ID to the indices of its samples.

        Returns:
            One ``int64`` array of sample indices per part, training part
            first. Sorted indices keep reads from the cache sequential.
        """

    @abstractmethod
    def to_dict(self) -> dict:
        """Returns a JSON-serialisable description of the split.

        It goes into the processed-cache key, so it must change whenever the
        parts would, and is saved as ``SampleDataset.fit_split``.
        """


@dataclass(frozen=True)
class PatientSplit(Split):
    """A patient-level split for ``BaseDataset.set_task(task, split=...)``.

    With a split, ``set_task`` fits every processor on the training patients
    only and returns one dataset per part, so validation and test patients
    never shape preprocessing (vocabularies, learned statistics).

    Patients are sorted by ID before shuffling with ``seed``, so the same
    ``PatientSplit`` gives the same patients on every run and machine,
    whatever order the samples are stored in.

    Unlike :func:`split_by_patient`, which splits an already-processed
    ``SampleDataset`` whose processors were fitted on all samples, the parts
    are chosen before fitting. ``split_by_patient`` shuffles patients in the
    order they appear in the dataset, so for the same ratios and seed it
    generally picks different patients.

    Args:
        ratios: Two or more non-negative fractions summing to 1. The first
            part is the training part, e.g. (train, test), (train, val, test)
            or (train, val, cal, test).
        seed: Seed for the shuffle.

    Examples:
        >>> from pyhealth.datasets import PatientSplit
        >>> split = PatientSplit(ratios=(0.7, 0.1, 0.2), seed=42)
        >>> parts = split.split_indices({"p1": [0, 1], "p2": [2], "p3": [3, 4]})
        >>> sorted(int(i) for part in parts for i in part)
        [0, 1, 2, 3, 4]
    """

    ratios: Sequence[float]
    seed: int = 0

    def __post_init__(self):
        ratios = tuple(float(r) for r in self.ratios)
        if len(ratios) < 2:
            raise ValueError(f"PatientSplit needs at least 2 ratios, training part first; got {ratios}.")
        if any(r < 0 for r in ratios):
            raise ValueError(f"PatientSplit ratios must be non-negative, got {ratios}.")
        if not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
            raise ValueError(f"PatientSplit ratios must sum to 1, got {ratios} (sum {sum(ratios)}).")
        object.__setattr__(self, "ratios", ratios)

    def to_dict(self) -> dict:
        """JSON-serialisable description, used in cache keys and metadata.

        ``cuts`` names the rule that turns ratios into part sizes, so a change
        of rule changes the cache key.
        """
        return {
            "kind": "patient",
            "ratios": list(self.ratios),
            "seed": int(self.seed),
            "cuts": _CUT_RULE,
        }

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Splits sample indices by patient.

        Patients are sorted, shuffled with ``seed`` and cut by ``ratios``.

        Args:
            patient_to_index: Patient ID to the indices of its samples.

        Returns:
            One sorted ``int64`` array of sample indices per ratio, in order
            (train first). Each patient's samples land in exactly one part.
        """
        patients = sorted(patient_to_index, key=str)
        order = np.random.default_rng(self.seed).permutation(len(patients))
        cuts = [
            _cut_index(len(patients), sum(self.ratios[: k + 1]))
            for k in range(len(self.ratios) - 1)
        ]
        parts = []
        for part in np.split(order, cuts):
            indices = np.fromiter(
                chain.from_iterable(patient_to_index[patients[p]] for p in part),
                dtype=np.int64,
            )
            indices.sort()
            parts.append(indices)
        return parts


@dataclass(frozen=True)
class SubjectSplit(Split):
    """A split that assigns subjects to parts by explicit id lists.

    Use this with ``BaseDataset.set_task(task, split=...)`` so processors
    are fitted on the training subjects only. Subjects are never shuffled:
    each list is one part, training part first. A subject that appears in
    no list is left out. A subject that is listed but missing from the
    dataset is skipped with a warning, and the rest of its part is kept.

    Ids are compared as strings. Within a part the order does not matter;
    each part is sorted so the same subjects always give the same cache key.

    Args:
        subjects: Two or more non-empty, disjoint lists of subject ids.
            The first list is the training part.

    Raises:
        TypeError: If a part is a string rather than a list of ids.
        ValueError: If there are fewer than two parts, a part is empty,
            or a subject is listed more than once.

    Examples:
        >>> from pyhealth.datasets import SubjectSplit
        >>> split = SubjectSplit((["chb02", "chb01"], ["chb03"]))
        >>> parts = split.split_indices(
        ...     {"chb01": [0, 1], "chb02": [2], "chb03": [3], "chb04": [4]}
        ... )
        >>> [part.tolist() for part in parts]
        [[0, 1, 2], [3]]
    """

    subjects: Sequence[Sequence[str]]

    def __post_init__(self) -> None:
        """Validate the subject lists and store them sorted.

        Raises:
            TypeError: If a part is a bare string.
            ValueError: If the parts are too few, empty, or overlapping.
        """
        parts: list[tuple[str, ...]] = []
        for index, part in enumerate(self.subjects):
            if isinstance(part, (str, bytes)):
                raise TypeError(
                    "SubjectSplit parts must be sequences of subject ids, "
                    f"not a string (part {index})."
                )
            parts.append(tuple(sorted(str(subject) for subject in part)))
        if len(parts) < 2:
            raise ValueError(
                "SubjectSplit needs at least 2 parts, training part first; "
                f"got {len(parts)}."
            )
        seen: dict[str, int] = {}
        for index, part in enumerate(parts):
            if len(part) == 0:
                raise ValueError(f"SubjectSplit part {index} is empty.")
            for subject in part:
                if subject in seen:
                    raise ValueError(
                        f"Subject {subject!r} is listed in part {seen[subject]} "
                        f"and part {index}."
                    )
                seen[subject] = index
        object.__setattr__(self, "subjects", tuple(parts))

    @classmethod
    def draw(cls, patient_ids: Sequence[str], split: "PatientSplit") -> "SubjectSplit":
        """Fixes a seeded split as explicit patient lists.

        A seeded split shuffles the patients that have samples, so tasks
        with different cohorts can put one patient in different parts.
        Drawn once over every patient of a dataset (and saved), the lists
        put each patient in the same part for every task and every view.

        Args:
            patient_ids: The patients to assign, usually all of a dataset.
            split: The seeded split to apply, training ratio first.

        Returns:
            One part per ratio; each patient is in exactly one.

        Examples:
            >>> from pyhealth.datasets import PatientSplit, SubjectSplit
            >>> split = SubjectSplit.draw(["a", "b", "c", "d"], PatientSplit((0.5, 0.5)))
            >>> sorted(pid for part in split.subjects for pid in part)
            ['a', 'b', 'c', 'd']
        """
        ids = sorted({str(pid) for pid in patient_ids})
        parts = split.split_indices({pid: [i] for i, pid in enumerate(ids)})
        return cls(tuple([ids[i] for i in part] for part in parts))

    def save(self, path: str | Path, drawn_with: dict | None = None) -> None:
        """Writes the patient lists to ``path`` as JSON.

        The file is written next to ``path`` and then renamed into place, so
        a run reading it concurrently never sees a partly written split.

        Args:
            path: Where to write.
            drawn_with: The ``to_dict()`` of the split the lists were drawn
                with, kept so :meth:`load_or_draw` can check it.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"subjects": [list(part) for part in self.subjects], "drawn_with": drawn_with}
        partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        partial.write_text(json.dumps(payload))
        os.replace(partial, path)

    @classmethod
    def load(cls, path: str | Path) -> "SubjectSplit":
        """Reads patient lists written by :meth:`save`."""
        return cls(tuple(json.loads(Path(path).read_text())["subjects"]))

    @classmethod
    def load_or_draw(cls, dataset, name: str, split: "PatientSplit") -> "SubjectSplit":
        """The dataset's saved split ``name``, drawn with ``split`` if new.

        The lists are kept in ``<dataset cache>/splits/<name>.json`` and drawn
        over every patient of ``dataset`` (:meth:`draw`). Once saved, the
        file is used as it is, so patients added to the dataset later are in
        no part; draw a new split under another name to include them.

        Args:
            dataset: A :class:`~pyhealth.datasets.BaseDataset`.
            name: Name of the saved split.
            split: The seeded split to draw a new one with.

        Returns:
            The saved split.

        Raises:
            ValueError: If ``name`` is not a plain file name, or a split of
                that name was drawn with a different ``split``.
        """
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Split name must be a plain file name, got {name!r}.")
        path = Path(dataset.cache_dir) / "splits" / f"{name}.json"
        if path.exists():
            saved = json.loads(path.read_text())["drawn_with"]
            if saved != split.to_dict():
                raise ValueError(
                    f"The saved split {name!r} was drawn with {saved}, not "
                    f"{split.to_dict()}. Use another name for a different split."
                )
            return cls.load(path)
        drawn = cls.draw(dataset.unique_patient_ids, split)
        drawn.save(path, drawn_with=split.to_dict())
        return drawn

    def to_dict(self) -> dict:
        """JSON description used in the processed-sample cache key.

        Returns:
            ``{"kind": "subject", "subjects": [...]}`` with each part sorted.
        """
        return {"kind": "subject", "subjects": [list(part) for part in self.subjects]}

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Return one sorted index array per subject list.

        Args:
            patient_to_index: Subject id to the indices of its samples.

        Returns:
            One ``int64`` array per part, training part first. Listed
            subjects that are absent from ``patient_to_index`` are omitted
            and reported with a warning.
        """
        lookup = {str(subject): subject for subject in patient_to_index}
        parts: list[np.ndarray] = []
        for part in self.subjects:
            missing = [subject for subject in part if subject not in lookup]
            if missing:
                # A split drawn over a whole dataset lists every patient, and
                # a task's cohort has samples for only some, so keep it short.
                logger.warning(
                    "SubjectSplit: %d listed subjects have no samples (skipped), e.g. %s",
                    len(missing),
                    missing[:5],
                )
            present = [subject for subject in part if subject in lookup]
            indices = np.fromiter(
                chain.from_iterable(patient_to_index[lookup[subject]] for subject in present),
                dtype=np.int64,
            )
            indices.sort()
            parts.append(indices)
        return parts


# Name of the rule below, stored in ``PatientSplit.to_dict``. Change it
# whenever the rule changes, so that cached splits are rebuilt.
_CUT_RULE = "floor of n * fraction, snapped to an integer within 1e-12 relative"

# Relative distance to an integer below which n * fraction is taken as that
# integer. The float error of a sum of a few ratios times n is about 1e-15
# relative at most. A ratio written with d decimals puts n * fraction at
# least 10**-d away from any integer it does not reach, so it is never
# snapped while n * 10**d < 10**12.
_CUT_SNAP = 1e-12


def _cut_index(n: int, fraction: float) -> int:
    """Return how many of ``n`` items fall in the first ``fraction``.

    The count is ``n * fraction`` rounded down. A product within a relative
    ``1e-12`` of an integer is first taken as that integer, because sums and
    products of decimal ratios are not exact in floating point: ``0.7 + 0.1``
    is ``0.7999999999999999``, so truncating ``10 * (0.7 + 0.1)`` directly
    gives 7 instead of 8. Products further from an integer are only rounded
    down, so ``_cut_index(2, 0.4999999)`` is 0.

    Args:
        n: Number of items to split.
        fraction: Cumulated ratio of the parts before the cut, in ``[0, 1]``.

    Returns:
        The index of the cut, between 0 and ``n``.
    """
    product = n * fraction
    nearest = round(product)
    if abs(product - nearest) <= _CUT_SNAP * max(1.0, abs(product)):
        return int(nearest)
    return math.floor(product)


def _validate_ratios(ratios: object, expected_length: int) -> None:
    """Validate split proportions without changing the caller's values."""
    if not isinstance(ratios, (list, tuple, np.ndarray)):
        raise TypeError("ratios must be a list, tuple, or 1-D NumPy array")
    if isinstance(ratios, np.ndarray) and ratios.ndim != 1:
        raise ValueError("ratios must be one-dimensional")
    if len(ratios) != expected_length:
        raise ValueError(f"ratios must contain exactly {expected_length} values")

    values = []
    for index, value in enumerate(ratios):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"ratios[{index}] must be a real number, not a boolean")
        try:
            numeric_value = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                f"ratios[{index}] must be finite and between 0 and 1"
            ) from exc
        if not math.isfinite(numeric_value):
            raise ValueError(f"ratios[{index}] must be finite")
        if not 0 <= value <= 1:
            raise ValueError(f"ratios[{index}] must be between 0 and 1")
        values.append(numeric_value)

    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"ratios must sum to 1.0 within 1e-6; got {total!r}")


def _label_to_int(label) -> int:
    """Convert a stored label (int/np scalar/torch scalar) to Python int."""
    if torch.is_tensor(label):
        return int(label.item())
    return int(label)


def sample_balanced(
    dataset: SampleDataset,
    ratio: float = 1.0,
    subsample: float = 1.0,
    seed: Optional[int] = None,
) -> SampleDataset:
    """Keep positives and negatives at a target ratio, then cap total size.

    Args:
        dataset: Dataset with ``patient_to_index`` populated.
        ratio: Negatives per positive (e.g., 1.0 -> ~1 neg per pos). Values <=0 keep only positives.
        subsample: Max fraction of the original dataset size to retain. If the ratio-selected set
            exceeds ``len(dataset) * subsample``, both positives and negatives are downsampled
            proportionally while preserving the ratio as closely as possible.
        seed: Optional RNG seed for reproducible negative sampling.

    Returns:
        A new ``SampleDataset`` containing all positives plus sampled negatives,
        with refreshed ``patient_to_index`` and ``record_to_index`` mappings.
    """

    if ratio < 0:
        raise ValueError("ratio must be non-negative")
    if subsample <= 0 or subsample > 1:
        raise ValueError("subsample must be in (0, 1]")

    rng = np.random.default_rng(seed)

    pos_indices: List[int] = []
    neg_indices: List[int] = []

    for idx in range(len(dataset)):
        label = _label_to_int(dataset[idx]["label"])
        if label == 1:
            pos_indices.append(idx)
        else:
            neg_indices.append(idx)

    if not pos_indices:
        return dataset

    desired_pos = len(pos_indices)
    desired_neg = min(len(neg_indices), int(round(desired_pos * ratio)))

    cap = max(1, int(len(dataset) * subsample))
    desired_total = desired_pos + desired_neg

    if desired_total <= cap:
        keep_pos = desired_pos
        keep_neg = desired_neg
    else:
        ratio_effective = desired_neg / desired_pos if desired_pos > 0 else 0.0
        keep_pos = max(1, min(desired_pos, int(cap / (1 + ratio_effective))))
        keep_neg = int(round(keep_pos * ratio_effective)) if ratio_effective > 0 else 0
        keep_neg = min(keep_neg, len(neg_indices))
        if keep_pos + keep_neg > cap:
            keep_neg = max(0, cap - keep_pos)

    if keep_pos < desired_pos:
        pos_keep = list(rng.choice(pos_indices, size=keep_pos, replace=False))
    else:
        pos_keep = pos_indices

    if keep_neg > 0:
        neg_keep = list(rng.choice(neg_indices, size=keep_neg, replace=False))
    else:
        neg_keep = []

    keep_indices = pos_keep + neg_keep

    balanced = dataset.subset(keep_indices)  # type: ignore

    # Rebuild patient_to_index and record_to_index for the reduced set.
    balanced.patient_to_index = {}
    balanced.record_to_index = {}
    for i in range(len(balanced)):
        sample = balanced[i]
        pid = sample.get("patient_id")
        rid = sample.get("record_id", sample.get("visit_id"))
        if pid is not None:
            balanced.patient_to_index.setdefault(pid, []).append(i)
        if rid is not None:
            balanced.record_to_index.setdefault(rid, []).append(i)

    return balanced


def split_by_visit(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float], List[float]],
    seed: Optional[int] = None,
):
    """Splits the dataset by visit (i.e., samples).

    Args:
        dataset: a `SampleDataset` object
        ratios: a list/tuple of ratios for train / val / test
        seed: random seed for shuffling the dataset

    Returns:
        train_dataset, val_dataset, test_dataset: ``SampleDataset`` views
            (``dataset.subset``) over the same processed samples.

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2} for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, test = split_by_visit(dataset, [0.5, 0.25, 0.25], seed=42)
        >>> [len(part) for part in (train, val, test)]
        [4, 2, 2]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=3)
    rng = np.random.default_rng(seed)
    index = np.arange(len(dataset))
    rng.shuffle(index)
    train_end = _cut_index(len(dataset), ratios[0])
    val_end = _cut_index(len(dataset), ratios[0] + ratios[1])
    train_index = index[:train_end]
    val_index = index[train_end:val_end]
    test_index = index[val_end:]
    train_dataset = dataset.subset(train_index) # type: ignore
    val_dataset = dataset.subset(val_index) # type: ignore
    test_dataset = dataset.subset(test_index) # type: ignore
    return train_dataset, val_dataset, test_dataset


def split_by_patient(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float], List[float]],
    seed: Optional[int] = None,
):
    """Splits the dataset by patient.

    Args:
        dataset: a `SampleDataset` object
        ratios: a list/tuple of ratios for train / val / test
        seed: random seed for shuffling the dataset. Patients are sorted by ID
            before shuffling, so the split depends only on the seed and the
            set of patients, not on the order of the samples.

    Returns:
        train_dataset, val_dataset, test_dataset: ``SampleDataset`` views
            (``dataset.subset``) over the same processed samples.

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2} for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, test = split_by_patient(dataset, [0.5, 0.25, 0.25], seed=42)
        >>> [len(part) for part in (train, val, test)]
        [4, 2, 2]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=3)
    rng = np.random.default_rng(seed)
    # Sort first: dict order follows sample order, which callers may change.
    patient_indx = sorted(dataset.patient_to_index, key=str)
    num_patients = len(patient_indx)
    rng.shuffle(patient_indx)
    train_end = _cut_index(num_patients, ratios[0])
    val_end = _cut_index(num_patients, ratios[0] + ratios[1])
    train_patient_indx = patient_indx[:train_end]
    val_patient_indx = patient_indx[train_end:val_end]
    test_patient_indx = patient_indx[val_end:]
    train_index = list(
        chain(*[dataset.patient_to_index[i] for i in train_patient_indx])
    )
    val_index = list(chain(*[dataset.patient_to_index[i] for i in val_patient_indx]))
    test_index = list(chain(*[dataset.patient_to_index[i] for i in test_patient_indx]))
    train_dataset = dataset.subset(train_index) # type: ignore
    val_dataset = dataset.subset(val_index) # type: ignore
    test_dataset = dataset.subset(test_index) # type: ignore
    return train_dataset, val_dataset, test_dataset


def split_by_subject(
    dataset: SampleDataset,
    subjects: Sequence[Sequence[str]],
) -> tuple:
    """Split an already-processed dataset by explicit subject lists.

    Every sample of a subject stays in that subject's part. Subjects in no
    list are left out. This splits a ``SampleDataset`` whose processors were
    already fitted on every sample. To fit processors on the training
    subjects only, pass :class:`SubjectSplit` to ``set_task`` instead.

    Args:
        dataset: A ``SampleDataset`` with ``patient_to_index``.
        subjects: Two or more disjoint subject-id lists, training part first.
            Same rules as :class:`SubjectSplit`.

    Returns:
        One ``dataset.subset`` view per list, in the same order.

    Raises:
        TypeError: If a part is a string rather than a list of ids.
        ValueError: If the lists are too few, empty, or overlapping.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, split_by_subject
        >>> samples = [
        ...     {"patient_id": f"chb0{i}", "record_id": f"r{i}", "feature": i,
        ...      "label": i % 2}
        ...     for i in range(1, 5)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"feature": "raw"}, {"label": "raw"}
        ... )
        >>> train, test = split_by_subject(dataset, (["chb01", "chb02"], ["chb04"]))
        >>> sorted(train[i]["patient_id"] for i in range(len(train)))
        ['chb01', 'chb02']

    Note:
        The processors of ``dataset`` were fitted on all of its samples. To
        fit them on the training subjects only, use
        ``base_dataset.set_task(task, split=SubjectSplit(subjects))``.
    """
    parts = SubjectSplit(subjects).split_indices(dataset.patient_to_index)
    return tuple(dataset.subset(index) for index in parts)  # type: ignore


def split_by_strat_fold(
    dataset: SampleDataset,
    train_folds: tuple[int, ...] | list[int] = tuple(range(1, 9)),
    val_folds: tuple[int, ...] | list[int] = (9,),
    test_folds: tuple[int, ...] | list[int] = (10,),
    fold_field: str = "strat_fold",
    folds: tuple[int, ...] | list[int] | None = None,
    check_patient_disjoint: bool = False,
):
    """Split a sample dataset using integer fold assignments.

    The recommended PTB-XL protocol uses folds 1–8 for training, fold 9 for
    validation, and fold 10 for testing. Official PTB-XL folds are
    patient-disjoint; this helper does not assume that of arbitrary data.
    Pass ``check_patient_disjoint=True`` to verify no ``patient_id`` appears
    in more than one of train/val/test (uses ``dataset.patient_to_index``).

    Pass ``folds`` (one integer per sample, aligned with dataset indices) to
    avoid decoding every sample via ``dataset[i]``. When omitted, fold values
    are read from ``sample[fold_field]``.

    Args:
        dataset (SampleDataset): A :class:`~pyhealth.datasets.SampleDataset`
            (or compatible object exposing ``subset`` and ``__getitem__``).
        train_folds (Tuple[int, ...] | List[int]): Folds assigned to train
            (default ``1..8``).
        val_folds (Tuple[int, ...] | List[int]): Folds assigned to validation
            (default ``9``).
        test_folds (Tuple[int, ...] | List[int]): Folds assigned to test
            (default ``10``).
        fold_field (str): Sample key holding the fold integer when ``folds``
            is not provided. Defaults to ``\"strat_fold\"``.
        folds (Tuple[int, ...] | List[int] | None): Optional precomputed fold
            for each index. Length must equal ``len(dataset)``.
        check_patient_disjoint (bool): If True, raise ``ValueError`` when a
            ``patient_id`` has samples in more than one split. Requires
            ``dataset.patient_to_index``. Defaults to False.

    Returns:
        tuple: ``(train_dataset, val_dataset, test_dataset)`` subsets.

    Raises:
        KeyError: If ``folds`` is omitted and a sample is missing ``fold_field``.
        TypeError: If ``check_patient_disjoint`` is True but the dataset has
            no ``patient_to_index``.
        ValueError: If fold sets overlap, ``folds`` has the wrong length, a
            sample fold is unassigned, or a patient leaks across splits.

    Examples:
        >>> # doctest: +SKIP
        >>> from pyhealth.datasets import split_by_strat_fold
        >>> train, val, test = split_by_strat_fold(sample_dataset)
    """
    train_set = {int(f) for f in train_folds}
    val_set = {int(f) for f in val_folds}
    test_set = {int(f) for f in test_folds}
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("train_folds, val_folds, and test_folds must be disjoint")

    n_samples = len(dataset)
    if folds is not None:
        if len(folds) != n_samples:
            raise ValueError(
                f"folds has length {len(folds)} but dataset has {n_samples} samples"
            )
        fold_values = [int(f) for f in folds]
    else:
        fold_values = []
        for i in range(n_samples):
            sample = dataset[i]
            if fold_field not in sample:
                raise KeyError(
                    f"sample is missing {fold_field!r}; pass folds= to avoid "
                    "decoding samples, or emit this field from the task"
                )
            fold_values.append(int(sample[fold_field]))

    train_index: list[int] = []
    val_index: list[int] = []
    test_index: list[int] = []
    for i, fold in enumerate(fold_values):
        if fold in train_set:
            train_index.append(i)
        elif fold in val_set:
            val_index.append(i)
        elif fold in test_set:
            test_index.append(i)
        else:
            raise ValueError(
                f"{fold_field}={fold} is not in train/val/test fold sets"
            )

    if check_patient_disjoint:
        patient_to_index = getattr(dataset, "patient_to_index", None)
        if patient_to_index is None:
            raise TypeError(
                "check_patient_disjoint=True requires dataset.patient_to_index"
            )
        split_of_index = {}
        for i in train_index:
            split_of_index[i] = "train"
        for i in val_index:
            split_of_index[i] = "val"
        for i in test_index:
            split_of_index[i] = "test"
        leaks = []
        for pid, indices in patient_to_index.items():
            splits = {split_of_index[i] for i in indices if i in split_of_index}
            if len(splits) > 1:
                leaks.append((str(pid), splits))
        if leaks:
            details = "; ".join(
                f"{pid} in {sorted(splits)}" for pid, splits in leaks
            )
            raise ValueError(
                "check_patient_disjoint: "
                f"{len(leaks)} patient(s) appear in multiple splits: {details}"
            )

    return (
        dataset.subset(train_index),  # type: ignore
        dataset.subset(val_index),  # type: ignore
        dataset.subset(test_index),  # type: ignore
    )


def split_by_sample(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float], List[float]],
    seed: Optional[int] = None,
    get_index: Optional[bool] = False,
):
    """Splits the dataset by sample

    Args:
        dataset: a `SampleDataset` object
        ratios: a list/tuple of ratios for train / val / test
        seed: random seed for shuffling the dataset
        get_index: if True, return three ``torch.Tensor`` index vectors
            instead of datasets

    Returns:
        train_dataset, val_dataset, test_dataset: ``SampleDataset`` views
            (``dataset.subset``) over the same processed samples, or index
            tensors if ``get_index`` is True.

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2} for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, test = split_by_sample(dataset, [0.5, 0.25, 0.25], seed=42)
        >>> [len(part) for part in (train, val, test)]
        [4, 2, 2]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=3)
    rng = np.random.default_rng(seed)
    index = np.arange(len(dataset))
    rng.shuffle(index)
    train_end = _cut_index(len(dataset), ratios[0])
    val_end = _cut_index(len(dataset), ratios[0] + ratios[1])
    train_index = index[:train_end]
    val_index = index[train_end:val_end]
    test_index = index[val_end:]
    train_dataset = dataset.subset(train_index) # type: ignore
    val_dataset = dataset.subset(val_index) # type: ignore
    test_dataset = dataset.subset(test_index) # type: ignore

    if get_index:
        return (
            torch.tensor(train_index),
            torch.tensor(val_index),
            torch.tensor(test_index),
        )
    else:
        return train_dataset, val_dataset, test_dataset


def split_by_visit_conformal(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float, float], List[float]],
    seed: Optional[int] = None,
):
    """Splits the dataset by visit (i.e., samples) for conformal prediction.

    Args:
        dataset: a `SampleDataset` object
        ratios: a list/tuple of ratios for train / val / cal / test
        seed: random seed for shuffling the dataset

    Returns:
        train_dataset, val_dataset, cal_dataset, test_dataset:
            ``SampleDataset`` views (``dataset.subset``) over the same
            processed samples.

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2} for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, cal, test = split_by_visit_conformal(
        ...     dataset, [0.5, 0.25, 0.125, 0.125], seed=42)
        >>> [len(part) for part in (train, val, cal, test)]
        [4, 2, 1, 1]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=4)
    rng = np.random.default_rng(seed)

    index = np.arange(len(dataset))
    rng.shuffle(index)

    # Calculate split points
    train_end = _cut_index(len(dataset), ratios[0])
    val_end = _cut_index(len(dataset), ratios[0] + ratios[1])
    cal_end = _cut_index(len(dataset), ratios[0] + ratios[1] + ratios[2])

    train_index = index[:train_end]
    val_index = index[train_end:val_end]
    cal_index = index[val_end:cal_end]
    test_index = index[cal_end:]

    train_dataset = dataset.subset(train_index) # type: ignore
    val_dataset = dataset.subset(val_index) # type: ignore
    cal_dataset = dataset.subset(cal_index) # type: ignore
    test_dataset = dataset.subset(test_index) # type: ignore

    return train_dataset, val_dataset, cal_dataset, test_dataset


def split_by_patient_conformal(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float, float], List[float]],
    seed: Optional[int] = None,
):
    """Splits the dataset by patient for conformal prediction.

    Args:
        dataset: a `SampleDataset` object
        ratios: a list/tuple of ratios for train / val / cal / test
        seed: random seed for shuffling the dataset

    Returns:
        train_dataset, val_dataset, cal_dataset, test_dataset:
            ``SampleDataset`` views (``dataset.subset``) over the same
            processed samples.

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2} for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, cal, test = split_by_patient_conformal(
        ...     dataset, [0.5, 0.25, 0.125, 0.125], seed=42)
        >>> [len(part) for part in (train, val, cal, test)]
        [4, 2, 1, 1]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=4)
    rng = np.random.default_rng(seed)

    # Sort first: dict order follows sample order, which callers may change.
    patient_indx = sorted(dataset.patient_to_index, key=str)
    num_patients = len(patient_indx)
    rng.shuffle(patient_indx)

    # Calculate split points
    train_end = _cut_index(num_patients, ratios[0])
    val_end = _cut_index(num_patients, ratios[0] + ratios[1])
    cal_end = _cut_index(num_patients, ratios[0] + ratios[1] + ratios[2])

    train_patient_indx = patient_indx[:train_end]
    val_patient_indx = patient_indx[train_end:val_end]
    cal_patient_indx = patient_indx[val_end:cal_end]
    test_patient_indx = patient_indx[cal_end:]

    train_index = list(
        chain(*[dataset.patient_to_index[i] for i in train_patient_indx])
    )
    val_index = list(chain(*[dataset.patient_to_index[i] for i in val_patient_indx]))
    cal_index = list(chain(*[dataset.patient_to_index[i] for i in cal_patient_indx]))
    test_index = list(chain(*[dataset.patient_to_index[i] for i in test_patient_indx]))

    train_dataset = dataset.subset(train_index) # type: ignore
    val_dataset = dataset.subset(val_index) # type: ignore
    cal_dataset = dataset.subset(cal_index) # type: ignore
    test_dataset = dataset.subset(test_index) # type: ignore

    return train_dataset, val_dataset, cal_dataset, test_dataset


def split_by_patient_conformal_tuh(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float], List[float]],
    seed: Optional[int] = None,
    get_index: Optional[bool] = False,
):
    """Splits a TUH EEG dataset by PATIENT within the TUH train partition.

    Unlike :func:`split_by_sample_conformal_tuh`, which shuffles windows
    independently, this function ensures that **all windows from a given patient
    stay in the same split** (train, val, or cal).  This prevents within-patient
    data leakage between training and calibration — a critical requirement for
    honest evaluation of conformal prediction methods, especially NCP, which
    relies on nearest-neighbor search in embedding space.

    The TUH corpus is designed so that each patient appears exclusively in either
    the training partition (265 patients for TUSZ) or the evaluation partition (50
    patients), never both.  The test set is therefore always the TUH eval
    partition (fixed, fully held-out patients).

    Args:
        dataset: a ``SampleDataset`` produced by ``EEGEventsTUEV`` or
            ``EEGAbnormalTUAB``.  Each sample must carry a ``"split"`` field
            (``"train"`` or ``"eval"``) and the dataset must have a
            ``patient_to_index`` mapping.
        ratios: fraction of *patients* in the TUH train partition to assign to
            train / val / cal respectively.  Must be a length-3 sequence summing
            to 1.0.
        seed: random seed used to shuffle the patient list.
        get_index: if ``True``, return four :class:`torch.Tensor` index vectors
            instead of datasets.

    Returns:
        ``(train_dataset, val_dataset, cal_dataset, test_dataset)``

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2, "split": "train" if i < 6 else "eval"}
        ...            for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, cal, test = split_by_patient_conformal_tuh(
        ...     dataset, [0.5, 0.25, 0.25], seed=42)
        >>> [len(part) for part in (train, val, cal, test)]
        [3, 1, 2, 2]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=3)

    # Bucket patients by partition using dataset.patient_to_index (fast path).
    # TUH guarantees each patient is in exactly one partition, so inspecting the
    # first sample per patient is sufficient.
    train_patient_to_indices: dict = {}
    test_list: List[int] = []

    for pid, indices in dataset.patient_to_index.items():
        first_sample = dataset[indices[0]]
        assert "split" in first_sample, (
            f"Patient {pid}: sample missing 'split' field. "
            "Use EEGEventsTUEV or EEGAbnormalTUAB to build the dataset."
        )
        if first_sample["split"] == "train":
            train_patient_to_indices[pid] = list(indices)
        else:
            test_list.extend(list(indices))

    # Shuffle patients deterministically
    patient_ids = sorted(train_patient_to_indices, key=str)
    rng = np.random.default_rng(seed)
    rng.shuffle(patient_ids)

    n = len(patient_ids)
    train_end = _cut_index(n, ratios[0])
    val_end = _cut_index(n, ratios[0] + ratios[1])

    train_pids = patient_ids[:train_end]
    val_pids = patient_ids[train_end:val_end]
    cal_pids = patient_ids[val_end:]

    train_index = np.array(list(chain(*[train_patient_to_indices[p] for p in train_pids])))
    val_index = np.array(list(chain(*[train_patient_to_indices[p] for p in val_pids])))
    cal_index = np.array(list(chain(*[train_patient_to_indices[p] for p in cal_pids])))
    test_index = np.array(test_list)

    if get_index:
        return (
            torch.tensor(train_index),
            torch.tensor(val_index),
            torch.tensor(cal_index),
            torch.tensor(test_index),
        )
    else:
        return (
            dataset.subset(train_index),  # type: ignore
            dataset.subset(val_index),    # type: ignore
            dataset.subset(cal_index),    # type: ignore
            dataset.subset(test_index),   # type: ignore
        )


def split_by_sample_conformal_tuh(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float], List[float]],
    seed: Optional[int] = None,
    get_index: Optional[bool] = False,
):
    """Splits a TUH EEG dataset (TUEV/TUAB) using its pre-defined train/eval split.

    Args:
        dataset: a ``SampleDataset`` object produced by ``EEGEventsTUEV`` or ``EEGAbnormalTUAB``
        ratios: the fraction of the train pool assigned to train / val / cal respectively
        seed: random seed for shuffling the train pool
        get_index: if True, return four ``torch.Tensor`` index vectors instead
            of datasets

    Returns:
        train_dataset, val_dataset, cal_dataset, test_dataset

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2, "split": "train" if i < 6 else "eval"}
        ...            for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, cal, test = split_by_sample_conformal_tuh(
        ...     dataset, [0.5, 0.25, 0.25], seed=42)
        >>> [len(part) for part in (train, val, cal, test)]
        [3, 1, 2, 2]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=3)

    # verify every sample has the required "split" field
    for i in range(len(dataset)):
        assert "split" in dataset[i], (
            f"Sample {i} is missing the 'split' field. "
            "Make sure you used EEGEventsTUEV or EEGAbnormalTUAB to build the dataset."
        )

    train_pool: List[int] = []
    test_list: List[int] = []
    for i in range(len(dataset)):
        if dataset[i]["split"] == "train":
            train_pool.append(i)
        else:
            test_list.append(i)

    # shuffle only the train pool
    rng = np.random.default_rng(seed)
    train_arr = np.array(train_pool)
    rng.shuffle(train_arr)

    # Slice into train / val / cal.
    n = len(train_arr)
    train_end = _cut_index(n, ratios[0])
    val_end = _cut_index(n, ratios[0] + ratios[1])

    train_index = train_arr[:train_end]
    val_index = train_arr[train_end:val_end]
    cal_index = train_arr[val_end:]
    test_index = np.array(test_list)

    if get_index:
        return (
            torch.tensor(train_index),
            torch.tensor(val_index),
            torch.tensor(cal_index),
            torch.tensor(test_index),
        )
    else:
        return (
            dataset.subset(train_index),  # type: ignore
            dataset.subset(val_index),    # type: ignore
            dataset.subset(cal_index),    # type: ignore
            dataset.subset(test_index),   # type: ignore
        )


def split_by_patient_tuh(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float], List[float]],
    seed: Optional[int] = None,
    get_index: Optional[bool] = False,
):
    """Splits a TUH EEG dataset by PATIENT within the TUH train partition.

    Like :func:`split_by_patient_conformal_tuh` but returns a 3-way split
    (train / val / test) instead of 4-way (train / val / cal / test).  The
    test set is always the TUH eval partition; no calibration set is produced.

    Ensures that **all windows from a given patient stay in the same split**
    (train or val), preventing within-patient data leakage.

    Args:
        dataset: a ``SampleDataset`` produced by ``EEGEventsTUEV`` or
            ``EEGAbnormalTUAB``.  Each sample must carry a ``"split"`` field
            (``"train"`` or ``"eval"``) and the dataset must have a
            ``patient_to_index`` mapping.
        ratios: fraction of *patients* in the TUH train partition to assign to
            train / val respectively.  Must be a length-2 sequence summing
            to 1.0.
        seed: random seed used to shuffle the patient list.
        get_index: if ``True``, return three :class:`torch.Tensor` index
            vectors instead of datasets.

    Returns:
        ``(train_dataset, val_dataset, test_dataset)``

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2, "split": "train" if i < 6 else "eval"}
        ...            for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, test = split_by_patient_tuh(dataset, [0.5, 0.5], seed=42)
        >>> [len(part) for part in (train, val, test)]
        [3, 3, 2]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=2)

    train_patient_to_indices: dict = {}
    test_list: List[int] = []

    for pid, indices in dataset.patient_to_index.items():
        first_sample = dataset[indices[0]]
        assert "split" in first_sample, (
            f"Patient {pid}: sample missing 'split' field. "
            "Use EEGEventsTUEV or EEGAbnormalTUAB to build the dataset."
        )
        if first_sample["split"] == "train":
            train_patient_to_indices[pid] = list(indices)
        else:
            test_list.extend(list(indices))

    patient_ids = sorted(train_patient_to_indices, key=str)
    rng = np.random.default_rng(seed)
    rng.shuffle(patient_ids)

    n = len(patient_ids)
    train_end = _cut_index(n, ratios[0])

    train_pids = patient_ids[:train_end]
    val_pids = patient_ids[train_end:]

    train_index = np.array(
        list(chain(*[train_patient_to_indices[p] for p in train_pids]))
    )
    val_index = np.array(
        list(chain(*[train_patient_to_indices[p] for p in val_pids]))
    )
    test_index = np.array(test_list)

    if get_index:
        return (
            torch.tensor(train_index),
            torch.tensor(val_index),
            torch.tensor(test_index),
        )
    else:
        return (
            dataset.subset(train_index),  # type: ignore
            dataset.subset(val_index),    # type: ignore
            dataset.subset(test_index),   # type: ignore
        )


def split_by_sample_tuh(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float], List[float]],
    seed: Optional[int] = None,
    get_index: Optional[bool] = False,
):
    """Splits a TUH EEG dataset (TUEV/TUAB) using its pre-defined split.

    Like :func:`split_by_sample_conformal_tuh` but returns a 3-way split
    (train / val / test) instead of 4-way (train / val / cal / test).  The
    test set is always the TUH eval partition; no calibration set is produced.

    Args:
        dataset: a ``SampleDataset`` object produced by ``EEGEventsTUEV`` or
            ``EEGAbnormalTUAB``
        ratios: the fraction of the train pool assigned to train / val
            respectively.  Must be a length-2 sequence summing to 1.0.
        seed: random seed for shuffling the train pool
        get_index: if True, return three ``torch.Tensor`` index vectors instead
            of datasets

    Returns:
        train_dataset, val_dataset, test_dataset

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2, "split": "train" if i < 6 else "eval"}
        ...            for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, test = split_by_sample_tuh(dataset, [0.5, 0.5], seed=42)
        >>> [len(part) for part in (train, val, test)]
        [3, 3, 2]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=2)

    for i in range(len(dataset)):
        assert "split" in dataset[i], (
            f"Sample {i} is missing the 'split' field. "
            "Use EEGEventsTUEV or EEGAbnormalTUAB to build the dataset."
        )

    train_pool: List[int] = []
    test_list: List[int] = []
    for i in range(len(dataset)):
        if dataset[i]["split"] == "train":
            train_pool.append(i)
        else:
            test_list.append(i)

    rng = np.random.default_rng(seed)
    train_arr = np.array(train_pool)
    rng.shuffle(train_arr)

    n = len(train_arr)
    train_end = _cut_index(n, ratios[0])

    train_index = train_arr[:train_end]
    val_index = train_arr[train_end:]
    test_index = np.array(test_list)

    if get_index:
        return (
            torch.tensor(train_index),
            torch.tensor(val_index),
            torch.tensor(test_index),
        )
    else:
        return (
            dataset.subset(train_index),  # type: ignore
            dataset.subset(val_index),    # type: ignore
            dataset.subset(test_index),   # type: ignore
        )


def split_by_sample_conformal(
    dataset: SampleDataset,
    ratios: Union[Tuple[float, float, float, float], List[float]],
    seed: Optional[int] = None,
    get_index: Optional[bool] = False,
):
    """Splits the dataset by sample for conformal prediction.

    Args:
        dataset: a `SampleDataset` object
        ratios: a list/tuple of ratios for train / val / cal / test
        seed: random seed for shuffling the dataset
        get_index: if True, return indices instead of datasets

    Returns:
        train_dataset, val_dataset, cal_dataset, test_dataset:
            ``SampleDataset`` views (``dataset.subset``) over the same
            processed samples, or four index tensors if ``get_index`` is True.

    Raises:
        TypeError: If ``ratios`` has an unsupported container or element type.
        ValueError: If its length, components, or total is invalid.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [{"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i,
        ...             "label": i % 2} for i in range(8)]
        >>> dataset = create_sample_dataset(samples, {"feature": "raw"}, {"label": "raw"})
        >>> train, val, cal, test = split_by_sample_conformal(
        ...     dataset, [0.5, 0.25, 0.125, 0.125], seed=42)
        >>> [len(part) for part in (train, val, cal, test)]
        [4, 2, 1, 1]

    Note:
        The processors of ``dataset`` (vocabularies, learned statistics) were
        fitted on all of its samples, so every part shaped them. To fit them on
        the training part only, split inside ``set_task`` instead:
        ``base_dataset.set_task(task, split=...)`` with :class:`PatientSplit`
        or a custom :class:`Split`.
    """
    _validate_ratios(ratios, expected_length=4)
    rng = np.random.default_rng(seed)

    index = np.arange(len(dataset))
    rng.shuffle(index)

    # Calculate split points
    train_end = _cut_index(len(dataset), ratios[0])
    val_end = _cut_index(len(dataset), ratios[0] + ratios[1])
    cal_end = _cut_index(len(dataset), ratios[0] + ratios[1] + ratios[2])

    train_index = index[:train_end]
    val_index = index[train_end:val_end]
    cal_index = index[val_end:cal_end]
    test_index = index[cal_end:]

    if get_index:
        return (
            torch.tensor(train_index),
            torch.tensor(val_index),
            torch.tensor(cal_index),
            torch.tensor(test_index),
        )
    else:
        train_dataset = dataset.subset(train_index) # type: ignore
        val_dataset = dataset.subset(val_index) # type: ignore
        cal_dataset = dataset.subset(cal_index) # type: ignore
        test_dataset = dataset.subset(test_index) # type: ignore
        return train_dataset, val_dataset, cal_dataset, test_dataset
