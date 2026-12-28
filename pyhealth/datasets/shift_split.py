"""A split that trains on one population and tests on another (RQ3 shift).

Used by the RQ3 shift protocols (hospital, temporal and dataset shift): input
processors are fitted on source training patients only, and the target
patients form a separate, shifted test part.
"""

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Any

import numpy as np
import polars as pl

from .splitter import PatientSplit, Split

logger = logging.getLogger(__name__)

type GroupSpec = str | int | Sequence[str | int]
"""One group value, or several, naming a population (e.g. ``"A"``)."""


def _as_groups(spec: GroupSpec, name: str) -> tuple[str, ...]:
    """Normalises one group value or a list of them to sorted strings."""
    values = [spec] if isinstance(spec, (str, int)) else list(spec)
    groups = tuple(sorted({str(value) for value in values}))
    if not groups:
        raise ValueError(f"ShiftSplit {name} names no group.")
    return groups


def patient_groups(dataset: Any, attribute: str) -> dict[str, str]:
    """Reads one group value per patient from a dataset attribute.

    Args:
        dataset: A loaded :class:`~pyhealth.datasets.BaseDataset`.
        attribute: ``"<table>/<column>"``, e.g. ``"patients/hospital"`` for
            :class:`~pyhealth.datasets.PhysioNet2019Dataset`,
            ``"patient/hospitalid"`` for eICU or
            ``"patients/anchor_year_group"`` for MIMIC-IV. Values are
            compared as strings.

    Returns:
        Patient ID to its group value. Patients whose value is missing are
        left out.

    Raises:
        ValueError: If ``attribute`` is not ``"<table>/<column>"``, or a
            patient has more than one value (the split would be ambiguous).

    Examples:
        >>> from pyhealth.datasets import PhysioNet2019Dataset
        >>> from pyhealth.datasets.shift_split import patient_groups
        >>> dataset = PhysioNet2019Dataset(root="data/physionet2019")  # doctest: +SKIP
        >>> patient_groups(dataset, "patients/hospital")["p000001"]  # doctest: +SKIP
        'A'
    """
    table, sep, column = attribute.partition("/")
    if not sep or not table or not column:
        raise ValueError(f"attribute must be '<table>/<column>', got {attribute!r}.")
    rows = (
        dataset.global_event_df.filter(pl.col("event_type") == table)
        .select(
            pl.col("patient_id").cast(pl.Utf8),
            pl.col(attribute).cast(pl.Utf8).alias("group"),
        )
        .drop_nulls()
        .unique()
        .collect()
    )
    conflicting = (
        rows.group_by("patient_id").len().filter(pl.col("len") > 1)["patient_id"]
    )
    if len(conflicting):
        examples = sorted(conflicting.to_list())[:5]
        raise ValueError(
            f"{len(conflicting)} patients have more than one {attribute!r} value "
            f"(e.g. {examples}); a shift split needs one group per patient."
        )
    return dict(zip(rows["patient_id"].to_list(), rows["group"].to_list()))


@dataclass(frozen=True)
class ShiftSplit(Split):
    """A patient split that trains on source groups and tests on target groups.

    Source patients are split by :class:`PatientSplit` with ``ratios`` and
    ``seed``, so they get exactly the parts ``PatientSplit`` would give them
    alone (usually train, validation and in-distribution test). Every target
    patient then goes into one last part, the shifted test. Patients in
    neither population are left out. Reusing ``PatientSplit`` for the source
    cut, its ratio check and its cache-key entry is deliberate: the source
    parts follow the same cut rule as a plain patient split with the same
    seed, so a model's in-distribution score is comparable with PyHealth's
    usual random-split results.

    ``set_task`` fits processors on part 0 only, so with this split no target
    patient shapes the input processors (code vocabularies, learned input
    statistics). Label vocabularies are the exception: ``set_task`` builds them
    from every part by design (see ``LabelProcessor.fit_test``), so they cover
    target labels too. Statistics a task computes itself, outside the
    processors, are not covered either.

    Unlike :func:`~pyhealth.tasks.physionet2019_sepsis.split_by_hospital`,
    which splits an already processed ``SampleDataset`` whose processors saw
    both hospitals, this is a :class:`Split` for ``set_task``. It works for any
    patient attribute (PhysioNet 2019 hospital, eICU ``hospitalid``, MIMIC-IV
    ``anchor_year_group``), and it keeps an in-distribution test part, so the
    loss under shift can be measured.

    Args:
        groups: Patient ID to group value, e.g. from :func:`patient_groups`.
            Stored as sorted ``(patient, group)`` string pairs.
        source: Group value(s) of the training population.
        target: Group value(s) of the shifted test population; disjoint from
            ``source``.
        ratios: Fractions of source patients per part, training part first,
            e.g. ``(0.8, 0.1, 0.1)`` for train, validation, in-distribution
            test.
        seed: Seed of the source split.

    Raises:
        ValueError: If ``source`` or ``target`` is empty, they share a group,
            or ``ratios`` is invalid (see :class:`PatientSplit`).

    Examples:
        >>> from pyhealth.datasets import ShiftSplit
        >>> groups = {f"a{i}": "A" for i in range(10)} | {"b0": "B", "b1": "B"}
        >>> split = ShiftSplit(groups, source="A", target="B", seed=0)
        >>> index = {pid: [i] for i, pid in enumerate(sorted(groups))}
        >>> train, val, id_test, shifted = split.split_indices(index)
        >>> len(train), len(val), len(id_test), shifted.tolist()
        (8, 1, 1, [10, 11])
    """

    groups: Mapping[str, str]
    source: GroupSpec
    target: GroupSpec
    ratios: Sequence[float] = (0.8, 0.1, 0.1)
    seed: int = 0

    def __post_init__(self) -> None:
        """Normalises groups, source and target, and validates the ratios."""
        source = _as_groups(self.source, "source")
        target = _as_groups(self.target, "target")
        shared = sorted(set(source) & set(target))
        if shared:
            raise ValueError(f"ShiftSplit source and target share groups {shared}.")
        patient_split = PatientSplit(ratios=self.ratios, seed=self.seed)
        pairs = tuple(sorted((str(p), str(g)) for p, g in dict(self.groups).items()))
        object.__setattr__(self, "groups", pairs)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "ratios", patient_split.ratios)

    @classmethod
    def from_dataset(
        cls,
        dataset: Any,
        attribute: str,
        source: GroupSpec,
        target: GroupSpec,
        ratios: Sequence[float] = (0.8, 0.1, 0.1),
        seed: int = 0,
    ) -> "ShiftSplit":
        """Builds the split from a dataset attribute (see :func:`patient_groups`).

        Examples:
            >>> from pyhealth.datasets import PhysioNet2019Dataset, ShiftSplit
            >>> dataset = PhysioNet2019Dataset(root="data/physionet2019")  # doctest: +SKIP
            >>> split = ShiftSplit.from_dataset(
            ...     dataset, "patients/hospital", source="A", target="B", seed=42
            ... )  # doctest: +SKIP
        """
        return cls(patient_groups(dataset, attribute), source, target, ratios, seed)

    def to_dict(self) -> dict:
        """JSON description, used in cache keys and metadata.

        ``groups_sha256`` fingerprints the patient-to-group map, so the cache
        key changes whenever any patient's group does.
        """
        digest = hashlib.sha256(json.dumps(self.groups).encode("utf-8")).hexdigest()
        return {
            "kind": "shift",
            "source": list(self.source),
            "target": list(self.target),
            "source_split": PatientSplit(ratios=self.ratios, seed=self.seed).to_dict(),
            "groups_sha256": digest,
        }

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Splits source patients by ratio and puts target patients last.

        Args:
            patient_to_index: Patient ID to the indices of its samples.

        Returns:
            One sorted ``int64`` array per ratio for the source patients, then
            one for all target patients.

        Raises:
            ValueError: If no patient with samples is in the source, or none
                is in the target.
        """
        groups = dict(self.groups)
        source, target = set(self.source), set(self.target)
        source_index: dict[str, Sequence[int]] = {}
        target_patients: list[str] = []
        left_out = 0
        for patient, indices in patient_to_index.items():
            group = groups.get(str(patient))
            if group in source:
                source_index[patient] = indices
            elif group in target:
                target_patients.append(patient)
            else:
                left_out += 1
        if not source_index:
            raise ValueError(
                f"No patient with samples is in source groups {sorted(source)}."
            )
        if not target_patients:
            raise ValueError(
                f"No patient with samples is in target groups {sorted(target)}."
            )
        if left_out:
            logger.info(
                "ShiftSplit left out %d patients in neither population.", left_out
            )
        parts = PatientSplit(ratios=self.ratios, seed=self.seed).split_indices(
            source_index
        )
        shifted = np.fromiter(
            chain.from_iterable(patient_to_index[p] for p in target_patients),
            dtype=np.int64,
        )
        shifted.sort()
        return [*parts, shifted]
