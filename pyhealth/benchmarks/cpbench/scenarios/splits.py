"""Deployment-shift scenarios: train and calibrate on some sites or periods, test on others.

A random patient split makes calibration and test exchangeable, which is the one setting
split conformal prediction guarantees. Real deployments shift: a new hospital, a later
period. :class:`ShiftSplit` holds out whole groups of patients (hospitals, time periods,
recording sites) as the test part, and splits the remaining patients at random into
training and calibration. Calibration is then *source* data and the test part is
*target* data, so the gap between nominal and observed coverage measures the shift.

The groups come from a column of a registered dataset (its ``shift_axes``), looked up
through the dataset registry, so the split's parameters name the dataset and axis and
contain no file path: the same scenario has the same identity on every machine.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from pyhealth.datasets import Split

from ..registry.datasets import get_spec, resolve_root

logger = logging.getLogger(__name__)


def _table_path(root: Path, relative: str) -> Path:
    """The file, trying the name as given and with ``.gz`` added or removed."""
    candidates = [root / relative]
    candidates.append(
        root / relative[:-3] if relative.endswith(".gz") else root / (relative + ".gz")
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no table {relative!r} (or its .gz variant) under {root}")


@lru_cache(maxsize=16)
def _read_groups(path: str, patient_column: str, column: str) -> dict[str, str]:
    frame = pd.read_csv(path, usecols=[patient_column, column], dtype=str)
    frame = frame.dropna(subset=[patient_column, column])
    distinct = frame.groupby(patient_column)[column].nunique()
    if (distinct > 1).any():
        logger.warning(
            "%d patients appear in more than one %s group in %s; their first group is used",
            int((distinct > 1).sum()), column, path,
        )
    return frame.drop_duplicates(subset=[patient_column]).set_index(patient_column)[column].to_dict()


@lru_cache(maxsize=16)
def _read_lookup(path: str, key: str, column: str) -> dict[str, str]:
    frame = pd.read_csv(path, usecols=[key, column], dtype=str).dropna()
    return frame.set_index(key)[column].to_dict()


def patient_groups(
    dataset: str,
    axis: str,
    *,
    roots: Mapping[str, os.PathLike] | None = None,
    specs=None,
) -> dict[str, str]:
    """Group of every patient along a registered shift axis.

    Args:
        dataset: Registered dataset name.
        axis: One of the dataset's ``shift_axes`` (for example ``"site"``).
        roots: Optional dataset root overrides, as for the registry.
        specs: Specs to use instead of the packaged registry.

    Returns:
        Mapping from patient id (a string) to group label (a string). A patient that
        appears in several groups gets the first. On an axis with a ``lookup``,
        a value the second table lacks or leaves blank is the group ``"unknown"``.

    Raises:
        ValueError: If the dataset does not declare the axis or its source.
        DatasetRootError: If the dataset root cannot be resolved.

    Examples:
        >>> groups = patient_groups("mimic4", "anchor_year_group")  # doctest: +SKIP
    """
    spec = get_spec(dataset, specs)
    if axis not in spec.shift_axes:
        raise ValueError(
            f"dataset {dataset!r} has no shift axis {axis!r}; it declares {sorted(spec.shift_axes)}"
        )
    source = spec.axis_sources.get(axis)
    if source is None:
        raise ValueError(f"dataset {dataset!r} declares axis {axis!r} without a source to read")
    root = resolve_root(spec, roots)
    path = _table_path(root, source["file"])
    groups = dict(_read_groups(str(path), source["patient_id"], source["column"]))
    lookup = source.get("lookup")
    if lookup:
        table = _read_lookup(
            str(_table_path(root, lookup["file"])), source["column"], lookup["column"]
        )
        groups = {patient: table.get(value, "unknown") for patient, value in groups.items()}
    return groups


def available_groups(dataset: str, axis: str, **kwargs) -> dict[str, int]:
    """Group labels along an axis with their patient counts, in sorted order.

    Examples:
        >>> counts = available_groups("mimic4", "anchor_year_group")  # doctest: +SKIP
    """
    counts: dict[str, int] = {}
    for group in patient_groups(dataset, axis, **kwargs).values():
        counts[group] = counts.get(group, 0) + 1
    return dict(sorted(counts.items()))


def _hold_out(patient_to_index, groups, test_groups, ratios, seed) -> list[np.ndarray]:
    """Test: the patients of ``test_groups``; the rest split at random by ``ratios``."""
    held_out = set(test_groups)
    source: list[str] = []
    target: list[str] = []
    for patient in patient_to_index:
        group = groups.get(str(patient))
        if group is None:
            continue
        (target if group in held_out else source).append(patient)
    if not source or not target:
        raise ValueError(
            f"the shift scenario leaves {len(source)} source and {len(target)} target patients; "
            "both parts need patients"
        )
    source.sort(key=str)
    order = np.random.default_rng(seed).permutation(len(source))
    parts = len(ratios)
    if len(source) < parts:
        raise ValueError(f"{len(source)} source patients cannot fill {parts} parts")
    cuts = [0]
    for index, share in enumerate(np.cumsum(ratios)[:-1]):
        low, high = cuts[-1] + 1, len(source) - (parts - 1 - index)
        cuts.append(min(max(round(float(share) * len(source)), low), high))
    cuts.append(len(source))
    shares = [[source[i] for i in order[a:b]] for a, b in itertools.pairwise(cuts)]

    def indices(patients: Sequence[str]) -> np.ndarray:
        collected: list[int] = []
        for patient in patients:
            collected.extend(patient_to_index[patient])
        return np.array(sorted(collected), dtype=np.int64)

    return [indices(share) for share in shares] + [indices(target)]


@dataclass(frozen=True)
class ShiftSplit(Split):
    """Hold out whole groups as the test part; split the rest at random.

    Parts are returned in the order ``set_task`` expects: training, calibration, test,
    or with three ratios training, validation (for tuning), calibration, test.
    Patients with no group along the axis are left out of every part.

    Attributes:
        dataset: Registered dataset name.
        axis: A shift axis the dataset declares.
        test_groups: Group labels (strings) that form the test part.
        ratios: Training and calibration shares of the remaining (source) patients, or
            training, validation and calibration shares.
        seed: Seed of the random training/calibration assignment.
        roots: Optional data roots, ``{dataset name: folder}``. Without them the root
            is found as for the dataset registry (environment or roots file).

    Examples:
        >>> split = ShiftSplit("eicu", "site", ["59"], ratios=[0.75, 0.25], seed=1)  # doctest: +SKIP
        >>> split.to_dict()["kind"]  # doctest: +SKIP
        'shift'
    """

    dataset: str
    axis: str
    test_groups: tuple[str, ...]
    ratios: tuple[float, ...] = (0.75, 0.25)
    seed: int = 0
    #: Data roots, as for :func:`patient_groups`. Where the data lives is not part of
    #: the split, so they are left out of ``to_dict`` and of comparisons.
    roots: Mapping[str, os.PathLike] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.test_groups, str):  # it would be split into characters
            raise ValueError(f"test_groups must be a list of groups, got the string {self.test_groups!r}")  # noqa: TRY004 - a bad config value is a ValueError here
        groups = tuple(str(g) for g in self.test_groups)
        if not groups or len(set(groups)) != len(groups):
            raise ValueError("test_groups must be a nonempty list of distinct groups")
        object.__setattr__(self, "test_groups", groups)
        ratios = tuple(float(r) for r in self.ratios)
        if len(ratios) not in (2, 3) or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-9:
            raise ValueError(
                f"ratios must be two or three positive values summing to 1, got {ratios}"
            )
        object.__setattr__(self, "ratios", ratios)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")  # noqa: TRY004 - a bad config value is a ValueError here

    def _groups(self) -> dict[str, str]:
        return patient_groups(self.dataset, self.axis, roots=self.roots)

    def split_indices(self, patient_to_index: Mapping[str, Sequence[int]]) -> list[np.ndarray]:
        groups = self._groups()
        unknown = set(self.test_groups) - set(groups.values())
        if unknown:
            raise ValueError(
                f"{sorted(unknown)} are not groups of {self.dataset}.{self.axis}; "
                f"available: {sorted(set(groups.values()))}"
            )
        return _hold_out(patient_to_index, groups, self.test_groups, self.ratios, self.seed)

    def to_dict(self) -> dict:
        digest = hashlib.sha256(
            "\n".join(f"{p}\t{g}" for p, g in sorted(self._groups().items())).encode()
        ).hexdigest()
        return {
            "kind": "shift",
            "dataset": self.dataset,
            "axis": self.axis,
            "test_groups": sorted(self.test_groups),
            "ratios": list(self.ratios),
            "seed": self.seed,
            "groups_sha256": digest,
        }


@dataclass(frozen=True)
class SiteSplit(Split):
    """Hold out whole sites of a :class:`~pyhealth.datasets.PooledDataset`.

    The site of a patient is the part of its id before ``":"``. Parts are returned as
    :class:`ShiftSplit` returns them: training, calibration, test, or with three
    ratios training, validation, calibration, test.

    Attributes:
        test_sites: Sites that form the test part.
        ratios: Shares of the remaining patients.
        seed: Seed of their random assignment.

    Examples:
        >>> SiteSplit(["eicu"], seed=1).to_dict()["kind"]
        'site'
    """

    test_sites: tuple[str, ...]
    ratios: tuple[float, ...] = (0.75, 0.25)
    seed: int = 0

    def __post_init__(self) -> None:
        checked = ShiftSplit("pooled", "site", self.test_sites, self.ratios, self.seed)
        object.__setattr__(self, "test_sites", checked.test_groups)
        object.__setattr__(self, "ratios", checked.ratios)

    def split_indices(self, patient_to_index: Mapping[str, Sequence[int]]) -> list[np.ndarray]:
        unprefixed = sum(":" not in str(p) for p in patient_to_index)
        if unprefixed:
            raise ValueError(
                f"{unprefixed} patient ids carry no 'site:' prefix; SiteSplit is for pooled data"
            )
        groups = {str(p): str(p).split(":", 1)[0] for p in patient_to_index}
        unknown = set(self.test_sites) - set(groups.values())
        if unknown:
            raise ValueError(
                f"{sorted(unknown)} are not sites of the data; found {sorted(set(groups.values()))}"
            )
        return _hold_out(patient_to_index, groups, self.test_sites, self.ratios, self.seed)

    def to_dict(self) -> dict:
        return {
            "kind": "site",
            "test_sites": list(self.test_sites),
            "ratios": list(self.ratios),
            "seed": self.seed,
        }
