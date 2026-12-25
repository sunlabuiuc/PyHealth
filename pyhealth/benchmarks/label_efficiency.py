# Author: Junwei He
# Description: RQ1 label-efficiency split and benchmark protocol (BTY-81).

"""Label-efficiency split and benchmark protocol for PyHealth tasks.

Implements the RQ1 label-efficiency protocol (:doc:`/research/rq1_foundation_models`):
models are trained on 1%, 5%, 10%, 25% and 100% of training patients with a
fixed deterministic nested subsample per seed, while the validation and test
splits remain unchanged across fractions.

Passing :class:`LabelEfficiencySplit` to ``BaseDataset.set_task(task, split=...)``
fits all feature processors (vocabularies, normalizers, imputers) strictly on
the subsampled training patients for each fraction, preventing preprocessing
leakage from unused training patients as well as validation and test patients.
"""

import gc
import inspect
import json
import logging
import math
import pickle
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import chain
from numbers import Real
from pathlib import Path
from typing import Any, override

import numpy as np

from pyhealth.datasets.sample_dataset import SampleDataset
from pyhealth.datasets.splitter import _CUT_RULE, PatientSplit, Split, _cut_index

from ._serialization import _resolve
from .base import Evaluation, Result
from .model import (
    ModelBenchmark,
    _save_processors_and_split,
    _write_json,
    summarize,
)

logger = logging.getLogger(__name__)

#: Standard RQ1 training-patient fractions (1%, 5%, 10%, 25% and 100%).
LABEL_EFFICIENCY_FRACTIONS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 1.0)

#: Standard RQ1 evaluation split seeds.
LABEL_EFFICIENCY_SEEDS: tuple[int, ...] = (42, 1337, 2024)

# Stored in ``LabelEfficiencySplit.to_dict`` so a rule change invalidates stale caches.
_SUBSAMPLE_RULE = "round(n * fraction) clamped to [min(n, min_patients), n]"


def _validate_fraction(fraction: float) -> float:
    """Validates a training-patient fraction in ``(0.0, 1.0]``."""
    if isinstance(fraction, (bool, np.bool_)) or not isinstance(fraction, Real):
        raise TypeError(
            f"fraction must be a real number in (0, 1], not {type(fraction).__name__}."
        )
    value = float(fraction)
    if not math.isfinite(value):
        raise ValueError(f"fraction must be finite, got {fraction!r}.")
    if not (0.0 < value <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {value}.")
    if math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return 1.0
    return value


def _validate_seed(seed: int) -> int:
    """Validates an integer RNG seed (rejecting booleans)."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, not {type(seed).__name__}.")
    return int(seed)


def _validate_min_patients(min_patients: int) -> int:
    """Validates the minimum number of retained training patients (>= 1)."""
    if isinstance(min_patients, (bool, np.bool_)) or not isinstance(
        min_patients, (int, np.integer)
    ):
        raise TypeError(
            f"min_patients must be an integer >= 1, not {type(min_patients).__name__}."
        )
    value = int(min_patients)
    if value < 1:
        raise ValueError(f"min_patients must be >= 1, got {value}.")
    return value


def _validate_fractions(fractions: Sequence[float]) -> tuple[float, ...]:
    """Validates a non-empty sequence of unique training-patient fractions."""
    if isinstance(fractions, (str, bytes)) or not isinstance(
        fractions, (Sequence, np.ndarray)
    ):
        raise TypeError("fractions must be a sequence of real numbers in (0, 1].")
    validated: list[float] = []
    seen: set[float] = set()
    for raw in fractions:
        val = _validate_fraction(raw)
        if val in seen:
            raise ValueError(f"Duplicate training fraction {val} in fractions.")
        seen.add(val)
        validated.append(val)
    if not validated:
        raise ValueError("fractions must contain at least one value in (0, 1].")
    return tuple(validated)


def subsample_patient_count(
    n_patients: int,
    fraction: float,
    min_patients: int = 1,
) -> int:
    """Returns how many of ``n_patients`` training patients to keep at ``fraction``.

    Uses ``round(n_patients * fraction)`` clamped to
    ``[min(n_patients, min_patients), n_patients]``. At ``fraction == 1.0``,
    all ``n_patients`` are kept; for ``n_patients > 0`` and small fractions,
    at least ``min(n_patients, min_patients)`` patients are retained so the
    training split is never empty.

    Args:
        n_patients: Total number of full (100%) training patients (``>= 0``).
        fraction: Fraction of training patients to retain, in ``(0, 1]``.
        min_patients: Minimum number of training patients when ``n_patients > 0``
            (default ``1``).

    Returns:
        Number of training patients to select, between ``0`` and ``n_patients``.

    Raises:
        TypeError: If any argument has an invalid type (e.g., boolean).
        ValueError: If ``n_patients < 0``, ``fraction`` is outside ``(0, 1]``,
            or ``min_patients < 1``.

    Examples:
        >>> from pyhealth.benchmarks import (
        ...     LABEL_EFFICIENCY_FRACTIONS,
        ...     subsample_patient_count,
        ... )
        >>> [subsample_patient_count(100, f) for f in LABEL_EFFICIENCY_FRACTIONS]
        [1, 5, 10, 25, 100]
        >>> subsample_patient_count(10, 0.01, min_patients=1)
        1
    """
    if isinstance(n_patients, (bool, np.bool_)) or not isinstance(
        n_patients, (int, np.integer)
    ):
        raise TypeError(
            f"n_patients must be a non-negative integer, not {type(n_patients).__name__}."
        )
    total = int(n_patients)
    if total < 0:
        raise ValueError(f"n_patients must be non-negative, got {total}.")
    frac = _validate_fraction(fraction)
    floor_count = _validate_min_patients(min_patients)
    if total == 0:
        return 0
    if frac == 1.0:
        return total
    raw = round(total * frac)
    return min(total, max(min(total, floor_count), raw))


def format_fraction_tag(fraction: float) -> str:
    """Formats a training fraction in ``(0, 1]`` as a collision-free path tag.

    Converts ``fraction`` to an exact decimal percentage without trailing zeros
    and appends ``"pct"``, e.g., ``0.01 -> "1pct"``, ``0.25 -> "25pct"``,
    ``1.0 -> "100pct"``, and ``0.025 -> "2.5pct"``.

    Args:
        fraction: Training-patient fraction in ``(0, 1]``.

    Returns:
        Percentage directory tag ending with ``"pct"``.

    Raises:
        TypeError: If ``fraction`` is not a real number (or is a boolean).
        ValueError: If ``fraction`` is not finite or lies outside ``(0, 1]``.

    Examples:
        >>> from pyhealth.benchmarks import (
        ...     LABEL_EFFICIENCY_FRACTIONS,
        ...     format_fraction_tag,
        ... )
        >>> [format_fraction_tag(f) for f in LABEL_EFFICIENCY_FRACTIONS]
        ['1pct', '5pct', '10pct', '25pct', '100pct']
        >>> format_fraction_tag(0.025)
        '2.5pct'
    """
    val = _validate_fraction(fraction)
    pct = Decimal(str(val)) * Decimal(100)
    text = format(pct, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text}pct"


@dataclass(frozen=True)
class LabelEfficiencySplit(Split):
    """Patient-level split with a fixed nested training subsample per seed.

    First partitions sorted patients using the exact :class:`PatientSplit`
    shuffle and cut rule for ``(ratios, seed)``. Holdout parts (validation,
    test, and any additional parts) are left completely unchanged across all
    ``fraction`` values. From the full training patient permutation of ``seed``,
    keeps the leading :func:`subsample_patient_count` prefix, guaranteeing:

    - **Identical validation and test sets** to
      ``PatientSplit(ratios=ratios, seed=seed)`` for every ``fraction``.
    - **Fixed nested subsamples per seed**: for ``0 < f1 < f2 <= 1.0`` and the
      same ``seed``, ``train_patients(f1) <= train_patients(f2)``, and at
      ``fraction == 1.0`` the training split and cache key match
      :class:`PatientSplit` exactly.
    - **Zero preprocessing leakage**: when passed to
      ``BaseDataset.set_task(task, split=...)``, feature processors are fitted
      strictly on the subsampled training patients (part 0).

    Args:
        ratios: Two or more non-negative split fractions summing to 1, training
            part first (default ``(0.8, 0.1, 0.1)``).
        fraction: Fraction of training patients to retain, in ``(0, 1]``
            (default ``1.0``).
        seed: Random seed controlling both the patient partition and the fixed
            nested training subsample order (default ``0``).
        min_patients: Minimum retained training patients when the full training
            partition is non-empty (default ``1``).

    Examples:
        >>> from pyhealth.benchmarks import LabelEfficiencySplit
        >>> p2i = {f"p{i:02d}": [i] for i in range(25)}
        >>> s5 = LabelEfficiencySplit(ratios=(0.8, 0.1, 0.1), fraction=0.05, seed=42)
        >>> s25 = LabelEfficiencySplit(ratios=(0.8, 0.1, 0.1), fraction=0.25, seed=42)
        >>> [len(part) for part in s5.split_indices(p2i)]
        [1, 2, 3]
        >>> [len(part) for part in s25.split_indices(p2i)]
        [5, 2, 3]
        >>> set(s5.split_indices(p2i)[0]).issubset(set(s25.split_indices(p2i)[0]))
        True
    """

    ratios: Sequence[float] = (0.8, 0.1, 0.1)
    fraction: float = 1.0
    seed: int = 0
    min_patients: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.ratios, (str, bytes)) or not isinstance(
            self.ratios, (Sequence, np.ndarray)
        ):
            raise TypeError("LabelEfficiencySplit ratios must be a sequence of floats.")
        parsed_ratios: list[float] = []
        for idx, ratio in enumerate(self.ratios):
            if isinstance(ratio, (bool, np.bool_)) or not isinstance(ratio, Real):
                raise TypeError(
                    f"ratios[{idx}] must be a real number, not {type(ratio).__name__}."
                )
            val = float(ratio)
            if not math.isfinite(val):
                raise ValueError(f"ratios[{idx}] must be finite, got {ratio!r}.")
            if val < 0.0:
                raise ValueError(
                    f"LabelEfficiencySplit ratios must be non-negative, got {self.ratios}."
                )
            parsed_ratios.append(val)
        ratios_tuple = tuple(parsed_ratios)
        if len(ratios_tuple) < 2:
            raise ValueError(
                "LabelEfficiencySplit needs at least 2 ratios, training part first; "
                f"got {ratios_tuple}."
            )
        total = math.fsum(ratios_tuple)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"LabelEfficiencySplit ratios must sum to 1, got {ratios_tuple} "
                f"(sum {total})."
            )
        object.__setattr__(self, "ratios", ratios_tuple)
        object.__setattr__(self, "fraction", _validate_fraction(self.fraction))
        object.__setattr__(self, "seed", _validate_seed(self.seed))
        object.__setattr__(
            self, "min_patients", _validate_min_patients(self.min_patients)
        )

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable description for the processed-sample cache key.

        At ``fraction == 1.0``, returns the exact :class:`PatientSplit` cache
        dictionary because ``split_indices`` is byte-for-byte identical, so
        100% label-efficiency runs share their processed cache with standard
        :class:`ModelBenchmark` runs.
        """
        if self.fraction == 1.0:
            return PatientSplit(ratios=self.ratios, seed=self.seed).to_dict()
        return {
            "kind": "label_efficiency",
            "ratios": list(self.ratios),
            "fraction": self.fraction,
            "seed": int(self.seed),
            "min_patients": int(self.min_patients),
            "cuts": _CUT_RULE,
            "subsample": _SUBSAMPLE_RULE,
        }

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Splits sample indices by patient and subsamples training patients.

        Args:
            patient_to_index: Mapping from patient ID to its sample indices.

        Returns:
            One sorted ``int64`` array of sample indices per split part, with
            part 0 restricted to the deterministic ``fraction`` subsample of
            training patients and all holdout parts identical to
            ``PatientSplit(ratios=self.ratios, seed=self.seed)``.
        """
        patients = sorted(patient_to_index, key=str)
        order = np.random.default_rng(self.seed).permutation(len(patients))
        cuts = [
            _cut_index(len(patients), sum(self.ratios[: k + 1]))
            for k in range(len(self.ratios) - 1)
        ]
        patient_parts = list(np.split(order, cuts))
        train_order = patient_parts[0]
        keep = subsample_patient_count(
            len(train_order), self.fraction, min_patients=self.min_patients
        )
        patient_parts[0] = train_order[:keep]

        parts: list[np.ndarray] = []
        for part in patient_parts:
            indices = np.fromiter(
                chain.from_iterable(patient_to_index[patients[p]] for p in part),
                dtype=np.int64,
            )
            indices.sort()
            parts.append(indices)
        return parts


@dataclass(frozen=True)
class _SubsampledSplit(Split):
    """Wraps an arbitrary :class:`Split` to subsample part-0 training patients."""

    base_split: Split
    fraction: float
    seed: int = 0
    min_patients: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.base_split, Split):
            raise TypeError(
                f"base_split must be a Split instance, got {type(self.base_split).__name__}."
            )
        object.__setattr__(self, "fraction", _validate_fraction(self.fraction))
        object.__setattr__(self, "seed", _validate_seed(self.seed))
        object.__setattr__(
            self, "min_patients", _validate_min_patients(self.min_patients)
        )

    def to_dict(self) -> dict[str, Any]:
        if self.fraction == 1.0:
            return self.base_split.to_dict()
        return {
            "kind": "label_efficiency_wrapped",
            "base": self.base_split.to_dict(),
            "fraction": self.fraction,
            "seed": int(self.seed),
            "min_patients": int(self.min_patients),
            "subsample": _SUBSAMPLE_RULE,
        }

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        parts = [
            np.array(part, dtype=np.int64)
            for part in self.base_split.split_indices(patient_to_index)
        ]
        if self.fraction == 1.0 or not parts:
            return parts
        train_set = set(parts[0].tolist())
        train_patients = sorted(
            (
                pid
                for pid, indices in patient_to_index.items()
                if any(idx in train_set for idx in indices)
            ),
            key=str,
        )
        keep = subsample_patient_count(
            len(train_patients), self.fraction, min_patients=self.min_patients
        )
        order = np.random.default_rng(self.seed).permutation(len(train_patients))
        selected = {train_patients[i] for i in order[:keep]}
        allowed = {
            idx
            for pid in selected
            for idx in patient_to_index[pid]
            if idx in train_set
        }
        parts[0] = np.array(sorted(allowed), dtype=np.int64)
        return parts


def subsample_training_patients(
    train_dataset: SampleDataset,
    fraction: float,
    seed: int = 0,
    min_patients: int = 1,
) -> SampleDataset:
    """Subsamples an already-built training ``SampleDataset`` by patient.

    Sorts ``train_dataset.patient_to_index`` keys as strings, permutes them
    deterministically with ``seed``, selects the leading
    :func:`subsample_patient_count` prefix, and returns a
    ``train_dataset.subset(...)`` view containing all samples of the selected
    patients in sorted index order. Because selection uses a fixed permutation
    prefix per ``seed``, smaller fractions are strict subsets of larger
    fractions for the same ``seed``.

    Note:
        If ``train_dataset`` was created before subsampling (for example via
        ``create_sample_dataset`` or ``split_by_patient``), its feature
        processors were already fitted on the unsubsampled dataset. Whenever
        processors learn vocabularies or statistics from training data, prefer
        ``base_dataset.set_task(task, split=LabelEfficiencySplit(...))`` so
        processors are fitted strictly on the subsampled training patients.

    Args:
        train_dataset: Training :class:`~pyhealth.datasets.SampleDataset` with
            ``patient_to_index`` populated.
        fraction: Fraction of training patients to keep, in ``(0, 1]``.
        seed: RNG seed controlling the nested patient permutation (default ``0``).
        min_patients: Minimum patients to retain when ``train_dataset`` has at
            least one patient (default ``1``).

    Returns:
        A ``SampleDataset`` subset restricted to the selected training patients.

    Raises:
        TypeError: If ``train_dataset`` lacks ``patient_to_index`` or any
            parameter has an invalid type.
        ValueError: If ``fraction`` is outside ``(0, 1]`` or ``min_patients < 1``.

    Examples:
        >>> from pyhealth.benchmarks import subsample_training_patients
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i:02d}",
        ...         "visit_id": f"v{i}",
        ...         "x": [float(i)],
        ...         "y": i % 2,
        ...     }
        ...     for i in range(20)
        ... ]
        >>> train_ds = create_sample_dataset(
        ...     samples, input_schema={"x": "tensor"}, output_schema={"y": "binary"}
        ... )
        >>> sub10 = subsample_training_patients(train_ds, fraction=0.10, seed=42)
        >>> sub25 = subsample_training_patients(train_ds, fraction=0.25, seed=42)
        >>> (len(sub10.patient_to_index), len(sub25.patient_to_index))
        (2, 5)
        >>> set(sub10.patient_to_index).issubset(set(sub25.patient_to_index))
        True
    """
    frac = _validate_fraction(fraction)
    clean_seed = _validate_seed(seed)
    floor_count = _validate_min_patients(min_patients)

    patient_to_index = getattr(train_dataset, "patient_to_index", None)
    if not isinstance(patient_to_index, Mapping):
        raise TypeError("train_dataset must expose a patient_to_index mapping.")
    if not patient_to_index:
        return train_dataset.subset([])

    patients = sorted(patient_to_index, key=str)
    order = np.random.default_rng(clean_seed).permutation(len(patients))
    keep = subsample_patient_count(len(patients), frac, min_patients=floor_count)
    selected_patients = [patients[i] for i in order[:keep]]
    indices = sorted(
        idx for pid in selected_patients for idx in patient_to_index[pid]
    )
    return train_dataset.subset(indices)


def _count_full_train_patients(train_part: Any, full_split: Split) -> int:
    """Computes the 100% training patient count from ``schema.pkl`` metadata."""
    train_path = getattr(train_part, "path", None)
    if train_path:
        schema_file = Path(train_path) / "schema.pkl"
        if schema_file.is_file():
            with open(schema_file, "rb") as f:
                schema_meta = pickle.load(f)
            full_p2i = schema_meta.get("patient_to_index")
            if isinstance(full_p2i, Mapping):
                if isinstance(full_split, (PatientSplit, LabelEfficiencySplit)):
                    return _cut_index(len(full_p2i), full_split.ratios[0])
                full_train_idx = set(full_split.split_indices(full_p2i)[0].tolist())
                return sum(
                    1
                    for indices in full_p2i.values()
                    if any(i in full_train_idx for i in indices)
                )
    return len(train_part.patient_to_index)


class LabelEfficiencyBenchmark(ModelBenchmark):
    """Evaluates benchmark tasks across training-patient fractions over all seeds.

    Extends :class:`ModelBenchmark` with the RQ1 label-efficiency protocol:
    each ``(task id, model id, fraction, version)`` tuple is one
    :class:`~pyhealth.benchmarks.Evaluation` that subsamples training patients
    to ``fraction`` via :class:`LabelEfficiencySplit` (or a wrapped custom
    :class:`~pyhealth.datasets.Split`), fits processors solely on that
    subsampled training set, and evaluates on the unchanged validation and test
    splits for every configured seed.

    Outputs of one evaluation, in
    ``<output_dir>[/dev]/<task id>/fraction_<tag>/<model id>/``:
        - ``result.json``: aggregate metrics and aggregate patient/sample counts
          (never per-patient IDs or predictions), keyed by ``version`` and
          ``metadata["fraction"]``.
        - ``seed<N>/``: training log, checkpoints, fitted ``processors.pkl``,
          and ``split.json`` for local reproducibility. With
          ``save_predictions``, also ``predictions.npz``, as in
          :class:`ModelBenchmark`.

    Args:
        env: Environment dict matching :class:`ModelBenchmark` (``compute``,
            ``paths``, ``dev``, ``save_predictions``).
        tasks: Sequence of :class:`ModelBenchmark` task configuration dicts.
        fractions: Sequence of unique training-patient fractions in ``(0, 1]``.
            Defaults to :data:`LABEL_EFFICIENCY_FRACTIONS`
            ``(0.01, 0.05, 0.10, 0.25, 1.0)``.
        min_patients: Minimum training patients retained per seed when a
            fraction rounds below ``1`` (default ``1``).

    Examples:
        >>> from pathlib import Path
        >>> from pyhealth.benchmarks import LabelEfficiencyBenchmark
        >>> task = {
        ...     "task": {"id": "mortality"},
        ...     "models": [{"id": "rnn", "version": "abc123"}],
        ... }
        >>> bench = LabelEfficiencyBenchmark({"compute": {"device": "cpu"}}, [task])
        >>> [ev.params["fraction"] for ev in bench.run_configs]
        [0.01, 0.05, 0.1, 0.25, 1.0]
        >>> bench.run_output_dir(next(iter(bench.run_configs)), Path("out")).as_posix()
        'out/mortality/fraction_1pct/rnn'
    """

    def __init__(
        self,
        env: Mapping[str, Any],
        tasks: Sequence[Mapping[str, Any]],
        fractions: Sequence[float] = LABEL_EFFICIENCY_FRACTIONS,
        min_patients: int = 1,
    ) -> None:
        self.fractions = _validate_fractions(fractions)
        self.min_patients = _validate_min_patients(min_patients)
        self._validate_tasks(tasks)
        self.env, self.tasks = env, tasks
        self.dev = bool(env.get("dev", False))
        self.device = env.get("compute", {}).get("device", "cpu")
        self.run_configs = self.build_run_configs(tasks, self.fractions)

    @staticmethod
    def _validate_tasks(tasks: Sequence[Mapping[str, Any]]) -> None:
        """Validates split targets and seed lists on configured tasks."""
        for task in tasks:
            if "split" not in task:
                continue
            task_id = task.get("task", {}).get("id", "<unknown>")
            split_cfg = task["split"]
            target_path = split_cfg.get("target")
            if not isinstance(target_path, str):
                raise TypeError(
                    f"Task {task_id!r} split.target must be an import path string."
                )
            target = _resolve(target_path)
            if not (isinstance(target, type) and issubclass(target, Split)):
                raise TypeError(
                    f"Task {task_id!r} split target {target_path!r} must resolve to a "
                    "pyhealth.datasets.Split subclass."
                )
            seeds = split_cfg.get("params", {}).get("seeds")
            if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence):
                raise TypeError(
                    f"Task {task_id!r} split.params.seeds must be a sequence of ints."
                )
            cleaned_seeds = [_validate_seed(s) for s in seeds]
            if not cleaned_seeds:
                raise ValueError(
                    f"Task {task_id!r} split.params.seeds must not be empty."
                )
            if len(set(cleaned_seeds)) != len(cleaned_seeds):
                raise ValueError(
                    f"Task {task_id!r} split.params.seeds contains duplicate seeds: "
                    f"{cleaned_seeds}."
                )

    @staticmethod
    def build_run_configs(  # type: ignore[override]
        tasks: Sequence[Mapping[str, Any]],
        fractions: Sequence[float] = LABEL_EFFICIENCY_FRACTIONS,
    ) -> dict[Evaluation, tuple[Mapping[str, Any], Mapping[str, Any]]]:
        """Maps each ``(task, fraction, model)`` evaluation to ``(task, model)``.

        Args:
            tasks: Sequence of task config mappings.
            fractions: Training-patient fractions in ``(0, 1]``.

        Returns:
            Mapping from :class:`~pyhealth.benchmarks.Evaluation` to its
            ``(task_config, model_config)`` pair, ordered by task, then
            fraction, then model so low-resource sanity runs execute first.

        Examples:
            >>> task = {
            ...     "task": {"id": "sepsis"},
            ...     "models": [{"id": "mlp", "version": "v1"}],
            ... }
            >>> cfgs = LabelEfficiencyBenchmark.build_run_configs([task], (0.05, 1.0))
            >>> [(e.params["model_id"], e.params["fraction"]) for e in cfgs]
            [('mlp', 0.05), ('mlp', 1.0)]
        """
        validated_fractions = _validate_fractions(fractions)
        return {
            Evaluation(
                {
                    "task_id": task["task"]["id"],
                    "model_id": model["id"],
                    "fraction": float(fraction),
                    "version": str(model["version"]),
                }
            ): (task, model)
            for task in tasks
            for fraction in validated_fractions
            for model in task["models"]
        }

    @property
    @override
    def name(self) -> str:
        return "label_efficiency"

    @override
    def run_output_dir(self, ev: Evaluation, output_dir: Path) -> Path:
        """``<output_dir>[/dev]/<task id>/fraction_<tag>/<model id>/``."""
        root = output_dir / "dev" if self.dev else output_dir
        tag = f"fraction_{format_fraction_tag(ev.params['fraction'])}"
        return root / ev.params["task_id"] / tag / ev.params["model_id"]

    @override
    def saved(self, ev: Evaluation, output_dir: Path | None) -> Result | None:
        """Returns the cached result if both ``version`` and ``fraction`` match."""
        if output_dir is None:
            return None
        path = self.run_output_dir(ev, output_dir) / "result.json"
        if not path.is_file():
            return None
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != ev.params["version"]:
            logger.info(
                f"[new version] {path}: {data.get('version')} -> {ev.params['version']}"
            )
            return None
        saved_fraction = data.get("metadata", {}).get("fraction")
        if isinstance(saved_fraction, bool) or not isinstance(saved_fraction, Real):
            return None
        if not math.isclose(
            float(saved_fraction),
            float(ev.params["fraction"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            logger.info(
                f"[new fraction] {path}: {saved_fraction} -> {ev.params['fraction']}"
            )
            return None
        return Result("success", data["metrics"], data["metadata"])

    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        results: dict[Evaluation, Result] = {}
        datasets_by_task: dict[str, Any] = {}
        for ev in evaluations:
            task_config, model_config = self.run_configs[ev]
            fraction = _validate_fraction(ev.params["fraction"])
            tag = format_fraction_tag(fraction)
            label = f"{ev.params['task_id']} / {tag} / {ev.params['model_id']}"
            if (hit := self.saved(ev, output_dir)) is not None:
                logger.info(f"[done before] {label}")
                results[ev] = hit
                continue
            try:
                run_dir = (
                    self.run_output_dir(ev, output_dir)
                    if output_dir is not None
                    else None
                )
                if run_dir is not None:  # shows a run that fails early
                    run_dir.mkdir(parents=True, exist_ok=True)
                task_id = ev.params["task_id"]
                if task_id not in datasets_by_task:
                    datasets_by_task[task_id] = self._load_dataset(
                        task_config, cache_dir
                    )
                dataset = datasets_by_task[task_id]
                if run_dir is not None:
                    shutil.rmtree(run_dir, ignore_errors=True)
                    run_dir.mkdir(exist_ok=True)
                result = self._evaluate_one_fraction(
                    task_config,
                    model_config,
                    fraction,
                    dataset,
                    run_dir,
                )
            except Exception as exc:  # one failed evaluation spares the rest
                logger.exception(f"[failed] {label}")
                results[ev] = Result(
                    "failed",
                    {},
                    {"error": str(exc), "error_type": type(exc).__name__},
                )
                continue
            if run_dir is not None:
                _write_json(
                    run_dir / "result.json",
                    {
                        "version": ev.params["version"],
                        "metrics": result.metrics,
                        "metadata": result.metadata,
                    },
                )
            logger.info(f"[done] {label}: {result.metrics}")
            results[ev] = result
        return results

    def _build_seed_splits(
        self,
        split_target: type[Split],
        split_params: Mapping[str, Any],
        fraction: float,
        seed: int,
    ) -> tuple[Split, Split]:
        """Builds ``(subsampled_split, full_100pct_split)`` for one ``seed``."""
        if issubclass(split_target, PatientSplit):
            ratios = split_params["ratios"]
            return (
                LabelEfficiencySplit(
                    ratios=ratios,
                    fraction=fraction,
                    seed=seed,
                    min_patients=self.min_patients,
                ),
                PatientSplit(ratios=ratios, seed=seed),
            )
        if issubclass(split_target, LabelEfficiencySplit):
            params = dict(split_params)
            min_p = params.pop("min_patients", self.min_patients)
            ratios = params.pop("ratios", (0.8, 0.1, 0.1))
            params.pop("fraction", None)
            return (
                split_target(
                    ratios=ratios,
                    fraction=fraction,
                    seed=seed,
                    min_patients=min_p,
                    **params,
                ),
                split_target(
                    ratios=ratios,
                    fraction=1.0,
                    seed=seed,
                    min_patients=min_p,
                    **params,
                ),
            )

        sig = inspect.signature(split_target)
        accepts_seed = "seed" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        base_kwargs = dict(split_params)
        if accepts_seed:
            base_kwargs["seed"] = seed
        base_split = split_target(**base_kwargs)
        if fraction == 1.0:
            return base_split, base_split
        return (
            _SubsampledSplit(
                base_split=base_split,
                fraction=fraction,
                seed=seed,
                min_patients=self.min_patients,
            ),
            base_split,
        )

    def _evaluate_one_fraction(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        fraction: float,
        dataset: Any,
        output_dir: Path | None,
    ) -> Result:
        """Trains and tests ``model`` on ``task`` at ``fraction`` over all seeds."""
        task_cfg, split_cfg = task["task"], task["split"]
        task_obj = _resolve(task_cfg["target"])(**task_cfg.get("params", {}))
        split_target = _resolve(split_cfg["target"])
        split_params = {
            k: v for k, v in split_cfg["params"].items() if k != "seeds"
        }

        runs: dict[int, dict[str, float]] = {}
        seed_metadata: dict[str, dict[str, Any]] = {}
        for raw_seed in split_cfg["params"]["seeds"]:
            seed = _validate_seed(raw_seed)
            split, full_split = self._build_seed_splits(
                split_target, split_params, fraction, seed
            )
            parts = dataset.set_task(task_obj, split=split)
            if len(parts) != 3:
                raise ValueError(
                    "LabelEfficiencyBenchmark expects a 3-way (train, val, test) "
                    f"split, got {len(parts)} parts."
                )
            train, val, test = parts
            if output_dir is not None:
                _save_processors_and_split(
                    (train, val, test), output_dir / f"seed{seed}"
                )
            n_full_train = (
                len(train.patient_to_index)
                if fraction == 1.0
                else _count_full_train_patients(train, full_split)
            )
            metrics = self._train_and_test(
                task, model, seed, (train, val, test), output_dir
            )
            runs[seed] = metrics
            seed_metadata[str(seed)] = {
                "metrics": {
                    k: v if math.isfinite(v) else None for k, v in metrics.items()
                },
                "n_train_patients": len(train.patient_to_index),
                "n_full_train_patients": n_full_train,
                "n_val_patients": len(val.patient_to_index),
                "n_test_patients": len(test.patient_to_index),
                "n_train_samples": len(train),
                "n_val_samples": len(val),
                "n_test_samples": len(test),
            }
            gc.collect()

        return Result(
            "success",
            summarize(list(runs.values())),
            {
                "fraction": float(fraction),
                "seeds": seed_metadata,
            },
        )
