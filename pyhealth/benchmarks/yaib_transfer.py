"""ZhaojieC · RQ3 cross-dataset batching for PyHealth YAIB ICU mortality.

Uses the existing retrospective task definitions, including hourly bins 0..24.
Bin 24 can contain observations after hour 24. MIMIC-IV uses whole-stay chart
medians for height and weight. This is not a strict hour-24 prediction design.
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from numbers import Integral
from typing import Any, Literal

import numpy as np
import torch

from pyhealth.datasets import PatientSplit
from pyhealth.processors import JaggedFeatureProcessor
from pyhealth.tasks import YAIBMortalityEICU, YAIBMortalityMIMIC4

_Row = Mapping[str, Any]
_Key = tuple[str, str]
_Part = Literal["train", "validation", "source_test", "target_test"]
_FEATURES = ("dynamic", "static")


def _identifier(value: object) -> str:
    """Return one canonical string for an integer or nonblank string ID."""
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise TypeError("Expected a string or integer ID")
    text = str(value)
    if not text or text.strip() != text:
        raise ValueError("Invalid ID")
    return text


def _index(domain: str, rows: Iterable[_Row]) -> list[tuple[_Key, _Key, _Row]]:
    """Validate raw task rows and retain references in stable stay order."""
    indexed = []
    seen = set()
    for row in rows:
        patient = (domain, _identifier(row["patient_id"]))
        stay = (domain, _identifier(row["stay_id"]))
        if stay in seen:
            raise ValueError("Duplicate stay within dataset")
        seen.add(stay)
        label = row["mortality"]
        if (
            isinstance(label, bool)
            or not isinstance(label, Integral)
            or label not in (0, 1)
        ):
            raise ValueError("Expected integer ICU mortality in {0, 1}")
        if not np.array_equal(row["dynamic"]["time"], np.arange(25)):
            raise ValueError("Expected hourly bins 0 through 24")
        for field, shape in (("dynamic", (25, 48)), ("static", (1, 4))):
            values = np.asarray(row[field]["values"])
            if (
                values.shape != shape
                or values.dtype.kind not in "iuf"
                or np.isinf(values).any()
            ):
                raise ValueError(f"Invalid {field} input")
        indexed.append((patient, stay, row))
    if not indexed:
        raise ValueError("Empty dataset")
    return sorted(indexed, key=lambda entry: entry[1])


def _processors() -> dict[str, JaggedFeatureProcessor]:
    """Check the ordered task definitions and build fresh unfitted processors."""
    left, right = YAIBMortalityMIMIC4, YAIBMortalityEICU
    for attr in ("DYNAMIC_FEATURES", "STATIC_FEATURES"):
        if getattr(left, attr) != getattr(right, attr):
            raise ValueError("YAIB feature orders differ")
    for task in (left, right):
        if (
            task.output_schema != {"mortality": "binary"}
            or task.OBSERVATION_HOURS != 24
            or task.MIN_STAY_HOURS != 30
            or set(task.input_schema) != set(_FEATURES)
        ):
            raise ValueError("Unexpected YAIB mortality contract")
    result = {}
    for field in _FEATURES:
        alias, config = left.input_schema[field]
        other, settings = right.input_schema[field]
        # SequenceProcessorV2 is the deprecated JaggedFeatureProcessor alias.
        if not {alias, other} <= {"sequence_v2", "jagged"} or config != settings:
            raise ValueError(f"Incompatible {field} processors")
        result[field] = JaggedFeatureProcessor(**config)
    return result


class YAIBMortalityTransfer:
    """Prepare one direction of a two-dataset ICU mortality comparison.

    Supply independent, unprocessed task outputs that remain stable during
    construction. After fitting, the view copies the inputs needed for batching
    into memory. Build a fresh instance per direction and seed.

    Args:
        mimic4: Raw rows from YAIBMortalityMIMIC4.
        eicu: Raw rows from YAIBMortalityEICU.
        source: Dataset used for the 80/10/10 patient split. The entire other
            dataset is reserved for shifted testing.
        seed: PatientSplit seed.

    Raises:
        TypeError: For non-string, non-integer identifiers.
        ValueError: For incompatible schemas, invalid rows or empty partitions.

    Examples:
        >>> import numpy as np
        >>> def rows():
        ...     for i in range(10):
        ...         yield dict(patient_id=i, stay_id=i, mortality=i % 2,
        ...                    dynamic=dict(time=list(range(25)),
        ...                                 values=np.zeros((25, 48))),
        ...                    static=dict(values=[[50, 1, 170, 70]]))
        >>> view = YAIBMortalityTransfer(rows(), rows(), source="eicu", seed=42)
        >>> len(view.keys("train")), len(view.keys("target_test"))
        (8, 10)
        >>> [len(y) for _, y in view.batches("target_test", batch_size=4)]
        [4, 4, 2]
    """

    def __init__(
        self,
        mimic4: Iterable[_Row],
        eicu: Iterable[_Row],
        *,
        source: Literal["mimic4", "eicu"],
        seed: int,
    ) -> None:
        if source not in ("mimic4", "eicu"):
            raise ValueError("Unknown source")
        if mimic4 is eicu:
            raise ValueError("Supply two independent datasets")
        self._processors = _processors()
        inputs = {"mimic4": mimic4, "eicu": eicu}
        target = "eicu" if source == "mimic4" else "mimic4"
        local = _index(source, inputs[source])
        index: dict[str, list[int]] = defaultdict(list)
        for i, (patient, _, _) in enumerate(local):
            index[patient[1]].append(i)
        split = PatientSplit((0.8, 0.1, 0.1), seed=seed)
        self._parts = {
            name: [local[i] for i in indices]
            for name, indices in zip(
                ("train", "validation", "source_test"),
                split.split_indices(index),
                strict=True,
            )
        }
        if not all(self._parts.values()):
            raise ValueError("Empty source partition")
        # No validation, test or label material reaches a fit call.
        for field, processor in self._processors.items():
            processor.fit(
                ({field: row[field]} for _, _, row in self._parts["train"]), field
            )
        shifted = _index(target, inputs[target])
        source_objects = {id(row) for _, _, row in local}
        if any(id(row) in source_objects for _, _, row in shifted):
            raise ValueError("Shared sample objects across datasets")
        self._parts["target_test"] = shifted

        # Fit on the original training objects and check row identity first.
        # Distinct dictionaries may still share writable array views.
        for records in self._parts.values():
            for i, (patient, stay, row) in enumerate(records):
                snapshot = {
                    "dynamic": {
                        "time": np.array(row["dynamic"]["time"], copy=True),
                        "values": np.array(row["dynamic"]["values"], copy=True),
                    },
                    "static": {"values": np.array(row["static"]["values"], copy=True)},
                    "mortality": int(row["mortality"]),
                }
                records[i] = (patient, stay, snapshot)

    def keys(self, part: _Part) -> tuple[tuple[_Key, _Key], ...]:
        """Get dataset-qualified keys in batch order for local pairing only.

        Args:
            part: Partition name.

        Returns:
            Patient and stay key pairs. Keep these identifiers private.

        Examples:
            >>> def cohort():
            ...     for i in range(10):
            ...         yield dict(patient_id=i, stay_id=i, mortality=i%2,
            ...                    dynamic=dict(time=list(range(25)),
            ...                                 values=np.zeros((25, 48))),
            ...                    static=dict(values=[[50, 1, 170, 70]]))
            >>> view = YAIBMortalityTransfer(cohort(), cohort(), source="eicu", seed=0)
            >>> view.keys("train")[0][0][0]
            'eicu'
        """
        return tuple((patient, stay) for patient, stay, _ in self._parts[part])

    def batches(
        self, part: _Part, *, batch_size: int
    ) -> Iterator[tuple[dict[str, tuple[torch.Tensor, ...]], torch.Tensor]]:
        """Pack consecutive stays with the same source-trained processors.

        Args:
            part: train, validation, source_test or target_test.
            batch_size: Positive maximum number of stays per batch.

        Yields:
            Dynamic and static tensors in JaggedFeatureProcessor.batch_schema
            order, and separate float32 mortality labels of shape (B, 1).
            The last batch may be shorter.

        Examples:
            >>> def cohort():
            ...     for i in range(10):
            ...         yield dict(patient_id=i, stay_id=i, mortality=i%2,
            ...                    dynamic=dict(time=list(range(25)),
            ...                                 values=np.zeros((25, 48))),
            ...                    static=dict(values=[[50, 1, 170, 70]]))
            >>> view = YAIBMortalityTransfer(cohort(), cohort(), source="eicu", seed=0)
            >>> x, y = next(view.batches("train", batch_size=3))
            >>> sorted(x), tuple(y.shape)
            (['dynamic', 'static'], (3, 1))
        """
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Expected a positive integer batch size")
        records = self._parts[part]
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            features = {}
            for field, proc in self._processors.items():
                packed = proc.collate([proc.process(row[field]) for _, _, row in batch])
                proc.validate(packed, batched=True)
                features[field] = packed
            labels = [row["mortality"] for _, _, row in batch]
            yield features, torch.tensor(labels, dtype=torch.float32).reshape(-1, 1)
