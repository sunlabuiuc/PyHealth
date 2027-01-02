"""Source-fitted labels for paired YAIB kidney-function task outputs."""

from collections import defaultdict
from collections.abc import Sequence
from numbers import Integral, Real
from typing import Literal

import numpy as np
import torch

from pyhealth.datasets import PatientSplit
from pyhealth.processors import RegressionLabelProcessor
from pyhealth.tasks import YAIBKidneyFunctionEICU, YAIBKidneyFunctionMIMIC4


def _id(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise TypeError("Expected a patient or stay ID")
    if not str(value).strip() or str(value).strip() != str(value):
        raise ValueError("Invalid ID")
    return str(value)


def _labels(domain: str, rows: Sequence[dict]) -> list[tuple[str, str, float]]:
    values = []
    seen = set()
    for row in rows:
        patient = _id(row["patient_id"])
        stay = _id(row["stay_id"])
        if stay in seen:
            raise ValueError("Duplicate stay within dataset")
        seen.add(stay)
        y = row.get("creatinine")
        if isinstance(y, bool) or not isinstance(y, Real) or not 0 <= y <= 15:
            raise ValueError("Expected a finite YAIB creatinine label in [0, 15]")
        values.append((patient, stay, float(y)))
    if not values:
        raise ValueError(f"Empty {domain} cohort")
    return sorted(values, key=lambda x: x[1])


class KidneyLabels:
    """Fit on source training patients and retain keyed labels for evaluation.

    Args:
        mimic4: Raw, unscaled YAIBKidneyFunctionMIMIC4 outputs.
        eicu: Raw, unscaled YAIBKidneyFunctionEICU outputs.
        source: Domain for the source 80/10/10 patient split.
        seed: PatientSplit seed.

    Attributes:
        keys: Private (domain, patient, stay) keys in tensor order by split.
        scaled: Float32 tensors of shape (stays, 1) in training units.
        processor: Native processor fitted once. Do not refit.
        constant: Whether source training labels have zero range.

    Examples:
        >>> def rows(v):
        ...     return [dict(patient_id=i,stay_id=i,creatinine=v) for i in range(10)]
        >>> labels = KidneyLabels(rows(2.), rows(4.), source="eicu", seed=42)
        >>> labels.constant, labels.scaled["target_test"][0].item()
        (True, -2.0)
    """

    def __init__(
        self,
        mimic4: Sequence[dict],
        eicu: Sequence[dict],
        *,
        source: Literal["mimic4", "eicu"],
        seed: int,
    ) -> None:
        if source not in ("mimic4", "eicu"):
            raise ValueError("Unknown source")
        if mimic4 is eicu or {id(r) for r in mimic4}.intersection(map(id, eicu)):
            raise ValueError("Shared rows across datasets")
        a, b = YAIBKidneyFunctionMIMIC4, YAIBKidneyFunctionEICU
        for task in (a, b):
            if (
                task.output_schema
                != {"creatinine": ("regression", {"normalization": "minmax"})}
                or task.OBSERVATION_HOURS != 24
                or task.MIN_STAY_HOURS != 48
            ):
                raise ValueError("Incompatible YAIB definition")
        domains = {"mimic4": mimic4, "eicu": eicu}
        target = "eicu" if source == "mimic4" else "mimic4"
        local = _labels(source, domains[source])
        index = defaultdict(list)
        for i, (patient, _, _) in enumerate(local):
            index[patient].append(i)
        indices = PatientSplit((0.8, 0.1, 0.1), seed=seed).split_indices(index)
        parts = {
            name: [local[i] for i in ids]
            for name, ids in zip(
                ("train", "validation", "source_test"), indices, strict=True
            )
        }
        if not all(parts.values()):
            raise ValueError("Empty source partition")
        train = [y for _, _, y in parts["train"]]
        self.constant = min(train) == max(train)
        self.processor = RegressionLabelProcessor(**a.output_schema["creatinine"][1])
        self.processor.fit(({"creatinine": v} for v in train), "creatinine")
        parts["target_test"] = _labels(target, domains[target])
        self.keys = {}
        self.scaled = {}
        for name, rows in parts.items():
            domain = target if name == "target_test" else source
            self.keys[name] = tuple((domain, p, s) for p, s, _ in rows)
            values = torch.stack([self.processor.process(y) for _, _, y in rows])
            if not torch.isfinite(values).all():
                raise ValueError("Non-finite normalized labels")
            self.scaled[name] = values

    def mg_dl(
        self, part: str, predictions: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        """Restore truth and scaled predictions together, preserving extrapolation.

        Args:
            part: train, validation, source_test or target_test.
            predictions: Finite scaled outputs in the corresponding key order.

        Returns:
            Truth and prediction arrays in mg/dL.

        Examples:
            >>> y = [dict(patient_id=i,stay_id=i,creatinine=2.) for i in range(10)]
            >>> t = [dict(patient_id=0,stay_id=0,creatinine=5.)]
            >>> labels = KidneyLabels(y,t,source="mimic4",seed=42)
            >>> labels.mg_dl("target_test",torch.tensor([[2.]]))[1].item()
            4.0
        """
        truth = self.scaled[part]
        if predictions.shape != truth.shape or not torch.isfinite(predictions).all():
            raise ValueError("Invalid predictions")
        restored = self.processor.gather(*self.processor.to_numpy(truth, predictions))
        if not all(np.isfinite(arr).all() for arr in restored):
            raise ValueError("Non-finite inverse transform")
        return restored
