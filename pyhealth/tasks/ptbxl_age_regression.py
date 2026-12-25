"""Age regression on PTB-XL: predict a patient's age from a 12-lead ECG.

Age is a classic target for ECG deep learning (the heart age of a record); it has a measurable label for every record, so it gives the benchmark
a signal regression task next to the length-of-stay tasks. PTB-XL stores ages above 89 as 300 for anonymisation and flags them; records with
a missing or censored age are left out.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pyhealth.data import Patient

from .base_task import BaseTask

__all__ = ["PTBXLAgeRegression"]

MAX_AGE = 120.0


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "1.0", "yes")


class PTBXLAgeRegression(BaseTask):
    """Regress age in years from the ECG, one sample per record with a known age.

    Works with :class:`~pyhealth.datasets.PTBXLDataset`. Each sample has ``signal`` (the 12-lead record), ``age`` (a z-scored regression
    label, in years before the processor's normalisation), ``sex`` (0 male, 1 female) and ``record_id``.

    Examples:
        >>> PTBXLAgeRegression.output_schema["age"][0]
        'regression'
    """

    task_name: str = "PTBXLAgeRegression"
    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}
    output_schema: ClassVar[dict[str, Any]] = {"age": ("regression", {"normalization": "zscore"})}

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        # Shared with the dataset on purpose, so this task reads a WFDB record exactly as the other PTB-XL tasks do.
        from pyhealth.datasets.ptbxl import load_ptbxl_record

        samples = []
        for event in patient.get_events(event_type="records"):
            if _flag(event.age_is_missing) or _flag(event.age_is_censored):
                continue
            try:
                age = float(event.age)
            except (TypeError, ValueError):
                continue
            if not 0.0 < age <= MAX_AGE:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "record_id": str(event.record_id),
                    "signal": load_ptbxl_record(event.signal_file),
                    "age": age,
                    "sex": int(float(event.sex)),
                }
            )
        return samples
