"""Sleep efficiency regression on MMASH."""

from statistics import mean
from typing import ClassVar

from .base_task import BaseTask


class MMASHSleepEfficiency(BaseTask):
    """Predicts sleep efficiency from wearable data before sleep onset.

    Features are mean heart rate, total steps and mean vector magnitude.

    Examples:
        >>> samples = dataset.set_task(MMASHSleepEfficiency())  # doctest: +SKIP
    """

    task_name: str = "MMASHSleepEfficiency"
    input_schema: ClassVar[dict] = {"features": "tensor"}
    output_schema: ClassVar[dict] = {"efficiency": "regression"}

    def __call__(self, patient) -> list:
        sleep = patient.get_events(event_type="sleep")
        if not sleep:
            return []
        onset = sleep[0].timestamp
        events = [
            e
            for e in patient.get_events(event_type="actigraph", end=onset)
            if e.timestamp < onset
            and e.steps is not None
            and e.vector_magnitude is not None
        ]
        heart_rates = [
            float(e.heart_rate) for e in events if e.heart_rate is not None
        ]
        if not heart_rates:
            return []
        features = [
            mean(heart_rates),
            sum(float(e.steps) for e in events),
            mean(float(e.vector_magnitude) for e in events),
        ]
        return [
            {
                "patient_id": patient.patient_id,
                "features": features,
                "efficiency": float(sleep[0].efficiency),
            }
        ]
