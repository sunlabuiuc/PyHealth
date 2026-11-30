# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Right-censored survival prediction task for WHAS500."""

from __future__ import annotations

from math import isfinite
from typing import Any, Sequence

from ..data import Patient
from ..datasets._whas500_data import FEATURE_NAMES
from .base_task import BaseTask


class WHAS500SurvivalPrediction(BaseTask):
    """Map each WHAS500 patient to numeric features and a censored outcome.

    The two labels retain the observed duration and event indicator instead
    of reducing death/survival to binary classification. Features are in a
    stable order and do not include either outcome field. Scaling is left to
    the training/experiment pipeline so that it can be fitted on training
    patients only.

    Args:
        feature_names: Ordered subset of WHAS500 covariates. By default all 14
            are used. For example, excluding 'los' tests whether the model's
            robustness depends on the length-of-stay covariate.

    Examples:
        >>> from pyhealth.tasks import WHAS500SurvivalPrediction
        >>> task = WHAS500SurvivalPrediction(feature_names=("age", "hr"))
        >>> task.input_schema
        {'features': 'tensor'}
    """

    task_name: str = "WHAS500SurvivalPrediction"
    input_schema: dict[str, str] = {"features": "tensor"}
    output_schema: dict[str, str] = {"duration": "tensor", "event": "tensor"}

    def __init__(self, feature_names: Sequence[str] | None = None) -> None:
        super().__init__()
        self.feature_names = tuple(
            FEATURE_NAMES if feature_names is None else feature_names
        )
        if not self.feature_names or (
            len(set(self.feature_names)) != len(self.feature_names)
        ):
            raise ValueError("feature_names must be nonempty and contain no duplicates")
        unknown = set(self.feature_names) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Unknown or outcome-valued features: {sorted(unknown)}")

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Extract the patient sample with both right-censoring labels.

        Args:
            patient: PyHealth Patient with one WHAS500 record.

        Returns:
            Zero samples if the patient has no benchmark row, otherwise one
            sample containing patient_id, features, duration, and event.

        Raises:
            ValueError: For duplicated or invalid patient observations.
        """
        rows = patient.get_events(event_type="whas500")
        if not rows:
            return []
        if len(rows) != 1:
            raise ValueError(f"Patient {patient.patient_id} has multiple WHAS500 rows")
        row = rows[0]
        try:
            features = [float(row[name]) for name in self.feature_names]
            duration = float(row["duration"])
            event = float(row["event"])
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid WHAS500 row for {patient.patient_id}") from exc
        if not all(isfinite(value) for value in features):
            raise ValueError("feature values must be finite")
        if not isfinite(duration) or duration <= 0 or event not in (0.0, 1.0):
            raise ValueError("WHAS500 labels require duration > 0 and event in {0, 1}")
        return [
            {
                "patient_id": str(patient.patient_id),
                "features": features,
                "duration": [duration],
                "event": [event],
            }
        ]
