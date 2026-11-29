"""Configurable short-term mortality prediction for MIMIC-III."""

import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, ClassVar

from pyhealth.data import Event, Patient

from .base_task import BaseTask


class ShortTermSurvivalMIMIC3(BaseTask):
    """Predict short-term mortality using laboratory measurements.

    Inspired by Jeanselme et al. (2022), Imputation Strategies
    Under Clinical Presence: Impact on Algorithmic Fairness.

    The task preserves missing measurements and demographic
    metadata for downstream imputation and fairness evaluation.

    Args:
        lab_mapping: Mapping from MIMIC-III laboratory ITEMIDs
            to standardized feature names. Mapped measurements
            must have compatible units.
        observation_hours: Duration of the observation window.
        prediction_days: Mortality prediction horizon after
            the observation window.
        min_age: Exclusive minimum age threshold in years.
        observation_anchor: Start of observation, either
            "hospital" for hospital admission or "icu" for
            the first ICU admission of the hospitalization.
        admission_selection: Select the chronologically latest
            adult admission ("last") or all adult admissions
            ("all").

    Note:
        The hospital anchor follows the released research code.
        The ICU anchor follows the published paper description.

        Label 1 indicates recorded in-hospital death after the
        observation cutoff and before the prediction endpoint.
        Label 0 indicates no such recorded death.

        Missing values are represented by NaN. Imputation must
        be performed after splitting the data.
    """

    task_name = "ShortTermSurvivalMIMIC3"
    input_schema: ClassVar[dict[str, str]] = {
        "lab_values": "raw",
        "missing_mask": "raw",
    }
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        lab_mapping: dict[str, str],
        observation_hours: int = 24,
        prediction_days: int = 7,
        min_age: int = 18,
        observation_anchor: str = "hospital",
        admission_selection: str = "last",
    ) -> None:
        super().__init__()
        if observation_hours <= 0:
            raise ValueError("observation_hours must be positive.")
        if prediction_days <= 0:
            raise ValueError("prediction_days must be positive.")
        if min_age < 0:
            raise ValueError("min_age must be non-negative.")
        if observation_anchor not in {"hospital", "icu"}:
            raise ValueError("observation_anchor must be 'hospital' or 'icu'.")
        if admission_selection not in {"last", "all"}:
            raise ValueError("admission_selection must be 'last' or 'all'.")
        if not lab_mapping:
            raise ValueError("lab_mapping cannot be empty.")
        self.lab_mapping = {
            str(item_id): str(name).strip()
            for item_id, name in sorted(
                lab_mapping.items(), key=lambda pair: str(pair[0])
            )
        }
        if any(not name for name in self.lab_mapping.values()):
            raise ValueError("Feature names cannot be empty.")
        self.feature_names = sorted(set(self.lab_mapping.values()))
        self.observation_hours = observation_hours
        self.prediction_days = prediction_days
        self.min_age = min_age
        self.observation_anchor = observation_anchor
        self.admission_selection = admission_selection

    @staticmethod
    def _parse_datetime(value: Any) -> datetime | None:
        """Convert a timestamp into a datetime."""
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        try:
            return datetime.fromisoformat(str(value))
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _parse_numeric(value: Any) -> float | None:
        """Return a finite numerical value or None."""
        try:
            result = float(value)
        except (ValueError, TypeError):
            return None
        return result if math.isfinite(result) else None

    def _select_admissions(self, patient: Patient, dob: datetime) -> list[Event]:
        """Select adult admissions before observation filtering.
        Age is calculated using elapsed days divided by 365,
        following the original preprocessing implementation.
        """
        eligible = []
        for admission in patient.get_events(event_type="admissions"):
            start = self._parse_datetime(admission.timestamp)
            if start is None or start < dob:
                continue
            age = (start - dob).days / 365
            if age <= self.min_age:
                continue
            eligible.append(admission)
        eligible.sort(
            key=lambda event: (
                event.timestamp,
                str(event.hadm_id),
            )
        )
        if self.admission_selection == "last":
            return eligible[-1:]
        return eligible

    def _get_observation_start(
        self,
        patient: Patient,
        admission: Event,
    ) -> datetime | None:
        """Return the configured hospital or ICU admission time."""
        if self.observation_anchor == "hospital":
            return self._parse_datetime(admission.timestamp)
        if not patient.get_events(event_type="icustays"):
            return None
        stays = patient.get_events(
            event_type="icustays",
            filters=[("hadm_id", "==", admission.hadm_id)],
        )
        timestamps = [self._parse_datetime(stay.timestamp) for stay in stays]
        timestamps = [timestamp for timestamp in timestamps if timestamp is not None]
        return min(timestamps) if timestamps else None

    def _extract_lab_features(
        self,
        patient: Patient,
        admission: Event,
        start: datetime,
        cutoff: datetime,
    ) -> tuple[list[float], list[int]]:
        """Extract the latest valid value for each lab feature.

        Measurements exactly at either observation boundary
        are excluded. All records sharing a feature and
        timestamp are discarded before numerical aggregation.
        """
        events = patient.get_events(
            event_type="labevents",
            start=start,
            end=cutoff,
            filters=[("hadm_id", "==", admission.hadm_id)],
        )
        grouped = defaultdict(list)
        for event in events:
            timestamp = self._parse_datetime(event.timestamp)
            if timestamp is None:
                continue
            if not start < timestamp < cutoff:
                continue
            feature = self.lab_mapping.get(str(event.itemid))
            if feature is None:
                continue
            value = self._parse_numeric(getattr(event, "valuenum", None))
            # Count duplicates before removing invalid values.
            grouped[(feature, timestamp)].append(value)

        latest = {}
        for (feature, timestamp), values in grouped.items():
            # Discard every record in a duplicate group.
            if len(values) != 1:
                continue
            value = values[0]
            if value is None:
                continue
            previous = latest.get(feature)
            if previous is None or timestamp > previous[0]:
                latest[feature] = (timestamp, value)
        lab_values = [
            latest[name][1] if name in latest else float("nan")
            for name in self.feature_names
        ]
        missing_mask = [int(math.isnan(value)) for value in lab_values]
        return lab_values, missing_mask

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Convert patient events into mortality prediction samples.

        Args:
            patient: PyHealth Patient containing demographic,
                hospital admission, ICU and laboratory events.

        Returns:
            Eligible admission-level samples containing laboratory
            values, missingness indicators, demographic metadata
            and binary mortality labels.
        """
        demographics = patient.get_events(event_type="patients")
        if not demographics:
            return []
        demographic = demographics[0]
        dob = self._parse_datetime(getattr(demographic, "dob", None))
        if dob is None:
            return []
        admissions = self._select_admissions(patient, dob)
        samples = []
        for admission in admissions:
            start = self._get_observation_start(patient, admission)
            if start is None:
                continue
            cutoff = start + timedelta(hours=self.observation_hours)
            horizon = cutoff + timedelta(days=self.prediction_days)
            discharge = self._parse_datetime(getattr(admission, "dischtime", None))
            death_time = self._parse_datetime(getattr(admission, "deathtime", None))
            # Require sufficient observation time in hospital.
            if discharge is None or discharge < cutoff:
                continue
            # A patient must be alive at the prediction time.
            if death_time is not None and death_time <= cutoff:
                continue
            lab_values, missing_mask = self._extract_lab_features(
                patient, admission, start, cutoff
            )
            # Exclude admissions without any usable lab data.
            if all(missing_mask):
                continue
            # The authors use a strict upper mortality boundary.
            label = int(death_time is not None and cutoff < death_time < horizon)
            admission_id = str(admission.hadm_id)
            samples.append(
                {
                    "patient_id": str(patient.patient_id),
                    "visit_id": admission_id,
                    "hadm_id": admission_id,
                    "lab_values": lab_values,
                    "missing_mask": missing_mask,
                    "gender": getattr(demographic, "gender", None),
                    "ethnicity": getattr(admission, "ethnicity", None),
                    "insurance": getattr(admission, "insurance", None),
                    "label": label,
                }
            )
        return samples
