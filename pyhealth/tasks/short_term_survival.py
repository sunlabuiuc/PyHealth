# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Configurable MIMIC-III short-term mortality prediction task.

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

    This task extracts admission-level laboratory features and
    predicts recorded in-hospital mortality within a configurable
    horizon following an observation window. Missing measurements
    and demographic metadata are preserved for downstream
    imputation and fairness evaluation.

    Args:
        lab_mapping: Mapping from MIMIC-III laboratory ITEMIDs
            to standardized feature names. Mapped measurements
            must have compatible units.
        observation_hours: Duration of the observation window
            in hours. Defaults to 24.
        prediction_days: Mortality prediction horizon in days
            after the observation window. Defaults to 7.
        min_age: Exclusive minimum age threshold in years.
            Defaults to 18.
        observation_anchor: Start of observation, either
            "hospital" for hospital admission or "icu" for
            the first ICU admission of the hospitalization.
            Defaults to "hospital".
        admission_selection: Select the chronologically latest
            adult admission ("last") or all adult admissions
            ("all"). Defaults to "last".

    Attributes:
        task_name: Identifier of the prediction task.
        input_schema: Input fields for laboratory values and
            missingness indicators, both preserved as raw data.
        output_schema: Binary mortality label schema.
        lab_mapping: Normalized laboratory ITEMID mapping.
        feature_names: Sorted unique standardized laboratory
            feature names defining the order of feature vectors.
        observation_hours: Configured observation window.
        prediction_days: Configured prediction horizon.
        min_age: Exclusive minimum age threshold.
        observation_anchor: Configured observation anchor.
        admission_selection: Configured admission selection rule.

    Raises:
        ValueError: If the observation window or prediction
            horizon is non-positive, the minimum age is negative,
            the anchor or admission selection is unsupported,
            or the laboratory mapping is empty or contains
            empty feature names.

    Examples:
        Initialize the task using a small laboratory mapping:

        >>> from pyhealth.tasks import ShortTermSurvivalMIMIC3
        >>> task = ShortTermSurvivalMIMIC3(
        ...     lab_mapping={
        ...         "50809": "Glucose",
        ...         "50912": "Creatinine",
        ...     },
        ...     observation_hours=24,
        ...     prediction_days=7,
        ... )
        >>> task.feature_names
        ['Creatinine', 'Glucose']

        For an initialized MIMIC3Dataset containing patient,
        admission and laboratory events, call
        ``dataset.set_task(task)`` to generate samples.
        ICU events are additionally required for the ICU anchor.

        The runnable example in
        ``examples/mimic3_short_term_survival_lr.py``
        demonstrates preprocessing, model training and evaluation
        using either synthetic patients or authorized MIMIC-III data.

    Note:
        The default hospital anchor follows the released research
        code more closely than the published ICU description.
        The ICU anchor provides an alternative configuration.

        Label 1 indicates recorded in-hospital death strictly after
        the observation cutoff and strictly before the prediction
        endpoint. Label 0 indicates no such recorded death and does
        not establish survival following hospital discharge.

        Admissions must have sufficient observation time, survival
        beyond the observation cutoff, and at least one usable
        laboratory measurement.

        Missing values are represented by NaN. Imputation must
        be performed after splitting the data, with preprocessing
        statistics estimated using training data only.

        When selecting all admissions, use patient-level splits
        to avoid including the same patient in different splits.

        Changing the observation window also changes the start
        and end of the mortality prediction horizon.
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
        """Initialize and validate the mortality prediction task.

        Args:
            lab_mapping: Laboratory ITEMIDs mapped to standardized
                feature names.
            observation_hours: Observation window in hours.
            prediction_days: Prediction horizon in days.
            min_age: Exclusive minimum age threshold in years.
            observation_anchor: Hospital or ICU observation anchor.
            admission_selection: Latest or all adult admissions.

        Raises:
            ValueError: If any supplied configuration is invalid.
        """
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
    def _parse_datetime(value: object) -> datetime | None:
        """Convert a timestamp into a datetime.

        Args:
            value: Datetime object, ISO-formatted timestamp,
                or potentially missing or invalid event attribute.

        Returns:
            Parsed datetime, or None if the value is missing
            or cannot be parsed.
        """
        if value is None:
            return None

        if isinstance(value, datetime):
            return value

        try:
            return datetime.fromisoformat(str(value))
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _parse_numeric(value: object) -> float | None:
        """Convert a measurement into a finite numerical value.

        Args:
            value: Laboratory measurement that may be numeric,
                string-formatted, missing or invalid.

        Returns:
            A finite floating-point value, or None if conversion
            fails or the value is NaN or infinite.
        """
        try:
            result = float(value)
        except (ValueError, TypeError):
            return None

        return result if math.isfinite(result) else None

    def _select_admissions(
        self,
        patient: Patient,
        dob: datetime,
    ) -> list[Event]:
        """Select adult admissions before observation filtering.

        Age is calculated using elapsed days divided by 365,
        following the original preprocessing implementation.
        Admissions are sorted chronologically with the admission
        identifier used to resolve timestamp ties.

        Args:
            patient: Patient containing hospital admission events.
            dob: Parsed date of birth.

        Returns:
            All eligible adult admissions, or only the latest
            eligible adult admission, according to the configured
            admission selection rule.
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
        """Return the configured hospital or ICU admission time.

        For the ICU anchor, only ICU stays belonging to the
        current hospital admission are considered.

        Args:
            patient: Patient containing hospital and ICU events.
            admission: Hospital admission associated with the
                prediction sample.

        Returns:
            Hospital admission timestamp or earliest valid
            ICU admission timestamp, depending on configuration.
            Returns None if no valid observation anchor exists.
        """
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
        are excluded. All records sharing a standardized feature
        and timestamp are discarded before numerical aggregation.

        Args:
            patient: Patient containing laboratory events.
            admission: Hospital admission used to restrict
                laboratory events to the appropriate admission.
            start: Exclusive start of the observation window.
            cutoff: Exclusive end of the observation window.

        Returns:
            A tuple containing laboratory values and binary
            missingness indicators. Both lists follow the sorted
            feature order defined by ``self.feature_names``.

            Missing measurements are represented by NaN.
            Missingness indicators are 1 for missing values
            and 0 for observed values.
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
                hospital admission and laboratory events.
                ICU events are additionally needed for the ICU
                observation anchor.

        Returns:
            A list of eligible admission-level samples.
            Returns an empty list if no admissions meet the
            task eligibility requirements.

            Each sample contains the following fields:

            - patient_id: String patient identifier.
            - visit_id: String hospital admission identifier.
            - hadm_id: String hospital admission identifier.
            - lab_values: List of floating-point laboratory
              values ordered according to feature_names.
            - missing_mask: List of binary missingness indicators.
            - gender: Recorded gender, or None if unavailable.
            - ethnicity: Recorded ethnicity, or None if unavailable.
            - insurance: Recorded insurance, or None if unavailable.
            - label: Integer binary mortality outcome.

            Demographic fields are preserved as metadata for
            downstream subgroup analysis and are not included
            in the default model input schema.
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
