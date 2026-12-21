"""
Temporal Clinical Outcome Prediction for MIMIC-IV.

This task predicts whether a specified ICD-10-CM diagnosis will be
recorded in a future hospital admission within a configurable prediction
window following hospital discharge. Clinical features are extracted
from a historical lookback window and may include diagnoses, procedures,
laboratory measurements, and medication prescriptions. The task adapts
the clinical outcome prediction framework proposed by Ji et al. to
MIMIC-IV electronic health records, enabling investigation of temporal
distribution shifts across clinical outcomes, feature sets, prediction
horizons, and patient subpopulations.

Reference:
    Ji et al. (2023). A Large-Scale Study of Temporal Shift in
    Health Insurance Claims.
    https://arxiv.org/abs/2305.05087
"""
import math
import re
from typing import Any, ClassVar

import pandas as pd

from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask


class TemporalClinicalOutcomePredictionMIMIC4(BaseTask):
    """Predict a future ICD diagnosis from a patient's recent clinical history.

    Each sample represents a patient at a hospital-discharge anchor.

    Features:
        cond_proc: Diagnoses and procedures from completed admissions
                   within the lookback window.
        labs: Laboratory measurements recorded within the lookback window.
        drugs: Medication prescriptions active during the lookback window.
        all: All four feature modalities.

    Outcome:
        Whether a future hospital admission initiated within the prediction
        window contains the specified ICD diagnosis.

    MIMIC-IV diagnoses are admission-level records. The task cannot determine
    the exact date a diagnosis was documented. A positive label therefore
    means that a future admission initiated within the prediction window
    contains the target diagnosis.

    Required tables are admissions, patients, and diagnoses_icd, plus
    procedures_icd, labevents, or prescriptions for selected features.
    Codes are matched exactly, not by ICD category prefix. Format validation
    does not establish that a code exists in the ICD vocabulary. Negative
    labels represent absence of a recorded diagnosis, not verified absence
    of disease. Prior outcomes are limited to recorded completed admissions.
    Death exclusion conditions the cohort on survival; date-only death
    records have day-level precision. Diagnosis and procedure features use
    admissions initiated within the lookback and completed by discharge.

    Examples:
        >>> from pyhealth.tasks import TemporalClinicalOutcomePredictionMIMIC4
        >>> task = TemporalClinicalOutcomePredictionMIMIC4("N17.9")
        >>> # samples = dataset.set_task(task)

    The anchor timestamp is used internally and is never returned as a
    model feature.
    """

    task_name: str = "TemporalClinicalOutcomePredictionMIMIC4"

    FEATURE_SETS: ClassVar[dict[str, list[str]]] = {
        "cond_proc": ["conditions", "procedures"],
        "labs": ["labs"],
        "drugs": ["drugs"],
        "all": ["conditions", "procedures", "labs", "drugs"],
    }

    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        outcome_code: str,
        icd_version: int = 10,
        lookback_days: int = 30,
        prediction_days: int = 90,
        feature_set: str = "cond_proc",
        exclude_prior_outcome: bool = True,
        require_followup: bool = True,
        min_recorded_history_days: int | None = None,
        exclude_death_during_followup: bool = True,
        **kwargs,
    ) -> None:
        """Initialize the temporal outcome prediction task.

        Args:
            outcome_code: ICD-10-CM diagnosis code to predict.
                Accepts any code in standard ICD-10-CM format,
                with or without a decimal point.
            icd_version: ICD version. Only ICD-10 is supported.
            lookback_days: Number of days of clinical history used as input.
            prediction_days: Number of days after discharge used for
                the prediction window.
            feature_set: One of "cond_proc", "labs", "drugs", or "all".
            exclude_prior_outcome: Exclude anchors where the patient has
                already had the target diagnosis.
            require_followup: Require a later admission beyond the horizon
                for negative samples; this is only a proxy for follow-up.
            min_recorded_history_days: Require at least this many days
                between the first recorded admission and the anchor.
            exclude_death_during_followup: Exclude anchors where death is
                recorded during the prediction window.
            **kwargs: Additional arguments passed to BaseTask.
        """
        super().__init__(**kwargs)

        if outcome_code is None:
            raise ValueError("outcome_code must be a valid ICD-10-CM code.")

        self.outcome_code = self.normalize_code(outcome_code)
        if not re.fullmatch(
            r"[A-Za-z][0-9][A-Za-z0-9](?:\.?[A-Za-z0-9]{1,4})?",
            str(outcome_code).strip(),
        ):
            raise ValueError("Invalid ICD-10-CM code format.")

        if icd_version != 10:
            raise ValueError("Only ICD-10-CM diagnosis codes are supported.")
        self.icd_version = int(icd_version)

        for name, value in (
            ("lookback_days", lookback_days),
            ("prediction_days", prediction_days),
            ("min_recorded_history_days", min_recorded_history_days),
        ):
            if name == "min_recorded_history_days" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        self.lookback_days = int(lookback_days)
        self.prediction_days = int(prediction_days)
        self.feature_set = feature_set.lower()
        self.exclude_prior_outcome = exclude_prior_outcome
        self.require_followup = require_followup
        self.min_recorded_history_days = min_recorded_history_days
        self.exclude_death_during_followup = (
            exclude_death_during_followup
        )

        if self.feature_set not in self.FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {list(self.FEATURE_SETS)}"
            )

        if self.lookback_days <= 0 or self.prediction_days <= 0:
            raise ValueError(
                "Lookback and prediction windows must be positive."
            )

        if (
            self.min_recorded_history_days is not None
            and self.min_recorded_history_days < 0
        ):
            raise ValueError(
                "min_recorded_history_days cannot be negative."
            )

        self.input_schema: dict[str, str] = {
            feature: "sequence"
            for feature in self.FEATURE_SETS[self.feature_set]
        }



    def normalize_code(self, code: Any) -> str:
        """Normalize an ICD code by removing decimal points."""
        if self._missing(code):
            return ""
        return str(code).strip().upper().replace(".", "")

    def _missing(self, value: Any) -> bool:
        """Return whether a scalar event field is missing."""
        return value is None or bool(pd.isna(value))

    def _value(
        self, event: Any, field: str, default: Any = None
    ) -> Any:
        """Read a nonmissing field from a PyHealth Event."""
        try:
            value = getattr(event, field)
        except (AttributeError, KeyError):
            try:
                value = event[field]
            except (AttributeError, KeyError, TypeError, IndexError):
                return default
        return default if self._missing(value) else value

    def _to_datetime(self, value: Any) -> Any:
        """Convert a value to a pandas timestamp."""
        return pd.to_datetime(value, errors="coerce", utc=True)

    def _clean_tokens(self, values: list[Any]) -> list[str]:
        """Remove missing and duplicate tokens while preserving order."""
        result = []
        seen = set()

        for value in values:
            if value is None:
                continue

            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass

            token = str(value).strip()

            if token and token not in seen:
                result.append(token)
                seen.add(token)

        return result

    def _add_empty_sequence_tokens(
        self,
        sample: dict[str, Any],
        feature_names: list[str],
    ) -> None:
        """Replace empty feature sequences with explicit sentinel tokens."""
        for feature in feature_names:
            if not sample[feature]:
                sample[feature] = [f"__NO_{feature.upper()}__"]

    def _get_target_admissions(
        self,
        patient: Patient,
    ) -> set[str]:
        """Find admissions containing the requested ICD diagnosis."""
        target_admissions = set()

        for event in patient.get_events(event_type="diagnoses_icd"):
            code = self.normalize_code(
                self._value(event, "icd_code", "")
            )

            if not code:
                continue

            version = self._value(event, "icd_version")

            try:
                version = int(version)
            except (TypeError, ValueError):
                continue

            hadm_id = self._value(event, "hadm_id")

            if (
                code == self.outcome_code
                and version == self.icd_version
                and hadm_id is not None
            ):
                target_admissions.add(str(hadm_id))

        return target_admissions

    def _get_condition_features(
        self,
        patient: Patient,
        admission_ids: set[str],
    ) -> list[str]:
        """Get diagnosis codes from admissions in the lookback window."""
        features = []

        for event in patient.get_events(event_type="diagnoses_icd"):
            hadm_id = self._value(event, "hadm_id")

            if hadm_id is None or str(hadm_id) not in admission_ids:
                continue

            code = self.normalize_code(
                self._value(event, "icd_code", "")
            )

            if not code:
                continue

            version = self._value(event, "icd_version")

            try:
                version = int(version)
                features.append(f"ICD{version}:{code}")
            except (TypeError, ValueError):
                if code:
                    features.append(code)

        return self._clean_tokens(features)

    def _get_procedure_features(
        self,
        patient: Patient,
        admission_ids: set[str],
    ) -> list[str]:
        """Get procedure codes from admissions in the lookback window."""
        features = []

        for event in patient.get_events(event_type="procedures_icd"):
            hadm_id = self._value(event, "hadm_id")

            if hadm_id is None or str(hadm_id) not in admission_ids:
                continue

            code = self.normalize_code(
                self._value(event, "icd_code", "")
            )

            if not code:
                continue

            version = self._value(event, "icd_version")

            try:
                version = int(version)
                features.append(f"ICD{version}:{code}")
            except (TypeError, ValueError):
                if code:
                    features.append(code)

        return self._clean_tokens(features)

    def _get_lab_features(
        self,
        patient: Patient,
        lookback_start: pd.Timestamp,
        anchor_time: pd.Timestamp,
    ) -> list[str]:
        """Create categorical tokens from lab measurements in the window."""
        features = []

        for event in patient.get_events(event_type="labevents"):
            charttime = self._value(event, "charttime")

            if charttime is None:
                charttime = self._value(event, "timestamp")

            charttime = self._to_datetime(charttime)

            if pd.isna(charttime):
                continue

            if not (lookback_start <= charttime <= anchor_time):
                continue

            storetime = self._to_datetime(self._value(event, "storetime"))
            if pd.notna(storetime) and storetime > anchor_time:
                continue

            itemid = self._value(event, "itemid")

            if itemid is None:
                continue

            try:
                if pd.isna(itemid):
                    continue
            except (TypeError, ValueError):
                continue

            item = str(itemid)
            features.append(f"LAB_{item}_MEASURED")

            value = self._value(event, "valuenum")
            lower = self._value(event, "ref_range_lower")
            upper = self._value(event, "ref_range_upper")

            try:
                value = float(value)
            except (TypeError, ValueError):
                continue

            try:
                lower = float(lower)
            except (TypeError, ValueError):
                lower = None

            try:
                upper = float(upper)
            except (TypeError, ValueError):
                upper = None

            if not math.isfinite(value):
                continue
            if lower is not None and not math.isfinite(lower):
                lower = None
            if upper is not None and not math.isfinite(upper):
                upper = None
            if lower is not None and upper is not None and lower > upper:
                continue

            if lower is not None and value < lower:
                features.append(f"LAB_{item}_LOW")

            elif upper is not None and value > upper:
                features.append(f"LAB_{item}_HIGH")

            elif lower is not None and upper is not None:
                features.append(f"LAB_{item}_NORMAL")

        return self._clean_tokens(features)

    def _get_drug_features(
        self,
        patient: Patient,
        lookback_start: pd.Timestamp,
        anchor_time: pd.Timestamp,
    ) -> list[str]:
        """Get prescriptions active during the lookback window."""
        features = []

        for event in patient.get_events(event_type="prescriptions"):
            starttime = self._value(event, "starttime")

            if starttime is None:
                starttime = self._value(event, "timestamp")

            starttime = self._to_datetime(starttime)

            stoptime = self._to_datetime(
                self._value(event, "stoptime")
            )

            if pd.isna(starttime) or starttime > anchor_time:
                continue

            # Unknown duration: retain only prescriptions started in-window.
            if pd.isna(stoptime):
                if starttime < lookback_start:
                    continue
            elif stoptime < starttime or stoptime < lookback_start:
                continue

            drug = self._value(event, "drug")

            if drug is None:
                drug = self._value(event, "drug_name")

            if drug is None:
                drug = self._value(event, "ndc")

            if drug is None:
                continue

            try:
                if pd.isna(drug):
                    continue
            except (TypeError, ValueError):
                continue

            drug = " ".join(str(drug).upper().split())

            if drug:
                features.append(f"DRUG_{drug}")

        return self._clean_tokens(features)

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Generate temporal prediction samples for one PyHealth patient.

        Each eligible admission discharge creates one sample. Features are
        drawn from the lookback period before that discharge, and the label
        is determined from admissions initiated in the subsequent prediction
        window.
        """
        admissions = patient.get_events(event_type="admissions")

        if not admissions:
            return []

        # Extract and sort admission information.
        admission_records = []

        for event in admissions:
            admit_time = self._value(event, "admittime")

            if admit_time is None:
                admit_time = self._value(event, "timestamp")

            admit_time = self._to_datetime(admit_time)

            discharge_time = self._to_datetime(
                self._value(event, "dischtime")
            )

            hadm_id = self._value(event, "hadm_id")

            if (
                pd.isna(admit_time)
                or pd.isna(discharge_time)
                or hadm_id is None
                or discharge_time < admit_time
            ):
                continue

            admission_records.append(
                {
                    "event": event,
                    "hadm_id": str(hadm_id),
                    "admittime": admit_time,
                    "dischtime": discharge_time,
                }
            )

        admission_records.sort(key=lambda x: x["admittime"])

        if not admission_records:
            return []

        target_admissions = self._get_target_admissions(patient)

        selected_features = self.FEATURE_SETS[self.feature_set]
        first_admission_time = admission_records[0]["admittime"]

        # Collect recorded death timestamps.
        death_times = []

        for record in admission_records:
            death_time = self._to_datetime(
                self._value(record["event"], "deathtime")
            )

            if pd.notna(death_time):
                death_times.append(death_time)

        for event in patient.get_events(event_type="patients"):
            death_time = self._to_datetime(self._value(event, "dod"))
            if pd.notna(death_time):
                death_times.append(death_time)

        samples = []

        for anchor in admission_records:
            anchor_id = anchor["hadm_id"]
            anchor_time = anchor["dischtime"]

            if str(self._value(anchor["event"], "hospital_expire_flag", 0)) in (
                "1", "1.0", "True"
            ) or any(death_time <= anchor_time for death_time in death_times):
                continue

            lookback_start = anchor_time - pd.Timedelta(
                days=self.lookback_days
            )

            prediction_end = anchor_time + pd.Timedelta(
                days=self.prediction_days
            )

            # Require a minimum amount of previously recorded history.
            if self.min_recorded_history_days is not None:
                required_history_start = (
                    anchor_time
                    - pd.Timedelta(
                        days=self.min_recorded_history_days
                    )
                )

                if first_admission_time > required_history_start:
                    continue

            previous_ids = set()
            lookback_ids = set()
            future_ids = set()

            for record in admission_records:
                admission_id = record["hadm_id"]
                admit_time = record["admittime"]
                discharge_time = record["dischtime"]

                # Admissions discharged by the prediction anchor.
                if discharge_time <= anchor_time:
                    previous_ids.add(admission_id)

                # Admissions initiated in the lookback window and
                # completed by the prediction anchor.
                if (
                    lookback_start <= admit_time <= anchor_time
                    and discharge_time <= anchor_time
                ):
                    lookback_ids.add(admission_id)

                # Future admissions initiated inside the outcome window.
                if anchor_time < admit_time <= prediction_end:
                    future_ids.add(admission_id)

            # Exclude patients with the outcome before or at the anchor.
            if (
                self.exclude_prior_outcome
                and previous_ids.intersection(target_admissions)
            ):
                continue

            label = int(
                bool(future_ids.intersection(target_admissions))
            )

            # Treat death during follow-up as a competing event.
            if self.exclude_death_during_followup:
                death_during_window = any(
                    anchor_time < death_time <= prediction_end
                    for death_time in death_times
                )

                if death_during_window:
                    continue

            # For negative samples, require a later recorded admission
            # beyond the prediction horizon. This is a follow-up proxy,
            # not proof of continuous observation.
            if self.require_followup and label == 0:
                has_later_record = any(
                    record["admittime"] > prediction_end
                    for record in admission_records
                )

                if not has_later_record:
                    continue

            sample = {
                "patient_id": patient.patient_id,
                "visit_id": anchor_id,
            }

            # Extract only the selected feature modalities.
            if "conditions" in selected_features:
                sample["conditions"] = self._get_condition_features(
                    patient,
                    lookback_ids,
                )

            if "procedures" in selected_features:
                sample["procedures"] = self._get_procedure_features(
                    patient,
                    lookback_ids,
                )

            if "labs" in selected_features:
                sample["labs"] = self._get_lab_features(
                    patient,
                    lookback_start,
                    anchor_time,
                )

            if "drugs" in selected_features:
                sample["drugs"] = self._get_drug_features(
                    patient,
                    lookback_start,
                    anchor_time,
                )

            self._add_empty_sequence_tokens(
                sample,
                selected_features,
            )

            sample["label"] = label
            samples.append(sample)

        return samples
