"""Prospective lab-record event times on MIMIC-III.

Author: Yuechi Xu (yuechix2).
Paper: Neural Conditional Event Time Models, Engelhard et al. (2020).
https://proceedings.mlr.press/v126/engelhard20a.html

This task adapts the paper's clinical testing events to a fixed 24-hour
admission landmark. It predicts the first recorded target lab after that
landmark, rather than disease onset or an abnormal lab result.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, ClassVar

from pyhealth.data import Patient

from .base_task import BaseTask


def _identifier(value: Any) -> str | None:
    """Normalize integer IDs read as strings, integers, or floats.

    Args:
        value: An admission or laboratory item identifier.

    Returns:
        Its integer string, or None for a missing or invalid identifier.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return str(int(number)) if math.isfinite(number) and number.is_integer() else None


def _datetime(value: Any) -> datetime | None:
    """Read a discharge timestamp from a configured admission event.

    Args:
        value: A datetime or ISO-format timestamp string.

    Returns:
        The parsed timestamp, or None if it is missing or invalid.
    """
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


class LabEventTimeMIMIC3(BaseTask):
    """Time to the first target lab record after 24 hospital hours.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset` using its
    ``admissions`` and ``labevents`` tables. The default target, ITEMID
    50956 (Lipase), is one of the clinical testing events in the CET
    authors' reference preprocessing. ITEMIDs are from MIMIC-III's
    ``D_LABITEMS`` dictionary.

    A sample is one admission still in hospital at admission + 24 hours,
    with no target record between admission and the landmark, inclusive.
    The first matching record in (landmark, discharge] is observed;
    otherwise follow-up is right-censored at discharge. ``event=0`` does
    not establish that the event will never occur. Labs without a matching
    HADM_ID are not assigned to an admission by timestamp alone. Target
    records timestamped outside [admission, discharge] are ignored.

    ``features`` contains five lab-record counts in ``feature_names``
    order. Counts use only the same admission's non-target records in
    [landmark - lookback_hours, landmark). A record at the landmark is
    excluded from features. No numeric result, diagnosis, discharge
    attribute, or future record is used as a predictor. The feature width
    and eligible cohort remain unchanged between 6- and 24-hour lookbacks.
    Fit scaling only on training patients, after patient-level splitting.

    Outputs ``duration`` and ``event`` are one-element float lists, ready
    for :class:`~pyhealth.models.CET` with the tensor processors. Duration
    is strictly positive and measured in hours from the landmark.

    Args:
        target_itemid: MIMIC-III lab ITEMID to predict. Defaults to Lipase.
        lookback_hours: Feature-history length ending just before the fixed
            24-hour landmark; must be positive and no greater than 24.

    Attributes:
        feature_names: The fixed order of the five count features.
        landmark_hours: Hours from admission to the prediction time.

    Examples:
        >>> from pyhealth.tasks import LabEventTimeMIMIC3
        >>> task = LabEventTimeMIMIC3(lookback_hours=6)
        >>> task.target_itemid
        '50956'
        >>> len(task.feature_names)
        5
        >>> task.output_schema
        {'duration': 'tensor', 'event': 'tensor'}
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimiciii-demo-1.4",
        ...     tables=["labevents"],
        ... )  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "LabEventTimeMIMIC3"
    input_schema: ClassVar[dict[str, str]] = {"features": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {
        "duration": "tensor",
        "event": "tensor",
    }
    landmark_hours: ClassVar[float] = 24.0
    feature_names: ClassVar[tuple[str, ...]] = (
        "lab_record_count",
        "distinct_lab_item_count",
        "creatinine_record_count",
        "potassium_record_count",
        "wbc_record_count",
    )
    _FEATURE_ITEMIDS: ClassVar[tuple[str, ...]] = ("50912", "50971", "51301")

    def __init__(
        self, target_itemid: str | int = "50956", lookback_hours: float = 24.0
    ) -> None:
        """Choose the target and feature lookback without changing the landmark.

        Args:
            target_itemid: Integer lab ITEMID, given as a string or integer.
            lookback_hours: Positive history length of at most 24 hours.

        Raises:
            ValueError: If the target ID or lookback length is invalid.
        """
        super().__init__()
        target = _identifier(target_itemid)
        if target is None:
            raise ValueError("target_itemid must be an integer ITEMID")
        if not math.isfinite(lookback_hours) or not 0 < lookback_hours <= 24:
            raise ValueError("lookback_hours must be finite and in (0, 24]")
        self.target_itemid = target
        self.lookback_hours = float(lookback_hours)

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Create eligible admission samples from a patient's configured events.

        Args:
            patient: Patient with ``admissions`` events carrying ``hadm_id``
                and ``dischtime``, and ``labevents`` events carrying
                ``hadm_id`` and ``itemid``. Event timestamps represent
                ADMITTIME and CHARTTIME respectively.

        Returns:
            Admission samples containing patient_id, hadm_id, features,
            duration, and event. Admissions with missing essential fields,
            discharge at/before the landmark, or an earlier target record
            are omitted. Missing or unlinked lab records are ignored.
        """
        labs_by_admission: dict[str, list[tuple[datetime, str]]] = {}
        for lab in patient.get_events("labevents"):
            hadm_id = _identifier(lab.attr_dict.get("hadm_id"))
            itemid = _identifier(lab.attr_dict.get("itemid"))
            if hadm_id is not None and itemid is not None and lab.timestamp is not None:
                labs_by_admission.setdefault(hadm_id, []).append(
                    (lab.timestamp, itemid)
                )

        samples = []
        for admission in patient.get_events("admissions"):
            hadm_id = _identifier(admission.attr_dict.get("hadm_id"))
            start = admission.timestamp
            end = _datetime(admission.attr_dict.get("dischtime"))
            if hadm_id is None or start is None or end is None:
                continue
            landmark = start + timedelta(hours=self.landmark_hours)
            if end <= landmark:
                continue
            labs = labs_by_admission.get(hadm_id, [])
            target_times = [
                time
                for time, item in labs
                if item == self.target_itemid and start <= time <= end
            ]
            if any(time <= landmark for time in target_times):
                continue
            future = [time for time in target_times if landmark < time <= end]
            event_time = min(future) if future else end
            history_start = landmark - timedelta(hours=self.lookback_hours)
            history = [
                item
                for time, item in labs
                if history_start <= time < landmark and item != self.target_itemid
            ]
            features = [float(len(history)), float(len(set(history)))]
            features.extend(
                float(history.count(item)) for item in self._FEATURE_ITEMIDS
            )
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "hadm_id": hadm_id,
                    "features": features,
                    "duration": [(event_time - landmark).total_seconds() / 3600.0],
                    "event": [float(bool(future))],
                }
            )
        return samples
