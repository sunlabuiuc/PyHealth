# Contributor: KrysT4L75
"""Landmark prediction of two incident ICU events in MIMIC-IV."""

from datetime import timedelta
from itertools import chain
from typing import Any, ClassVar

from .prediction_window import (
    PredictionWindow,
    _date,
    _measurements,
    _views,
    _WindowTask,
)

_VITALS = {
    "220045": "heart_rate",
    "220210": "respiratory_rate",
    "220277": "spo2",
    "220052": "arterial_map",
}
_LABS = {
    "50813": "lactate",
    "50882": "bicarbonate",
    "50912": "creatinine",
    "50931": "glucose",
}
_TERMS = ("edema", "effusion", "consolidation")
_DEFAULT = PredictionWindow(
    lookback=timedelta(hours=6), lead=timedelta(hours=2), horizon=timedelta(hours=6)
)


def _reports(patient, admission):
    """Use timestamped radiology mentions, never discharge summaries or raw text."""
    for note in patient.get_events(event_type="radiology"):
        if str(note.hadm_id) != str(admission) or not note.timestamp or not note.text:
            continue
        available = _date(getattr(note, "storetime", None))
        text = str(note.text).lower()
        for term in _TERMS:
            yield note.timestamp, available, term, float(term in text)


class _ICUEvent(_WindowTask):
    """One fixed landmark per ICU stay, with patient-wide prior-event exclusion."""

    features = (*_VITALS.values(), *_LABS.values(), *_TERMS)
    views = _views(features)
    history_tables = ("icustays", "procedureevents", "radiology")
    measurement_items: ClassVar[dict[str, tuple[str, ...]]] = {
        "chartevents": tuple(_VITALS),
        "labevents": tuple(_LABS),
    }
    item: str
    requires_intent = False

    def __init__(
        self,
        window: PredictionWindow = _DEFAULT,
        bins: int = 6,
        *,
        view=None,
        model=None,
        view_overrides=None,
    ):
        super().__init__(
            window, bins, view=view, model=model, view_overrides=view_overrides
        )

    def _confirmed(self, events) -> bool:
        return True

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Label only within a stay. A competing or ambiguous event censors it."""
        stays = patient.get_events(event_type="icustays")
        if not stays:
            return []
        if "procedureevents/itemid" not in patient.data_source.columns:
            raise ValueError("Load procedureevents to ascertain ICU outcomes")
        if (
            self.requires_intent
            and "procedureevents/intent" not in patient.data_source.columns
        ):
            raise ValueError(
                "Add a reviewed procedureevents/intent column before training"
            )
        procedures = [
            p
            for p in patient.get_events(event_type="procedureevents")
            if str(p.itemid) == self.item and p.statusdescription == "FinishedRunning"
        ]
        if any(p.timestamp is None for p in procedures):
            return []
        first = min((p.timestamp for p in procedures), default=None)
        samples = []
        for stay in stays:
            end = _date(stay.outtime)
            if (
                not stay.timestamp
                or end is None
                or stay.stay_id is None
                or stay.hadm_id is None
            ):
                continue
            index = stay.timestamp + self.window.lookback
            label = self.window.label(index, first, end)
            if label is None:
                continue
            if label:
                matched = [
                    p
                    for p in procedures
                    if p.timestamp == first
                    and str(p.stay_id) == str(stay.stay_id)
                    and str(p.hadm_id) == str(stay.hadm_id)
                ]
                if not matched or not self._confirmed(matched):
                    continue
            observations = chain(
                _measurements(
                    patient,
                    "chartevents",
                    _VITALS,
                    admission=stay.hadm_id,
                    stay=stay.stay_id,
                ),
                _measurements(patient, "labevents", _LABS, admission=stay.hadm_id),
                _reports(patient, stay.hadm_id),
            )
            sample = self._sample(
                patient.patient_id, stay.stay_id, index, label, observations
            )
            if sample is not None:
                samples.append(sample)
        return samples


class InHospitalCardiacArrestMIMIC4(_ICUEvent):
    """Predict a first ICU-documented cardiac arrest during hospitalization.

    The endpoint is a finished procedureevents entry for item 225466.
    Ascertainment is restricted to ICU coverage. A code recorded elsewhere
    in the hospital, or an arrest without an ICU record, may be missed.

    Args:
        window: Predict at ICU entry plus lookback. Defaults to hours (8, 14]
            from information available before hour 6.
        bins: Number of equal-width bins in the lookback interval.
        view: Input layout, defaulting to jagged records.
        model: Model to select a compatible task view.
        view_overrides: Optional settings for the chosen view.

    Examples:
        >>> from pyhealth.tasks import InHospitalCardiacArrestMIMIC4
        >>> task = InHospitalCardiacArrestMIMIC4()
        >>> task.item
        '225466'
    """

    task_name = "InHospitalCardiacArrestMIMIC4"
    item = "225466"


class UnplannedIntubationMIMIC4(_ICUEvent):
    """Predict a first ICU intubation adjudicated as unplanned.

    Item 224385 alone does not establish intent. Add a locally reviewed
    ``intent`` attribute to procedureevents. Only a first intubation marked
    ``unplanned`` is positive. Planned, missing and conflicting indications
    in the forecast window are excluded. This target excludes reintubations
    after any previous recorded intubation.

    Args:
        window: Predict at ICU entry plus lookback. Defaults to hours (8, 14]
            from information available before hour 6.
        bins: Number of equal-width bins in the lookback interval.
        view: Input layout, defaulting to jagged records.
        model: Model to select a compatible task view.
        view_overrides: Optional settings for the chosen view.

    Examples:
        >>> from pyhealth.tasks import UnplannedIntubationMIMIC4
        >>> task = UnplannedIntubationMIMIC4()
        >>> task.item
        '224385'
    """

    task_name = "UnplannedIntubationMIMIC4"
    item = "224385"
    requires_intent = True

    def _confirmed(self, events) -> bool:
        return all(
            str(getattr(p, "intent", "")).strip().lower() == "unplanned" for p in events
        )
