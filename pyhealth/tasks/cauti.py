# Author: Xiao Cui
# Description: RQ7 catheter-associated urinary infection proxy prediction.

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from statistics import median
from typing import Any, ClassVar

from .base_task import BaseTask
from .task_card import FeatureInfo, TaskCard

# Public MIMIC-IV v2.2 d_items and d_labitems dictionaries.
_FOLEY = "229351"
_LABS = {
    "50912": ("creatinine", "mg/dL", "LOINC/2160-0"),
    "51006": ("urea_nitrogen", "mg/dL", "LOINC/3094-0"),
    "51301": ("white_blood_cells", "K/uL", "LOINC/6690-2"),
    "50983": ("sodium", "mEq/L", "LOINC/2951-2"),
    "50971": ("potassium", "mEq/L", "LOINC/2823-3"),
}
_NAMES = [x[0] for x in _LABS.values()]
_STATIC = ["age", "sex_male"]
# Restrict ICD-10 wording to acute (initial encounter) codes for an
# indwelling urethral catheter; retain the historical nonspecific code.
_ICD10 = {"T83511A", "T8351XA"}
_ICD9 = {"99664"}
_HOUR = timedelta(hours=1)
_OBSERVATION = timedelta(hours=24)
_HORIZON = timedelta(hours=48)


def _dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time.min)
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _id(value: Any) -> str | None:
    if value is None:
        return None
    number = _number(value)
    return (
        str(int(number)) if number is not None and number.is_integer() else str(value)
    )


def _get(event: Any, field: str) -> Any:
    return getattr(event, field, None)


def _is_cauti_code(event: Any) -> bool:
    code = str(_get(event, "icd_code") or "").strip().upper().replace(".", "")
    version = _id(_get(event, "icd_version"))
    return (version == "9" and code in _ICD9) or (version == "10" and code in _ICD10)


def _catheter_intervals(
    events: list[Any],
    adm_id: str,
    stay_id: str,
    intime: datetime,
    outtime: datetime,
) -> list[tuple[datetime, datetime]]:
    """Merge only overlapping or abutting valid documented Foley intervals."""
    spans = []
    for e in events:
        if _id(_get(e, "hadm_id")) != adm_id or _id(_get(e, "stay_id")) != stay_id:
            continue
        if _id(_get(e, "itemid")) != _FOLEY:
            continue
        status = str(_get(e, "statusdescription") or "").strip().casefold()
        if status not in {"finishedrunning", "stopped", "paused", "changed"}:
            continue
        start, end = _dt(e.timestamp), _dt(_get(e, "endtime"))
        if start is None or end is None or end <= start:
            continue
        if start < intime or start >= outtime:
            continue
        spans.append((start, min(end, outtime)))
    merged: list[tuple[datetime, datetime]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            prev = merged.pop()
            merged.append((prev[0], max(prev[1], end)))
        else:
            merged.append((start, end))
    return merged


def _urine_cultures(
    rows: list[Any],
    adm_id: str,
) -> tuple[list[datetime], list[datetime], bool]:
    """Return dated positive specimens, ambiguous days, and undated ambiguity.

    Repeated organism rows (e.g., susceptibility results) share a specimen.
    Mixed/flora reports, >2 organisms and absent/contradictory timestamps
    are not converted to documented negative cultures. Nonempty organism
    names are a proxy, not a validated bacterial or CFU classification.
    """
    specimens: dict[str, list[Any]] = defaultdict(list)
    uncertain: list[datetime] = []
    undated = False
    for e in rows:
        if _id(_get(e, "hadm_id")) != adm_id:
            continue
        specimen = str(_get(e, "spec_type_desc") or "").strip().upper()
        test = str(_get(e, "test_name") or "").strip().upper()
        if not specimen.startswith("URINE") or "CULTURE" not in test:
            continue
        sid = _id(_get(e, "micro_specimen_id"))
        # A missing ID cannot be safely deduplicated.
        if sid is None:
            day = _dt(e.timestamp)
            if day is None:
                undated = True
            else:
                uncertain.append(day)
            continue
        specimens[sid].append(e)
    positives = []
    for group in specimens.values():
        names = {str(_get(e, "org_name") or "").strip().upper() for e in group}
        names -= {"", "NO GROWTH", "NEGATIVE"}
        if not names:
            continue
        times = {_dt(_get(e, "charttime")) for e in group}
        ambiguous_name = any(
            term in name
            for name in names
            for term in (
                "MIXED",
                "FLORA",
                "YEAST",
                "CANDIDA",
                "FUNG",
                "CANCEL",
                "PENDING",
                "CONTAMIN",
                "NO ORGANISM",
            )
        )
        if len(names) > 2 or ambiguous_name or len(times) != 1 or None in times:
            dates = [_dt(e.timestamp) for e in group]
            dates = [d for d in dates if d is not None]
            if dates:
                uncertain.append(min(dates))
            else:
                undated = True
            continue
        positives.append(next(iter(times)))
    return sorted(set(positives)), sorted(set(uncertain)), undated


def _exposed(
    event: datetime,
    spans: list[tuple[datetime, datetime]],
) -> bool:
    """Restrictive elapsed-time and next-calendar-day device association."""
    return any(
        event - start >= timedelta(hours=48)
        and end - start >= timedelta(hours=48)
        and start <= event
        and event.date() <= end.date() + timedelta(days=1)
        for start, end in spans
    )


def _observation(
    rows: list[Any],
    adm_id: str,
    start: datetime,
    index: datetime,
) -> dict[str, Any] | None:
    """Summarize only measured AND available labs in the observation window."""
    values: dict[tuple[int, int], list[float]] = defaultdict(list)
    for e in rows:
        if _id(_get(e, "hadm_id")) != adm_id:
            continue
        item = _id(_get(e, "itemid"))
        if item not in _LABS:
            continue
        event_time, available = _dt(e.timestamp), _dt(_get(e, "storetime"))
        if event_time is None or available is None:
            continue
        if not start <= event_time <= available < index:
            continue
        name, unit, _ = _LABS[item]
        # Keep measurement units compatible across views. No unit inference.
        if str(_get(e, "valueuom") or "").strip().casefold() != unit.casefold():
            continue
        result = _number(_get(e, "valuenum"))
        if result is None:
            continue
        hour = (event_time - start) // _HOUR
        values[(hour, _NAMES.index(name))].append(result)
    if not values:
        return None
    matrix = [[math.nan] * len(_NAMES) for _ in range(24)]
    for (hour, col), quantity in values.items():
        matrix[hour][col] = median(quantity)
    return {"time": [float(i) for i in range(24)], "values": matrix}


def _static(patient: Any, index: datetime) -> list[float] | None:
    demographics = patient.get_events(event_type="patients")
    if not demographics:
        return None
    e = demographics[0]
    age, year = _number(_get(e, "anchor_age")), _number(_get(e, "anchor_year"))
    if age is None or year is None:
        return None
    age += index.year - year
    if not 18 <= age <= 110:
        return None
    male = {"M": 1.0, "F": 0.0}.get(str(_get(e, "gender")).upper(), math.nan)
    return [age, male]


class CAUTIPredictionMIMIC4(BaseTask):
    """Research prediction of a documented catheter-associated UTI proxy.

    One sample per hospital admission: first eligible ICU Foley episode,
    prediction at 24 hours after insertion, outcome in the next 48 hours.
    No label, culture, discharge code or future catheter duration is used as
    a feature. Complete ICU and hospital observation through the horizon
    is required. See the task card and docs for label limitations: this
    is neither clinical diagnosis nor an NHSN surveillance implementation.

    Examples:
        >>> from pyhealth.tasks import CAUTIPredictionMIMIC4
        >>> task = CAUTIPredictionMIMIC4(view="tabular")
        >>> sorted(task.input_schema)
        ['dynamic', 'static']
    """

    task_name = "CAUTIPredictionMIMIC4"
    output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}
    REQUIRED_TABLES: ClassVar[tuple[str, ...]] = (
        "procedureevents",
        "microbiologyevents",
        "diagnoses_icd",
        "labevents",
    )
    views: ClassVar[dict[str, dict[str, Any]]] = {
        "jagged": {
            "dynamic": (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "series",
                            "values": [len(_NAMES)],
                            "impute": [
                                {"method": "forward_fill"},
                                {"method": "mean", "by_dims": ()},
                                {"method": "zero"},
                            ],
                            "normalize": {"method": "zscore"},
                            "missing_indicator": True,
                        }
                    ]
                },
            ),
            "static": (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "single",
                            "values": [len(_STATIC)],
                            "impute": [
                                {"method": "mean", "by_dims": ()},
                                {"method": "zero"},
                            ],
                            "normalize": {"method": "zscore"},
                            "missing_indicator": True,
                        }
                    ]
                },
            ),
        },
        "dense": {
            "dynamic": (
                "dense_series",
                {
                    "forward_fill": True,
                    "normalize": True,
                    "missing_indicator": True,
                },
            ),
            "static": (
                "dense_static",
                {
                    "normalize": True,
                    "missing_indicator": True,
                },
            ),
        },
        "events": {
            "dynamic": (
                "event_stream",
                {
                    "names": _NAMES,
                    "codes": {name: code for name, _, code in _LABS.values()},
                    "units": {name: unit for name, unit, _ in _LABS.values()},
                },
            ),
            "static": ("event_birth", {"age_index": 0}),
        },
        "tabular": {
            "dynamic": (
                "tabular_series",
                {
                    "forward_fill": True,
                    "normalize": True,
                },
            ),
            "static": (
                "dense_static",
                {
                    "normalize": True,
                    "missing_indicator": True,
                },
            ),
        },
    }
    default_view = "jagged"

    def task_card(self) -> TaskCard:
        """Describe the research cohort, time windows and proxy limitations."""
        features = {
            name: FeatureInfo(name.replace("_", " "), "laboratory", unit=unit)
            for name, unit, _ in _LABS.values()
        }
        features.update(
            {
                "age": FeatureInfo(
                    "Approximate age at prediction", "demographics", unit="years"
                ),
                "sex_male": FeatureInfo("Recorded male sex indicator", "demographics"),
            }
        )
        return TaskCard(
            population="Adults with a documented first Foley episode in an ICU stay",
            prediction_time="24 hours after start; catheter still present",
            outcome="First documented timed urine culture + CAUTI-specific ICD proxy",
            horizon="(index, index + 48 hours]",
            exclusions=[
                "Prior positive culture; incomplete observation or outcome follow-up",
                "Uncertain culture timing or discordant label evidence",
                "Missing age or all pre-index eligible lab measurements",
            ],
            columns={"dynamic": _NAMES, "static": _STATIC},
            features=features,
            notes=(
                "Not a clinical or NHSN diagnosis: no adjudicated symptoms, "
                "quantitative bacterial counts, location attribution or "
                "bacteremia confirmation. Test-negative/untested absence "
                "means no documented proxy, not proven absence of infection."
            ),
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Extract fixed-window, non-leaking samples shared by all four views."""
        admissions = {}
        for event in patient.get_events(event_type="admissions"):
            key = _id(_get(event, "hadm_id"))
            if key is not None:
                admissions[key] = event
        procedures = patient.get_events(event_type="procedureevents")
        labs = patient.get_events(event_type="labevents")
        cultures = patient.get_events(event_type="microbiologyevents")
        diagnoses = patient.get_events(event_type="diagnoses_icd")
        seen = set()
        samples = []
        stays = sorted(
            (
                e
                for e in patient.get_events(event_type="icustays")
                if _dt(e.timestamp) is not None
            ),
            key=lambda e: _dt(e.timestamp),
        )
        for stay in stays:
            adm_id, stay_id = _id(_get(stay, "hadm_id")), _id(_get(stay, "stay_id"))
            if adm_id is None or stay_id is None or adm_id in seen:
                continue
            admission = admissions.get(adm_id)
            if admission is None:
                continue
            intime = _dt(stay.timestamp)
            outtime = _dt(_get(stay, "outtime"))
            adm_start = _dt(admission.timestamp)
            discharge = _dt(_get(admission, "dischtime"))
            if None in (intime, outtime, adm_start, discharge):
                continue
            if not adm_start <= intime < outtime <= discharge:
                continue
            spans = _catheter_intervals(procedures, adm_id, stay_id, intime, outtime)
            if not spans:
                continue
            # Do not resample later insertions based on outcome ascertainment.
            seen.add(adm_id)
            start, end = spans[0]
            index = start + _OBSERVATION
            horizon = index + _HORIZON
            if end <= index or min(outtime, discharge) < horizon:
                continue
            static = _static(patient, index)
            if static is None:
                continue
            positive, uncertain, undated = _urine_cultures(cultures, adm_id)
            if undated or any(d.date() <= horizon.date() for d in uncertain):
                continue
            if any(t <= index for t in positive):
                continue
            has_code = any(
                _id(_get(d, "hadm_id")) == adm_id and _is_cauti_code(d)
                for d in diagnoses
            )
            first = positive[0] if positive else None
            if first is None:
                if has_code:
                    continue  # Code without timed culture: unknown onset.
                label = 0
            elif first > horizon:
                if has_code and not _exposed(first, spans):
                    continue
                label = 0
            elif _exposed(first, spans) and has_code:
                label = 1
            else:
                continue  # Culture without corroborating CAUTI label/exposure.
            dynamic = _observation(labs, adm_id, start, index)
            if dynamic is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": adm_id,
                    "stay_id": stay_id,
                    "dynamic": dynamic,
                    "static": {"values": [static]},
                    "label": label,
                }
            )
        return samples
