# Zhaojie Chai (ZhaojieC)
"""Evaluation-only sidecars for raw binary task samples, before processors."""

import re
from datetime import date, datetime, timedelta

from pandas import isna

_TASKS = {
    "ReadmissionPredictionOMOP": ("visit_occurrence", "visit_occurrence_id"),
    "YAIBMortalityMIMIC3": ("icustays", "icustay_id"),
    "YAIBMortalityMIMIC4": ("icustays", "stay_id"),
    "YAIBMortalityEICU": ("patient", "patientunitstayid"),
}


def _id(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("Missing identifier")
    if str(value).strip() != str(value):
        raise ValueError("Noncanonical identifier")
    return str(value)


def _yaib_id(value):
    """YAIB casts stay and hospital IDs to Int64 before emitting a sample."""
    text = _id(value)
    if not re.fullmatch(r"[+-]?[0-9]+", text) or not -(2**63) <= int(text) < 2**63:
        raise ValueError("Expected a YAIB integer identifier")
    return str(int(text))


def _one(events, field=None, key=None, normalize=_id):
    hits = [
        e
        for e in events
        if field is None
        or (e.attr_dict.get(field) is not None and normalize(e.attr_dict[field]) == key)
    ]
    if len(hits) > 1:
        raise ValueError("Ambiguous event key")
    return hits[0] if hits else None


def _band(age):
    if age is None or not 0 <= age <= 120:
        return None
    for limit, name in ((18, "<18"), (45, "18-44"), (65, "45-64"), (90, "65-89")):
        if age < limit:
            return name
    return "90+"


def _number(v):
    return int(v) if str(v).isdecimal() else None


def _age(read, event, task, at):
    if task == "ReadmissionPredictionOMOP":
        y, m, d = (
            _number(read(event, f"{part}_of_birth"))
            for part in ("year", "month", "day")
        )
        if not y or y > at.year:
            return None
        if m is None or d is None:
            age = at.year - y
            return _band(age) if _band(age) == _band(age - 1) else None
        try:
            dob = date(y, m, d)
        except (ValueError, OverflowError):
            return None
    elif task == "YAIBMortalityMIMIC3":
        raw = read(event, "dob")
        if not raw:
            return None
        try:
            dob = datetime.fromisoformat(str(raw)).date()
        except ValueError:
            return None
    elif task == "YAIBMortalityMIMIC4":
        a = _number(read(event, "anchor_age"))
        y = _number(read(event, "anchor_year"))
        if a is None or a > 100 or not y or y > at.year:
            return None
        return _band(90 if a >= 90 else a + at.year - y)
    else:
        raw = str(read(event, "age")).strip()
        if raw == "> 89":
            return "90+"
        try:
            age = float(raw)
        except ValueError:
            return None
        return _band(age) if 0 <= age <= 100 else None
    age = at.year - dob.year - ((at.month, at.day) < (dob.month, dob.day))
    if task == "YAIBMortalityMIMIC3" and 250 <= age <= 350:
        return "90+"
    return _band(age)


def subgroup_row(patient, sample, task, *, available, categories):
    """Build one unlabeled row for subgroup_scores and its observed-field mask.

    available(event, field) returns a trusted visibility datetime, or a
    stay-relative timedelta for eICU. None means unavailable. categories maps
    (table, field, raw string) to approved labels for this dataset. Supply only
    one immutable version per encounter and demographic record.

    Examples:
        >>> from types import SimpleNamespace as Box
        >>> fields = {"patientunitstayid": 2, "gender": "Female"}
        >>> stay = Box(event_type="patient", attr_dict=fields)
        >>> p = Box(patient_id=1, get_events=lambda event_type: [stay])
        >>> sample = {"patient_id": 1, "stay_id": 2}
        >>> row, mask = subgroup_row(
        ...     p, sample, "YAIBMortalityEICU", available=lambda e, f: timedelta(0),
        ...     categories={("patient", "gender", "Female"): "F"})
        >>> row["sex"], mask["age_group"]
        ('F', False)
    """
    table, field = _TASKS[task]
    pid = _id(patient.patient_id)
    if pid != _id(sample["patient_id"]):
        raise ValueError("Different patient")
    omop = table == "visit_occurrence"
    normalize = _id if omop else _yaib_id
    sid = normalize(sample["visit_id" if omop else "stay_id"])
    visit = _one(patient.get_events(event_type=table), field, sid, normalize)
    if visit is None:
        raise ValueError("Missing index encounter")
    if omop:
        at = datetime.strptime(visit.visit_end_datetime, "%Y-%m-%d %H:%M:%S")
        if visit.timestamp is None or at < visit.timestamp:
            raise ValueError("Invalid visit bounds")
        demo = _one(patient.get_events(event_type="person"))
    elif table == "patient":
        at = timedelta(hours=24)
        demo = visit
    else:
        if not isinstance(visit.timestamp, datetime):
            raise ValueError("Missing ICU start")
        at = visit.timestamp + timedelta(hours=24)
        demo = _one(patient.get_events(event_type="patients"))

    def read(event, name):
        if event is None:
            return None
        stamp = available(event, name)
        # NaT is unordered. Read only fields known to be visible by the cutoff.
        if isna(stamp):
            return None
        clock = timedelta if table == "patient" else datetime
        if not isinstance(stamp, clock):
            raise TypeError("Wrong visibility clock")
        try:
            visible = stamp <= at
        except TypeError as exc:
            raise TypeError("Incompatible visibility clock") from exc
        return event.attr_dict.get(name) if visible else None

    def category(event, name):
        value = read(event, name)
        if value is None or str(value).strip().upper() in (
            "",
            "UNKNOWN",
            "NAN",
            "NONE",
        ):
            return None
        if name.endswith("_concept_id") and not _number(value):
            return None
        label = categories.get((event.event_type, name, str(value).strip()))
        if label is not None and (
            not isinstance(label, str)
            or not label.strip()
            or label.strip().lower() == "unknown"
        ):
            raise ValueError("Use None for missing groups")
        return label

    attrs = {
        "age_group": _age(read, demo, task, at),
        "sex": None,
        "race": None,
        "ethnicity": None,
    }
    if omop:
        for attr, stem in (
            ("sex", "gender"),
            ("race", "race"),
            ("ethnicity", "ethnicity"),
        ):
            attrs[attr] = category(demo, stem + "_concept_id")
    else:
        attrs["sex"] = category(demo, "gender")
        if table == "patient":
            attrs["ethnicity"] = category(demo, "ethnicity")
        elif visit.attr_dict.get("hadm_id") is not None:
            adm = _one(
                patient.get_events(event_type="admissions"),
                "hadm_id",
                _yaib_id(visit.hadm_id),
                _yaib_id,
            )
            if adm and adm.timestamp is not None and adm.timestamp <= visit.timestamp:
                attr = "ethnicity" if field == "icustay_id" else "race"
                attrs[attr] = category(adm, attr)
    stamp = "hour-24" if table == "patient" else at.isoformat(timespec="microseconds")
    row = dict(patient_id=pid, stay_id=sid, as_of=stamp, **attrs)
    return row, {k: v is not None for k, v in attrs.items()}


def score_task(task, cases, predictions, *, threshold, available, categories):
    """Score one held-out endpoint. cases yields (patient, raw task sample).

    available(patient_id, event, field) must use independent provenance.
    Keep masks and identifiers local. No attributes enter model inputs.

    Examples:
        >>> from types import SimpleNamespace as Box
        >>> def case(i):
        ...     stay = Box(event_type="patient", attr_dict={"patientunitstayid": i})
        ...     p = Box(patient_id=i, get_events=lambda event_type: [stay])
        ...     return p, {"patient_id": i, "stay_id": i, "mortality": i}
        >>> pred = [dict(patient_id=str(i), stay_id=str(i), as_of="hour-24",
        ...              prob=float(i)) for i in (0, 1)]
        >>> score = score_task(
        ...     "YAIBMortalityEICU", [case(0), case(1)], pred, threshold=0.5,
        ...     available=lambda pid, e, f: None, categories={})
        >>> score["groups"]["sex"]["counts"]
        {'unknown': 2}
    """
    from .subgroups import subgroup_scores

    target = "readmission" if task == "ReadmissionPredictionOMOP" else "mortality"
    rows = []
    for patient, sample in cases:

        def clock(event, field, pid=patient.patient_id):
            return available(pid, event, field)

        row, _ = subgroup_row(
            patient, sample, task, available=clock, categories=categories
        )
        rows.append(dict(row, label=sample[target]))
    return subgroup_scores(rows, predictions, threshold=threshold)
