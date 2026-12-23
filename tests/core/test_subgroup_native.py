# Zhaojie Chai (ZhaojieC)
"""Synthetic raw task outputs. No loader, model, or production category map."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import polars as pl
import pytest

from pyhealth.benchmarks.subgroup_events import subgroup_row
from pyhealth.data import Patient
from pyhealth.tasks import (
    ReadmissionPredictionOMOP,
    YAIBMortalityEICU,
    YAIBMortalityMIMIC3,
    YAIBMortalityMIMIC4,
)

T = datetime(2020, 6, 1, 9)
H = timedelta(hours=1)
DAY = 24 * H
M3, M4, EICU = YAIBMortalityMIMIC3, YAIBMortalityMIMIC4, YAIBMortalityEICU
OMOP = ReadmissionPredictionOMOP
GROUPS = {
    ("patients", "gender", "F"): "F",
    ("admissions", "ethnicity", "x3"): "E",
    ("admissions", "race", "x4"): "R",
    ("patient", "gender", "Female"): "F",
    ("patient", "ethnicity", "xe"): "E",
    ("person", "gender_concept_id", "11"): "F",
    ("person", "race_concept_id", "12"): "R",
    ("person", "ethnicity_concept_id", "13"): "E",
}


def event(table, when=None, **values):
    data = {f"{table}/{k}": v for k, v in values.items()}
    return dict(event_type=table, timestamp=when, **data)


def icu(task, sid="7", *, age="> 89", hadm="9", last=24):
    if task is EICU:
        yield event(
            "patient",
            patientunitstayid=sid,
            age=age,
            gender="Female",
            ethnicity="xe",
            hospitalid="3",
            admissionheight="170",
            admissionweight="70",
            unitdischargeoffset="1920",
            unitdischargestatus="Expired",
        )
        for hour in (0, 8, 16, last):
            yield event(
                "vitalperiodic",
                patientunitstayid=sid,
                observationoffset=str(hour * 60),
                heartrate="80",
                systemicdiastolic="60",
                systemicmean="80",
                systemicsystolic="115",
                sao2="97",
                respiration="16",
                temperature="37",
            )
        return
    key = {"icustay_id" if task is M3 else "stay_id": sid}
    dob = (
        {"dob": "1975-06-02 00:00:00"}
        if task is M3
        else {
            "anchor_age": "64",
            "anchor_year": "2019",
        }
    )
    yield event("patients", gender="F", **dob)
    group = {"ethnicity": "x3"} if task is M3 else {"race": "x4"}
    yield event(
        "admissions",
        T - H,
        hadm_id=hadm,
        hospital_expire_flag="0",
        deathtime="",
        **group,
    )
    yield event("icustays", T, **key, hadm_id="9", outtime=str(T + 32 * H))
    for hour in (0, 8, 16, last):
        yield event(
            "chartevents",
            T + hour * H,
            **key,
            hadm_id="9",
            itemid="220045",
            valuenum="80",
            valueuom="bpm",
        )


def visits():
    yield event(
        "person",
        year_of_birth="1955",
        month_of_birth="6",
        day_of_birth="2",
        gender_concept_id="11",
        race_concept_id="12",
        ethnicity_concept_id="13",
    )
    # Distinct text keys, even though both would cast to integer 7.
    for key, days in [("007", 0), ("7", 4)]:
        start = T + days * DAY
        yield event(
            "visit_occurrence",
            start,
            visit_occurrence_id=key,
            visit_end_datetime=str(start + DAY),
        )
        for stem, suffix in (
            ("drug", "exposure"),
            ("procedure", "occurrence"),
            ("condition", "occurrence"),
        ):
            yield event(
                f"{stem}_{suffix}",
                start,
                visit_occurrence_id=key,
                **{f"{stem}_concept_id": "99"},
            )


def patient(task, rows):
    frame = pl.from_dicts(list(rows), schema_overrides={"timestamp": pl.Datetime("ms")})
    if task is not OMOP:
        # Empty measurement tables still need their selector columns in pre_filter.
        empty = (
            [
                "lab/labname",
                "intakeoutput/celllabel",
                "vitalaperiodic/observationoffset",
                "respiratorycharting/respchartvaluelabel",
                "nursecharting/nursingchartcelltypevalname",
            ]
            if task is EICU
            else ["labevents/itemid", "outputevents/itemid", "transfers/hadm_id"]
        )
        frame = frame.with_columns(
            pl.lit(None, dtype=pl.String).alias(k) for k in empty
        )
        frame = task().pre_filter(frame.lazy()).collect()
    return Patient("007", frame)


def sidecar(task, p, sample, clock):
    return subgroup_row(p, sample, task.__name__, available=clock, categories=GROUPS)


@pytest.mark.parametrize(
    "task,age,race,ethnicity",
    [
        (M3, "45-64", None, "E"),
        (M4, "65-89", "R", None),
        (EICU, "90+", None, "E"),
        (OMOP, "65-89", "R", "E"),
    ],
)
def test_native_endpoints(task, age, race, ethnicity):
    p = patient(task, visits() if task is OMOP else icu(task))
    (sample,) = task()(p)
    target = "readmission" if task is OMOP else "mortality"
    assert sample[target] == int(task in (EICU, OMOP))
    if task is not OMOP:
        assert sample["dynamic"]["time"] == list(range(25))
        assert sample["stay_id"] == 7
        if task is M4:
            # YAIB retains anchor age. The sidecar estimates age at the index.
            assert sample["static"]["values"][0][0] == 64
    at = DAY if task is EICU else T + DAY
    row, mask = sidecar(task, p, sample, lambda e, f: at)
    assert row == {
        "patient_id": "007",
        "stay_id": "007" if task is OMOP else "7",
        "as_of": "hour-24" if task is EICU else "2020-06-02T09:00:00.000000",
        "age_group": age,
        "sex": "F",
        "race": race,
        "ethnicity": ethnicity,
    }
    assert mask == {
        "age_group": True,
        "sex": True,
        "race": race is not None,
        "ethnicity": ethnicity is not None,
    }
    flipped = {**sample, target: 1 - sample[target]}
    assert sidecar(task, p, flipped, lambda e, f: at) == (row, mask)
    for stamp in (None, at + timedelta(microseconds=1)):
        hidden, seen = sidecar(task, p, sample, lambda e, f, stamp=stamp: stamp)
        assert not any(seen.values()) and all(hidden[k] is None for k in seen)


@pytest.mark.parametrize("task", [M3, M4, EICU])
def test_integer_stay_key(task):
    rows = list(icu(task, sid="007"))
    p = patient(task, rows)
    (sample,) = task()(p)
    assert sample["stay_id"] == 7
    assert sidecar(task, p, sample, lambda e, f: None)[0]["stay_id"] == "7"


@pytest.mark.parametrize("task", [M3, M4, EICU])
def test_ambiguous_stay_alias(task):
    rows = list(icu(task, sid="007"))
    (sample,) = task()(patient(task, rows))
    table = "patient" if task is EICU else "icustays"
    alias = next(r for r in icu(task) if r["event_type"] == table)
    ambiguous = patient(task, rows + [alias])
    with pytest.raises(ValueError, match="Ambiguous"):
        sidecar(task, ambiguous, sample, lambda e, f: None)


@pytest.mark.parametrize("task,field", [(M3, "ethnicity"), (M4, "race")])
def test_hospital_key(task, field):
    rows = list(icu(task, hadm="009"))
    p = patient(task, rows)
    (sample,) = task()(p)
    assert sidecar(task, p, sample, lambda e, f: T)[1][field]


@pytest.mark.parametrize("task", [M3, M4])
def test_ambiguous_hospital_alias(task):
    rows = list(icu(task, hadm="009"))
    (sample,) = task()(patient(task, rows))
    duplicate = next(r for r in icu(task) if r["event_type"] == "admissions")
    with pytest.raises(ValueError, match="Ambiguous"):
        sidecar(task, patient(task, rows + [duplicate]), sample, lambda e, f: T)


@pytest.mark.parametrize(
    "age,band", [("45.0", "45-64"), ("4 5", None), ("101", None), (">89", None)]
)
def test_eicu_age(age, band):
    p = patient(EICU, icu(EICU, age=age))
    (sample,) = EICU()(p)
    observed = sample["static"]["values"][0][0]
    if band is None:
        assert pd.isna(observed)
    else:
        assert observed == 45
    row, mask = sidecar(EICU, p, sample, lambda e, f: DAY)
    assert (row["age_group"], mask["age_group"]) == (band, band is not None)


@pytest.mark.parametrize("task", [M3, M4, EICU])
def test_last_bin_is_not_proof_of_visibility(task):
    p = patient(task, icu(task, last=24.5))
    (sample,) = task()(p)
    assert sample["dynamic"]["values"][24, task.DYNAMIC_FEATURES.index("hr")] == 80
    at = DAY if task is EICU else T + DAY
    row, mask = sidecar(
        task, p, sample, lambda e, f: at + H / 2 if f == "gender" else at
    )
    assert row["sex"] is None and not mask["sex"] and mask["age_group"]


@pytest.mark.parametrize("task", [EICU, OMOP])
def test_missing_visibility_is_not_permission(task):
    p = patient(task, visits() if task is OMOP else icu(task))
    (sample,) = task()(p)
    _, mask = sidecar(task, p, sample, lambda e, f: pd.NaT)
    assert not any(mask.values())


@pytest.mark.parametrize("task", [M3, M4, EICU])
def test_no_coercion_of_mixed_clocks(task):
    p = patient(task, icu(task))
    (sample,) = task()(p)
    with pytest.raises(TypeError):
        sidecar(task, p, sample, lambda e, f: T if task is EICU else DAY)
    if task is not EICU:
        with pytest.raises(TypeError):
            sidecar(task, p, sample, lambda e, f: T.replace(tzinfo=UTC))


def test_reject_keys_outside_the_native_integer_domain():
    (sample,) = EICU()(patient(EICU, icu(EICU)))
    # Matching malformed IDs on both sides must never be sufficient.
    for bad in ("7.0", "7_0", "9223372036854775808"):
        p = patient(EICU, icu(EICU, sid=bad))
        with pytest.raises(ValueError, match="integer identifier"):
            sidecar(EICU, p, {**sample, "stay_id": bad}, lambda e, f: None)


def test_late_anchors_and_unmapped_categories_stay_missing():
    rows = list(icu(M4))
    for row in rows:
        if row["event_type"] == "admissions":
            row["admissions/race"] = "not-in-policy"
    p = patient(M4, rows)
    (sample,) = M4()(p)
    assert sample["static"]["values"][0][:2] == [64, 0]
    row, seen = sidecar(
        M4, p, sample, lambda e, f: T + 2 * DAY if f == "anchor_year" else T
    )
    assert row["age_group"] is None and row["race"] is None
    assert seen == {"sex": True, "age_group": False, "race": False, "ethnicity": False}
