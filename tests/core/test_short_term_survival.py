# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Unit tests for the short-term survival prediction task.

"""Unit tests for the MIMIC-III short-term survival task."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from pyhealth.data import Patient
from pyhealth.tasks import ShortTermSurvivalMIMIC3

START = datetime(2020, 1, 1)

LAB_MAPPING = {
    "100": "glucose",
    "200": "creatinine",
    "300": "glucose",
}


def make_lab(hour, itemid="100", value="100", hadm_id="A"):
    return {
        "event_type": "labevents",
        "timestamp": START + timedelta(hours=hour),
        "labevents/hadm_id": hadm_id,
        "labevents/itemid": itemid,
        "labevents/valuenum": value,
    }


def make_patient(
    labs=None,
    age=50,
    death_hour=None,
    discharge_hour=240,
    icu_hour=6,
    extra_admissions=None,
):
    death = START + timedelta(hours=death_hour) if death_hour is not None else None

    rows = [
        {
            "event_type": "patients",
            "timestamp": None,
            "patients/dob": (START - timedelta(days=365 * age)).isoformat(),
            "patients/gender": "F",
        },
        {
            "event_type": "admissions",
            "timestamp": START,
            "admissions/hadm_id": "A",
            "admissions/dischtime": (
                START + timedelta(hours=discharge_hour)
            ).isoformat(),
            "admissions/deathtime": (death.isoformat() if death else None),
            "admissions/ethnicity": "BLACK",
            "admissions/insurance": "Private",
        },
    ]

    if icu_hour is not None:
        rows.append(
            {
                "event_type": "icustays",
                "timestamp": (START + timedelta(hours=icu_hour)),
                "icustays/hadm_id": "A",
                "icustays/icustay_id": "ICU-A",
            }
        )

    if extra_admissions:
        rows.extend(extra_admissions)

    if labs is None:
        labs = [make_lab(10)]

    rows.extend(labs)

    for index, row in enumerate(rows):
        row["patient_id"] = "synthetic-patient"
        row["_source_row"] = index

    frame = pl.from_dicts(
        rows,
        infer_schema_length=None,
    )

    return Patient(
        patient_id="synthetic-patient",
        data_source=frame,
    )


@pytest.fixture
def task():
    return ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
    )


def test_default_configuration(task):
    assert task.observation_hours == 24
    assert task.prediction_days == 7
    assert task.observation_anchor == "hospital"
    assert task.admission_selection == "last"
    assert list(task.feature_names) == [
        "creatinine",
        "glucose",
    ]


def test_adult_patient(task):
    samples = task(make_patient())

    assert len(samples) == 1
    assert samples[0]["label"] == 0
    assert samples[0]["patient_id"] == "synthetic-patient"
    assert samples[0]["visit_id"] == "A"


@pytest.mark.parametrize("age", [10, 17, 18])
def test_underage_patient_excluded(task, age):
    assert task(make_patient(age=age)) == []


@pytest.mark.parametrize("death_hour", [1, 12, 24])
def test_death_before_prediction_excluded(task, death_hour):
    assert task(make_patient(death_hour=death_hour)) == []


@pytest.mark.parametrize(
    ("death_hour", "expected"),
    [
        (25, 1),
        (72, 1),
        (191, 1),
        (192, 0),
        (200, 0),
        (None, 0),
    ],
)
def test_mortality_label(task, death_hour, expected):
    sample = task(make_patient(death_hour=death_hour))[0]

    assert sample["label"] == expected


def test_early_discharge_excluded(task):
    assert task(make_patient(discharge_hour=12)) == []


def test_latest_valid_measurement(task):
    patient = make_patient(
        labs=[
            make_lab(2, value="90"),
            make_lab(10, value="110"),
            make_lab(20, value="130"),
            make_lab(22, value=None),
            make_lab(26, value="999"),
        ]
    )

    assert task(patient)[0]["lab_values"][1] == 130.0


def test_observation_boundaries(task):
    patient = make_patient(
        labs=[
            make_lab(0, value="900"),
            make_lab(12, value="100"),
            make_lab(24, value="800"),
            make_lab(25, value="700"),
        ]
    )

    assert task(patient)[0]["lab_values"][1] == 100.0


def test_other_admission_labs_excluded(task):
    patient = make_patient(
        labs=[
            make_lab(5, value="100"),
            make_lab(20, value="999", hadm_id="OTHER"),
        ]
    )

    assert task(patient)[0]["lab_values"][1] == 100.0


def test_duplicate_measurements_removed(task):
    patient = make_patient(
        labs=[
            make_lab(5, value="90"),
            make_lab(15, value="100"),
            make_lab(15, itemid="300", value="120"),
        ]
    )

    assert task(patient)[0]["lab_values"][1] == 90.0


def test_missingness_preserved(task):
    sample = task(make_patient())[0]

    assert np.isnan(sample["lab_values"][0])
    assert sample["lab_values"][1] == 100.0

    assert list(sample["missing_mask"]) == [1, 0]


def test_all_measurements_missing(task):
    patient = make_patient(labs=[make_lab(10, value=None)])

    assert task(patient) == []


@pytest.mark.parametrize(
    "value",
    ["invalid", "nan", "inf", "-inf"],
)
def test_invalid_numeric_measurements(task, value):
    patient = make_patient(
        labs=[
            make_lab(5, value="90"),
            make_lab(10, value=value),
        ]
    )

    assert task(patient)[0]["lab_values"][1] == 90.0


def test_demographic_metadata(task):
    sample = task(make_patient())[0]

    assert sample["gender"] == "F"
    assert sample["ethnicity"] == "BLACK"
    assert sample["insurance"] == "Private"


def test_observation_anchor_difference():
    patient = make_patient(
        labs=[
            make_lab(2, value="90"),
            make_lab(20, value="110"),
            make_lab(28, value="150"),
        ]
    )

    hospital_task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        observation_anchor="hospital",
    )

    icu_task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        observation_anchor="icu",
    )

    assert hospital_task(patient)[0]["lab_values"][1] == 110
    assert icu_task(patient)[0]["lab_values"][1] == 150


def test_hospital_mode_without_icu(task):
    patient = make_patient(icu_hour=None)

    assert len(task(patient)) == 1

    icu_task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        observation_anchor="icu",
    )

    assert icu_task(patient) == []


@pytest.mark.parametrize(
    ("hours", "expected"),
    [(12, 90), (24, 110), (48, 150)],
)
def test_configurable_observation_window(hours, expected):
    patient = make_patient(
        labs=[
            make_lab(5, value="90"),
            make_lab(20, value="110"),
            make_lab(40, value="150"),
        ]
    )

    task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        observation_hours=hours,
    )

    assert task(patient)[0]["lab_values"][1] == expected


def test_configurable_prediction_horizon():
    patient = make_patient(death_hour=72)

    short_task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        prediction_days=1,
    )

    long_task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        prediction_days=7,
    )

    assert short_task(patient)[0]["label"] == 0
    assert long_task(patient)[0]["label"] == 1


def test_admission_selection():
    second_start = START + timedelta(days=30)

    second_admission = {
        "event_type": "admissions",
        "timestamp": second_start,
        "admissions/hadm_id": "B",
        "admissions/dischtime": (second_start + timedelta(days=10)).isoformat(),
        "admissions/deathtime": None,
        "admissions/ethnicity": "BLACK",
        "admissions/insurance": "Private",
    }

    patient = make_patient(
        extra_admissions=[second_admission],
        labs=[
            make_lab(10, value="100"),
            make_lab(
                30 * 24 + 10,
                value="200",
                hadm_id="B",
            ),
        ],
    )

    last_task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        admission_selection="last",
    )

    all_task = ShortTermSurvivalMIMIC3(
        lab_mapping=LAB_MAPPING,
        admission_selection="all",
    )

    last_samples = last_task(patient)
    all_samples = all_task(patient)

    assert len(last_samples) == 1
    assert last_samples[0]["hadm_id"] == "B"

    assert len(all_samples) == 2
    assert {sample["hadm_id"] for sample in all_samples} == {"A", "B"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"observation_hours": 0},
        {"prediction_days": 0},
        {"min_age": -1},
        {"observation_anchor": "invalid"},
        {"admission_selection": "invalid"},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ShortTermSurvivalMIMIC3(
            lab_mapping=LAB_MAPPING,
            **kwargs,
        )


def test_empty_mapping():
    with pytest.raises(ValueError):
        ShortTermSurvivalMIMIC3(lab_mapping={})
