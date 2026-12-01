"""Tests for SepsisMortalityMIMIC3.

Synthetic MIMIC-III-shaped fixtures (no real data needed). Four patients
cover the task's cohort rules:

    - p1: adult sepsis admission, died within 28 days -> included, label 1.
    - p2: adult sepsis admission, survived -> included, label 0.
    - p3: adult sepsis admission, died on day 40 -> included, label 0.
    - p4: child sepsis admission -> excluded.
    - p5: adult non-sepsis admission -> excluded.
"""

from pyhealth.tasks.sepsis_mortality_mimic3 import (
    FEATURE_NAMES,
    HORIZON_DAYS,
    LAB_ITEMIDS,
    SEPSIS_ICD9,
    _build_cohort,
)
import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from pyhealth.tasks import SepsisMortalityMIMIC3


class _FakePatient:
    """Minimal stand-in for ``pyhealth.data.Patient``.

    The task only reads ``patient_id``; constructing a real Patient from
    thin air requires a data_source polars frame, which is unnecessary for
    these unit tests.
    """

    def __init__(self, patient_id: str, **_: object) -> None:
        self.patient_id = patient_id


# Reference admission time for the fixtures.
T0 = datetime(2150, 6, 1, 8, 0)
FMT = "%Y-%m-%d %H:%M:%S"

# Lab itemids we reference below; all are from LAB_ITEMIDS.
SODIUM_ID = 50983
CREATININE_ID = 50912
BUN_ID = 51006
WBC_ID = 51300
HEMOGLOBIN_ID = 51222
LACTATE_ID = 50813

# Column schema for the synthetic global event frame. Matches what
# MIMIC3Dataset produces: string attribute columns plus a datetime timestamp.
_SCHEMA: dict[str, type] = {
    "patient_id": pl.String,
    "event_type": pl.String,
    "timestamp": pl.Datetime("ns"),
    "patients/gender": pl.String,
    "patients/dob": pl.String,
    "patients/dod": pl.String,
    "admissions/hadm_id": pl.String,
    "admissions/dischtime": pl.String,
    "diagnoses_icd/hadm_id": pl.String,
    "diagnoses_icd/icd9_code": pl.String,
    "labevents/hadm_id": pl.String,
    "labevents/itemid": pl.String,
    "labevents/valuenum": pl.String,
}


def _empty_row() -> dict[str, object]:
    """A fully-null row shaped like the global event frame.

    Returns:
        Dict with every column set to None, so test rows can override only
        what they need.
    """
    return {name: None for name in _SCHEMA}


def _patient_row(pid: str, age_years: int, gender: str, dod: datetime | None):
    """Build a 'patients' event row.

    Args:
        pid: Patient id.
        age_years: Age in years at ``T0``. DOB is backdated by this many
            years.
        gender: 'M' or 'F'.
        dod: Date of death, or None if alive.

    Returns:
        Row dict with the 'patients' event fields populated.
    """
    row = _empty_row()
    row["patient_id"] = pid
    row["event_type"] = "patients"
    row["patients/gender"] = gender
    row["patients/dob"] = (T0 - timedelta(days=365 * age_years)).strftime(FMT)
    row["patients/dod"] = dod.strftime(FMT) if dod is not None else None
    return row


def _admission_row(pid: str, hadm: str, admittime: datetime, dischtime: datetime):
    """Build an 'admissions' event row.

    The timestamp column holds the admit time (per the mimic3.yaml config).
    """
    row = _empty_row()
    row["patient_id"] = pid
    row["event_type"] = "admissions"
    row["timestamp"] = admittime
    row["admissions/hadm_id"] = hadm
    row["admissions/dischtime"] = dischtime.strftime(FMT)
    return row


def _diagnosis_row(pid: str, hadm: str, icd9: str):
    """Build a 'diagnoses_icd' event row for one ICD-9 code on an admission."""
    row = _empty_row()
    row["patient_id"] = pid
    row["event_type"] = "diagnoses_icd"
    row["diagnoses_icd/hadm_id"] = hadm
    row["diagnoses_icd/icd9_code"] = icd9
    return row


def _lab_row(pid: str, hadm: str, charttime: datetime, itemid: int, value: float):
    """Build a 'labevents' event row for one lab measurement."""
    row = _empty_row()
    row["patient_id"] = pid
    row["event_type"] = "labevents"
    row["timestamp"] = charttime
    row["labevents/hadm_id"] = hadm
    row["labevents/itemid"] = str(itemid)
    row["labevents/valuenum"] = str(value)
    return row


def _make_frame(rows: list[dict[str, object]]) -> pl.LazyFrame:
    """Turn a list of row dicts into a LazyFrame with the expected schema."""
    return pl.DataFrame(rows, schema=_SCHEMA).lazy()


def _build_fixture() -> pl.LazyFrame:
    """Build the full test fixture with all five patients.

    Returns:
        LazyFrame shaped like ``MIMIC3Dataset.global_event_df``.
    """
    rows: list[dict[str, object]] = []

    # p1: adult male, sepsis (99591), died on day 10 -> included, label 1.
    rows.append(
        _patient_row(
            "1", age_years=70, gender="M", dod=T0 + timedelta(days=10)
        )
    )
    rows.append(_admission_row("1", "100", T0, T0 + timedelta(days=5)))
    rows.append(_diagnosis_row("1", "100", "99591"))
    rows.append(_diagnosis_row("1", "100", "4019"))  # hypertension prefix 401
    rows.append(_diagnosis_row("1", "100", "25000"))  # diabetes prefix 250
    rows.append(_lab_row("1", "100", T0 + timedelta(hours=2), SODIUM_ID, 138.0))
    rows.append(_lab_row("1", "100", T0 + timedelta(hours=5), SODIUM_ID, 140.0))
    rows.append(
        _lab_row("1", "100", T0 + timedelta(hours=3), CREATININE_ID, 2.5)
    )
    rows.append(_lab_row("1", "100", T0 + timedelta(hours=3), LACTATE_ID, 4.2))

    # p2: adult female, severe sepsis (99592), survived -> included, label 0.
    rows.append(_patient_row("2", age_years=55, gender="F", dod=None))
    rows.append(_admission_row("2", "200", T0, T0 + timedelta(days=8)))
    rows.append(_diagnosis_row("2", "200", "99592"))
    rows.append(
        _diagnosis_row("2", "200", "2720")
    )  # hyperlipidemia prefix 2720
    rows.append(_lab_row("2", "200", T0 + timedelta(hours=4), SODIUM_ID, 135.0))
    rows.append(_lab_row("2", "200", T0 + timedelta(hours=4), WBC_ID, 12.5))
    rows.append(_lab_row("2", "200", T0 +
                timedelta(hours=4), HEMOGLOBIN_ID, 10.1))
    rows.append(_lab_row("2", "200", T0 + timedelta(hours=4), BUN_ID, 18.0))

    # p3: adult sepsis admission, died on day 40 -> included, label 0
    # (death is outside the 28-day horizon).
    rows.append(
        _patient_row(
            "3", age_years=65, gender="M", dod=T0 + timedelta(days=40)
        )
    )
    rows.append(_admission_row("3", "300", T0, T0 + timedelta(days=15)))
    rows.append(_diagnosis_row("3", "300", "99591"))
    rows.append(_lab_row("3", "300", T0 +
                timedelta(hours=1), CREATININE_ID, 1.2))

    # p4: 10-year-old sepsis patient -> excluded (below MIN_AGE).
    rows.append(_patient_row("4", age_years=10, gender="F", dod=None))
    rows.append(_admission_row("4", "400", T0, T0 + timedelta(days=4)))
    rows.append(_diagnosis_row("4", "400", "99591"))

    # p5: adult admission with no sepsis code -> excluded.
    rows.append(_patient_row("5", age_years=60, gender="M", dod=None))
    rows.append(_admission_row("5", "500", T0, T0 + timedelta(days=3)))
    rows.append(_diagnosis_row("5", "500", "4280"))  # heart failure, no sepsis

    return _make_frame(rows)


class TestBuildCohort(unittest.TestCase):
    """Tests the private ``_build_cohort`` helper directly."""

    def setUp(self):
        self.frame = _build_fixture()
        self.cohort = _build_cohort(self.frame)

    def test_cohort_size(self):
        """Only the three adult sepsis patients make the cohort."""
        self.assertEqual(self.cohort.height, 3)
        self.assertEqual(
            sorted(self.cohort["patient_id"].to_list()), ["1", "2", "3"]
        )

    def test_mortality_labels(self):
        """p1 dies within 28d (1); p2 survives (0); p3 dies on day 40 (0)."""
        labels = dict(
            zip(self.cohort["patient_id"].to_list(),
                self.cohort["mortality"].to_list())
        )
        self.assertEqual(labels["1"], 1)
        self.assertEqual(labels["2"], 0)
        self.assertEqual(labels["3"], 0)

    def test_feature_order(self):
        """Columns after patient_id/hadm_id/mortality follow FEATURE_NAMES."""
        expected = ["patient_id", "hadm_id", "mortality", *FEATURE_NAMES]
        self.assertEqual(self.cohort.columns, expected)
        self.assertEqual(len(FEATURE_NAMES), 11)

    def test_demographics(self):
        """Age and gender are set correctly from the fixtures."""
        rows = {r["patient_id"]: r for r in self.cohort.to_dicts()}
        self.assertEqual(rows["1"]["gender"], 1.0)  # male
        self.assertEqual(rows["2"]["gender"], 0.0)  # female
        # Ages come from (T0 - dob) / 365.25; allow one day of slack.
        self.assertAlmostEqual(rows["1"]["age"], 70.0, delta=0.5)
        self.assertAlmostEqual(rows["2"]["age"], 55.0, delta=0.5)

    def test_history_flags(self):
        """History flags come from ICD-9 prefix match on cohort admissions."""
        rows = {r["patient_id"]: r for r in self.cohort.to_dicts()}
        self.assertEqual(rows["1"]["hypertension"], 1.0)
        self.assertEqual(rows["1"]["diabetes"], 1.0)
        self.assertEqual(rows["1"]["hyperlipidemia"], 0.0)
        self.assertEqual(rows["2"]["hyperlipidemia"], 1.0)
        self.assertEqual(rows["2"]["hypertension"], 0.0)
        self.assertEqual(rows["3"]["hypertension"], 0.0)
        self.assertEqual(rows["3"]["diabetes"], 0.0)

    def test_lab_medians(self):
        """Labs are aggregated as the median of observed valuenums."""
        rows = {r["patient_id"]: r for r in self.cohort.to_dicts()}
        # p1: sodium values 138.0 and 140.0 -> median 139.0.
        self.assertAlmostEqual(rows["1"]["sodium"], 139.0)
        # p1: creatinine single value 2.5.
        self.assertAlmostEqual(rows["1"]["creatinine"], 2.5)
        # p1: lactate single value 4.2.
        self.assertAlmostEqual(rows["1"]["lactate"], 4.2)
        # p3: bun never measured -> None (polars fills missing pivot cells
        # with null, which to_dicts() exposes as Python None).
        bun = rows["3"]["bun"]
        self.assertTrue(
            bun is None or (isinstance(bun, float) and np.isnan(bun))
        )


class TestSepsisMortalityTask(unittest.TestCase):
    """Tests the public task class end to end (pre_filter + __call__)."""

    def setUp(self):
        self.frame = _build_fixture()
        self.task = SepsisMortalityMIMIC3()
        self.task.pre_filter(self.frame)

    def test_schemas_and_name(self):
        """Public contract: task name and schema shapes."""
        self.assertEqual(self.task.task_name, "SepsisMortalityMIMIC3")
        self.assertEqual(self.task.input_schema, {"features": "tensor"})
        self.assertEqual(self.task.output_schema, {"mortality": "binary"})

    def test_feature_names(self):
        """feature_names() returns the 11 names in a stable order."""
        names = self.task.feature_names()
        self.assertEqual(len(names), 11)
        self.assertEqual(names[0], "age")
        self.assertEqual(names[1], "gender")
        self.assertIn("sodium", names)
        self.assertIn("lactate", names)

    def test_call_returns_one_sample_per_cohort_patient(self):
        """__call__ yields exactly one sample per cohort patient."""
        samples_1 = self.task(_FakePatient(patient_id="1", data_source=None))
        samples_2 = self.task(_FakePatient(patient_id="2", data_source=None))
        self.assertEqual(len(samples_1), 1)
        self.assertEqual(len(samples_2), 1)
        self.assertEqual(samples_1[0]["patient_id"], "1")
        self.assertEqual(samples_1[0]["hadm_id"], "100")
        self.assertEqual(samples_1[0]["mortality"], 1)
        self.assertEqual(samples_2[0]["mortality"], 0)
        self.assertEqual(samples_1[0]["features"].shape, (11,))
        self.assertEqual(samples_1[0]["features"].dtype, np.float32)

    def test_call_returns_empty_outside_cohort(self):
        """A patient not in the cohort yields no samples."""
        self.assertEqual(
            self.task(_FakePatient(patient_id="4", data_source=None)), []
        )
        self.assertEqual(
            self.task(_FakePatient(patient_id="5", data_source=None)), []
        )
        self.assertEqual(
            self.task(_FakePatient(patient_id="999", data_source=None)), []
        )

    def test_call_before_pre_filter_raises(self):
        """Using the task without pre_filter is a RuntimeError."""
        fresh = SepsisMortalityMIMIC3()
        with self.assertRaises(RuntimeError):
            fresh(_FakePatient(patient_id="1", data_source=None))


class TestConstants(unittest.TestCase):
    """Sanity checks on module-level constants."""

    def test_sepsis_codes(self):
        self.assertEqual(SEPSIS_ICD9, ("99591", "99592"))

    def test_horizon(self):
        self.assertEqual(HORIZON_DAYS, 28)

    def test_lab_itemids_cover_all_feature_labs(self):
        """Every lab in FEATURE_NAMES (after demographics+history) has itemids."""
        lab_features = FEATURE_NAMES[-len(LAB_ITEMIDS):]
        self.assertEqual(set(lab_features), set(LAB_ITEMIDS.keys()))


class TestMissingColumnError(unittest.TestCase):
    """_build_cohort raises a helpful error when the frame is misconfigured."""

    def test_missing_labevents_columns(self):
        """A frame without labevents columns should fail fast with guidance."""
        minimal_schema = {
            "patient_id": pl.String,
            "event_type": pl.String,
            "timestamp": pl.Datetime("ns"),
        }
        bad_frame = pl.DataFrame([], schema=minimal_schema).lazy()
        with self.assertRaises(ValueError) as cm:
            _build_cohort(bad_frame)
        self.assertIn("labevents", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
