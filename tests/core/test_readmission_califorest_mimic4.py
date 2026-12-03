"""Tests for ReadmissionCaliForestMIMIC4 and the CaliForest calibration metrics.

No MIMIC data is used. Patients are built by hand from a few event rows, and
the metric functions are checked against small synthetic arrays. Everything
here runs in milliseconds.
"""

import unittest
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.metrics.calibration_extra import (
    calibration_report,
    hosmer_lemeshow,
    reliability_curve,
    scaled_brier_score,
    spiegelhalter_z,
)
from pyhealth.tasks import ReadmissionCaliForestMIMIC4

FMT = "%Y-%m-%d %H:%M:%S"
T0 = datetime(2180, 3, 1, 8, 0, 0)


def ev(table: str, timestamp: datetime | None, **attrs: Any) -> dict[str, Any]:
    """One event row in PyHealth's ``table/attribute`` column format."""
    row = {"event_type": table, "timestamp": timestamp}
    row.update(
        {f"{table}/{k}": None if v is None else str(v) for k, v in attrs.items()}
    )
    return row


def admission(start: datetime, discharge: datetime, hadm_id: int) -> dict[str, Any]:
    """An ``admissions`` row."""
    return ev(
        "admissions",
        start,
        hadm_id=hadm_id,
        dischtime=discharge.strftime(FMT),
    )


def lab(
    start: datetime, itemid: str, value: float, hours: float = 1.0
) -> dict[str, Any]:
    """A ``labevents`` row ``hours`` after ``start``."""
    return ev(
        "labevents",
        start + timedelta(hours=hours),
        itemid=itemid,
        valuenum=value,
    )


def build_patient(*events: dict[str, Any], age: int = 60, pid: str = "p1") -> Patient:
    """A Patient from the given rows plus a ``patients`` row."""
    person = ev("patients", None, anchor_age=age)
    df = pl.from_dicts([person, *events], infer_schema_length=None)
    df = df.with_columns(
        pl.lit(pid).alias("patient_id"),
        pl.col("timestamp").cast(pl.Datetime("ms")),
        *(pl.col(c).cast(pl.String) for c in df.columns if "/" in c),
    )
    return Patient(patient_id=pid, data_source=df)


class TestReadmissionTask(unittest.TestCase):
    """The task turns admissions into labelled, flat feature vectors."""

    def test_feature_vector_length(self) -> None:
        """Each sample has one feature per lab item in LAB_ITEMS."""
        p = build_patient(
            admission(T0, T0 + timedelta(days=2), hadm_id=1),
            lab(T0, "50912", 1.2),
        )
        samples = ReadmissionCaliForestMIMIC4()(p)
        self.assertEqual(len(samples), 1)
        self.assertEqual(
            len(samples[0]["features"]),
            len(ReadmissionCaliForestMIMIC4.LAB_ITEMS),
        )

    def test_lab_value_is_averaged(self) -> None:
        """Repeated measurements of a lab item are averaged into its slot."""
        p = build_patient(
            admission(T0, T0 + timedelta(days=2), hadm_id=1),
            lab(T0, "50912", 1.0, hours=1),
            lab(T0, "50912", 3.0, hours=2),
        )
        samples = ReadmissionCaliForestMIMIC4()(p)
        creatinine_slot = ReadmissionCaliForestMIMIC4.LAB_ITEMS.index("50912")
        self.assertAlmostEqual(samples[0]["features"][creatinine_slot], 2.0)

    def test_readmission_within_window_is_positive(self) -> None:
        """A second admission inside the window labels the first positive."""
        d1 = T0 + timedelta(days=2)
        second = d1 + timedelta(days=10)  # within 30 days of first discharge
        p = build_patient(
            admission(T0, d1, hadm_id=1),
            admission(second, second + timedelta(days=2), hadm_id=2),
            lab(T0, "50912", 1.2),
            lab(second, "50912", 1.5),
        )
        samples = ReadmissionCaliForestMIMIC4()(p)
        by_id = {s["admission_id"]: s["label"] for s in samples}
        self.assertEqual(by_id["1"], 1)  # readmitted
        self.assertEqual(by_id["2"], 0)  # no following admission

    def test_readmission_outside_window_is_negative(self) -> None:
        """A late second admission leaves the first negative."""
        d1 = T0 + timedelta(days=2)
        second = d1 + timedelta(days=90)  # well past 30 days
        p = build_patient(
            admission(T0, d1, hadm_id=1),
            admission(second, second + timedelta(days=2), hadm_id=2),
            lab(T0, "50912", 1.2),
            lab(second, "50912", 1.5),
        )
        samples = ReadmissionCaliForestMIMIC4()(p)
        by_id = {s["admission_id"]: s["label"] for s in samples}
        self.assertEqual(by_id["1"], 0)

    def test_minor_excluded(self) -> None:
        """Patients under 18 produce no samples by default."""
        p = build_patient(
            admission(T0, T0 + timedelta(days=2), hadm_id=1),
            lab(T0, "50912", 1.2),
            age=15,
        )
        self.assertEqual(ReadmissionCaliForestMIMIC4()(p), [])

    def test_admission_without_labs_skipped(self) -> None:
        """An admission with no labs in the window is dropped."""
        p = build_patient(admission(T0, T0 + timedelta(days=2), hadm_id=1))
        self.assertEqual(ReadmissionCaliForestMIMIC4()(p), [])

    def test_unparseable_discharge_does_not_crash(self) -> None:
        """A bad discharge time yields label 0 instead of raising."""
        second = T0 + timedelta(days=5)
        rows = [
            ev("admissions", T0, hadm_id=1, dischtime="not-a-date"),
            admission(second, second + timedelta(days=2), hadm_id=2),
            lab(T0, "50912", 1.2),
            lab(second, "50912", 1.3),
        ]
        p = build_patient(*rows)
        samples = ReadmissionCaliForestMIMIC4()(p)
        self.assertEqual({s["admission_id"]: s["label"] for s in samples}["1"], 0)

    def test_missing_age_excluded(self) -> None:
        """A patient with no age is dropped when excluding minors."""
        person = ev("patients", None, anchor_age=None)
        rows = [
            person,
            admission(T0, T0 + timedelta(days=2), hadm_id=1),
            lab(T0, "50912", 1.2),
        ]
        df = pl.from_dicts(rows, infer_schema_length=None).with_columns(
            pl.lit("p1").alias("patient_id"),
            pl.col("timestamp").cast(pl.Datetime("ms")),
            *(pl.col(c).cast(pl.String) for c in ["patients/anchor_age"]),
        )
        df = df.with_columns(
            *(pl.col(c).cast(pl.String) for c in df.columns if "/" in c)
        )
        p = Patient(patient_id="p1", data_source=df)
        self.assertEqual(ReadmissionCaliForestMIMIC4()(p), [])


class TestCalibrationMetrics(unittest.TestCase):
    """The paper's calibration statistics behave as expected."""

    def test_scaled_brier_perfect(self) -> None:
        """Exact probabilities give a scaled Brier score of 1."""
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(scaled_brier_score(y, y.astype(float)), 1.0)

    def test_spiegelhalter_zero_for_balanced_half(self) -> None:
        """Constant 0.5 on a balanced set gives Z = 0."""
        y = np.array([0, 1, 0, 1])
        p = np.full(4, 0.5)
        self.assertAlmostEqual(spiegelhalter_z(y, p)["z"], 0.0)

    def test_hosmer_lemeshow_keys_and_sign(self) -> None:
        """The HL statistic is non-negative and reports its dof."""
        rng = np.random.default_rng(0)
        p = rng.random(200)
        y = (rng.random(200) < p).astype(int)
        res = hosmer_lemeshow(y, p, n_groups=10)
        self.assertGreaterEqual(res["statistic"], 0.0)
        self.assertEqual(res["dof"], 8)

    def test_calibrated_beats_miscalibrated(self) -> None:
        """Well-calibrated probs score lower HL than inflated ones."""
        rng = np.random.default_rng(1)
        p = rng.uniform(0.05, 0.95, size=500)
        y = (rng.random(500) < p).astype(int)
        good = hosmer_lemeshow(y, p)["statistic"]
        bad = hosmer_lemeshow(y, np.clip(p + 0.3, 0, 1))["statistic"]
        self.assertLess(good, bad)

    def test_reliability_curve_counts(self) -> None:
        """Every point lands in exactly one bin."""
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        out = reliability_curve(y, p, n_bins=2)
        self.assertEqual(int(out["count"].sum()), 4)

    def test_single_class_scaled_brier_is_nan(self) -> None:
        """With one class present the scaled Brier baseline is undefined."""
        y = np.array([1, 1, 1, 1])
        self.assertTrue(np.isnan(scaled_brier_score(y, np.array([0.6, 0.7, 0.8, 0.9]))))

    def test_shape_mismatch_raises(self) -> None:
        """Mismatched lengths are rejected."""
        with self.assertRaises(ValueError):
            spiegelhalter_z(np.array([0, 1]), np.array([0.5]))

    def test_empty_input_raises(self) -> None:
        """Empty input is rejected rather than silently returning."""
        with self.assertRaises(ValueError):
            hosmer_lemeshow(np.array([]), np.array([]))

    def test_all_zero_probability_spiegelhalter_safe(self) -> None:
        """Degenerate all-zero probabilities give a defined Z of 0."""
        y = np.array([0, 0, 1, 0])
        self.assertEqual(spiegelhalter_z(y, np.zeros(4))["z"], 0.0)

    def test_report_bundles_all_metrics(self) -> None:
        """The report dict exposes every headline statistic."""
        rng = np.random.default_rng(2)
        p = rng.random(100)
        y = (rng.random(100) < p).astype(int)
        report = calibration_report(y, p)
        for key in [
            "hl_statistic",
            "hl_p_value",
            "spiegelhalter_z",
            "spiegelhalter_p_value",
            "scaled_brier",
        ]:
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
