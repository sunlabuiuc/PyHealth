"""Admission-level task tests using synthetic MIMIC-III-shaped patients.

Author: Yuechi Xu (yuechix2).
Paper: Neural Conditional Event Time Models, Engelhard et al. (2020).
https://proceedings.mlr.press/v126/engelhard20a.html
"""

import math
import unittest
from datetime import datetime, timedelta
from typing import Any

import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks.lab_event_time_mimic3 import LabEventTimeMIMIC3

_ORIGIN = datetime(2020, 1, 1)
_SCHEMA = {
    "patient_id": pl.String,
    "event_type": pl.String,
    "timestamp": pl.Datetime,
    "admissions/hadm_id": pl.String,
    "admissions/dischtime": pl.String,
    "labevents/hadm_id": pl.String,
    "labevents/itemid": pl.String,
}


def _patient(
    admissions: list[tuple[Any, float, float | None]],
    labs: list[tuple[Any, Any, float | None]],
    patient_id: str = "p1",
) -> Patient:
    """Build configured admission and lab events entirely in memory."""
    rows = []
    for hadm_id, start, end in admissions:
        rows.append(
            {
                "patient_id": patient_id,
                "event_type": "admissions",
                "timestamp": _ORIGIN + timedelta(hours=start),
                "admissions/hadm_id": None if hadm_id is None else str(hadm_id),
                "admissions/dischtime": (
                    None if end is None else str(_ORIGIN + timedelta(hours=end))
                ),
            }
        )
    for hadm_id, itemid, time in labs:
        rows.append(
            {
                "patient_id": patient_id,
                "event_type": "labevents",
                "timestamp": None if time is None else _ORIGIN + timedelta(hours=time),
                "labevents/hadm_id": None if hadm_id is None else str(hadm_id),
                "labevents/itemid": None if itemid is None else str(itemid),
            }
        )
    return Patient(patient_id, pl.from_dicts(rows, schema=_SCHEMA))


class TestLabEventTimeMIMIC3(unittest.TestCase):
    """Check labels, time boundaries, history variation, and admission joins."""

    def setUp(self) -> None:
        self.task = LabEventTimeMIMIC3()

    def test_schema_and_default_configuration(self) -> None:
        self.assertEqual(self.task.task_name, "LabEventTimeMIMIC3")
        self.assertEqual(self.task.input_schema, {"features": "tensor"})
        self.assertEqual(
            self.task.output_schema, {"duration": "tensor", "event": "tensor"}
        )
        self.assertEqual(self.task.target_itemid, "50956")
        self.assertEqual(self.task.landmark_hours, 24)
        self.assertEqual(len(self.task.feature_names), 5)

    def test_first_future_target_is_observed(self) -> None:
        patient = _patient(
            [(100, 0, 80)],
            [(100, 50956, 50), (100, 50956, 25.5), (100, 50912, 10)],
        )
        sample = self.task(patient)[0]
        self.assertEqual(sample["patient_id"], "p1")
        self.assertEqual(sample["hadm_id"], "100")
        self.assertEqual(sample["duration"], [1.5])
        self.assertEqual(sample["event"], [1.0])
        self.assertEqual(sample["features"], [1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertTrue(all(type(value) is float for value in sample["features"]))

    def test_no_target_is_right_censored_at_discharge(self) -> None:
        patient = _patient([(100, 0, 72)], [])
        sample = self.task(patient)[0]
        self.assertEqual(sample["duration"], [48.0])
        self.assertEqual(sample["event"], [0.0])
        self.assertEqual(sample["features"], [0.0] * 5)
        self.assertNotIn("occurrence", sample)

    def test_target_at_discharge_is_observed(self) -> None:
        patient = _patient([(100, 0, 72)], [(100, 50956, 72)])
        self.assertEqual(self.task(patient)[0]["event"], [1.0])
        self.assertEqual(self.task(patient)[0]["duration"], [48.0])

    def test_target_after_discharge_does_not_extend_followup(self) -> None:
        patient = _patient([(100, 0, 72)], [(100, 50956, 73)])
        sample = self.task(patient)[0]
        self.assertEqual(sample["duration"], [48.0])
        self.assertEqual(sample["event"], [0.0])

    def test_target_at_or_before_landmark_excludes_admission(self) -> None:
        for time in (0, 12, 24):
            with self.subTest(time=time):
                patient = _patient(
                    [(100, 0, 72)], [(100, 50956, time), (100, 50956, 30)]
                )
                self.assertEqual(self.task(patient), [])

    def test_targets_outside_admission_are_ignored(self) -> None:
        patient = _patient(
            [(100, 0, 72)], [(100, 50956, -1), (100, 50956, 73)]
        )
        sample = self.task(patient)[0]
        self.assertEqual(sample["event"], [0.0])
        self.assertEqual(sample["duration"], [48.0])

    def test_discharge_at_or_before_landmark_excludes_admission(self) -> None:
        for discharge in (12, 24):
            with self.subTest(discharge=discharge):
                patient = _patient([(100, 0, discharge)], [])
                self.assertEqual(self.task(patient), [])

    def test_lookback_changes_features_but_not_labels_or_cohort(self) -> None:
        patients = [
            _patient(
                [(100, 0, 72)],
                [
                    (100, 50912, 2),
                    (100, 50971, 18),
                    (100, 51301, 23),
                    (100, 50956, 36),
                ],
            ),
            _patient([(200, 0, 90)], [(200, 50912, 3)], patient_id="p2"),
        ]
        short = [LabEventTimeMIMIC3(lookback_hours=6)(p)[0] for p in patients]
        full = [self.task(p)[0] for p in patients]
        self.assertEqual(short[0]["features"], [2.0, 2.0, 0.0, 1.0, 1.0])
        self.assertEqual(full[0]["features"], [3.0, 3.0, 1.0, 1.0, 1.0])
        for a, b in zip(short, full, strict=True):
            self.assertEqual(len(a["features"]), len(b["features"]))
            for field in ("patient_id", "hadm_id", "duration", "event"):
                self.assertEqual(a[field], b[field])

    def test_history_is_left_closed_and_strictly_before_landmark(self) -> None:
        patient = _patient(
            [(100, 0, 72)],
            [
                (100, 50912, 17),
                (100, 50912, 18),
                (100, 50971, 23),
                (100, 51301, 24),
                (100, 51301, 25),
            ],
        )
        sample = LabEventTimeMIMIC3(lookback_hours=6)(patient)[0]
        self.assertEqual(sample["features"], [2.0, 2.0, 1.0, 1.0, 0.0])

    def test_pre_admission_records_are_not_features(self) -> None:
        patient = _patient(
            [(100, 0, 72)], [(100, 50912, -1), (100, 50971, 0)]
        )
        self.assertEqual(self.task(patient)[0]["features"], [1.0, 1.0, 0.0, 1.0, 0.0])

    def test_two_admissions_are_joined_by_id_not_timestamp(self) -> None:
        patient = _patient(
            [(100, 0, 72), (200, 200, 280)],
            [
                (100, 50912, 5),
                (200, 50971, 5),
                (100, 50971, 210),
                (200, 51301, 210),
                (200, 50956, 230),
            ],
        )
        first, second = self.task(patient)
        self.assertEqual(first["features"], [1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(first["event"], [0.0])
        self.assertEqual(first["duration"], [48.0])
        self.assertEqual(second["features"], [1.0, 1.0, 0.0, 0.0, 1.0])
        self.assertEqual(second["event"], [1.0])
        self.assertEqual(second["duration"], [6.0])

    def test_missing_or_unlinked_lab_records_are_ignored(self) -> None:
        patient = _patient(
            [(100, 0, 72)],
            [
                (None, 50956, 12),
                (999, 50956, 12),
                (100, 50956, None),
                (100, None, 12),
            ],
        )
        sample = self.task(patient)[0]
        self.assertEqual(sample["features"], [0.0] * 5)
        self.assertEqual(sample["event"], [0.0])

    def test_integer_ids_in_different_source_formats_join(self) -> None:
        patient = _patient(
            [("100", 0, 72)], [(100.0, "50956.0", 30), ("100.0", 50912, 2)]
        )
        sample = self.task(patient)[0]
        self.assertEqual(sample["hadm_id"], "100")
        self.assertEqual(sample["event"], [1.0])
        self.assertEqual(sample["features"][2], 1.0)

    def test_missing_admission_fields_and_empty_patient(self) -> None:
        self.assertEqual(self.task(_patient([(100, 0, None)], [])), [])
        self.assertEqual(self.task(_patient([(None, 0, 72)], [])), [])
        self.assertEqual(self.task(_patient([], [])), [])

    def test_configurable_target(self) -> None:
        patient = _patient([(100, 0, 72)], [(100, 51003, 27), (100, 50956, 30)])
        sample = LabEventTimeMIMIC3(target_itemid=51003)(patient)[0]
        self.assertEqual(sample["duration"], [3.0])
        self.assertEqual(sample["event"], [1.0])

    def test_invalid_configuration_is_rejected(self) -> None:
        for hours in (0, -1, 25, math.inf, math.nan):
            with self.subTest(hours=hours), self.assertRaises(ValueError):
                LabEventTimeMIMIC3(lookback_hours=hours)
        for item in (None, "not-an-item", "nan", 1.5):
            with self.subTest(item=item), self.assertRaises(ValueError):
                LabEventTimeMIMIC3(target_itemid=item)


if __name__ == "__main__":
    unittest.main()
