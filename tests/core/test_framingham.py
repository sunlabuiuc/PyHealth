"""Framingham dataset/task tests on fabricated participants, never real data.

Contributor: Yang Chen (yangc9).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html
"""

import csv
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import FraminghamDataset
from pyhealth.tasks import CompetingRisksFramingham
from pyhealth.tasks.competing_risks_framingham import (
    DAYS_PER_YEAR,
    FRAMINGHAM_CATEGORICAL,
    FRAMINGHAM_FEATURES,
    FRAMINGHAM_NUMERIC,
    FRAMINGHAM_RISK_SCORE_FEATURES,
    framingham_features,
)


def fake_row(**changes: Any) -> dict[str, Any]:
    """One fabricated examination row with the teaching dataset's columns."""
    row = {
        **{name: codes[0] for name, codes in FRAMINGHAM_CATEGORICAL.items()},
        **dict.fromkeys(FRAMINGHAM_NUMERIC, 100.0),
        "TIME": 0,
        "PERIOD": 1,
        "CVD": 0,
        "DEATH": 0,
        "TIMECVD": 8766,
        "TIMEDTH": 8766,
    }
    row.update(changes)
    return row


def fake_patient(*rows: dict[str, Any], patient_id: str = "fake") -> Patient:
    """Wrap fabricated rows in PyHealth's Patient/Event representation."""
    return Patient(
        patient_id,
        pl.DataFrame(
            [
                {
                    "timestamp": None,
                    "event_type": "framingham",
                    **{f"framingham/{name}": value for name, value in row.items()},
                }
                for row in rows
            ]
        ),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write fabricated rows as the dataset's CSV source."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TestCompetingRisksFramingham(unittest.TestCase):
    def test_labels_times_and_shapes(self) -> None:
        task = CompetingRisksFramingham()
        cases = (
            ({}, 0, 8767.0),
            ({"DEATH": 1, "TIMEDTH": 3000}, 2, 3001.0),
            ({"CVD": 1, "TIMECVD": 2000, "DEATH": 1, "TIMEDTH": 3000}, 1, 2001.0),
            ({"CVD": 1, "TIMECVD": 0}, 1, 1.0),
        )
        for changes, event, time in cases:
            with self.subTest(changes=changes):
                sample = task(fake_patient(fake_row(**changes)))[0]
                self.assertEqual(sample["patient_id"], "fake")
                self.assertEqual((sample["event"], sample["time"]), (event, time))
                self.assertEqual(len(sample["features"]), 18)
                self.assertEqual(sample["missing_mask"], [0.0] * 18)
        self.assertEqual(task.num_risks, 2)
        self.assertEqual(task.feature_names, FRAMINGHAM_FEATURES)

    def test_death_as_censoring_and_covariate_sets(self) -> None:
        task = CompetingRisksFramingham(covariates="risk_score", competing=False)
        self.assertEqual(task.num_risks, 1)
        dead = task(fake_patient(fake_row(DEATH=1, TIMEDTH=500)))[0]
        self.assertEqual((dead["event"], dead["time"]), (0, 501.0))
        self.assertEqual(len(dead["features"]), len(FRAMINGHAM_RISK_SCORE_FEATURES))
        cvd = task(fake_patient(fake_row(CVD=1, TIMECVD=400, AGE=61)))[0]
        self.assertEqual(cvd["event"], 1)
        self.assertEqual(
            cvd["features"][FRAMINGHAM_RISK_SCORE_FEATURES.index("AGE")], 61.0
        )

    def test_time_unit_and_shift(self) -> None:
        years = CompetingRisksFramingham(time_unit="years", time_shift_days=0.0)
        sample = years(fake_patient(fake_row(DEATH=1, TIMEDTH=DAYS_PER_YEAR * 4)))[0]
        self.assertAlmostEqual(sample["time"], 4.0)
        shifted = CompetingRisksFramingham(time_shift_days=10.0)
        self.assertEqual(shifted(fake_patient(fake_row(TIMEDTH=5)))[0]["time"], 15.0)

    def test_baseline_exam_without_backfill(self) -> None:
        later = fake_row(TIME=2000, PERIOD=2, TOTCHOL=250.0, GLUCOSE=90.0)
        baseline = fake_row(TOTCHOL="", GLUCOSE=None)
        sample = CompetingRisksFramingham()(fake_patient(later, baseline))[0]
        index = FRAMINGHAM_FEATURES.index("TOTCHOL")
        self.assertTrue(np.isnan(sample["features"][index]))
        self.assertTrue(
            np.isnan(sample["features"][FRAMINGHAM_FEATURES.index("GLUCOSE")])
        )
        self.assertEqual(sample["missing_mask"][index], 1.0)
        self.assertEqual(sum(sample["missing_mask"]), 2.0)
        self.assertEqual(sample["time"], 8767.0)
        # The exam day of the baseline row defines the start of follow-up.
        delayed = fake_row(TIME=100, DEATH=1, TIMEDTH=600)
        self.assertEqual(
            CompetingRisksFramingham()(fake_patient(delayed))[0]["time"], 501.0
        )

    def test_feature_codes_and_missing_markers(self) -> None:
        row = fake_row(SEX=2, educ="NA", BPMEDS="1", CIGPDAY="20.5")
        values = framingham_features(
            fake_patient(row).get_events("framingham")[0], FRAMINGHAM_FEATURES
        )
        self.assertEqual(values[FRAMINGHAM_FEATURES.index("SEX")], 2.0)
        self.assertTrue(np.isnan(values[FRAMINGHAM_FEATURES.index("educ")]))
        self.assertEqual(values[FRAMINGHAM_FEATURES.index("BPMEDS")], 1.0)
        self.assertEqual(values[FRAMINGHAM_FEATURES.index("CIGPDAY")], 20.5)

    def test_invalid_rows(self) -> None:
        task = CompetingRisksFramingham()
        for changes in (
            {"SEX": 3},
            {"educ": 5},
            {"CVD": 2},
            {"DEATH": "yes"},
            {"TIMEDTH": ""},
            {"TIMEDTH": -1},
            {"TIME": -5},
            {"CVD": 1, "TIMECVD": 9000, "TIMEDTH": 8766},
            {"CVD": 1, "TIMECVD": ""},
            {"BMI": float("inf")},
            {"AGE": "old"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                task(fake_patient(fake_row(**changes)))
        for kwargs in (
            {"covariates": "some"},
            {"time_unit": "months"},
            {"time_shift_days": -1.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CompetingRisksFramingham(**kwargs)

    def test_empty_patient(self) -> None:
        empty = Patient(
            "empty", pl.DataFrame({"timestamp": [None], "event_type": ["other"]})
        )
        self.assertEqual(CompetingRisksFramingham()(empty), [])


class TestFraminghamDataset(unittest.TestCase):
    def test_yaml_csv_loading_and_event_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "framingham.csv"
            with self.assertRaises(FileNotFoundError):
                FraminghamDataset(directory)
            rows = [
                {"RANDID": "1", **fake_row(CVD=1, TIMECVD=1500, TOTCHOL="")},
                {"RANDID": "1", **fake_row(TIME=2000, PERIOD=2, CVD=1, TIMECVD=1500)},
                {"RANDID": "2", **fake_row(DEATH=1, TIMEDTH=4000)},
                {"RANDID": "3", **fake_row()},
            ]
            write_csv(path, rows)
            cohort = FraminghamDataset(directory, cache_dir=Path(directory) / "cache")
            self.assertEqual(cohort.dataset_name, "framingham")
            self.assertIsInstance(cohort.default_task, CompetingRisksFramingham)
            frame = pl.from_pandas(
                cohort.load_table("framingham").compute(scheduler="synchronous")
            )
            self.assertEqual(len(frame), 4)
            samples = []
            for key, partition in frame.partition_by(
                "patient_id", as_dict=True
            ).items():
                samples.extend(cohort.default_task(Patient(str(key[0]), partition)))
            samples.sort(key=lambda sample: sample["patient_id"])
            self.assertEqual([s["event"] for s in samples], [1, 2, 0])
            self.assertEqual([s["time"] for s in samples], [1501.0, 4001.0, 8767.0])
            self.assertTrue(
                np.isnan(samples[0]["features"][FRAMINGHAM_FEATURES.index("TOTCHOL")])
            )
            config = cohort.config.model_dump()
            config["tables"]["framingham"]["attributes"].remove("CVD")
            bad = Path(directory) / "bad.yaml"
            bad.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError):
                FraminghamDataset(directory, config_path=str(bad))
            with self.assertRaises(ValueError):
                FraminghamDataset(directory, tables=["other"])
            path.write_text("RANDID,AGE\n1,50\n")
            with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
                FraminghamDataset(directory)

    def test_dataset_name_and_missing_patient_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "framingham.csv"
            write_csv(path, [{"RANDID": "7", **fake_row()}])
            cohort = FraminghamDataset(
                directory, dataset_name="custom", cache_dir=Path(directory) / "cache"
            )
            self.assertEqual(cohort.dataset_name, "custom")
            for identifier in ("", " ", "NA"):
                write_csv(
                    path,
                    [
                        {"RANDID": "7", **fake_row()},
                        {"RANDID": identifier, **fake_row()},
                    ],
                )
                with (
                    self.subTest(identifier=identifier),
                    self.assertRaisesRegex(ValueError, "patient ID"),
                ):
                    FraminghamDataset(directory, cache_dir=Path(directory) / "cache")


if __name__ == "__main__":
    unittest.main()
