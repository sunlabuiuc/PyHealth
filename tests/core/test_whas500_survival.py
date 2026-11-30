# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""WHAS500 dataset and right-censoring task tests using only artificial rows."""

import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unittest

import numpy as np

from pyhealth.datasets._whas500_data import (
    FEATURE_NAMES,
    synthetic_whas500,
    validate_whas500_csv,
    validate_whas500_frame,
    write_whas500_csv,
)
from pyhealth.datasets.whas500 import WHAS500Dataset
from pyhealth.tasks.whas500_survival import WHAS500SurvivalPrediction


class TestWHAS500Dataset(unittest.TestCase):
    """Exercise native ingestion and validation on four synthetic patients."""

    def setUp(self) -> None:
        """Create isolated synthetic data and cache directories."""
        # LitData can retain memory-mapped cache files until process exit.
        # On Windows, clean up as much as possible without failing the test
        # solely because a temporary cache file remains locked.
        temporary = TemporaryDirectory(ignore_cleanup_errors=os.name == "nt")
        self.addCleanup(temporary.cleanup)
        # Release any cyclic cache/mmap references before Windows removes files.
        self.addCleanup(gc.collect)
        self.root = Path(temporary.name) / "source"
        self.cache_dir = Path(temporary.name) / "cache"
        x, _, _ = synthetic_whas500(4, seed=17)
        path = write_whas500_csv(
            self.root, x, [5.0, 9.0, 15.0, 20.0], [1, 0, 1, 0]
        )
        self.frame = validate_whas500_csv(path)

    def test_dataset_and_task_pipeline(self) -> None:
        """Read native events, then build the processed SampleDataset."""
        original = self.frame
        data = WHAS500Dataset(self.root, cache_dir=self.cache_dir, num_workers=1)
        self.assertEqual(set(data.unique_patient_ids), set(original["patient_id"]))
        patient = data.get_patient("whas-0000")
        events = patient.get_events(event_type="whas500")
        self.assertEqual(len(events), 1)
        self.assertEqual(float(events[0]["duration"]), 5.0)
        self.assertEqual(float(events[0]["event"]), 1.0)
        np.testing.assert_allclose(
            float(events[0]["age"]), original.loc[0, "age"], rtol=1e-6, atol=1e-12
        )

        task = data.default_task
        self.assertIsInstance(task, WHAS500SurvivalPrediction)
        samples = data.set_task(task, num_workers=1)
        self.assertEqual(len(samples), 4)
        self.assertEqual(list(samples.input_schema), ["features"])
        self.assertEqual(set(samples.output_schema), {"duration", "event"})
        keyed = {str(samples[i]["patient_id"]): samples[i] for i in range(len(samples))}
        for _, row in original.iterrows():
            sample = keyed[row["patient_id"]]
            np.testing.assert_allclose(
                np.asarray(sample["features"]),
                row[list(FEATURE_NAMES)].to_numpy(dtype=float),
                rtol=2e-6,
            )
            self.assertEqual(float(sample["duration"].reshape(-1)[0]), row["duration"])
            self.assertEqual(float(sample["event"].reshape(-1)[0]), row["event"])

    def test_validation_rejects_bad_data(self) -> None:
        """Never silently convert a missing or invalid survival label."""
        frame = self.frame
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_whas500_frame(frame.drop(columns="duration"))
        invalid = frame.copy()
        invalid.loc[0, "event"] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            validate_whas500_frame(invalid)
        invalid = frame.copy()
        invalid.loc[0, "duration"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_whas500_frame(invalid)
        invalid = frame.copy()
        invalid.loc[1, "patient_id"] = invalid.loc[0, "patient_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_whas500_frame(invalid)
        with self.assertRaises(FileExistsError):
            write_whas500_csv(
                self.root, frame[list(FEATURE_NAMES)], frame.duration, frame.event
            )


class _Patient:
    """Minimal patient-shaped fixture for task edge cases (no dataset I/O)."""

    patient_id = "synthetic"

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def get_events(self, event_type: str) -> list[dict[str, Any]]:
        assert event_type == "whas500"
        return self.rows


class TestWHAS500Task(unittest.TestCase):
    """Check label extraction and task edge cases without dataset I/O."""

    def test_task_feature_selection_and_censoring(self) -> None:
        """The outcome stays separate and feature order is configurable."""
        task = WHAS500SurvivalPrediction(("hr", "age"))
        sample = task(_Patient([dict(hr=82, age=65, duration=28, event=0)]))[0]
        self.assertEqual(
            sample,
            dict(patient_id="synthetic", features=[82.0, 65.0],
                 duration=[28.0], event=[0.0]),
        )
        self.assertEqual(task(_Patient([])), [])
        with self.assertRaisesRegex(ValueError, "multiple"):
            task(_Patient([{}, {}]))
        with self.assertRaisesRegex(ValueError, "labels"):
            task(_Patient([dict(hr=82, age=65, duration=28, event=2)]))
        with self.assertRaisesRegex(ValueError, "outcome-valued"):
            WHAS500SurvivalPrediction(("age", "duration"))
        with self.assertRaisesRegex(ValueError, "duplicates"):
            WHAS500SurvivalPrediction(("age", "age"))
