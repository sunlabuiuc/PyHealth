"""Tests for NHANESAccelMortalityPrediction.

Contributors:
    Srihas Rao (NetID: srao57)
    Deepak Salian (NetID: dsali5)
    Arjit Bose (NetID: arjit2)

Paper (reproduced):
    Song, Yin, et al. "MotionAge: A Deep Learning Framework for Biological
    Age Prediction from Wearable Activity." MLHC 2026.
    https://openreview.net/pdf?id=xGw1o9acWa

All data is synthetic: the made-up participants from
``tests/core/test_nhanes_accel.py``, or small frames built in memory.
"""

import datetime
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from pyhealth.datasets import NHANESAccelDataset
from pyhealth.tasks import NHANESAccelMortalityPrediction
from pyhealth.tasks.nhanes_accel_mortality import mortality_label

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_nhanes_accel import write_synthetic_nhanes

EPOCHS_PER_DAY = 288
NONWEAR = slice(12, 36)  # The synthetic 01:00-03:00 non-wear block.


def _epochs(
    epochs: list[int],
    wear_fraction: list[float],
    activity: list[float],
    day_of_week: int,
    start: datetime.datetime,
) -> pl.DataFrame:
    """Builds activity events like ``get_events("activity", return_df=True)``."""
    step = datetime.timedelta(minutes=5)
    return pl.DataFrame(
        {
            "timestamp": [start + step * (e - epochs[0]) for e in epochs],
            "activity/epoch": epochs,
            "activity/day_of_week": [day_of_week] * len(epochs),
            "activity/activity": activity,
            "activity/wear_fraction": wear_fraction,
        }
    )


class _StubPatient:
    """A participant with fixed events, for tests that skip the dataset."""

    def __init__(self, demographics, mortality, activity) -> None:
        self.patient_id = "stub"
        self._events = {"demographics": demographics, "mortality": mortality}
        self._activity = activity

    def get_events(self, event_type, return_df=False):
        if event_type == "activity":
            return self._activity
        attrs = self._events[event_type]
        return [] if attrs is None else [SimpleNamespace(attr_dict=attrs)]


class TestMortalityLabel(unittest.TestCase):
    """Labels from the linked mortality attributes."""

    def test_death_within_horizon(self) -> None:
        self.assertEqual(
            mortality_label({"mortstat": "1.0", "permth_exm": "30.0"}, 60), 1
        )

    def test_death_on_the_horizon_counts(self) -> None:
        self.assertEqual(mortality_label({"mortstat": "1", "permth_exm": "60"}, 60), 1)

    def test_death_after_horizon_is_negative(self) -> None:
        self.assertEqual(mortality_label({"mortstat": "1", "permth_exm": "90"}, 60), 0)

    def test_long_survivor_is_negative(self) -> None:
        self.assertEqual(mortality_label({"mortstat": "0", "permth_exm": "60"}, 60), 0)

    def test_short_survivor_is_skipped(self) -> None:
        self.assertIsNone(mortality_label({"mortstat": "0", "permth_exm": "59"}, 60))

    def test_missing_values_are_skipped(self) -> None:
        self.assertIsNone(mortality_label({}, 60))
        self.assertIsNone(mortality_label({"mortstat": None, "permth_exm": "80"}, 60))
        self.assertIsNone(mortality_label({"mortstat": "1", "permth_exm": "nan"}, 60))

    def test_exam_falls_back_to_interview(self) -> None:
        record = {"mortstat": "1", "permth_exm": None, "permth_int": "20"}
        self.assertEqual(mortality_label(record, 60), 1)

    def test_interview_clock(self) -> None:
        record = {"mortstat": "1", "permth_exm": "61", "permth_int": "59"}
        self.assertEqual(mortality_label(record, 60, from_exam=True), 0)
        self.assertEqual(mortality_label(record, 60, from_exam=False), 1)


class TestTaskOptions(unittest.TestCase):
    """Constructor checks and the input schema."""

    def test_invalid_options(self) -> None:
        for kwargs in (
            {"seq_len": 0},
            {"stride": 0},
            {"followup_months": 0},
            {"min_coverage": 1.5},
            {"min_epoch_wear": -0.1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NHANESAccelMortalityPrediction(**kwargs)

    def test_channel_count(self) -> None:
        task = NHANESAccelMortalityPrediction
        self.assertEqual(task().n_channels, 5)
        self.assertEqual(task(use_wear_mask=False).n_channels, 4)
        self.assertEqual(task(time_features=False).n_channels, 2)
        self.assertEqual(task(use_wear_mask=False, time_features=False).n_channels, 1)

    def test_stride_defaults_to_seq_len(self) -> None:
        self.assertEqual(NHANESAccelMortalityPrediction(seq_len=96).stride, 96)

    def test_demographics_schema_is_per_instance(self) -> None:
        with_demo = NHANESAccelMortalityPrediction(include_demographics=True)
        plain = NHANESAccelMortalityPrediction()
        self.assertIn("demographics", with_demo.input_schema)
        self.assertNotIn("demographics", plain.input_schema)


class TestEpochGrid(unittest.TestCase):
    """Placing epochs on the grid, without the dataset."""

    def setUp(self) -> None:
        # Saturday 23:50; epochs 3 and 4 are missing from the recording.
        self.epochs = _epochs(
            epochs=[10, 11, 12, 15],
            wear_fraction=[1.0, 0.4, 1.0, 1.0],
            activity=[100.0, 50.0, 0.0, 20.0],
            day_of_week=6,
            start=datetime.datetime.fromisoformat("2000-01-08T23:50"),
        )

    def test_wear_and_gaps(self) -> None:
        task = NHANESAccelMortalityPrediction()
        grid, worn = task._epoch_grid(self.epochs)
        self.assertEqual(grid.shape, (6, 5))
        # 0.4 of an epoch is under the 0.6 default; gaps are never worn.
        self.assertEqual(worn.tolist(), [True, False, True, False, False, True])
        np.testing.assert_allclose(grid[:, 1], worn.astype(float))
        np.testing.assert_allclose(
            grid[:, 0], np.log1p([100.0, 0.0, 0.0, 0.0, 0.0, 20.0])
        )

    def test_epoch_wear_threshold(self) -> None:
        task = NHANESAccelMortalityPrediction(min_epoch_wear=0.4)
        _, worn = task._epoch_grid(self.epochs)
        self.assertTrue(worn[1])

    def test_time_features_cross_midnight(self) -> None:
        grid, _ = NHANESAccelMortalityPrediction()._epoch_grid(self.epochs)
        # Row 2 is Sunday 00:00, row 5 Sunday 00:15; both are weekend days.
        self.assertAlmostEqual(grid[2, 2], 0.0)
        self.assertAlmostEqual(grid[2, 3], 1.0)
        angle = 2 * math.pi * 15 / 1440
        self.assertAlmostEqual(grid[5, 2], math.sin(angle))
        self.assertTrue((grid[:, 4] == 1.0).all())

    def test_weekday_flag(self) -> None:
        epochs = _epochs(
            [0],
            [1.0],
            [10.0],
            day_of_week=2,
            start=datetime.datetime.fromisoformat("2000-01-04"),
        )
        grid, _ = NHANESAccelMortalityPrediction()._epoch_grid(epochs)
        self.assertEqual(grid[0, 4], 0.0)

    def test_ablation_drops_only_the_wear_column(self) -> None:
        full, _ = NHANESAccelMortalityPrediction()._epoch_grid(self.epochs)
        ablated, worn = NHANESAccelMortalityPrediction(use_wear_mask=False)._epoch_grid(
            self.epochs
        )
        np.testing.assert_allclose(ablated, np.delete(full, 1, axis=1))
        self.assertEqual(int(worn.sum()), 3)  # Coverage still uses real wear.

    def test_participant_without_records(self) -> None:
        task = NHANESAccelMortalityPrediction(seq_len=2)
        no_demo = _StubPatient(None, {"mortstat": "1", "permth_exm": "5"}, self.epochs)
        self.assertEqual(task(no_demo), [])
        no_label = _StubPatient({"age": "60", "sex": "1"}, None, self.epochs)
        self.assertEqual(task(no_label), [])

    def test_stub_participant_windows(self) -> None:
        task = NHANESAccelMortalityPrediction(seq_len=2, min_coverage=0.5)
        patient = _StubPatient(
            {"age": "60", "sex": "2"},
            {"mortstat": "1", "permth_exm": "5"},
            self.epochs,
        )
        samples = task(patient)
        # Windows [0, 2) and [2, 4) have one worn epoch each; [4, 6) has one.
        self.assertEqual([s["window_start"] for s in samples], [0, 2, 4])
        self.assertTrue(all(s["mortality"] == 1 for s in samples))


class TestOnSyntheticDataset(unittest.TestCase):
    """The task on the synthetic NHANESAccelDataset."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp())
        cls.cache = Path(tempfile.mkdtemp())
        write_synthetic_nhanes(cls.root, cycles=("c", "d"))
        cls.dataset = NHANESAccelDataset(root=str(cls.root), cache_dir=cls.cache)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.cache)

    def _samples(self, patient_id: str, **kwargs) -> list[dict]:
        task = NHANESAccelMortalityPrediction(**kwargs)
        return task(self.dataset.get_patient(patient_id))

    def test_labels(self) -> None:
        self.assertEqual(self._samples("1001", seq_len=96)[0]["mortality"], 1)
        self.assertEqual(self._samples("1002", seq_len=96)[0]["mortality"], 0)

    def test_shorter_horizon_flips_label(self) -> None:
        # 1001 died at 30 months: after a 24-month horizon.
        samples = self._samples("1001", seq_len=96, followup_months=24)
        self.assertEqual(samples[0]["mortality"], 0)

    def test_censored_survivor_is_skipped(self) -> None:
        # 1002 was followed for 180 months, short of a 200-month horizon.
        self.assertEqual(self._samples("1002", seq_len=96, followup_months=200), [])

    def test_windows_and_coverage(self) -> None:
        samples = self._samples("1001", seq_len=96)
        self.assertEqual([s["window_start"] for s in samples], [0, 96, 192])
        signal = np.asarray(samples[0]["signal"])
        self.assertEqual(signal.shape, (96, 5))
        self.assertTrue((signal[NONWEAR, 1] == 0).all())
        self.assertTrue((signal[NONWEAR, 0] == 0).all())
        # The first window is 75% worn, so a 0.8 minimum drops it.
        strict = self._samples("1001", seq_len=96, min_coverage=0.8)
        self.assertEqual([s["window_start"] for s in strict], [96, 192])

    def test_stride(self) -> None:
        samples = self._samples("1001", seq_len=96, stride=48)
        self.assertEqual([s["window_start"] for s in samples], [0, 48, 96, 144, 192])

    def test_window_longer_than_recording(self) -> None:
        self.assertEqual(self._samples("1001", seq_len=EPOCHS_PER_DAY + 1), [])

    def test_min_age(self) -> None:
        self.assertEqual(self._samples("1002", seq_len=96, min_age=50), [])
        self.assertTrue(self._samples("1001", seq_len=96, min_age=50))

    def test_demographics(self) -> None:
        samples = self._samples("1002", seq_len=96, include_demographics=True)
        self.assertEqual(samples[0]["demographics"], [45.0, 1.0])

    def test_set_task(self) -> None:
        task = NHANESAccelMortalityPrediction(seq_len=96, include_demographics=True)
        samples = self.dataset.set_task(task)
        self.assertEqual(len(samples), 12)  # 4 participants x 3 windows.
        first = samples[0]
        self.assertEqual(tuple(first["signal"].shape), (96, 5))
        self.assertEqual(first["signal"].dtype, torch.float32)
        self.assertEqual(tuple(first["demographics"].shape), (2,))
        labels = sorted(int(samples[i]["mortality"].item()) for i in range(12))
        self.assertEqual(labels, [0] * 6 + [1] * 6)

    def test_set_task_ablation(self) -> None:
        task = NHANESAccelMortalityPrediction(seq_len=96, use_wear_mask=False)
        samples = self.dataset.set_task(task)
        self.assertEqual(tuple(samples[0]["signal"].shape), (96, 4))


if __name__ == "__main__":
    unittest.main()
