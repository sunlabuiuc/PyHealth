"""Tests for DSADataset and DSAActivityClassification with synthetic segments."""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from pyhealth.datasets.dsa import METADATA_COLUMNS, METADATA_FILE, DSADataset
from pyhealth.tasks.dsa_activity_classification import (
    DSA_ACTIVITIES,
    DSA_SENSORS,
    DSAActivityClassification,
    activity_name,
    channel_indices,
    load_segment,
)

N_ROWS, N_COLS = 125, 45


def write_segment(root: Path, activity: int, subject: int, segment: int) -> Path:
    """Writes a synthetic segment whose column c holds the constant value c.

    Constant columns make channel selection easy to check: the selected
    signal's channel j must equal the source column index.
    """
    path = root / "data" / f"a{activity:02d}" / f"p{subject}" / f"s{segment:02d}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.tile(np.arange(N_COLS, dtype=np.float32), (N_ROWS, 1))
    values += activity * 100  # makes activities distinguishable
    np.savetxt(path, values, delimiter=",", fmt="%.1f")
    return path


def make_patient(patient_id: str, files: list) -> SimpleNamespace:
    """A minimal stand-in for pyhealth.data.Patient with ``segments`` events."""
    events = [
        SimpleNamespace(
            record_id=f"rec{i}",
            activity=activity_name(activity),
            signal_file=str(path),
        )
        for i, (activity, path) in enumerate(files)
    ]
    return SimpleNamespace(
        patient_id=patient_id,
        get_events=lambda event_type=None: events,
    )


class TestDSAHelpers(unittest.TestCase):
    def test_activity_name(self):
        self.assertEqual(activity_name(1), "sitting")
        self.assertEqual(activity_name(19), "playing_basketball")
        self.assertEqual(len(DSA_ACTIVITIES), 19)
        with self.assertRaises(ValueError):
            activity_name(0)
        with self.assertRaises(ValueError):
            activity_name(20)

    def test_channel_indices(self):
        self.assertEqual(channel_indices("torso"), list(range(9)))
        self.assertEqual(channel_indices("left_leg"), list(range(36, 45)))
        self.assertEqual(channel_indices("right_arm", ["mag"]), [15, 16, 17])
        # Order of the request does not matter; output follows column order.
        self.assertEqual(
            channel_indices("torso", ["mag", "acc"]), [0, 1, 2, 6, 7, 8]
        )

    def test_channel_indices_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            channel_indices("head")
        with self.assertRaises(ValueError):
            channel_indices("torso", ["ecg"])
        with self.assertRaises(ValueError):
            channel_indices("torso", [])


class TestDSAActivityClassification(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.files = [
            (1, write_segment(self.root, 1, 1, 1)),
            (12, write_segment(self.root, 12, 1, 2)),
        ]

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_load_segment_shape_and_validation(self):
        data = load_segment(str(self.files[0][1]))
        self.assertEqual(data.shape, (N_ROWS, N_COLS))
        self.assertEqual(data.dtype, np.float32)
        bad = self.root / "bad.txt"
        np.savetxt(bad, np.zeros((10, 45)), delimiter=",")
        with self.assertRaises(ValueError):
            load_segment(str(bad))

    def test_target_only_samples(self):
        task = DSAActivityClassification(target_sensor="left_arm")
        samples = task(make_patient("p1", self.files))
        self.assertEqual(len(samples), 2)
        first = samples[0]
        self.assertEqual(set(first), {"patient_id", "record_id", "signal", "label"})
        self.assertEqual(first["patient_id"], "p1")
        self.assertEqual(first["label"], "sitting")
        self.assertEqual(samples[1]["label"], "running_on_treadmill")
        self.assertEqual(tuple(first["signal"].shape), (N_ROWS, 9))
        self.assertEqual(first["signal"].dtype, torch.float32)
        # left_arm occupies columns 18-26; activity 1 adds 100.
        np.testing.assert_allclose(
            first["signal"][0].numpy(), np.arange(18, 27) + 100.0
        )

    def test_modalities_select_feature_subset(self):
        task = DSAActivityClassification(
            target_sensor="torso", modalities=["acc", "gyro"]
        )
        sample = task(make_patient("p1", self.files[:1]))[0]
        self.assertEqual(tuple(sample["signal"].shape), (N_ROWS, 6))
        np.testing.assert_allclose(sample["signal"][0].numpy(), np.arange(6) + 100.0)

    def test_paired_sources(self):
        task = DSAActivityClassification(
            target_sensor="left_arm", source_sensors="others", modalities=["acc"]
        )
        self.assertEqual(
            task.source_sensors, ["torso", "right_arm", "right_leg", "left_leg"]
        )
        self.assertIn("source_signal", task.input_schema)
        sample = task(make_patient("p1", self.files[:1]))[0]
        self.assertEqual(tuple(sample["source_signal"].shape), (4, N_ROWS, 3))
        # Source q holds the acc columns of its sensor at the same moment.
        for q, sensor in enumerate(task.source_sensors):
            start = DSA_SENSORS.index(sensor) * 9
            np.testing.assert_allclose(
                sample["source_signal"][q, 0].numpy(),
                np.arange(start, start + 3) + 100.0,
            )

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            DSAActivityClassification(target_sensor="head")
        with self.assertRaises(ValueError):
            DSAActivityClassification(
                target_sensor="torso", source_sensors=["torso"]
            )

    def test_unreadable_segment_is_skipped(self):
        broken = self.root / "broken.txt"
        broken.write_text("not,a,number\n", encoding="utf-8")
        missing = self.root / "missing.txt"
        task = DSAActivityClassification()
        samples = task(
            make_patient("p1", [(1, broken), (1, missing), self.files[0]])
        )
        self.assertEqual(len(samples), 1)

    def test_no_segments_gives_no_samples(self):
        self.assertEqual(DSAActivityClassification()(make_patient("p1", [])), [])


class TestDSADatasetMetadata(unittest.TestCase):
    """Metadata scanning, tested without starting the full BaseDataset."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        # 2 subjects x 2 activities x 2 segments = 8 segments.
        for subject in (1, 2):
            for activity in (1, 5):
                for segment in (1, 2):
                    write_segment(self.root, activity, subject, segment)
        # Files that must be ignored.
        (self.root / "data" / "README.txt").write_text("x", encoding="utf-8")
        self.ds = DSADataset.__new__(DSADataset)
        self.ds.root = str(self.root)
        self.ds.download = False

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_prepare_metadata_lists_every_segment(self):
        self.ds.prepare_metadata()
        df = pd.read_csv(self.root / METADATA_FILE)
        self.assertEqual(list(df.columns), METADATA_COLUMNS)
        self.assertEqual(len(df), 8)
        self.assertEqual(sorted(df["patient_id"].unique()), ["p1", "p2"])
        row = df.iloc[0]
        self.assertEqual(row["record_id"], "a01_p1_s01")
        self.assertEqual(row["activity"], "sitting")
        self.assertEqual(row["activity_id"], 1)
        self.assertTrue(Path(row["signal_file"]).is_file())
        self.assertEqual(
            set(df[df.activity_id == 5]["activity"]), {"ascending_stairs"}
        )

    def test_metadata_is_reused_then_rebuilt_when_stale(self):
        self.ds.prepare_metadata()
        key = self.ds._metadata_cache_key()
        self.ds.prepare_metadata()
        self.assertEqual(self.ds._metadata_cache_key(), key)
        # Removing a segment makes the CSV stale, so it is rebuilt.
        (self.root / "data" / "a05" / "p2" / "s02.txt").unlink()
        self.ds.prepare_metadata()
        self.assertEqual(len(pd.read_csv(self.root / METADATA_FILE)), 7)
        self.assertNotEqual(self.ds._metadata_cache_key(), key)

    def test_missing_data_raises(self):
        empty = DSADataset.__new__(DSADataset)
        empty.root = tempfile.mkdtemp()
        empty.download = False
        try:
            with self.assertRaises(FileNotFoundError):
                empty.prepare_metadata()
        finally:
            shutil.rmtree(empty.root)

    def test_default_task(self):
        task = self.ds.default_task
        self.assertIsInstance(task, DSAActivityClassification)
        self.assertEqual(task.target_sensor, "left_arm")


if __name__ == "__main__":
    unittest.main()
