"""Tests for DREAMT sleep staging using synthetic BVP recordings."""

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pyhealth.datasets import DREAMTDataset
from pyhealth.tasks.sleep_staging_dreamt_epoch import SleepStagingDREAMTEpoch


@dataclass
class _DummyEvent:
    file_64hz: str
    age: float = 60.0
    gender: str = "M"
    ahi: float = 5.0


class _DummyPatient:
    def __init__(self, patient_id, events):
        self.patient_id = patient_id
        self._events = events

    def get_events(self, event_type=None):
        return self._events


class TestSleepStagingDREAMTEpoch(unittest.TestCase):
    def _run_task(self, stages, invalid_epoch=None, task=None):
        """Create a temporary 64 Hz CSV and run the DREAMT task."""
        samples_per_epoch = 64 * 30
        bvp = np.sin(np.arange(len(stages) * samples_per_epoch) * 2 * np.pi / 64)

        stage_values = []
        for stage in stages:
            stage_values.extend([stage] * samples_per_epoch)

        if invalid_epoch is not None:
            start = invalid_epoch * samples_per_epoch
            bvp[start : start + 10] = np.nan

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "synthetic_dreamt.csv"
            pd.DataFrame({"BVP": bvp, "Sleep_Stage": stage_values}).to_csv(
                csv_path, index=False
            )

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            task = task or SleepStagingDREAMTEpoch()

            # Use predictable IBI values so these tests focus on task behavior.
            with patch.object(
                task,
                "_extract_ibi",
                side_effect=lambda epoch: np.full(len(epoch), 0.8, dtype=np.float32),
            ):
                return task(patient)

    def test_stage_mapping(self):
        task = SleepStagingDREAMTEpoch()
        self.assertEqual(task._map_stage("W"), 0)
        self.assertEqual(task._map_stage("N1"), 1)
        self.assertEqual(task._map_stage("N2"), 1)
        self.assertEqual(task._map_stage("N3"), 1)
        self.assertEqual(task._map_stage("R"), 2)
        self.assertIsNone(task._map_stage("Missing"))

    def test_three_class_labels_and_epoch_shape(self):
        samples = self._run_task(["W", "N2", "R"])

        self.assertEqual([s["label"] for s in samples], [0, 1, 2])
        self.assertEqual(samples[0]["signal"].shape, (1, 1920))
        self.assertEqual(samples[0]["patient_id"], "S_TEST")
        self.assertEqual(samples[0]["signal"].dtype, np.float32)

    def test_sequence_first_output_shape(self):
        task = SleepStagingDREAMTEpoch(sequence_first=True)
        samples = self._run_task(["W"], task=task)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["signal"].shape, (1920, 1))
        self.assertEqual(samples[0]["signal"].dtype, np.float32)

    def test_default_output_shape_is_preserved(self):
        task = SleepStagingDREAMTEpoch()
        samples = self._run_task(["W"], task=task)

        self.assertEqual(samples[0]["signal"].shape, (1, 1920))

    def test_sequence_first_must_be_boolean(self):
        with self.assertRaises(ValueError):
            SleepStagingDREAMTEpoch(sequence_first="yes")

    def test_mixed_stage_epoch_is_skipped(self):
        samples_per_epoch = 64 * 30
        bvp = np.ones(samples_per_epoch, dtype=np.float64)
        stages = np.array(["N2"] * samples_per_epoch, dtype=object)

        # Make the final 10 seconds have a different sleep stage.
        stages[-640:] = "R"

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "mixed_stage.csv"
            pd.DataFrame({"BVP": bvp, "Sleep_Stage": stages}).to_csv(
                csv_path, index=False
            )

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            task = SleepStagingDREAMTEpoch()
            with patch.object(
                task,
                "_extract_ibi",
                return_value=np.full(1920, 0.8, dtype=np.float32),
            ):
                samples = task(patient)

        self.assertEqual(samples, [])

    def test_nan_epoch_is_skipped(self):
        samples = self._run_task(["W", "N2", "R"], invalid_epoch=1)
        self.assertEqual([s["label"] for s in samples], [0, 2])

    def test_missing_file_is_skipped(self):
        patient = _DummyPatient(
            "S_TEST",
            [_DummyEvent(file_64hz="/nonexistent/dreamt.csv")],
        )
        self.assertEqual(SleepStagingDREAMTEpoch()(patient), [])

    def test_missing_metadata_file_path_is_skipped(self):
        """Missing recording paths must not raise during task processing."""
        task = SleepStagingDREAMTEpoch(signal_type="IBI")

        for file_path in (np.nan, pd.NA, None, ""):
            with self.subTest(file_path=file_path):
                patient = _DummyPatient(
                    "S_TEST",
                    [_DummyEvent(file_64hz=file_path)],
                )

                with patch.object(pd, "read_csv") as read_csv:
                    self.assertEqual(task(patient), [])
                    read_csv.assert_not_called()

    def test_empty_patient_has_no_samples(self):
        patient = _DummyPatient("S_TEST", [])
        self.assertEqual(SleepStagingDREAMTEpoch()(patient), [])

    def test_flat_bvp_returns_zero_ibi(self):
        """Test that flat BVP produces a finite zero IBI sequence."""
        task = SleepStagingDREAMTEpoch()
        bvp = np.zeros(1920, dtype=np.float64)

        ibi = task._extract_ibi(bvp)

        self.assertEqual(ibi.shape, (1920,))
        self.assertEqual(ibi.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(ibi)))
        self.assertEqual(np.count_nonzero(ibi), 0)

    def test_short_recording_returns_no_samples(self):
        """Test that a recording shorter than one epoch is skipped."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "short_recording.csv"
            pd.DataFrame(
                {
                    "BVP": np.ones(1000),
                    "Sleep_Stage": ["W"] * 1000,
                }
            ).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            samples = SleepStagingDREAMTEpoch()(patient)

        self.assertEqual(samples, [])

    def test_missing_and_unknown_stage_epochs_are_skipped(self):
        """Test that missing and unsupported stage labels are skipped."""
        samples_per_epoch = 64 * 30
        bvp = np.ones(samples_per_epoch * 2)
        stages = [None] * samples_per_epoch + ["Unknown"] * samples_per_epoch

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "invalid_stages.csv"
            pd.DataFrame(
                {
                    "BVP": bvp,
                    "Sleep_Stage": stages,
                }
            ).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            samples = SleepStagingDREAMTEpoch()(patient)

        self.assertEqual(samples, [])

    def test_invalid_bvp_epoch_shape_raises_value_error(self):
        """Test that empty and non-1D BVP epochs are rejected."""
        task = SleepStagingDREAMTEpoch()

        invalid_signals = [
            np.array([]),
            np.zeros((2, 1920)),
        ]

        for signal in invalid_signals:
            with self.subTest(shape=signal.shape):
                with self.assertRaises(ValueError):
                    task._extract_ibi(signal)

    def test_missing_neurokit2_raises_import_error(self):
        """Missing NeuroKit2 must not silently discard valid epochs."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "missing_dependency.csv"
            time = np.arange(1920) / 64

            pd.DataFrame(
                {
                    "BVP": np.sin(2 * np.pi * time),
                    "Sleep_Stage": ["W"] * 1920,
                }
            ).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            task = SleepStagingDREAMTEpoch()

            with patch.dict("sys.modules", {"neurokit2": None}):
                with self.assertRaisesRegex(ImportError, "(?i)neurokit2"):
                    task(patient)

    def test_actual_bvp_to_ibi_extraction(self):
        """Test IBI extraction on a synthetic periodic BVP signal."""
        try:
            import neurokit2  # noqa: F401
        except ImportError:
            self.skipTest("NeuroKit2 is an optional DREAMT dependency.")

        task = SleepStagingDREAMTEpoch()
        time = np.arange(1920) / 64
        bvp = np.sin(2 * np.pi * time)

        ibi = task._extract_ibi(bvp)

        self.assertEqual(ibi.shape, (1920,))
        self.assertEqual(ibi.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(ibi)))
        self.assertGreater(np.count_nonzero(ibi), 0)

    def test_invalid_parameters_raise_value_error(self):
        """Test that invalid task configuration is rejected."""
        invalid_configs = [
            {"sampling_rate": 0},
            {"sampling_rate": -64},
            {"sampling_rate": 64.5},
            {"chunk_duration": 0},
            {"chunk_duration": -30},
            {"chunk_duration": 30.5},
            {"max_ibi_seconds": 0},
            {"max_ibi_seconds": -2.0},
            {"max_ibi_seconds": float("nan")},
        ]

        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    SleepStagingDREAMTEpoch(**config)

    def test_empty_csv_is_skipped(self):
        """Test that an empty CSV file is skipped with a warning."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "empty.csv"
            csv_path.write_text("")

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            with self.assertLogs(
                "pyhealth.tasks.sleep_staging_dreamt_epoch",
                level="WARNING",
            ):
                samples = SleepStagingDREAMTEpoch()(patient)

        self.assertEqual(samples, [])

    def test_missing_required_column_is_skipped(self):
        """Test that a CSV missing a required column is skipped."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "missing_column.csv"
            pd.DataFrame({"BVP": np.ones(1920)}).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            with self.assertLogs(
                "pyhealth.tasks.sleep_staging_dreamt_epoch",
                level="WARNING",
            ):
                samples = SleepStagingDREAMTEpoch()(patient)

        self.assertEqual(samples, [])

    def test_custom_column_names(self):
        """Test processing with custom BVP and sleep-stage columns."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "custom_columns.csv"
            pd.DataFrame(
                {
                    "Pulse": np.ones(1920),
                    "Stage": ["W"] * 1920,
                }
            ).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )

            task = SleepStagingDREAMTEpoch(
                bvp_column="Pulse",
                stage_column="Stage",
            )

            with patch.object(
                task,
                "_extract_ibi",
                return_value=np.full(1920, 0.8, dtype=np.float32),
            ):
                samples = task(patient)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["label"], 0)
        self.assertEqual(samples[0]["signal"].shape, (1, 1920))

    def test_invalid_column_names_raise_value_error(self):
        """Test that empty or invalid column names are rejected."""
        invalid_configs = [
            {"bvp_column": ""},
            {"bvp_column": "   "},
            {"bvp_column": None},
            {"stage_column": ""},
            {"stage_column": "   "},
            {"stage_column": None},
        ]

        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    SleepStagingDREAMTEpoch(**config)

    def test_bvp_is_the_default_signal_type(self):
        """Test that BVP remains the default input signal."""
        task = SleepStagingDREAMTEpoch()
        self.assertEqual(task.signal_type, "BVP")
        self.assertEqual(task.ibi_column, "IBI")

    def test_invalid_signal_type_raises_value_error(self):
        """Test that unsupported signal types are rejected."""
        for signal_type in ["ECG", "", None]:
            with self.subTest(signal_type=signal_type):
                with self.assertRaises(ValueError):
                    SleepStagingDREAMTEpoch(signal_type=signal_type)

    def test_precomputed_ibi_input(self):
        """Test that precomputed IBI values are used directly."""
        samples_per_epoch = 64 * 30
        ibi = np.full(samples_per_epoch, 0.9, dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "synthetic_ibi.csv"
            pd.DataFrame(
                {
                    "BVP": np.ones(samples_per_epoch),
                    "IBI": ibi,
                    "Sleep_Stage": ["N2"] * samples_per_epoch,
                }
            ).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )
            task = SleepStagingDREAMTEpoch(signal_type="IBI")

            with patch.object(
                task,
                "_extract_ibi",
                side_effect=AssertionError(
                    "BVP extraction should not run in IBI mode."
                ),
            ):
                samples = task(patient)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["label"], 1)
        self.assertEqual(samples[0]["signal"].shape, (1, samples_per_epoch))
        np.testing.assert_allclose(samples[0]["signal"], 0.9)

    def test_precomputed_ibi_invalid_values_become_zero(self):
        """Test that missing, negative, and long IBI values become zero."""
        samples_per_epoch = 64 * 30
        ibi = np.full(samples_per_epoch, 0.9, dtype=np.float64)
        ibi[0] = np.nan
        ibi[1] = -0.5
        ibi[2] = 0.0
        ibi[3] = 2.0
        ibi[4] = 2.5
        ibi[5] = np.inf

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "invalid_ibi.csv"
            pd.DataFrame(
                {
                    "BVP": np.ones(samples_per_epoch),
                    "IBI": ibi,
                    "Sleep_Stage": ["W"] * samples_per_epoch,
                }
            ).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )
            samples = SleepStagingDREAMTEpoch(signal_type="IBI")(patient)

        signal = samples[0]["signal"][0]
        np.testing.assert_array_equal(signal[:6], np.zeros(6))
        self.assertTrue(np.all(signal[6:] == np.float32(0.9)))

    def test_custom_ibi_column_name(self):
        """Test that a custom precomputed IBI column can be selected."""
        samples_per_epoch = 64 * 30

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "custom_ibi.csv"
            pd.DataFrame(
                {
                    "PulseInterval": np.full(samples_per_epoch, 0.75),
                    "Stage": ["R"] * samples_per_epoch,
                }
            ).to_csv(csv_path, index=False)

            patient = _DummyPatient(
                "S_TEST",
                [_DummyEvent(file_64hz=str(csv_path))],
            )
            task = SleepStagingDREAMTEpoch(
                signal_type="IBI",
                ibi_column="PulseInterval",
                stage_column="Stage",
            )
            samples = task(patient)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["label"], 2)
        np.testing.assert_allclose(samples[0]["signal"], 0.75)


class TestDREAMTDatasetSleepStagingIntegration(unittest.TestCase):
    """Test loading synthetic DREAMT files through the dataset and task."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        data_dir = self.root / "data_64Hz"
        data_dir.mkdir()

        patient_file = data_dir / "S_TEST_whole_df.csv"
        pd.DataFrame(
            {
                "IBI": np.full(1920, 0.8, dtype=np.float32),
                "Sleep_Stage": ["W"] * 1920,
            }
        ).to_csv(patient_file, index=False)

        pd.DataFrame(
            [
                {
                    "patient_id": "S_TEST",
                    "age": 60,
                    "gender": "M",
                    "bmi": 25.0,
                    "oahi": 5.0,
                    "ahi": 5.0,
                    "mean_sao2": 95.0,
                    "arousal_index": 10.0,
                    "medical_history": "Synthetic test record",
                    "file_64hz": str(patient_file),
                    "file_100hz": "",
                }
            ]
        ).to_csv(self.root / "dreamt-metadata.csv", index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dataset_to_sleep_staging_pipeline(self):
        """Load a fake DREAMT patient and generate a sleep-staging sample."""
        dataset = DREAMTDataset(
            root=str(self.root),
            cache_dir=str(self.root / "cache"),
        )

        self.assertEqual(dataset.unique_patient_ids, ["S_TEST"])

        samples = dataset.set_task(SleepStagingDREAMTEpoch(signal_type="IBI"))

        self.assertGreater(len(samples), 0)

        sample = samples[0]
        self.assertEqual(sample["patient_id"], "S_TEST")
        self.assertEqual(sample["signal"].shape, (1, 1920))
        self.assertEqual(sample["label"], 0)
        self.assertTrue(np.allclose(sample["signal"], 0.8))


if __name__ == "__main__":
    unittest.main()
