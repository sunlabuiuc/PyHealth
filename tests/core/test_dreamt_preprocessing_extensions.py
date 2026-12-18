"""Regression tests for optional DREAMT preprocessing extensions."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from pyhealth.datasets.base_dataset import BaseDataset
from pyhealth.tasks import SleepStagingDREAMT


TASK_MODULE = "pyhealth.tasks.sleep_staging_dreamt"
HELPER_MODULE = "pyhealth.tasks._dreamt_ibi"


class TestDREAMTPreprocessingExtensions(unittest.TestCase):
    """Verify compatibility with the merged DREAMT task."""

    @staticmethod
    def make_recording(fs=100):
        times = np.arange(90 * fs, dtype=float) / fs
        bvp = np.sin(2 * np.pi * 1.2 * times)
        ibi = np.full(len(times), np.nan)
        ibi[::fs] = 0.8
        stages = pd.Series(np.repeat(["W", "N2", "R"], 30 * fs))
        return bvp, ibi, stages, times

    def test_default_configuration(self):
        task = SleepStagingDREAMT()
        self.assertEqual(task.bvp_backend, "scipy")
        self.assertEqual(task.context_seconds, 0)
        self.assertEqual(task.recording_rate, 64)
        self.assertEqual(task.sampling_rate, 64.0)

    def test_implicit_and_explicit_defaults_match(self):
        bvp, ibi, stages, _ = self.make_recording(64)

        for source in ("bvp", "e4"):
            for fill in ("zero", "median", "interpolate"):
                for normalize in ("none", "night", "epoch"):
                    for mask in (False, True):
                        kwargs = {
                            "ibi_source": source,
                            "fill": fill,
                            "normalize": normalize,
                            "add_mask": mask,
                        }
                        with self.subTest(**kwargs):
                            implicit = SleepStagingDREAMT(**kwargs)
                            explicit = SleepStagingDREAMT(
                                **kwargs,
                                bvp_backend="scipy",
                                context_seconds=0,
                                recording_rate=64,
                            )
                            x0, y0 = implicit.build_night(bvp, ibi, stages)
                            x1, y1 = explicit.build_night(bvp, ibi, stages)
                            np.testing.assert_array_equal(x0, x1)
                            np.testing.assert_array_equal(y0, y1)

    def test_preprocessing_configurations_have_distinct_caches(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = SimpleNamespace(cache_dir=Path(directory))

            configs = [
                {},
                {"bvp_backend": "neurokit2"},
                {
                    "bvp_backend": "neurokit2",
                    "context_seconds": 5,
                },
                {
                    "bvp_backend": "neurokit2",
                    "recording_rate": 100,
                },
            ]

            paths = [
                BaseDataset._task_cache_dir(dataset, SleepStagingDREAMT(**config))
                for config in configs
            ]

            self.assertEqual(len(set(paths)), len(configs))

            explicit_default = SleepStagingDREAMT(
                bvp_backend="scipy",
                context_seconds=0,
                recording_rate=64,
            )

            self.assertEqual(
                paths[0],
                BaseDataset._task_cache_dir(dataset, explicit_default),
            )

            for config, expected in zip(configs, paths):
                self.assertEqual(
                    expected,
                    BaseDataset._task_cache_dir(dataset, SleepStagingDREAMT(**config)),
                )

    def test_invalid_configurations(self):
        cases = [
            {"bvp_backend": "unknown"},
            {"context_seconds": -1},
            {"context_seconds": 1.5},
            {"context_seconds": True},
            {"context_seconds": "5"},
            {"context_seconds": None},
            {"context_seconds": 5},
            {"recording_rate": 128},
            {"recording_rate": True},
            {"recording_rate": 100.0},
            {"recording_rate": 100, "sampling_rate": 50},
            {"ibi_source": "e4", "bvp_backend": "neurokit2"},
        ]

        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SleepStagingDREAMT(**kwargs)

    def test_100hz_downsampling(self):
        task = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
        )

        bvp, ibi, stages, times = self.make_recording()

        values = np.linspace(0.5, 1.5, 3000, dtype=np.float32)

        with patch(
            TASK_MODULE + "._contextual_epoch_ibi",
            return_value=values,
        ) as extract:
            x, labels = task.build_night(bvp, ibi, stages, timestamps=times)

        self.assertEqual(extract.call_count, 3)
        self.assertEqual(task.sampling_rate, 100.0)
        self.assertEqual(x.shape, (3, 750))
        self.assertEqual(x.dtype, np.float32)

        np.testing.assert_array_equal(labels, [0, 1, 2])
        np.testing.assert_array_equal(x, np.tile(values[::4], (3, 1)))

    def test_64hz_downsampling(self):
        task = SleepStagingDREAMT(bvp_backend="neurokit2")

        bvp, ibi, stages, times = self.make_recording(64)

        values = np.linspace(0.5, 1.5, 1920, dtype=np.float32)

        with patch(
            TASK_MODULE + "._contextual_epoch_ibi",
            return_value=values,
        ):
            x, labels = task.build_night(bvp, ibi, stages, timestamps=times)

        indices = np.floor(np.arange(750) * 64 / 25).astype(int)

        np.testing.assert_array_equal(x, np.tile(values[indices], (3, 1)))
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_context_preserves_labels_and_shape(self):
        bvp, ibi, stages, times = self.make_recording()

        def mock_extract(segment, sampling_rate, max_ibi):
            value = 0.8 if len(segment) == 3000 else 0.9
            return np.full(len(segment), value, dtype=np.float32)

        baseline = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
        )

        context = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
            context_seconds=5,
        )

        with patch(
            HELPER_MODULE + "._extract_epoch_ibi",
            side_effect=mock_extract,
        ):
            x0, y0 = baseline.build_night(bvp, ibi, stages, timestamps=times)
            x5, y5 = context.build_night(bvp, ibi, stages, timestamps=times)

        np.testing.assert_array_equal(y0, y5)
        self.assertEqual(x0.shape, x5.shape)

        np.testing.assert_array_equal(x0, np.full((3, 750), 0.8, dtype=np.float32))
        np.testing.assert_array_equal(x5, np.full((3, 750), 0.9, dtype=np.float32))

    def test_missing_timestamps_fallback(self):
        task = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
            context_seconds=5,
        )

        bvp, ibi, stages, _ = self.make_recording()

        with patch(
            HELPER_MODULE + "._extract_epoch_ibi",
            return_value=np.full(3000, 0.8, dtype=np.float32),
        ) as extract:
            x, labels = task.build_night(bvp, ibi, stages)

        self.assertEqual(extract.call_count, 3)

        np.testing.assert_array_equal(x, np.full((3, 750), 0.8, dtype=np.float32))
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_discontinuous_timestamps_fallback(self):
        task = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
            context_seconds=5,
        )

        bvp, ibi, stages, times = self.make_recording()
        times[3000:] += 1.0
        times[6000:] += 1.0

        with patch(
            HELPER_MODULE + "._extract_epoch_ibi",
            return_value=np.full(3000, 0.8, dtype=np.float32),
        ) as extract:
            x, labels = task.build_night(bvp, ibi, stages, timestamps=times)

        self.assertEqual(extract.call_count, 3)

        np.testing.assert_array_equal(x, np.full((3, 750), 0.8, dtype=np.float32))
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_missing_dependency_propagates(self):
        task = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
        )

        bvp, ibi, stages, times = self.make_recording()

        with patch.dict("sys.modules", {"neurokit2": None}):
            with self.assertRaisesRegex(ImportError, "NeuroKit2"):
                task.build_night(bvp, ibi, stages, timestamps=times)

    def test_failed_epoch_preserves_alignment(self):
        task = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
            add_mask=True,
        )

        bvp, ibi, stages, times = self.make_recording()

        valid = np.full(3000, 0.8, dtype=np.float32)

        with patch(
            TASK_MODULE + "._contextual_epoch_ibi",
            side_effect=[
                valid,
                RuntimeError("Synthetic extraction failure"),
                valid,
            ],
        ):
            x, labels = task.build_night(bvp, ibi, stages, timestamps=times)

        self.assertEqual(x.shape, (3, 2, 750))
        np.testing.assert_array_equal(labels, [0, 1, 2])
        np.testing.assert_array_equal(x[1], np.zeros((2, 750)))
        np.testing.assert_array_equal(x[0, 1], np.ones(750))
        np.testing.assert_array_equal(x[2, 1], np.ones(750))

    def test_validity_mask_and_missing_fill(self):
        task = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
            add_mask=True,
            fill="median",
        )

        bvp, ibi, stages, times = self.make_recording()

        values = np.full(3000, 0.8, dtype=np.float32)
        values[:400] = np.nan

        with patch(
            TASK_MODULE + "._contextual_epoch_ibi",
            return_value=values,
        ):
            x, labels = task.build_night(bvp, ibi, stages, timestamps=times)

        self.assertEqual(x.shape, (3, 2, 750))
        self.assertTrue(np.isfinite(x).all())

        np.testing.assert_allclose(x[:, 0], 0.8)
        np.testing.assert_array_equal(x[:, 1, :100], np.zeros((3, 100)))
        np.testing.assert_array_equal(x[:, 1, 100:], np.ones((3, 650)))
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_recording_selection_and_windowing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for fs in (64, 100):
                bvp, ibi, stages, times = self.make_recording(fs)

                pd.DataFrame(
                    {
                        "BVP": bvp,
                        "IBI": ibi,
                        "Sleep_Stage": stages,
                        "TIMESTAMP": times,
                    }
                ).to_csv(root / f"recording_{fs}.csv", index=False)

            event = SimpleNamespace(
                file_64hz=str(root / "recording_64.csv"),
                file_100hz=str(root / "recording_100.csv"),
            )

            patient = SimpleNamespace(
                patient_id="S_SYNTHETIC",
                get_events=lambda **kwargs: [event],
            )

            task = SleepStagingDREAMT(
                bvp_backend="neurokit2",
                context_seconds=5,
                recording_rate=100,
                window_epochs=2,
            )

            with patch(
                TASK_MODULE + "._contextual_epoch_ibi",
                return_value=np.full(3000, 0.8, dtype=np.float32),
            ) as extract:
                samples = task(patient)

            self.assertEqual(len(samples), 1)
            self.assertEqual(extract.call_count, 3)
            self.assertEqual(samples[0]["ibi"].shape, (2, 750))
            self.assertEqual(samples[0]["window_idx"], 0)

            np.testing.assert_array_equal(samples[0]["label"], [0, 1])

            args = extract.call_args_list[0].args
            self.assertEqual(len(args[0]), 9000)
            self.assertEqual(args[4], 100.0)
            self.assertEqual(args[6], 5)

            np.testing.assert_allclose(np.diff(args[1]), 0.01, atol=1e-8)

    def test_missing_selected_recording(self):
        task = SleepStagingDREAMT(recording_rate=100)

        event = SimpleNamespace(file_100hz=None)

        patient = SimpleNamespace(
            patient_id="S_SYNTHETIC",
            get_events=lambda **kwargs: [event],
        )

        self.assertEqual(task(patient), [])

    def test_actual_neurokit2_pipeline(self):
        try:
            import neurokit2  # noqa: F401
        except ImportError:
            self.skipTest("Optional NeuroKit2 dependency unavailable.")

        task = SleepStagingDREAMT(
            bvp_backend="neurokit2",
            recording_rate=100,
            context_seconds=5,
        )

        bvp, ibi, stages, times = self.make_recording()

        x, labels = task.build_night(bvp, ibi, stages, timestamps=times)

        self.assertEqual(x.shape, (3, 750))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x > 0).any())

        np.testing.assert_array_equal(labels, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
