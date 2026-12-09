"""Synthetic regression tests for DREAMT IBI preprocessing."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pyhealth.tasks._dreamt_ibi import (
    _contextual_epoch_ibi,
    _extract_epoch_ibi,
)


MODULE = "pyhealth.tasks._dreamt_ibi"


class TestEpochIBI(unittest.TestCase):
    def setUp(self):
        self.bvp = np.sin(np.arange(3000) / 10)

    def _extract_with_peaks(self, peaks):
        backend = SimpleNamespace(
            ppg_process=lambda *args, **kwargs: (None, {"PPG_Peaks": peaks})
        )
        with patch.dict("sys.modules", {"neurokit2": backend}):
            return _extract_epoch_ibi(self.bvp, 100, 2.0)

    def test_valid_intervals(self):
        result = self._extract_with_peaks([20, 100, 190])
        self.assertEqual(result.shape, (3000,))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isnan(result[:20]).all())
        np.testing.assert_allclose(result[20:100], 0.8)
        np.testing.assert_allclose(result[100:190], 0.9)
        self.assertTrue(np.isnan(result[190:]).all())

    def test_long_intervals_are_missing(self):
        result = self._extract_with_peaks([20, 220, 300])
        self.assertTrue(np.isnan(result[20:220]).all())
        np.testing.assert_allclose(result[220:300], 0.8)

    def test_invalid_peaks(self):
        for peaks in (
            [],
            [20],
            [-1, 100],
            [20, 3000],
            [100, 20],
            [20, 20],
            [[20, 100]],
        ):
            with self.subTest(peaks=peaks):
                result = self._extract_with_peaks(peaks)
                self.assertTrue(np.isnan(result).all())

    def test_constant_and_nonfinite_signals(self):
        backend = SimpleNamespace()
        with patch.dict("sys.modules", {"neurokit2": backend}):
            for signal in (
                np.zeros(3000),
                np.full(3000, np.nan),
                np.full(3000, np.inf),
                np.array([]),
            ):
                result = _extract_epoch_ibi(signal, 100, 2.0)
                self.assertEqual(result.shape, signal.shape)
                self.assertTrue(np.isnan(result).all())

    def test_missing_dependency(self):
        with patch.dict("sys.modules", {"neurokit2": None}):
            with self.assertRaisesRegex(ImportError, "NeuroKit2"):
                _extract_epoch_ibi(self.bvp, 100, 2.0)

    @unittest.skipUnless(
        importlib.util.find_spec("neurokit2") is not None,
        "Optional NeuroKit2 dependency is not installed",
    )
    def test_actual_neurokit2_extraction(self):
        t = np.arange(3000) / 100
        bvp = np.sin(2 * np.pi * 1.25 * t)
        bvp += 0.3 * np.sin(4 * np.pi * 1.25 * t)
        result = _extract_epoch_ibi(bvp, 100, 2.0)
        valid = result[np.isfinite(result)]
        self.assertGreater(valid.size, 0)
        self.assertTrue((valid > 0).all())
        self.assertTrue((valid < 2.0).all())
        self.assertAlmostEqual(float(np.median(valid)), 0.8, delta=0.15)


class TestContextualEpochIBI(unittest.TestCase):
    def setUp(self):
        self.bvp = np.sin(np.arange(9000) / 10)
        self.timestamps = np.arange(9000) / 100
        self.baseline = np.full(3000, 0.8, dtype=np.float32)

    def _run(self, timestamps, context=5, start=3000, end=6000):
        return _contextual_epoch_ibi(
            self.bvp,
            timestamps,
            start,
            end,
            100,
            2.0,
            context,
        )

    def test_zero_context(self):
        with patch(
            MODULE + "._extract_epoch_ibi",
            return_value=self.baseline,
        ) as extract:
            result = self._run(self.timestamps, context=0)

        extract.assert_called_once()
        np.testing.assert_array_equal(result, self.baseline)

    def test_context_crop(self):
        expanded = np.linspace(0.1, 1.5, 4000, dtype=np.float32)
        with patch(
            MODULE + "._extract_epoch_ibi",
            side_effect=[self.baseline, expanded],
        ) as extract:
            result = self._run(self.timestamps)

        self.assertEqual(extract.call_count, 2)
        np.testing.assert_array_equal(
            extract.call_args_list[1].args[0],
            self.bvp[2500:6500],
        )
        np.testing.assert_array_equal(result, expanded[500:3500])

    def test_missing_or_invalid_timestamps(self):
        discontinuous = self.timestamps.copy()
        discontinuous[2800:] += 1

        nonfinite = self.timestamps.copy()
        nonfinite[2800] = np.nan

        for timestamps in (
            None,
            self.timestamps[:-1],
            discontinuous,
            nonfinite,
        ):
            with self.subTest(timestamps=timestamps is None):
                with patch(
                    MODULE + "._extract_epoch_ibi",
                    return_value=self.baseline,
                ) as extract:
                    result = self._run(timestamps)

                extract.assert_called_once()
                np.testing.assert_array_equal(result, self.baseline)

    def test_nonfinite_context_signal(self):
        self.bvp[2800] = np.nan
        with patch(
            MODULE + "._extract_epoch_ibi",
            return_value=self.baseline,
        ) as extract:
            result = self._run(self.timestamps)

        extract.assert_called_once()
        np.testing.assert_array_equal(result, self.baseline)

    def test_context_extraction_failure(self):
        with patch(
            MODULE + "._extract_epoch_ibi",
            side_effect=[
                self.baseline,
                RuntimeError("Synthetic failure"),
            ],
        ):
            result = self._run(self.timestamps)

        np.testing.assert_array_equal(result, self.baseline)

    def test_context_import_error_propagates(self):
        with patch(
            MODULE + "._extract_epoch_ibi",
            side_effect=[
                self.baseline,
                ImportError("NeuroKit2"),
            ],
        ):
            with self.assertRaisesRegex(ImportError, "NeuroKit2"):
                self._run(self.timestamps)

    def test_invalid_context_candidates(self):
        for candidate in (
            np.zeros(100, dtype=np.float32),
            np.full(4000, np.nan, dtype=np.float32),
            np.full(4000, np.inf, dtype=np.float32),
            np.full(4000, -0.1, dtype=np.float32),
            np.full(4000, 2.0, dtype=np.float32),
            np.zeros(4000, dtype=np.float32),
        ):
            with self.subTest(shape=candidate.shape):
                with patch(
                    MODULE + "._extract_epoch_ibi",
                    side_effect=[self.baseline, candidate],
                ):
                    result = self._run(self.timestamps)

                np.testing.assert_array_equal(result, self.baseline)

    def test_recording_boundaries(self):
        expanded = np.full(3500, 0.9, dtype=np.float32)

        with patch(
            MODULE + "._extract_epoch_ibi",
            side_effect=[
                self.baseline,
                expanded,
                self.baseline,
                expanded,
            ],
        ) as extract:
            first = self._run(self.timestamps, start=0, end=3000)
            last = self._run(self.timestamps, start=6000, end=9000)

        np.testing.assert_array_equal(
            extract.call_args_list[1].args[0],
            self.bvp[:3500],
        )
        np.testing.assert_array_equal(
            extract.call_args_list[3].args[0],
            self.bvp[5500:],
        )
        self.assertEqual(first.shape, (3000,))
        self.assertEqual(last.shape, (3000,))
        np.testing.assert_allclose(first, 0.9)
        np.testing.assert_allclose(last, 0.9)


if __name__ == "__main__":
    unittest.main()
