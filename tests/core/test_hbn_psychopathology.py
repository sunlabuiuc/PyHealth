"""Tests for HBNPsychopathologyRegression, on synthetic BDF recordings."""

import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pyhealth.tasks import HBNPsychopathologyRegression
from pyhealth.tasks.hbn_psychopathology import read_hbn_recording
from tests.core.hbn_test_utils import CHANNELS, SFREQ, signal, write_bdf


@dataclass
class _Event:
    signal_file: str
    bids_task: str = "RestingState"
    availability: str = "available"
    release: str = "R1"
    sex: str = "F"
    age: str = "10.5"
    p_factor: str = "0.5"
    attention: str = "-1.0"
    internalizing: str = "n/a"
    externalizing: str = "0.25"


class _Patient:
    def __init__(self, patient_id, events):
        self.patient_id = patient_id
        self._events = events

    def get_events(self, event_type=None):
        return self._events


class TestHBNPsychopathologyRegression(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _bdf(self, name, seconds, offset=0):
        path = self.dir / name
        write_bdf(path, signal(seconds, offset))
        return str(path)

    def test_schema_and_invalid_arguments(self):
        task = HBNPsychopathologyRegression()
        self.assertEqual(task.input_schema, {"signal": "tensor"})
        self.assertEqual(task.output_schema, {"score": "regression"})
        with self.assertRaisesRegex(ValueError, "target must be"):
            HBNPsychopathologyRegression(target="anxiety")
        with self.assertRaisesRegex(ValueError, "window_sec"):
            HBNPsychopathologyRegression(window_sec=0)
        with self.assertRaisesRegex(ValueError, "max_windows_per_recording"):
            HBNPsychopathologyRegression(max_windows_per_recording=0)

    def test_read_recording_in_microvolts(self):
        data, names, sfreq = read_hbn_recording(self._bdf("a_eeg.bdf", 3, offset=7))
        self.assertEqual(names, list(CHANNELS))
        self.assertEqual(sfreq, SFREQ)
        np.testing.assert_allclose(data, signal(3, offset=7), atol=1e-6)
        with self.assertRaisesRegex(ValueError, ".bdf or .edf"):
            read_hbn_recording(str(self.dir / "a_eeg.set"))

    def test_consecutive_windows_and_targets(self):
        events = [_Event(self._bdf("rest_eeg.bdf", 5))]
        samples = HBNPsychopathologyRegression()(_Patient("p1", events))
        # 5 s at 100 Hz -> two 2 s windows; the last second is dropped.
        self.assertEqual(len(samples), 2)
        first, second = samples
        self.assertEqual(first["signal"].shape, (3, 200))
        self.assertEqual(first["signal"].dtype, np.float32)
        # Channel c holds 1000 * c plus the second index.
        np.testing.assert_allclose(first["signal"][1, [0, 199]], [1000, 1001])
        np.testing.assert_allclose(second["signal"][0, [0, 199]], [2, 3])
        self.assertEqual([s["window_index"] for s in samples], [0, 1])
        self.assertEqual(first["score"], 0.5)
        self.assertEqual(first["patient_id"], "p1")
        self.assertEqual(first["release"], "R1")
        self.assertEqual(first["record_id"], "rest_eeg.bdf")
        self.assertEqual(first["age"], 10.5)
        task = HBNPsychopathologyRegression(target="externalizing", window_sec=1.0)
        samples = task(_Patient("p1", events))
        self.assertEqual(len(samples), 5)
        self.assertEqual(samples[0]["score"], 0.25)
        self.assertEqual(samples[0]["signal"].shape, (3, 100))

    def test_window_cap_other_task_and_order(self):
        events = [
            _Event(self._bdf("b_eeg.bdf", 6, offset=100)),
            _Event(self._bdf("a_eeg.bdf", 6)),
            _Event(self._bdf("movie_eeg.bdf", 6), bids_task="DespicableMe"),
        ]
        task = HBNPsychopathologyRegression(max_windows_per_recording=2)
        samples = task(_Patient("p1", events))
        self.assertEqual(len(samples), 4)
        self.assertEqual(
            [s["record_id"] for s in samples],
            ["a_eeg.bdf", "a_eeg.bdf", "b_eeg.bdf", "b_eeg.bdf"],
        )

    def test_skips_are_counted(self):
        events = [
            _Event(self._bdf("ok_eeg.bdf", 2)),
            _Event(self._bdf("short_eeg.bdf", 1)),
            _Event(self._bdf("caution_eeg.bdf", 2), availability="caution"),
        ]
        task = HBNPsychopathologyRegression(allowed_availability=("available",))
        with self.assertLogs("pyhealth.tasks.hbn_psychopathology", "INFO") as logs:
            samples = task(_Patient("p1", events))
        self.assertEqual([s["record_id"] for s in samples], ["ok_eeg.bdf"])
        self.assertIn("'availability': 1", logs.output[-1])
        self.assertIn("'too short': 1", logs.output[-1])
        # Without the filter, the caution recording is kept.
        self.assertEqual(len(HBNPsychopathologyRegression()(_Patient("p1", events))), 2)

    def test_missing_target_skips_the_participant(self):
        events = [_Event(self._bdf("rest_eeg.bdf", 4))]
        task = HBNPsychopathologyRegression(target="internalizing")
        with self.assertLogs("pyhealth.tasks.hbn_psychopathology", "INFO") as logs:
            self.assertEqual(task(_Patient("p1", events)), [])
        self.assertIn("'no target': 1", logs.output[-1])
        events = [_Event(self._bdf("nan_eeg.bdf", 4), p_factor="nan")]
        self.assertEqual(HBNPsychopathologyRegression()(_Patient("p1", events)), [])

    def test_unreadable_recording_is_skipped_with_a_warning(self):
        bad = self.dir / "bad_eeg.bdf"
        bad.write_bytes(b"not a bdf")
        events = [_Event(str(bad)), _Event(self._bdf("ok_eeg.bdf", 2))]
        with self.assertLogs("pyhealth.tasks.hbn_psychopathology", "WARNING") as logs:
            samples = HBNPsychopathologyRegression()(_Patient("p1", events))
        self.assertEqual(len(samples), 1)
        self.assertIn("bad_eeg.bdf", logs.output[0])

    def test_unknown_age_is_nan(self):
        events = [_Event(self._bdf("rest_eeg.bdf", 2), age="n/a")]
        samples = HBNPsychopathologyRegression()(_Patient("p1", events))
        self.assertTrue(np.isnan(samples[0]["age"]))


if __name__ == "__main__":
    unittest.main()
