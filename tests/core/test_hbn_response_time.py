"""Tests for HBNResponseTimeRegression, on synthetic BDF and events files."""

import math
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pyhealth.datasets import HBNEEGDataset, PatientSplit
from pyhealth.tasks import HBNResponseTimeRegression
from pyhealth.tasks.hbn_response_time import events_file_for, read_ccd_trials
from tests.core.hbn_test_utils import signal, write_bdf, write_release

CCD = "contrastChangeDetection"

# Two complete trials closed by a third start: stimulus at 2.0 s answered at
# 3.2 s with the right hand, stimulus at 6.0 s answered at 6.9 s with the
# wrong hand.
TWO_TRIALS = [
    (0.0, "break cnt", "n/a"),
    (1.0, "contrastTrial_start", "n/a"),
    (2.0, "right_target", "n/a"),
    (3.2, "right_buttonPress", "smiley_face"),
    (5.0, "contrastTrial_start", "n/a"),
    (6.0, "left_target", "n/a"),
    (6.9, "right_buttonPress", "sad_face"),
    (8.0, "contrastTrial_start", "n/a"),
]


def write_events(path: Path, rows) -> Path:
    """Write ``(onset, value, feedback)`` rows as a BIDS events file."""
    lines = ["onset\tduration\tvalue\tevent_code\tfeedback"]
    lines += [
        f"{onset}\tn/a\t{value}\t0\t{feedback}" for onset, value, feedback in rows
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@dataclass
class _Event:
    signal_file: str
    bids_task: str = CCD
    availability: str = "available"
    release: str = "R1"
    sex: str = "F"
    age: str = "10.5"


class _Patient:
    def __init__(self, patient_id, events):
        self.patient_id = patient_id
        self._events = events

    def get_events(self, event_type=None):
        return self._events


class TestEventsAndTrials(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_events_file_for(self):
        self.assertEqual(
            events_file_for("/d/sub-A_task-x_run-2_eeg.bdf").name,
            "sub-A_task-x_run-2_events.tsv",
        )
        self.assertEqual(
            events_file_for("sub-A_task-x_eeg.EDF").name, "sub-A_task-x_events.tsv"
        )
        with self.assertRaisesRegex(ValueError, "_eeg.bdf"):
            events_file_for("sub-A_task-x.bdf")

    def test_trial_table_follows_eegdash(self):
        rows = [
            (1.0, "contrastTrial_start", "n/a"),
            (2.0, "right_target", "n/a"),
            (3.0, "right_buttonPress", "smiley_face"),
            # Trial 2: a stimulus, no press before the next trial.
            (5.0, "contrastTrial_start", "n/a"),
            (6.0, "left_target", "n/a"),
            # Trial 3: a late press before the stimulus is ignored; the first
            # press after it counts, here with the wrong hand.
            (8.4, "contrastTrial_start", "n/a"),
            (8.45, "right_buttonPress", "non_target"),
            (9.0, "left_target", "n/a"),
            (10.0, "right_buttonPress", "sad_face"),
            (10.2, "left_buttonPress", "smiley_face"),
            # Trial 4: a press without stimulus, timed from the trial start.
            (12.0, "contrastTrial_start", "n/a"),
            (12.5, "left_buttonPress", "non_target"),
            # Trial 5: the last start, without end_experiment, is dropped.
            (14.0, "contrastTrial_start", "n/a"),
            (15.0, "left_target", "n/a"),
        ]
        # Shuffled rows: the table sorts them by onset.
        path = write_events(self.dir / "a_events.tsv", rows[::-1])
        trials = read_ccd_trials(path)
        self.assertEqual(len(trials), 4)
        first, second, third, fourth = trials
        self.assertEqual((first["trial_start"], first["trial_stop"]), (1.0, 5.0))
        self.assertAlmostEqual(first["response_time"], 1.0)
        self.assertIs(first["correct"], True)
        self.assertEqual(first["response_type"], "right_buttonPress")
        self.assertEqual(second["stimulus_onset"], 6.0)
        self.assertIsNone(second["response_onset"])
        self.assertIsNone(second["response_time"])
        self.assertEqual(third["response_onset"], 10.0)
        self.assertAlmostEqual(third["response_time"], 1.0)
        self.assertIs(third["correct"], False)
        self.assertIsNone(fourth["stimulus_onset"])
        self.assertEqual(fourth["response_onset"], 12.5)
        self.assertIsNone(fourth["response_time"])
        self.assertIsNone(fourth["correct"])
        # end_experiment after the last start closes the last trial.
        path = write_events(
            self.dir / "b_events.tsv", rows + [(20.0, "end_experiment", "n/a")]
        )
        trials = read_ccd_trials(path)
        self.assertEqual(len(trials), 5)
        self.assertEqual(
            (trials[-1]["trial_start"], trials[-1]["trial_stop"]), (14.0, 20.0)
        )

    def test_bad_events_files_raise(self):
        path = self.dir / "c_events.tsv"
        path.write_text("onset\tduration\n1.0\tn/a\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "onset and value"):
            read_ccd_trials(path)
        path = write_events(
            self.dir / "d_events.tsv", [("soon", "contrastTrial_start", "n/a")]
        )
        with self.assertRaisesRegex(ValueError, "not a number"):
            read_ccd_trials(path)
        path = write_events(
            self.dir / "e_events.tsv", [("nan", "contrastTrial_start", "n/a")]
        )
        with self.assertRaisesRegex(ValueError, "not finite"):
            read_ccd_trials(path)
        empty = self.dir / "f_events.tsv"
        empty.write_text("", encoding="utf-8")
        self.assertEqual(read_ccd_trials(empty), [])


class TestHBNResponseTimeRegression(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _recording(self, name, seconds, rows=TWO_TRIALS):
        path = self.dir / f"{name}_eeg.bdf"
        write_bdf(path, signal(seconds))
        if rows is not None:
            write_events(events_file_for(path), rows)
        return str(path)

    def test_schema_and_invalid_arguments(self):
        task = HBNResponseTimeRegression()
        self.assertEqual(task.input_schema, {"signal": "tensor"})
        self.assertEqual(task.output_schema, {"response_time": "regression"})
        with self.assertRaisesRegex(ValueError, "window_sec"):
            HBNResponseTimeRegression(window_sec=0)
        with self.assertRaisesRegex(ValueError, "window_sec"):
            HBNResponseTimeRegression(window_sec=float("nan"))
        with self.assertRaisesRegex(ValueError, "window_offset_sec"):
            HBNResponseTimeRegression(window_offset_sec=float("inf"))
        with self.assertRaisesRegex(ValueError, "min_response_time"):
            HBNResponseTimeRegression(min_response_time=-0.1)

    def test_one_window_per_trial_after_the_stimulus(self):
        events = [_Event(self._recording("ccd_run-1", 10))]
        samples = HBNResponseTimeRegression()(_Patient("p1", events))
        self.assertEqual(len(samples), 2)
        first, second = samples
        self.assertEqual(first["signal"].shape, (3, 200))
        self.assertEqual(first["signal"].dtype, np.float32)
        # The window starts 0.5 s after the stimulus at 2.0 s: samples 250 to
        # 449, where channel c holds 1000 * c plus the second index.
        np.testing.assert_allclose(first["signal"][0, [0, 49, 50, 199]], [2, 2, 3, 4])
        np.testing.assert_allclose(first["signal"][2, 0], 2002)
        self.assertAlmostEqual(first["response_time"], 1.2)
        self.assertEqual(first["trial_index"], 0)
        self.assertEqual(first["stimulus_onset"], 2.0)
        self.assertEqual(first["correct"], 1.0)
        self.assertEqual(first["record_id"], "ccd_run-1_eeg.bdf")
        self.assertEqual(
            (first["patient_id"], first["release"], first["age"]), ("p1", "R1", 10.5)
        )
        self.assertAlmostEqual(second["response_time"], 0.9)
        self.assertEqual(second["correct"], 0.0)
        np.testing.assert_allclose(second["signal"][0, 0], 6)
        # Another window: 1 s from the stimulus itself.
        task = HBNResponseTimeRegression(window_offset_sec=0.0, window_sec=1.0)
        first = task(_Patient("p1", events))[0]
        self.assertEqual(first["signal"].shape, (3, 100))
        np.testing.assert_allclose(first["signal"][0, [0, 99]], [2, 2])

    def test_filters_are_counted(self):
        events = [_Event(self._recording("ccd_run-1", 10))]
        task = HBNResponseTimeRegression(min_response_time=1.0)
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            samples = task(_Patient("p1", events))
        self.assertEqual([s["trial_index"] for s in samples], [0])
        self.assertIn("'too fast': 1", logs.output[-1])
        task = HBNResponseTimeRegression(correct_only=True)
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            samples = task(_Patient("p1", events))
        self.assertEqual([s["trial_index"] for s in samples], [0])
        self.assertIn("'not correct': 1", logs.output[-1])

    def test_trials_without_stimulus_or_response_are_counted(self):
        rows = [
            (1.0, "contrastTrial_start", "n/a"),
            (2.0, "left_target", "n/a"),
            (4.0, "contrastTrial_start", "n/a"),
            (4.5, "left_buttonPress", "non_target"),
            (6.0, "contrastTrial_start", "n/a"),
        ]
        events = [_Event(self._recording("ccd_run-1", 10, rows))]
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            self.assertEqual(HBNResponseTimeRegression()(_Patient("p1", events)), [])
        self.assertIn("'no stimulus': 1", logs.output[-1])
        self.assertIn("'no response': 1", logs.output[-1])

    def test_windows_outside_the_recording_are_skipped(self):
        # 8 s: the second window would end at 8.5 s.
        events = [_Event(self._recording("ccd_run-1", 8))]
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            samples = HBNResponseTimeRegression()(_Patient("p1", events))
        self.assertEqual([s["trial_index"] for s in samples], [0])
        self.assertIn("'outside recording': 1", logs.output[-1])
        # A window that would start before the recording.
        task = HBNResponseTimeRegression(window_offset_sec=-3.0)
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            samples = task(_Patient("p1", events))
        self.assertEqual([s["trial_index"] for s in samples], [1])
        self.assertIn("'outside recording': 1", logs.output[-1])

    def test_recordings_skipped_and_order(self):
        events = [
            _Event(self._recording("b_run-1", 10)),
            _Event(self._recording("a_run-1", 10)),
            _Event(self._recording("rest", 10), bids_task="RestingState"),
            _Event(self._recording("noevents_run-1", 10, rows=None)),
            _Event(self._recording("caution_run-1", 10), availability="caution"),
        ]
        task = HBNResponseTimeRegression(allowed_availability=("available",))
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            samples = task(_Patient("p1", events))
        self.assertEqual(
            [s["record_id"] for s in samples],
            ["a_run-1_eeg.bdf"] * 2 + ["b_run-1_eeg.bdf"] * 2,
        )
        self.assertIn("'availability': 1", logs.output[-1])
        self.assertIn("'no events file': 1", logs.output[-1])

    def test_unreadable_files_are_skipped_with_a_warning(self):
        bad_signal = self.dir / "bad_run-1_eeg.bdf"
        bad_signal.write_bytes(b"not a bdf")
        write_events(events_file_for(bad_signal), TWO_TRIALS)
        bad_events = self._recording("badevents_run-1", 10)
        events_file_for(bad_events).write_text(
            "onset\tvalue\nsoon\tx\n", encoding="utf-8"
        )
        events = [
            _Event(str(bad_signal)),
            _Event(bad_events),
            _Event(self._recording("ok_run-1", 10)),
        ]
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "WARNING") as logs:
            samples = HBNResponseTimeRegression()(_Patient("p1", events))
        self.assertEqual({s["record_id"] for s in samples}, {"ok_run-1_eeg.bdf"})
        self.assertEqual(len(logs.output), 2)
        self.assertTrue(any("bad_run-1_eeg.bdf" in line for line in logs.output))
        self.assertTrue(
            any("badevents_run-1_events.tsv" in line for line in logs.output)
        )

    def test_recording_without_eeg_suffix_is_skipped_with_a_warning(self):
        odd = self.dir / "odd_run-1.bdf"
        write_bdf(odd, signal(10))
        events = [_Event(str(odd)), _Event(self._recording("ok_run-1", 10))]
        task = HBNResponseTimeRegression()
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            samples = task(_Patient("p1", events))
        self.assertEqual({s["record_id"] for s in samples}, {"ok_run-1_eeg.bdf"})
        self.assertTrue(any("odd_run-1.bdf" in line for line in logs.output))
        self.assertIn("'unreadable': 1", logs.output[-1])

    def test_correct_only_drops_unknown_feedback(self):
        rows = [
            r if r[1] != "right_buttonPress" else (r[0], r[1], "n/a")
            for r in TWO_TRIALS
        ]
        events = [_Event(self._recording("ccd_run-1", 10, rows))]
        task = HBNResponseTimeRegression(correct_only=True)
        with self.assertLogs("pyhealth.tasks.hbn_response_time", "INFO") as logs:
            self.assertEqual(task(_Patient("p1", events)), [])
        self.assertIn("'not correct': 2", logs.output[-1])

    def test_unknown_feedback_and_age_are_nan(self):
        rows = [
            r if r[1] != "right_buttonPress" else (r[0], r[1], "n/a")
            for r in TWO_TRIALS
        ]
        events = [_Event(self._recording("ccd_run-1", 10, rows), age="n/a")]
        sample = HBNResponseTimeRegression()(_Patient("p1", events))[0]
        self.assertTrue(math.isnan(sample["correct"]))
        self.assertTrue(math.isnan(sample["age"]))
        # An empty or missing age is unknown too.
        for age in ("", None):
            events = [_Event(self._recording("ccd_run-2", 10), age=age)]
            sample = HBNResponseTimeRegression()(_Patient("p1", events))[0]
            self.assertTrue(math.isnan(sample["age"]))


class TestSetTask(unittest.TestCase):
    """The full path through HBNEEGDataset.set_task, processors included."""

    def test_set_task_with_patient_split(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        subjects = [f"sub-NDARX{i}" for i in range(4)]
        folder = write_release(
            root,
            "R1",
            [
                {"participant_id": s, "contrastChangeDetection_1": "available"}
                for s in subjects
            ],
            [(s, CCD, 1, 10) for s in subjects]
            + [(subjects[0], "RestingState", None, 4)],
        )
        for s in subjects:
            name = f"{s}_task-{CCD}_run-1_events.tsv"
            write_events(folder / s / "eeg" / name, TWO_TRIALS)
        # On Windows the sample chunks stay mapped until the datasets are
        # garbage collected, so the cache gets its own lenient directory.
        cache = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(cache.cleanup)
        dataset = HBNEEGDataset(root=str(root), cache_dir=cache.name, num_workers=1)
        task = HBNResponseTimeRegression()
        samples = dataset.set_task(task)
        self.addCleanup(samples.close)
        # Two trials per recording, four recordings; the resting state is not used.
        self.assertEqual(len(samples), 8)
        first = samples[0]
        self.assertEqual(tuple(first["signal"].shape), (3, 200))
        self.assertEqual(tuple(first["response_time"].shape), (1,))
        self.assertEqual(samples.output_schema, {"response_time": "regression"})
        parts = dataset.set_task(task, split=PatientSplit(ratios=(0.5, 0.5), seed=0))
        for part in parts:
            self.addCleanup(part.close)
        ids = [{s["patient_id"] for s in part} for part in parts]
        self.assertFalse(ids[0] & ids[1])
        self.assertEqual(sum(len(part) for part in parts), 8)


if __name__ == "__main__":
    unittest.main()
