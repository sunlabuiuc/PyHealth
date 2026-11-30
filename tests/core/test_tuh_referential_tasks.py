"""Tests for the referential-channel TUAB and TUEV tasks, on synthetic signals."""

import unittest
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from pyhealth.tasks import (
    EEGAbnormalTUAB,
    EEGAbnormalTUABReferential,
    EEGEventsTUEV,
    EEGEventsTUEVReferential,
)
from pyhealth.tasks.tuh_referential_tasks import (
    TUH_REFERENTIAL_CHANNELS,
    missing_referential_channels,
    select_referential_channels,
)

FS = 200
PARENT_LOGGER = "pyhealth.tasks.temple_university_EEG_tasks"
EDF_CHANNELS = [f"EEG {name}-REF" for name in TUH_REFERENTIAL_CHANNELS]
# Channels found in TUH recordings that the tasks must leave out.
EXTRA_CHANNELS = ["EEG EKG1-REF", "EEG ROC-REF", "PHOTIC-REF"]


@dataclass
class _DummyEvent:
    signal_file: str
    label: str = "normal"


class _DummyPatient:
    def __init__(self, patient_id: str, events: list[_DummyEvent]):
        self.patient_id = patient_id
        self._events = events

    def get_events(self, event_type=None) -> list[_DummyEvent]:
        # Every dummy event belongs to the train split, so it is read once.
        return [] if event_type == "eval" else self._events


class _Raw:
    def __init__(self, ch_names):
        self.info = {"ch_names": ch_names}


def _recording(n_samples, drop=(), seed=0):
    """A shuffled recording whose channel ``i`` is filled with the value ``i``.

    Args:
        n_samples: Samples per channel.
        drop: Channel names to leave out.
        seed: Seed of the channel shuffle.

    Returns:
        ``(data, ch_names)``; ``data[r]`` holds the position of ``ch_names[r]``
        in ``EDF_CHANNELS`` (or a negative value for an extra channel).
    """
    names = [n for n in EDF_CHANNELS + EXTRA_CHANNELS if n not in drop]
    np.random.default_rng(seed).shuffle(names)
    values = [
        EDF_CHANNELS.index(n) if n in EDF_CHANNELS else -1.0 - EXTRA_CHANNELS.index(n)
        for n in names
    ]
    data = np.asarray(values, dtype=float)[:, None] * np.ones((1, n_samples))
    return data, names


class TestReferentialChannels(unittest.TestCase):
    def test_channel_list_is_the_labram_order(self):
        self.assertEqual(len(TUH_REFERENTIAL_CHANNELS), 23)
        self.assertEqual(len(set(TUH_REFERENTIAL_CHANNELS)), 23)
        self.assertEqual(TUH_REFERENTIAL_CHANNELS[:4], ("FP1", "FP2", "F3", "F4"))
        self.assertEqual(TUH_REFERENTIAL_CHANNELS[-4:], ("CZ", "PZ", "T1", "T2"))

    def test_select_reorders_and_drops_extra_channels(self):
        data, names = _recording(n_samples=5)
        out = select_referential_channels(data, names)
        self.assertEqual(out.shape, (23, 5))
        np.testing.assert_array_equal(out[:, 0], np.arange(23.0))

    def test_missing_channels_are_listed(self):
        _, names = _recording(5, drop=("EEG A1-REF", "EEG T2-REF"))
        self.assertEqual(
            missing_referential_channels(names), ["EEG A1-REF", "EEG T2-REF"]
        )
        self.assertEqual(missing_referential_channels(EDF_CHANNELS), [])
        with self.assertRaisesRegex(KeyError, "EEG A1-REF, EEG T2-REF"):
            select_referential_channels(np.zeros((len(names), 5)), names)


class TestEEGAbnormalTUABReferential(unittest.TestCase):
    def _patient(self, label="abnormal", n_events=1):
        events = [_DummyEvent(f"/dummy/rec{i}.edf", label) for i in range(n_events)]
        return _DummyPatient("patient-0", events)

    def _run(self, task, patient, recordings):
        """Run ``task`` with ``read_edf_uv`` returning ``recordings`` in turn."""
        side_effect = [(data, names, float(FS)) for data, names in recordings]
        with patch(f"{PARENT_LOGGER}.read_edf_uv", side_effect=side_effect):
            return task(patient)

    def test_schema_and_defaults(self):
        task = EEGAbnormalTUABReferential()
        self.assertIsInstance(task, EEGAbnormalTUAB)
        self.assertEqual(task.task_name, "EEG_abnormal_referential")
        self.assertNotEqual(task.task_name, EEGAbnormalTUAB.task_name)
        self.assertEqual(task.input_schema, {"signal": "tensor"})
        self.assertEqual(task.output_schema, {"label": "multiclass"})
        self.assertIsNone(task.normalization)
        self.assertEqual(
            EEGAbnormalTUABReferential(compute_stft=True).input_schema,
            {"signal": "tensor", "stft": "tensor"},
        )
        # The parent task keeps its own schema.
        self.assertEqual(
            EEGAbnormalTUAB.input_schema, {"signal": "tensor", "stft": "tensor"}
        )

    def test_windows_hold_the_23_channels_in_order(self):
        task = EEGAbnormalTUABReferential()
        samples = self._run(task, self._patient(), [_recording(FS * 25)])
        self.assertEqual(len(samples), 2)  # 25 s -> two 10 s windows
        for i, sample in enumerate(samples):
            self.assertEqual(tuple(sample["signal"].shape), (23, 2000))
            np.testing.assert_array_equal(
                sample["signal"][:, 0].numpy(), np.arange(23.0)
            )
            self.assertEqual(sample["label"], 1)
            self.assertEqual(sample["patient_id"], "patient-0")
            self.assertEqual(sample["split"], "train")
            self.assertEqual(sample["segment_id"], str(i))
            self.assertEqual(sample["start_time"], i * 2000)
            self.assertNotIn("stft", sample)

    def test_normal_label_and_short_recording(self):
        task = EEGAbnormalTUABReferential()
        samples = self._run(task, self._patient("normal"), [_recording(FS * 10)])
        self.assertEqual([s["label"] for s in samples], [0])
        samples = self._run(task, self._patient("normal"), [_recording(FS * 9)])
        self.assertEqual(samples, [])

    def test_normalization_options(self):
        data, names = _recording(FS * 10)
        task = EEGAbnormalTUABReferential(normalization="div_by_100")
        samples = self._run(task, self._patient(), [(data, names)])
        np.testing.assert_allclose(
            samples[0]["signal"][:, 0].numpy(), np.arange(23.0) / 100
        )

    def test_stft_field_when_requested(self):
        task = EEGAbnormalTUABReferential(compute_stft=True)
        samples = self._run(task, self._patient(), [_recording(FS * 10)])
        self.assertEqual(samples[0]["stft"].shape[0], 23)

    def test_recording_missing_a_referential_channel_is_skipped(self):
        # T1 is not one of the 16 electrodes of the bipolar montage, so the
        # parent task would keep this recording.
        task = EEGAbnormalTUABReferential()
        recordings = [_recording(FS * 25, drop=("EEG T1-REF",)), _recording(FS * 25)]
        with self.assertLogs(PARENT_LOGGER, level="WARNING") as logs:
            samples = self._run(task, self._patient(n_events=2), recordings)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("/dummy/rec0.edf", logs.output[0])
        self.assertIn("no EEG T1-REF channel,", logs.output[0])
        self.assertEqual({s["signal_file"] for s in samples}, {"/dummy/rec1.edf"})
        self.assertEqual(len(samples), 2)

    def test_warning_names_every_missing_channel(self):
        task = EEGAbnormalTUABReferential()
        recordings = [_recording(FS * 25, drop=("EEG A1-REF", "EEG FP1-REF"))]
        with self.assertLogs(PARENT_LOGGER, level="WARNING") as logs:
            samples = self._run(task, self._patient(), recordings)
        self.assertEqual(samples, [])
        self.assertIn("no EEG FP1-REF, EEG A1-REF channels,", logs.output[0])

    def test_unreadable_recording_is_skipped(self):
        task = EEGAbnormalTUABReferential()
        with (
            patch(f"{PARENT_LOGGER}.read_edf_uv", side_effect=ValueError("bad EDF")),
            self.assertLogs(PARENT_LOGGER, level="WARNING") as logs,
        ):
            samples = task(self._patient())
        self.assertEqual(samples, [])
        self.assertIn("bad EDF", logs.output[0])

    def test_parent_task_is_unchanged(self):
        # The bipolar task still returns its 16 channels from the same file.
        data, names = _recording(FS * 10)
        with patch(
            f"{PARENT_LOGGER}.read_edf_uv", return_value=(data, names, float(FS))
        ):
            samples = EEGAbnormalTUAB(compute_stft=False)(self._patient())
        self.assertEqual(tuple(samples[0]["signal"].shape), (16, 2000))


class TestEEGEventsTUEVReferential(unittest.TestCase):
    def _patient(self):
        return _DummyPatient("patient-0", [_DummyEvent("/dummy/tuev.edf")])

    def _run(self, task, data, names, rec):
        times = np.arange(data.shape[1]) / FS
        with patch.object(
            EEGEventsTUEV, "readEDF", return_value=(data, times, rec, _Raw(names))
        ):
            return task(self._patient())

    def test_schema_and_defaults(self):
        task = EEGEventsTUEVReferential()
        self.assertIsInstance(task, EEGEventsTUEV)
        self.assertEqual(task.task_name, "EEG_events_referential")
        self.assertNotEqual(task.task_name, EEGEventsTUEV.task_name)
        self.assertEqual(task.input_schema, {"signal": "tensor"})
        self.assertEqual(task.output_schema, {"label": "multiclass"})
        self.assertIsNone(task.normalization)

    def test_one_five_second_window_per_event(self):
        data, names = _recording(FS * 30)
        # .rec rows: channel, start (s), end (s), label (1-6)
        rec = np.array([[4, 10.0, 11.0, 2], [7, 20.0, 21.0, 6]])
        samples = self._run(EEGEventsTUEVReferential(), data, names, rec)
        self.assertEqual(len(samples), 2)
        self.assertEqual([s["label"] for s in samples], [1, 5])
        self.assertEqual([s["offending_channel"] for s in samples], [4, 7])
        for sample in samples:
            self.assertEqual(tuple(sample["signal"].shape), (23, 1000))
            np.testing.assert_array_equal(
                sample["signal"][:, 0].numpy(), np.arange(23.0)
            )
            self.assertEqual(sample["split"], "train")
            self.assertNotIn("stft", sample)

    def test_single_event_recording(self):
        data, names = _recording(FS * 30)
        samples = self._run(
            EEGEventsTUEVReferential(), data, names, np.array([0, 8.0, 9.0, 1])
        )
        self.assertEqual(len(samples), 1)
        self.assertEqual(tuple(samples[0]["signal"].shape), (23, 1000))

    def test_recording_without_referential_channels_is_skipped(self):
        # Linked-ear recordings name their channels "EEG XX-LE".
        data, names = _recording(FS * 30)
        le_names = [n.replace("-REF", "-LE") for n in names]
        rec = np.array([[0, 8.0, 9.0, 1]])
        with self.assertLogs(PARENT_LOGGER, level="WARNING") as logs:
            samples = self._run(EEGEventsTUEVReferential(), data, le_names, rec)
        self.assertEqual(samples, [])
        self.assertIn("/dummy/tuev.edf", logs.output[0])
        self.assertIn("EEG FP1-REF", logs.output[0])

    def test_recording_missing_a_referential_channel_is_skipped(self):
        data, names = _recording(FS * 30, drop=("EEG T2-REF",))
        rec = np.array([[0, 8.0, 9.0, 1]])
        with self.assertLogs(PARENT_LOGGER, level="WARNING") as logs:
            samples = self._run(EEGEventsTUEVReferential(), data, names, rec)
        self.assertEqual(samples, [])
        self.assertIn("EEG T2-REF", logs.output[0])

    def test_parent_task_is_unchanged(self):
        data, names = _recording(FS * 30)
        rec = np.array([[0, 8.0, 9.0, 1]])
        samples = self._run(EEGEventsTUEV(compute_stft=False), data, names, rec)
        self.assertEqual(tuple(samples[0]["signal"].shape), (16, 1000))


if __name__ == "__main__":
    unittest.main()
