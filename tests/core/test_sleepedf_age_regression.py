"""Sleep-EDF age regression task: windows between the first and last sleep epoch, one age per subject."""

import types
import unittest
from unittest import mock

import numpy as np

from pyhealth.tasks import SleepEDFAgeRegression

CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")


class FakeRaw:
    ch_names = list(CHANNELS) + ["EOG horizontal"]
    info = {"sfreq": 100.0}
    n_times = 100 * 600
    first_time = 0.0

    def __init__(self):
        rng = np.random.default_rng(0)
        self.data = rng.normal(loc=5.0, scale=3.0, size=(2, self.n_times))
        self.annotations = types.SimpleNamespace(onset=[0.0, 60.0, 300.0], duration=[60.0, 240.0, 120.0],
                                                 description=["Sleep stage W", "Sleep stage 2", "Sleep stage 3"])

    def set_annotations(self, annotations, emit_warning=False):
        pass

    def get_data(self, picks=None, start=0, stop=None):
        return self.data[:, start:stop]


def _patient(age="45", night="1", sex="2"):
    event = types.SimpleNamespace(age=age, night=night, sex=sex, signal_file="x.edf", label_file="y.edf")
    return types.SimpleNamespace(patient_id="SC400", get_events=lambda *a, **k: [event])


def _wake_only(raw):
    raw.data = np.zeros((2, FakeRaw.n_times))
    raw.annotations = types.SimpleNamespace(onset=[0.0], duration=[600.0], description=["Sleep stage W"])


class TestSleepEDFAgeRegression(unittest.TestCase):
    def run_task(self, patient, **kwargs):
        fake_mne = types.SimpleNamespace(io=types.SimpleNamespace(read_raw_edf=lambda *a, **k: FakeRaw()), read_annotations=lambda path: None)
        with mock.patch.dict("sys.modules", {"mne": fake_mne}):
            return SleepEDFAgeRegression(**kwargs)(patient)

    def test_windows_are_evenly_spaced_normalised_and_carry_the_subject_age(self):
        samples = self.run_task(_patient(), num_windows=5)
        self.assertEqual(len(samples), 5)
        self.assertEqual({s["age"] for s in samples}, {45.0})
        self.assertEqual({s["record_id"] for s in samples}, {"SC400-1"})
        self.assertEqual(samples[0]["signal"].shape, (2, 3000))
        self.assertTrue(all(abs(float(s["signal"].mean())) < 0.5 for s in samples))
        self.assertEqual(samples[0]["sex"], 2)

    def test_windows_run_from_the_first_to_the_last_sleep_epoch(self):
        samples = self.run_task(_patient(), num_windows=5)
        night = FakeRaw().data[:, 6000:42000]  # sleep spans 60 s to 420 s; wake before it is left out
        mean, std = night.mean(axis=1, keepdims=True), night.std(axis=1, keepdims=True)
        for sample, start in zip(samples, np.linspace(0, 36000 - 3000, 5).astype(int)):
            np.testing.assert_allclose(sample["signal"], (night[:, start:start + 3000] - mean) / std, rtol=1e-5, atol=1e-6)

    def test_sex_is_coded_the_same_for_both_subsets(self):
        for stored, code in (("1", 1), ("2.0", 2), ("F", 1), ("M", 2), ("", 0), (None, 0), ("nan", 0)):
            self.assertEqual(self.run_task(_patient(sex=stored), num_windows=1)[0]["sex"], code, stored)

    def test_a_night_without_sleep_is_skipped_and_a_missing_channel_is_an_error(self):
        with mock.patch.object(FakeRaw, "__init__", _wake_only):
            self.assertEqual(self.run_task(_patient()), [])
        with self.assertRaisesRegex(ValueError, "no channel"):
            self.run_task(_patient(), channels=["EEG C4-A1"])

    def test_subjects_without_a_usable_age_are_skipped(self):
        for age in ("", "nan", "0", "130", None):
            self.assertEqual(self.run_task(_patient(age=age)), [])

    def test_schema_and_argument_checks(self):
        self.assertEqual(SleepEDFAgeRegression.output_schema["age"][0], "regression")
        with self.assertRaises(ValueError):
            SleepEDFAgeRegression(channels=[])
        with self.assertRaises(ValueError):
            SleepEDFAgeRegression(num_windows=0)


if __name__ == "__main__":
    unittest.main()
