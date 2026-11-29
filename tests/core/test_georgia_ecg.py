"""Synthetic tests for Georgia ECG preprocessing.

Contributors:
    Jaspal Bainiwal (jaspalb2)
    Anthony Wu (adwu3)
    Pengshao Ye (py12)

Paper: In-depth Benchmarking of Deep Neural Network Architectures
for ECG Diagnosis
https://proceedings.mlr.press/v149/nonaka21a.html
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from pyhealth.tasks.georgia_ecg import (
    GeorgiaECGClassification,
    GeorgiaEvaluationDataset,
    GeorgiaTrainingDataset,
    eval_window,
    load_normalized_ecg,
    random_window,
)


LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]
CODES = [str(100000 + i) for i in range(30)]
READER = "pyhealth.tasks.georgia_ecg.wfdb.rdrecord"


class TestGeorgiaECG(unittest.TestCase):
    """Check signal processing, window selection, and task labels."""

    def setUp(self):
        self.mean = np.ones(12)
        self.std = np.full(12, 2.0)
        self.record = SimpleNamespace(
            fs=500,
            n_sig=12,
            units=["mV"] * 12,
            sig_name=LEADS.copy(),
            p_signal=np.full((5000, 12), 3.0),
        )

    def load_signal(self):
        with patch(READER, return_value=self.record):
            return load_normalized_ecg(
                "synthetic_record",
                self.mean,
                self.std,
                LEADS,
            )

    def test_normalization(self):
        signal = self.load_signal()

        self.assertEqual(signal.shape, (12, 5000))
        self.assertEqual(signal.dtype, np.float32)
        np.testing.assert_array_equal(signal, np.ones((12, 5000)))

    def test_left_padding_before_normalization(self):
        self.record.p_signal = np.full((2500, 12), 3.0)
        signal = self.load_signal()

        #raw padding is zero, so normalized padding is (0 - 1) / 2
        np.testing.assert_array_equal(
            signal[:, :2500], np.full((12, 2500), -0.5)
        )
        np.testing.assert_array_equal(
            signal[:, 2500:], np.ones((12, 2500))
        )

    def test_nan_replacement_and_infinity_rejection(self):
        self.record.p_signal[0, 0] = np.nan
        signal = self.load_signal()

        self.assertEqual(signal[0, 0], -0.5)
        self.assertTrue(np.isfinite(signal).all())

        self.record.p_signal[0, 0] = np.inf
        with self.assertRaises(ValueError):
            self.load_signal()

    def test_invalid_record_metadata(self):
        invalid_values = [
            ("fs", 250),
            ("n_sig", 11),
            ("units", ["uV"] * 12),
            ("sig_name", list(reversed(LEADS))),
        ]

        for field, value in invalid_values:
            with self.subTest(field=field):
                original = getattr(self.record, field)
                setattr(self.record, field, value)

                try:
                    with self.assertRaises(ValueError):
                        self.load_signal()
                finally:
                    setattr(self.record, field, original)

    def test_invalid_normalization_statistics(self):
        invalid_stats = [
            (np.ones(11), np.ones(12)),
            (np.ones(12), np.ones(11)),
            (np.full(12, np.nan), np.ones(12)),
            (np.ones(12), np.full(12, np.inf)),
            (np.ones(12), np.zeros(12)),
            (np.ones(12), -np.ones(12)),
        ]

        for mean, std in invalid_stats:
            with self.subTest(mean=mean, std=std):
                self.mean = mean
                self.std = std

                with self.assertRaises(ValueError):
                    self.load_signal()

    def test_record_longer_than_ten_seconds(self):
        self.record.p_signal = np.zeros((5001, 12))

        with self.assertRaises(ValueError):
            self.load_signal()

    def test_random_window_positions_and_copy(self):
        signal = np.tile(np.arange(10, dtype=np.float32), (12, 1))

        #force the last valid start to check the window boundary
        rng = Mock()
        rng.integers.return_value = 6

        window = random_window(signal, rng, window_size=4)

        rng.integers.assert_called_once_with(0, 7)
        np.testing.assert_array_equal(window, signal[:, 6:10])

        window[:] = -1
        self.assertEqual(signal[0, 6], 6)

    def test_random_window_repeatability_and_lengths(self):
        signal = np.ones((12, 20), dtype=np.float32)

        first = random_window(signal, np.random.default_rng(1), 4)
        repeat = random_window(signal, np.random.default_rng(1), 4)
        np.testing.assert_array_equal(first, repeat)

        exact = random_window(signal, np.random.default_rng(1), 20)
        np.testing.assert_array_equal(exact, signal)

        for size in [0, -2, 21]:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    random_window(signal, np.random.default_rng(1), size)

    def test_evaluation_overlap_and_padding(self):
        signal = np.tile(np.arange(8, dtype=np.float32), (12, 1))
        windows = eval_window(signal, window_size=4)

        expected = np.array([
            [0, 1, 2, 3],
            [2, 3, 4, 5],
            [4, 5, 6, 7],
            [6, 7, 0, 0],
        ], dtype=np.float32)

        self.assertEqual(windows.shape, (4, 12, 4))
        self.assertEqual(windows.dtype, np.float32)

        for lead in range(12):
            np.testing.assert_array_equal(windows[:, lead, :], expected)

        for size in [0, 3, 10]:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    eval_window(signal, window_size=size)

    def test_task_labels_and_source_filter(self):
        task = GeorgiaECGClassification(
            CODES, self.mean, self.std, LEADS
        )
        event = SimpleNamespace(
            source="georgia",
            signal_file="synthetic_record.mat",
            record_id="record_1",
            dx=f" {CODES[2]}; {CODES[0]}, {CODES[2]}, unknown ",
        )
        other_event = SimpleNamespace(source="other")
        patient = SimpleNamespace(
            patient_id="patient_1",
            get_events=lambda: [other_event, event],
        )

        with patch(READER, return_value=self.record) as reader:
            samples = task(patient)

        reader.assert_called_once_with("synthetic_record")
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["labels"], [CODES[0], CODES[2]])
        self.assertEqual(samples[0]["patient_id"], "patient_1")
        self.assertEqual(samples[0]["record_id"], "record_1")
        self.assertEqual(samples[0]["signal"].shape, (12, 5000))
        self.assertEqual(
            task.output_schema["labels"][1]["labels"], CODES
        )

        #missing diagnoses produce an empty label list
        event.dx = None
        with patch(READER, return_value=self.record):
            self.assertEqual(task(patient)[0]["labels"], [])

        patient.get_events = lambda: []
        self.assertEqual(task(patient), [])

    def test_invalid_label_vocabulary(self):
        for codes in [CODES[:-1], [CODES[0]] * 30]:
            with self.subTest(codes=codes):
                with self.assertRaises(ValueError):
                    GeorgiaECGClassification(
                        codes, self.mean, self.std, LEADS
                    )

    def test_dataset_wrappers_keep_labels_and_original_signal(self):
        original = {
            "record_id": "record_1",
            "signal": torch.ones(12, 5000),
            "labels": torch.zeros(30),
        }
        original["labels"][2] = 1

        train = GeorgiaTrainingDataset([original], seed=1)
        evaluation = GeorgiaEvaluationDataset([original])

        self.assertEqual(len(train), 1)
        self.assertEqual(len(evaluation), 1)

        training_sample = train[0]
        evaluation_sample = evaluation[0]

        self.assertEqual(training_sample["signal"].shape, (12, 1250))
        self.assertEqual(evaluation_sample["signal"].shape, (8, 12, 1250))

        for sample in [training_sample, evaluation_sample]:
            self.assertEqual(sample["record_id"], "record_1")
            self.assertTrue(torch.equal(sample["labels"], original["labels"]))

        self.assertEqual(original["signal"].shape, (12, 5000))
        self.assertTrue(torch.all(original["signal"] == 1))


if __name__ == "__main__":
    unittest.main()