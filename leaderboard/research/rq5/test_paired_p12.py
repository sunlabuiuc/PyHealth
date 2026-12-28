"""Regression checks for matched P12 comparisons."""

import unittest

import numpy as np
import torch
from paired_p12 import paired, summarize


class PairedTest(unittest.TestCase):
    def test_coverage_excludes_padding_and_preserves_port_inputs(self):
        nan = float("nan")
        x = torch.tensor([[[0.0, nan, nan], [2.0, 0.0, nan], [50.0, 100.0, 99.0]]])
        times = torch.tensor([[0.0, 2.0, nan]])
        original = x.clone()
        np.testing.assert_allclose(
            summarize(x, times), [[1.0, 0.0, 0.0, 1.0, 0.5, 0.0]]
        )
        torch.testing.assert_close(x, original, equal_nan=True)

    def test_identical_models_have_zero_paired_interval(self):
        labels = np.array([0, 1, 1, 0])
        scores = np.array([0.4, 0.3, 0.7, 0.2])
        result = paired(labels, scores, scores, 42)
        self.assertTrue(0 < result["valid_draws"] < 1000)
        for key in ("roc_auc", "average_precision"):
            self.assertEqual(result[key]["ci95"], [0.0, 0.0])

    def test_wrong_prediction_count_fails(self):
        with self.assertRaises(ValueError):
            paired(np.zeros(4), np.zeros(4), np.zeros(3), 42)
