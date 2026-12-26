"""Selective classification with Learn then Test (Angelopoulos et al., Section 3.2): the threshold search, its guarantee and the predictor."""
import math
import unittest

import numpy as np
import torch
from scipy.stats import binom

from pyhealth.calib.predictionset import BaseConformal, SelectiveLTT
from pyhealth.calib.predictionset.selective import select_threshold
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _reference(confidence, wrong, alpha, delta, grid, min_accepted):
    """The same procedure written as the paper describes it, one threshold at a time."""
    best = None
    for value in sorted(grid, reverse=True):
        accepted = confidence > value
        n = int(accepted.sum())
        if n < min_accepted:
            continue
        errors = int(wrong[accepted].sum())
        if binom.cdf(errors, n, alpha) <= delta:
            best = (float(value), n, errors)
        else:
            break
    return best if best else (None, 0, 0)


class TestSearch(unittest.TestCase):
    def test_pvalue_arithmetic(self):
        self.assertAlmostEqual(binom.cdf(0, 40, 0.1), 0.9 ** 40)                 # the exact tail with no errors among 40 accepted
        self.assertAlmostEqual(binom.cdf(0, 40, 0.1), 0.01478, places=5)

    def test_it_matches_the_one_threshold_at_a_time_reference(self):
        rng = np.random.default_rng(0)
        for trial in range(25):
            n = int(rng.integers(60, 400))
            confidence = rng.uniform(0.3, 1.0, size=n)
            wrong = rng.uniform(size=n) > confidence                              # a calibrated classifier
            grid = np.linspace(0, 1, 101)
            for alpha in (0.05, 0.1, 0.2):
                self.assertEqual(select_threshold(confidence, wrong, alpha, 0.1, grid, 25), _reference(confidence, wrong, alpha, 0.1, grid, 25), (trial, alpha))

    def test_a_threshold_accepting_fewer_than_the_minimum_is_left_out(self):
        confidence = np.array([0.95] * 10 + [0.6] * 90); wrong = np.zeros(100, dtype=bool)
        threshold, accepted, _ = select_threshold(confidence, wrong, 0.2, 0.1, np.array([0.0, 0.5, 0.9]), 25)
        self.assertEqual(threshold, 0.0); self.assertEqual(accepted, 100)         # 0.9 would accept only 10 points

    def test_nothing_is_certified_when_every_prediction_is_wrong(self):
        threshold, accepted, errors = select_threshold(np.linspace(0.5, 1, 200), np.ones(200, dtype=bool), 0.1, 0.1, np.linspace(0, 1, 11), 25)
        self.assertIsNone(threshold); self.assertEqual((accepted, errors), (0, 0))

    def test_the_selective_error_of_the_chosen_threshold_is_controlled_with_probability_one_minus_delta(self):
        # confidence ~ U(0.5, 1) and P(correct | confidence) = confidence, so the true selective error above t is 0.5 * (1 - t)
        rng = np.random.default_rng(1)
        alpha, delta, violations, kept = 0.2, 0.1, 0, []
        for _ in range(300):
            confidence = rng.uniform(0.5, 1.0, size=1500); wrong = rng.uniform(size=1500) > confidence
            threshold, accepted, _ = select_threshold(confidence, wrong, alpha, delta, np.linspace(0, 1, 1001), 25)
            if threshold is None:
                continue
            violations += 0.5 * (1 - max(threshold, 0.5)) > alpha + 1e-12
            kept.append(accepted / 1500)
        self.assertLessEqual(violations / 300, delta + 0.05)                      # the guarantee, with room for simulation noise
        self.assertGreater(np.mean(kept), 0.3)                                    # and it is not the trivial rule of abstaining always




if __name__ == "__main__":
    unittest.main()
