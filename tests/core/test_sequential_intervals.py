"""NexCP (Barber et al. 2023, Eq. 11) and SPCI (Xu and Xie 2023, Algorithm 1)."""

import math
import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import AdaptiveConformalInference, NexCP, SPCI
from pyhealth.calib.predictionset.sequential_intervals import weighted_quantile
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _regression_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True))


def _prepared(cls, residuals, **kwargs):
    method = cls(_regression_model(), alpha=kwargs.pop("alpha", 0.1), **kwargs)
    method._signed = np.asarray(residuals, dtype=float)
    method._calibration_scores = np.abs(method._signed)
    method._check_calibration(len(residuals))
    method.reset()
    return method


class TestWeightedQuantile(unittest.TestCase):
    def test_hand_checked_values_with_mass_at_infinity(self):
        values, weights = np.array([2.0, 1.0, 3.0]), np.array([0.5, 0.25, 1.0])         # weights of residuals 1, 2, 3 after sorting by value: 0.25, 0.5, 1
        # total 1.75 + 1 at infinity = 2.75: cumulative 0.0909, 0.2727, 0.6364
        self.assertEqual(weighted_quantile(values, weights, 0.2, infinite_weight=1.0), 2.0)
        self.assertEqual(weighted_quantile(values, weights, 0.5, infinite_weight=1.0), 3.0)
        self.assertTrue(math.isinf(weighted_quantile(values, weights, 0.95, infinite_weight=1.0)))




class TestSPCI(unittest.TestCase):
    @staticmethod
    def _volatility_clusters(n, seed):
        rng = np.random.default_rng(seed)
        scale = np.repeat(rng.choice([0.5, 3.0], size=n // 40 + 1), 40)[:n]          # calm and wild regimes of 40 steps
        return rng.normal(size=n) * scale

    def test_coverage_on_independent_residuals_is_close_to_nominal(self):
        errors = np.random.default_rng(0).normal(size=1500)
        method = _prepared(SPCI, errors[:400], lags=10, n_trees=30, stride=10)
        hits = []
        for e in errors[400:]:
            low, high = method._offsets(); hits.append(low <= e <= high); method._observe(e)
        self.assertGreater(np.mean(hits), 0.85); self.assertLess(np.mean(hits), 0.95)       # measured 0.886 at the default leaf size

    @staticmethod
    def _ar1(n, rho, seed):
        rng = np.random.default_rng(seed); e = np.zeros(n); z = rng.normal(size=n)
        for t in range(1, n):
            e[t] = rho * e[t - 1] + z[t]
        return e

    def test_autocorrelated_residuals_give_narrower_intervals_with_good_coverage(self):
        errors = self._ar1(1700, 0.8, 0)
        method = _prepared(SPCI, errors[:400], lags=5, n_trees=30, min_samples_leaf=20)
        hits, widths = [], []
        for e in errors[400:]:
            low, high = method._offsets(); hits.append(low <= e <= high); widths.append(high - low); method._observe(e)
        static = 2 * np.quantile(np.abs(errors[:400]), 0.9)
        self.assertGreater(np.mean(hits), 0.82)
        self.assertLess(np.mean(widths), 0.85 * static)

    def test_a_larger_stride_refits_less_often_but_features_follow_every_row(self):
        errors = self._ar1(450, 0.9, 3)
        method = _prepared(SPCI, errors[:300], lags=5, n_trees=10, stride=4)
        offsets = []
        for e in errors[300:312]:
            offsets.append(method._offsets()); method._observe(e)
        self.assertEqual(method._refits, 3)                                # rows 1, 5, 9
        self.assertGreater(len(set(offsets[:4])), 1)                       # the newest residuals change the interval inside a block

    def test_the_shortest_pair_is_chosen_for_a_skewed_distribution(self):
        # residuals mostly tiny with a long right tail: the shortest 90 percent pair is not the 5 / 95 percent pair
        rng = np.random.default_rng(3)
        errors = rng.exponential(size=600)
        method = _prepared(SPCI, errors, lags=3, n_trees=20, min_samples_leaf=20, stride=100, alpha=0.1)
        low, high = method._offsets()
        symmetric = np.quantile(errors, 0.95) - np.quantile(errors, 0.05)
        self.assertLess(high - low, symmetric)
        self.assertLessEqual(low, np.quantile(errors, 0.2))                 # the lower end is near the bottom of the distribution

    def test_argument_checks(self):
        with self.assertRaises(ValueError):
            SPCI(_regression_model(), alpha=0.1, lags=0)
        with self.assertRaises(ValueError):
            SPCI(_regression_model(), alpha=0.1, lags=10, history=12)
        method = SPCI(_regression_model(), alpha=0.1, lags=10)
        method._signed = np.zeros(20)
        with self.assertRaises(ValueError):
            method._check_calibration(20)


if __name__ == "__main__":
    unittest.main()
