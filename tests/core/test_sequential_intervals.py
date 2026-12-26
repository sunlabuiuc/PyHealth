"""NexCP (Barber et al. 2023, Eq. 11) and SPCI (Xu and Xie 2023, Algorithm 1)."""

import math
import unittest

import numpy as np

from pyhealth.calib.predictionset import SPCI, NexCP
from pyhealth.calib.predictionset.sequential_intervals import weighted_quantile
from pyhealth.datasets import create_sample_dataset, get_dataloader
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


class TestNexCP(unittest.TestCase):
    def test_without_decay_it_is_split_conformal(self):
        residuals = np.random.default_rng(0).normal(size=99)
        low, high = _prepared(NexCP, residuals, rho=1.0)._offsets()
        rank = math.ceil((len(residuals) + 1) * 0.9)
        self.assertEqual(high, float(np.sort(np.abs(residuals))[rank - 1]))
        self.assertEqual(low, -high)

    def test_recent_residuals_outweigh_old_ones(self):
        residuals = [10.0] * 300 + [1.0] * 300
        self.assertEqual(_prepared(NexCP, residuals, rho=0.99)._offsets()[1], 1.0)
        self.assertEqual(_prepared(NexCP, residuals, rho=1.0)._offsets()[1], 10.0)

    def test_tolerance_drops_only_residuals_that_do_not_change_the_quantile(self):
        residuals = np.random.default_rng(1).normal(size=400)
        short = _prepared(NexCP, residuals, rho=0.95, tolerance=1e-6)
        full = _prepared(NexCP, residuals, rho=0.95, tolerance=0.0)
        self.assertEqual(short._keep, math.ceil(math.log(1e-6) / math.log(0.95)))
        self.assertIsNone(full._keep)
        self.assertLess(short._keep, len(residuals))
        self.assertAlmostEqual(short._offsets()[1], full._offsets()[1])

    def test_argument_checks(self):
        with self.assertRaises(ValueError):
            NexCP(_regression_model(), alpha=0.1, rho=0.0)
        with self.assertRaises(ValueError):
            NexCP(_regression_model(), alpha=0.1, tolerance=1.0)


class TestPublicPath(unittest.TestCase):
    @staticmethod
    def _dataset(n=60):
        samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(n)]
        return create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True)

    def test_calibrate_then_predict_with_and_without_labels(self):
        data = self._dataset()
        batch = next(iter(get_dataloader(data, batch_size=4)))
        for cls, kwargs in ((NexCP, {}), (SPCI, {"lags": 3, "n_trees": 5})):
            with self.subTest(method=cls.__name__):
                method = cls(MLP(data).eval(), alpha=0.2, **kwargs)
                with self.assertRaises(RuntimeError):
                    method(**batch)
                with self.assertRaises(RuntimeError):
                    method.reset()
                method.calibrate(data)
                out = method(**batch)
                self.assertEqual(tuple(out["y_interval"].shape), (4, 2))
                self.assertTrue(bool((out["y_interval"][:, 0] <= out["y_interval"][:, 1]).all()))
                self.assertEqual(out["alpha_t"].tolist(), [0.2] * 4)
                newest = (batch["y"].reshape(-1) - out["y_prob"].reshape(-1)).tolist()
                np.testing.assert_allclose(method._history[-4:], newest, rtol=1e-5)
                before = list(method._history)
                unlabelled = method(x=batch["x"])
                self.assertEqual(tuple(unlabelled["y_interval"].shape), (4, 2))
                self.assertEqual(method._history, before)
                with self.assertRaises(ValueError):
                    method(x=batch["x"], y=batch["y"][:2])

    def test_classification_models_are_refused(self):
        samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 2} for i in range(10)]
        data = create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True)
        for cls in (NexCP, SPCI):
            with self.assertRaises(NotImplementedError):
                cls(MLP(data), alpha=0.1)


if __name__ == "__main__":
    unittest.main()
