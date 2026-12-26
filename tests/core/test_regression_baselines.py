"""Gaussian and uncorrected residual intervals (no-guarantee baselines)."""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictioninterval import (
    GaussianResidualInterval,
    SplitConformalRegressor,
    UncorrectedResidualQuantile,
)
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _data(n, seed, noise=1.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    samples = [{"patient_id": f"p{seed}-{i}", "x": [float(x[i])], "y": float(2 * x[i] + noise * rng.normal())} for i in range(n)]
    return create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True)


class _Zero(MLP):
    """A model that always predicts 0, so the residual is the label itself."""

    def forward(self, embed=False, **kwargs):
        out = super().forward(**kwargs)
        out["y_prob"] = torch.zeros_like(out["y_prob"])
        return out


class TestBaselines(unittest.TestCase):
    def test_gaussian_interval_matches_the_formula_by_hand(self):
        cal = _data(400, 0)
        model = _Zero(cal)
        predictor = GaussianResidualInterval(model, alpha=0.1)
        predictor.calibrate(cal)
        truth = np.array([float(s["y"]) for s in cal])
        from scipy.stats import norm

        self.assertAlmostEqual(predictor.q, norm.ppf(0.95) * truth.std(ddof=1), places=4)
        self.assertAlmostEqual(predictor.mean_residual, truth.mean(), places=4)

    def test_uncorrected_quantile_is_the_plain_empirical_quantile_and_never_wider_than_split_conformal(self):
        cal = _data(50, 1)
        model = _Zero(cal)
        plain = UncorrectedResidualQuantile(model, alpha=0.2); plain.calibrate(cal)
        split = SplitConformalRegressor(model, alpha=0.2); split.calibrate(cal)
        truth = np.abs([float(s["y"]) for s in cal])
        self.assertAlmostEqual(plain.q, float(np.quantile(truth, 0.8)), places=5)
        self.assertLessEqual(plain.q, split.q + 1e-9)

    def test_gaussian_is_miscalibrated_on_heavy_tails_where_conformal_hits_the_target(self):
        def heavy(n, seed):
            y = np.random.default_rng(seed).standard_t(df=2, size=n)
            samples = [{"patient_id": f"h{seed}-{i}", "x": [0.0], "y": float(y[i])} for i in range(n)]
            return create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True)
        cal = heavy(2000, 4)
        model = _Zero(cal)
        gaussian = GaussianResidualInterval(model, alpha=0.1); gaussian.calibrate(cal)
        split = SplitConformalRegressor(model, alpha=0.1); split.calibrate(cal)
        truth = np.random.default_rng(5).standard_t(df=2, size=200000)
        gaussian_cover = float(np.mean(np.abs(truth - gaussian.mean_residual) <= gaussian.q))
        split_cover = float(np.mean(np.abs(truth) <= split.q))
        self.assertGreater(gaussian_cover, 0.93)      # the variance of a heavy-tailed sample misleads the Gaussian rule: it overcovers
        self.assertLess(abs(split_cover - 0.9), 0.02)

    def test_the_gaussian_forward_centres_on_the_mean_residual(self):
        cal = _data(30, 7)
        predictor = GaussianResidualInterval(_Zero(cal), alpha=0.2)
        with self.assertRaises(RuntimeError):
            predictor(x=torch.zeros(2, 1))
        predictor.calibrate(cal)
        out = predictor(x=torch.zeros(2, 1))
        self.assertEqual(tuple(out["y_interval"].shape), (2, 2))
        low, high = out["y_interval"][:, 0].numpy(), out["y_interval"][:, 1].numpy()
        np.testing.assert_allclose((low + high) / 2, predictor.mean_residual, atol=1e-5)
        np.testing.assert_allclose((high - low) / 2, predictor.q, rtol=1e-5)

    def test_forward_adds_the_interval_and_needs_calibration(self):
        cal = _data(30, 6)
        model = _Zero(cal)
        predictor = UncorrectedResidualQuantile(model, alpha=0.2)
        with self.assertRaises(RuntimeError):
            predictor(x=torch.zeros(2, 1))
        predictor.calibrate(cal)
        out = predictor(x=torch.zeros(2, 1))
        self.assertEqual(tuple(out["y_interval"].shape), (2, 2))
        self.assertTrue(bool((out["y_interval"][:, 0] <= out["y_interval"][:, 1]).all()))


class TestOneCalibrationSample(unittest.TestCase):
    def test_gaussian_interval_is_unbounded_with_one_residual(self):
        predictor = GaussianResidualInterval.__new__(GaussianResidualInterval)
        predictor.alpha = 0.1
        predictor._collect = lambda data: (np.array([1.0]), np.array([1.5]), None)
        predictor.calibrate(None)
        self.assertEqual(predictor.q, np.inf)


if __name__ == "__main__":
    unittest.main()
