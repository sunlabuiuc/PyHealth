"""Tests for the APEx-GP metrics, baselines, regressor and model."""

import math
import unittest

import numpy as np
import torch
from scipy import stats

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models.apex_gp import (
    APExGP,
    APExGPPriors,
    APExGPRegressor,
    arctan_mean,
    draw_nested_subsets,
    epsilon_at_bound,
    fit_learning_curve_least_squares,
    interval_coverage,
    learning_curve_mean,
    power_law_mean,
    quantized_likelihood,
    rmse,
    run_pilot_experiment,
    split_by_group,
    truncated_normal_hdi,
)

PAPER_SIZES = np.array([60.0, 94.0, 147.0, 230.0, 360.0])
SIZES = [60, 94, 147, 230, 360]
AUROCS = [0.62, 0.66, 0.69, 0.71, 0.73]
# A fixed sigma prior skips the Monte Carlo calibration, which keeps tests fast.
PRIORS = APExGPPriors(sigma_loc=0.01, sigma_scale=0.01)


def _truncnorm_01(loc: float, scale: float):
    """Normal(loc, scale) truncated to [0, 1], built directly with SciPy."""
    return stats.truncnorm((0.0 - loc) / scale, (1.0 - loc) / scale, loc, scale)


class TestRMSE(unittest.TestCase):
    """Root-mean-squared error."""

    def test_known_example(self):
        """Errors (0, -0.1, 0.3) give sqrt((0 + 0.01 + 0.09) / 3)."""
        observed = np.array([0.7, 0.8, 0.9])
        predicted = np.array([0.7, 0.9, 0.6])
        self.assertAlmostEqual(rmse(observed, predicted), math.sqrt(0.1 / 3), 12)

    def test_perfect_prediction_is_zero(self):
        self.assertEqual(rmse(np.array([0.5, 0.6]), np.array([0.5, 0.6])), 0.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            rmse(np.array([0.5, 0.6]), np.array([0.5]))


class TestTruncatedNormalHDI(unittest.TestCase):
    """Highest-density interval of the [0, 1]-truncated predictive."""

    def test_far_from_bounds_matches_normal_interval(self):
        """With loc = 0.5 and scale 0.01, truncation is negligible."""
        lower, upper = truncated_normal_hdi(0.5, 0.01, 0.95)
        half_width = stats.norm.ppf(0.975) * 0.01  # 1.96 * scale
        self.assertAlmostEqual(lower, 0.5 - half_width, 6)
        self.assertAlmostEqual(upper, 0.5 + half_width, 6)

    def test_loc_above_one_pins_upper_bound_and_keeps_mass(self):
        """The density peaks at 1, so the HDI ends exactly at 1."""
        loc, scale = 1.05, 0.04
        lower, upper = truncated_normal_hdi(loc, scale, 0.95)
        self.assertEqual(upper, 1.0)
        self.assertLess(lower, 1.0)
        dist = _truncnorm_01(loc, scale)
        self.assertAlmostEqual(dist.cdf(upper) - dist.cdf(lower), 0.95, 8)

    def test_invalid_level_raises(self):
        for level in (0.0, 1.0, 1.5, -0.1):
            with self.subTest(level=level), self.assertRaises(ValueError):
                truncated_normal_hdi(0.5, 0.01, level)


class TestQuantizedLikelihood(unittest.TestCase):
    """Predictive mass on (y* - delta, y* + delta)."""

    def test_matches_direct_scipy_computation(self):
        observed = np.array([0.90, 0.62])
        loc = np.array([0.92, 0.60])
        scale = np.array([0.03, 0.05])
        expected = [
            _truncnorm_01(m, s).cdf(y + 0.01) - _truncnorm_01(m, s).cdf(y - 0.01)
            for y, m, s in zip(observed, loc, scale, strict=True)
        ]
        result = quantized_likelihood(observed, loc, scale, delta=0.01)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)

    def test_untruncated_case_is_normal_mass_within_one_sd(self):
        """delta equal to the scale, centered far from bounds: ~68.27%."""
        result = quantized_likelihood([0.5], [0.5], [0.01], delta=0.01)[0]
        expected = stats.norm.cdf(1.0) - stats.norm.cdf(-1.0)
        self.assertAlmostEqual(result, expected, 9)


class TestIntervalCoverage(unittest.TestCase):
    """Fraction of observations inside their interval."""

    def test_endpoints_count_as_covered(self):
        observed = np.array([0.5, 0.6, 0.7])
        lower = np.array([0.5, 0.5, 0.5])
        upper = np.array([0.6, 0.6, 0.6])
        self.assertAlmostEqual(interval_coverage(observed, lower, upper), 2 / 3, 12)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            interval_coverage(np.array([0.5, 0.6]), np.array([0.4]), np.array([0.7]))


class TestLeastSquaresBaselines(unittest.TestCase):
    """Least-squares learning-curve fits."""

    def test_recovers_noise_free_power_law(self):
        epsilon, theta1, theta2 = 0.05, 0.9, -0.45
        aurocs = learning_curve_mean(PAPER_SIZES, "power_law", epsilon, theta1, theta2)
        fit = fit_learning_curve_least_squares(PAPER_SIZES, aurocs, "power_law")
        self.assertAlmostEqual(fit.epsilon, epsilon, 6)
        self.assertAlmostEqual(fit.theta1, theta1, 5)
        self.assertAlmostEqual(fit.theta2, theta2, 6)
        self.assertLess(fit.mse, 1e-20)
        self.assertAlmostEqual(fit.ceiling, 1.0 - epsilon, 6)
        expected = learning_curve_mean([20000.0], "power_law", epsilon, theta1, theta2)
        self.assertAlmostEqual(fit.predict([20000.0])[0], expected[0], 8)

    def test_recovers_noise_free_arctan(self):
        epsilon, theta1, theta2 = 0.05, 0.02, 1.0
        aurocs = learning_curve_mean(PAPER_SIZES, "arctan", epsilon, theta1, theta2)
        fit = fit_learning_curve_least_squares(PAPER_SIZES, aurocs, "arctan")
        self.assertAlmostEqual(fit.epsilon, epsilon, 5)
        self.assertAlmostEqual(fit.theta1, theta1, 6)
        self.assertAlmostEqual(fit.theta2, theta2, 4)

    def test_epsilon_respects_upper_bound(self):
        """A flat curve forces epsilon to 1 - max(aurocs): ceiling = best pilot."""
        aurocs = np.array([0.60, 0.61, 0.60, 0.61, 0.60])
        fit = fit_learning_curve_least_squares(PAPER_SIZES, aurocs, "power_law")
        self.assertLessEqual(fit.epsilon, 1.0 - 0.61 + 1e-12)
        self.assertGreaterEqual(fit.epsilon, 0.0)

    def test_numpy_means_match_torch_means(self):
        """The LS curves and the GP mean functions use identical formulas."""
        x = np.array([60.0, 360.0, 5000.0])
        x_t = torch.as_tensor(x, dtype=torch.float64)
        for name, torch_fn, params in (
            ("power_law", power_law_mean, (0.1, 0.8, -0.3)),
            ("arctan", arctan_mean, (0.1, 0.01, 0.5)),
        ):
            with self.subTest(mean_function=name):
                np.testing.assert_allclose(
                    learning_curve_mean(x, name, *params),
                    np.asarray(torch_fn(x_t, *params)),
                    rtol=0,
                    atol=1e-12,
                )


class TestEpsilonAtBound(unittest.TestCase):
    """Ceiling diagnostic; support is [0, 1 - 0.62] = [0, 0.38] here."""

    def test_upper(self):
        self.assertEqual(epsilon_at_bound(0.38, 0.62), "upper")
        self.assertEqual(epsilon_at_bound(0.3765, 0.62), "upper")  # within 1%

    def test_lower(self):
        self.assertEqual(epsilon_at_bound(0.0, 0.62), "lower")
        self.assertEqual(epsilon_at_bound(0.0035, 0.62), "lower")  # within 1%

    def test_none(self):
        self.assertEqual(epsilon_at_bound(0.19, 0.62), "none")
        self.assertEqual(epsilon_at_bound(0.37, 0.62), "none")  # 2.6% from bound

    def test_respects_epsilon_min(self):
        self.assertEqual(epsilon_at_bound(0.1, 0.62, epsilon_min=0.1), "lower")


def synthetic_data(n_patients=10, per_patient=8, n_features=3):
    """Returns separable-with-noise features, balanced labels and patient IDs."""
    n = n_patients * per_patient
    labels = np.arange(n) % 2
    features = np.random.default_rng(0).normal(size=(n, n_features))
    features[:, 0] += labels
    groups = np.repeat(np.arange(n_patients), per_patient)
    return features, labels, groups


def regressor(**kwargs):
    config = {"priors": PRIORS, "n_iterations": 20, **kwargs}
    return APExGPRegressor(**config)


class TestAPExGPRegressor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gp = regressor().fit(SIZES, AUROCS)

    def test_fit(self):
        params = self.gp.hyperparameters_
        self.assertTrue(0.0 <= params.epsilon <= 1.0 - max(AUROCS))
        self.assertTrue(-1.0 <= params.theta2 <= 0.0)
        self.assertGreaterEqual(params.tau, 0.01)
        self.assertTrue(np.isfinite(self.gp.log_posterior_))
        self.assertEqual(len(self.gp.n_iterations_run_), 2)

    def test_fit_improves_with_iterations(self):
        short = regressor(n_iterations=1, n_restarts=1).fit(SIZES, AUROCS)
        longer = regressor(n_restarts=1).fit(SIZES, AUROCS)
        self.assertGreater(longer.log_posterior_, short.log_posterior_)

    def test_arctan_extra_restart_and_calibrated_prior(self):
        gp = APExGPRegressor(
            mean_function="arctan",
            priors=APExGPPriors(sigma_calibration_samples=10),
            n_iterations=5,
            n_restarts=3,
        ).fit(SIZES, AUROCS)
        self.assertEqual(len(gp.n_iterations_run_), 3)
        self.assertGreater(gp.sigma_prior_loc_, 0.0)
        self.assertGreaterEqual(gp.hyperparameters_.theta2, 0.0)

    def test_predict(self):
        mean, cov = self.gp.predict([500, 1000, 5000])
        self.assertEqual(mean.shape, (3,))
        self.assertEqual(cov.shape, (3, 3))
        torch.testing.assert_close(cov, cov.T)
        self.assertTrue((torch.diagonal(cov) > 0).all())

    def test_predict_interval(self):
        mean, lower, upper = self.gp.predict_interval([500, 5000])
        self.assertEqual(mean.shape, (2,))
        self.assertTrue(np.all((0 <= lower) & (lower < mean)))
        self.assertTrue(np.all((mean < upper) & (upper <= 1)))
        _, narrow_low, narrow_high = self.gp.predict_interval([500, 5000], level=0.5)
        self.assertTrue(np.all(narrow_high - narrow_low < upper - lower))

    def test_evaluate(self):
        metrics = self.gp.evaluate([500, 1000], [0.74, 0.75])
        self.assertEqual(set(metrics), {"rmse", "quantized_likelihood", "coverage"})
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))

    def test_errors(self):
        with self.assertRaises(RuntimeError):
            regressor().predict([100])
        with self.assertRaises(ValueError):
            APExGPRegressor(mean_function="linear")
        with self.assertRaises(ValueError):
            APExGPRegressor(n_restarts=0)
        for sizes, aurocs in (([60], [0.6]), ([0, 60], [0.6, 0.7]), (SIZES, [0.6])):
            with self.assertRaises(ValueError):
                regressor().fit(sizes, aurocs)


class TestPilotExperiment(unittest.TestCase):
    def test_split_by_group(self):
        _, _, groups = synthetic_data()
        parts = split_by_group(groups, seed=1)
        self.assertEqual([len(p) for p in parts], [48, 16, 16])
        patients = [set(groups[p]) for p in parts]
        self.assertEqual(sum(len(p) for p in patients), len(set(groups)))
        self.assertEqual(set().union(*patients), set(groups))
        for first, second in zip(parts, split_by_group(groups, seed=1)):
            np.testing.assert_array_equal(first, second)

    def test_split_by_group_errors(self):
        with self.assertRaises(ValueError):
            split_by_group(np.arange(10), (0.5, 0.2, 0.2))
        with self.assertRaises(ValueError):
            split_by_group(np.array([0, 1]))

    def test_draw_nested_subsets(self):
        _, labels, _ = synthetic_data()
        train = np.arange(10, 60)
        subsets = draw_nested_subsets(labels, train, [4, 10, 20])
        self.assertEqual([len(s) for s in subsets], [4, 10, 20])
        self.assertTrue(set(subsets[0]) < set(subsets[1]) < set(subsets[2]))
        self.assertTrue(set(subsets[2]) <= set(train))
        self.assertEqual(set(labels[subsets[0]]), {0, 1})

    def test_draw_nested_subsets_errors(self):
        _, labels, _ = synthetic_data()
        train = np.arange(20)
        for sizes in ([10, 4], [1, 4], [4, 40]):
            with self.assertRaises(ValueError):
                draw_nested_subsets(labels, train, sizes)
        with self.assertRaises(ValueError):
            draw_nested_subsets(np.zeros(20), train, [4])

    def test_run_pilot_experiment(self):
        features, labels, groups = synthetic_data()
        results = run_pilot_experiment(
            features, labels, groups, sizes=[10, 30], n_seeds=2, c_grid=[0.1, 1.0]
        )
        self.assertEqual(results.sizes.tolist(), [10, 30])
        self.assertEqual(results.auroc_per_seed.shape, (2, 2))
        np.testing.assert_allclose(
            results.auroc_mean, results.auroc_per_seed.mean(axis=0)
        )
        self.assertTrue(np.isin(results.best_c_per_seed, [0.1, 1.0]).all())
        self.assertIsNotNone(results.classifier)


class TestAPExGPModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        features, labels, groups = synthetic_data()
        samples = [
            {"patient_id": f"p{g}", "features": x.tolist(), "label": int(y)}
            for x, y, g in zip(features, labels, groups)
        ]
        cls.dataset = create_sample_dataset(
            samples,
            input_schema={"features": "tensor"},
            output_schema={"label": "binary"},
        )
        cls.model = cls.build().fit()

    @classmethod
    def build(cls, **kwargs):
        return APExGP(
            cls.dataset,
            subset_sizes=(10, 20, 40),
            n_seeds=2,
            c_grid=(0.1, 1.0),
            priors=PRIORS,
            n_iterations=10,
            **kwargs,
        )

    def batch(self):
        return next(iter(get_dataloader(self.dataset, batch_size=4)))

    def test_fit(self):
        self.assertTrue(bool(self.model.is_fitted))
        self.assertEqual(self.model.pilot_results_.sizes.tolist(), [10, 20, 40])
        mean, lower, upper = self.model.predict_interval([100, 1000])
        self.assertEqual(mean.shape, (2,))
        self.assertTrue(np.all((lower <= mean) & (mean <= upper)))

    def test_forward(self):
        batch = self.batch()
        output = self.model(**batch)
        for key in ("logit", "y_prob", "y_true"):
            self.assertEqual(output[key].shape, (4, 1))
        self.assertTrue(torch.isfinite(output["loss"]))
        # The stored weights reproduce the fitted scikit-learn classifier.
        expected = self.model.pilot_results_.classifier.predict_proba(
            batch["features"].numpy()
        )[:, 1]
        np.testing.assert_allclose(
            output["y_prob"].squeeze(-1).numpy(), expected, rtol=1e-4
        )

    def test_forward_without_label(self):
        output = self.model(features=self.batch()["features"])
        self.assertEqual(set(output), {"logit", "y_prob"})

    def test_state_dict(self):
        restored = self.build()
        restored.load_state_dict(self.model.state_dict())
        batch = self.batch()
        torch.testing.assert_close(
            restored(**batch)["y_prob"], self.model(**batch)["y_prob"]
        )

    def test_errors(self):
        with self.assertRaises(RuntimeError):
            self.build()(**self.batch())
        with self.assertRaises(KeyError):
            self.build(group_key="subject").fit()


if __name__ == "__main__":
    unittest.main()
