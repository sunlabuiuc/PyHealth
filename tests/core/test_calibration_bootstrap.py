"""Calibration metrics in binary_metrics_fn, and patient-clustered bootstrap CIs."""

import unittest
from unittest import mock

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from pyhealth.metrics import binary as binary_module
from pyhealth.metrics import binary_metrics_fn
from pyhealth.metrics.binary import _fit_logistic
from pyhealth.metrics.bootstrap import bootstrap_ci, paired_bootstrap_diff


def _logit(p):
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _calibrated(n=50_000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, size=n)
    y = (rng.uniform(size=n) < p).astype(int)
    return y, p


class TestCalibrationMetrics(unittest.TestCase):
    def setUp(self):
        self.y, self.p = _calibrated()

    def _metrics(self, p, names):
        return binary_metrics_fn(self.y, p, metrics=names)

    def test_brier_matches_sklearn(self):
        out = self._metrics(self.p, ["brier"])
        self.assertAlmostEqual(out["brier"], brier_score_loss(self.y, self.p))

    def test_oe_ratio_is_observed_over_expected(self):
        out = self._metrics(self.p, ["oe_ratio"])
        self.assertAlmostEqual(out["oe_ratio"], self.y.sum() / self.p.sum())

    def test_calibrated_model(self):
        out = self._metrics(
            self.p, ["oe_ratio", "calibration_slope", "calibration_intercept"]
        )
        self.assertAlmostEqual(out["oe_ratio"], 1.0, delta=0.02)
        self.assertAlmostEqual(out["calibration_slope"], 1.0, delta=0.05)
        self.assertAlmostEqual(out["calibration_intercept"], 0.0, delta=0.05)

    def test_overconfident_model_has_slope_below_one(self):
        overconfident = _sigmoid(2 * _logit(self.p))
        out = self._metrics(overconfident, ["calibration_slope"])
        self.assertAlmostEqual(out["calibration_slope"], 0.5, delta=0.03)

    def test_underpredicting_model_has_positive_intercept(self):
        too_low = _sigmoid(_logit(self.p) - 1.0)
        out = self._metrics(too_low, ["calibration_intercept", "oe_ratio"])
        self.assertAlmostEqual(out["calibration_intercept"], 1.0, delta=0.05)
        self.assertGreater(out["oe_ratio"], 1.0)

    def test_slope_matches_unpenalised_logistic_regression(self):
        y, p = _calibrated(n=3_000, seed=1)
        noisy = _sigmoid(1.3 * _logit(p) + 0.2)
        lr = LogisticRegression(penalty=None, tol=1e-10, max_iter=1000)
        lr.fit(_logit(noisy).reshape(-1, 1), y)
        out = binary_metrics_fn(y, noisy, metrics=["calibration_slope"])
        self.assertAlmostEqual(out["calibration_slope"], lr.coef_[0][0], places=4)

    def test_column_inputs_match_flat_inputs(self):
        # Trainer.evaluate passes binary labels and probabilities as (N, 1).
        y, p = _calibrated(n=500, seed=2)
        names = ["calibration_slope", "calibration_intercept"]
        flat = binary_metrics_fn(y, p, metrics=names)
        column = binary_metrics_fn(y[:, None], p[:, None], metrics=names)
        for name in names:
            with self.subTest(metric=name):
                self.assertTrue(np.isfinite(flat[name]))
                self.assertAlmostEqual(column[name], flat[name], places=10)

    def test_calibration_intercept_extreme_constant_probabilities(self):
        for y, p, expected in (
            (np.array([0, 1]), np.full(2, 0.01), np.log(99)),
            (np.array([0, 0, 0, 1]), np.full(4, 0.9), -np.log(27)),
        ):
            with self.subTest(probability=p[0]):
                out = binary_metrics_fn(y, p, metrics=["calibration_intercept"])
                self.assertAlmostEqual(out["calibration_intercept"], expected, delta=1e-8)

    def test_calibration_balanced_logit_groups(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.01, 0.02, 0.01, 0.02])
        out = binary_metrics_fn(y, p, metrics=["calibration_slope", "calibration_intercept"])
        self.assertAlmostEqual(out["calibration_slope"], 0.0, delta=1e-8)
        self.assertAlmostEqual(out["calibration_intercept"], 0.5 * np.log(99 * 49), delta=1e-8)

    def test_calibration_separated_logit_groups(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.01, 0.02, 0.01, 0.02])
        out = binary_metrics_fn(y, p, metrics=["calibration_slope", "calibration_intercept"])
        self.assertTrue(np.isnan(out["calibration_slope"]))
        self.assertAlmostEqual(out["calibration_intercept"], 0.5 * np.log(99 * 49), delta=1e-8)

        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.5, 0.5, 0.9])
        out = binary_metrics_fn(y, p, metrics=["calibration_slope"])
        self.assertTrue(np.isnan(out["calibration_slope"]))

    def test_calibration_slope_nearly_equal_distinct_predictions(self):
        # Distinct but nearly equal logits: the slope is finite and equals the
        # difference of the group log-odds over the difference of predicted log-odds.
        y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        p = np.repeat([0.9, 0.9000000001], 4)
        out = binary_metrics_fn(y, p, metrics=["calibration_slope"])
        logit_gap = _logit(p[-1:])[0] - _logit(p[:1])[0]
        expected = (np.log(3) - np.log(1 / 3)) / logit_gap
        self.assertTrue(np.isfinite(out["calibration_slope"]))
        self.assertAlmostEqual(out["calibration_slope"] / expected, 1.0, places=4)

    def test_calibration_constant_logit_slope(self):
        y = np.array([0, 1])
        p = np.array([0.01, 0.01])
        out = binary_metrics_fn(y, p, metrics=["calibration_slope"])
        self.assertTrue(np.isnan(out["calibration_slope"]))

    def test_calibration_single_class(self):
        p = np.array([0.1, 0.9])
        for label in (0, 1):
            with self.subTest(label=label):
                y = np.full(2, label)
                out = binary_metrics_fn(
                    y, p, metrics=["calibration_slope", "calibration_intercept"]
                )
                self.assertTrue(np.isnan(out["calibration_slope"]))
                self.assertTrue(np.isnan(out["calibration_intercept"]))

    def test_fit_logistic_returns_last_iterate_when_not_converged(self):
        y = np.array([0.0, 0.0, 0.0, 1.0])
        x = np.ones((4, 1))
        offset = np.zeros(4)
        # One Newton step from 0: grad = -1, hess = 1, step = -1. It improves
        # the likelihood, so it is taken in full and returned unconverged.
        np.testing.assert_allclose(_fit_logistic(x, y, offset, iters=1), [-1.0])
        np.testing.assert_allclose(
            _fit_logistic(x, y, offset), [-np.log(3)], rtol=0, atol=1e-12
        )

    def _fit_with_stalled_likelihood(self, offset):
        # The first call (starting likelihood) is real; every trial step is
        # rejected, so halving runs until it can no longer change beta.
        real = binary_module._log_likelihood
        calls = []

        def stalled(sign, eta):
            calls.append(1)
            return real(sign, eta) if len(calls) == 1 else -np.inf

        with mock.patch.object(binary_module, "_log_likelihood", side_effect=stalled):
            return _fit_logistic(np.ones((2, 1)), np.array([0.0, 1.0]), offset)

    def test_fit_logistic_stalled_small_step_returns_current_beta(self):
        # The optimum is -1e-8, so the full Newton step is about 1e-8: above
        # the 1e-10 tolerance and below the 1e-6 fallback.
        beta = self._fit_with_stalled_likelihood(np.full(2, 1e-8))
        np.testing.assert_array_equal(beta, [0.0])

    def test_fit_logistic_stalled_large_step_returns_nan(self):
        # The optimum is -1, so the full Newton step is about 1.18.
        beta = self._fit_with_stalled_likelihood(np.full(2, 1.0))
        self.assertTrue(np.isnan(beta).all())

    def test_fit_logistic_singular_hessian_returns_nan(self):
        # Two identical columns make the Hessian exactly singular.
        x = np.ones((4, 2))
        y = np.array([0.0, 1.0, 0.0, 1.0])
        beta = _fit_logistic(x, y, np.zeros(4))
        self.assertTrue(np.isnan(beta).all())

    def test_fit_logistic_non_finite_step_returns_nan(self):
        x = np.ones((2, 1))
        y = np.array([0.0, 1.0])
        with mock.patch.object(
            binary_module.np.linalg, "solve", return_value=np.array([np.inf])
        ):
            beta = _fit_logistic(x, y, np.zeros(2))
        self.assertTrue(np.isnan(beta).all())

    def test_fit_logistic_separation_check_only_on_requested_column(self):
        y = np.array([0.0, 0.0, 1.0, 1.0])
        x = np.column_stack([np.ones(4), [0.0, 1.0, 0.0, 1.0]])
        offset = np.zeros(4)
        # Column 1 does not separate y, so the fit is finite either way.
        np.testing.assert_allclose(
            _fit_logistic(x, y, offset, separation_column=1),
            [0.0, 0.0],
            atol=1e-12,
        )
        separated = np.column_stack([np.ones(4), [0.0, 0.0, 1.0, 1.0]])
        self.assertTrue(
            np.isnan(_fit_logistic(separated, y, offset, separation_column=1)).all()
        )


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        self.y, self.p = _calibrated(n=600, seed=2)

    def test_deterministic_and_contains_estimate(self):
        a = bootstrap_ci(self.y, self.p, "roc_auc", n_boot=200, seed=7)
        b = bootstrap_ci(self.y, self.p, "roc_auc", n_boot=200, seed=7)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["estimate"], roc_auc_score(self.y, self.p))
        self.assertLessEqual(a["lower"], a["estimate"])
        self.assertLessEqual(a["estimate"], a["upper"])
        self.assertEqual(a["n_boot"], 200)

    def test_callable_metric(self):
        out = bootstrap_ci(self.y, self.p, roc_auc_score, n_boot=50, seed=0)
        self.assertAlmostEqual(out["estimate"], roc_auc_score(self.y, self.p))

    def test_groups_resample_whole_patients(self):
        # Two samples per patient, each patient with its own probability.
        y = np.repeat(self.y[:200], 2)
        p = np.repeat(self.p[:200], 2)
        groups = np.repeat(np.arange(200), 2)

        def every_patient_whole(y_res, p_res):
            _, counts = np.unique(p_res, return_counts=True)
            if np.any(counts % 2):
                raise AssertionError("a patient's samples were split up")
            return roc_auc_score(y_res, p_res)

        out = bootstrap_ci(y, p, every_patient_whole, groups=groups, n_boot=100, seed=0)
        self.assertEqual(out["n_boot"], 100)

    def test_single_class_resamples_are_skipped_and_counted(self):
        y = np.zeros(40, dtype=int)
        y[0] = 1
        p = np.linspace(0.01, 0.99, 40)
        out = bootstrap_ci(y, p, "roc_auc", n_boot=300, seed=0)
        self.assertGreater(out["n_skipped"], 0)
        self.assertEqual(out["n_boot"] + out["n_skipped"], 300)

    def test_nonfinite_resamples_are_skipped_and_counted(self):
        y = np.array([0, 0, 1])
        p = np.array([0.1, 0.2, 0.8])
        q = np.array([0.4, 0.5, 0.6])
        n_boot = 100
        seed = 0

        draws = np.random.default_rng(seed).integers(0, 3, size=(n_boot, 3))
        positives = y[draws].sum(axis=1)
        n_single_class = np.count_nonzero((positives == 0) | (positives == 3))
        n_nonfinite = np.count_nonzero(positives == 2)
        used = draws[positives == 1]
        q_means = q[used].mean(axis=1)
        cases = (
            (bootstrap_ci, (q,), q.mean(), q_means),
            (
                paired_bootstrap_diff,
                (p, q),
                p.mean() - q.mean(),
                p[used].mean(axis=1) - q_means,
            ),
        )

        for bootstrap, probs, estimate, expected_stats in cases:
            for invalid in (np.nan, np.inf, -np.inf):

                def metric(labels, scores, bad=invalid):
                    if np.all(scores < 0.7) and labels.sum() == 2:
                        return bad
                    return float(np.mean(scores))

                with self.subTest(bootstrap=bootstrap.__name__, invalid=invalid):
                    out = bootstrap(y, *probs, metric, n_boot=n_boot, seed=seed)
                    self.assertEqual(out["n_boot"], len(used))
                    self.assertEqual(out["n_skipped"], n_single_class + n_nonfinite)
                    self.assertEqual(out["n_nonfinite"], n_nonfinite)
                    self.assertEqual(out["n_boot"] + out["n_skipped"], n_boot)
                    self.assertAlmostEqual(out["estimate"], estimate)
                    lower, upper = np.quantile(expected_stats, [0.025, 0.975])
                    self.assertAlmostEqual(out["lower"], lower)
                    self.assertAlmostEqual(out["upper"], upper)

            with self.subTest(bootstrap=bootstrap.__name__, all_invalid=True):
                out = bootstrap(y, *probs, lambda *_: np.nan, n_boot=n_boot, seed=seed)
                self.assertEqual(out["n_boot"], 0)
                self.assertEqual(out["n_skipped"], n_boot)
                self.assertEqual(out["n_nonfinite"], n_boot - n_single_class)
                self.assertTrue(np.isnan(out["estimate"]))
                self.assertTrue(np.isnan(out["lower"]))
                self.assertTrue(np.isnan(out["upper"]))

    def test_paired_difference_uses_identical_resamples(self):
        same = paired_bootstrap_diff(self.y, self.p, self.p, "roc_auc", n_boot=100, seed=0)
        self.assertEqual((same["estimate"], same["lower"], same["upper"]), (0.0, 0.0, 0.0))

        worse = np.clip(self.p + np.random.default_rng(3).normal(0, 0.3, self.p.size), 0.01, 0.99)
        diff = paired_bootstrap_diff(self.y, self.p, worse, "roc_auc", n_boot=300, seed=0)
        self.assertAlmostEqual(
            diff["estimate"], roc_auc_score(self.y, self.p) - roc_auc_score(self.y, worse)
        )
        self.assertGreater(diff["lower"], 0.0)  # the clean model is clearly better


if __name__ == "__main__":
    unittest.main()
