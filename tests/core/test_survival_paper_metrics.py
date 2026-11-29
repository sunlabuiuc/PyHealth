# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""Synthetic tests for the remaining survival and fairness metrics."""

import math
import unittest

import numpy as np

from pyhealth.metrics import (
    breslow_survival,
    cox_evaluation_fn,
    cumulative_dynamic_auc,
    individual_fairness,
    integrated_ipcw_brier_score,
    intersectional_fairness,
    log_partial_likelihood,
    mean_cumulative_dynamic_auc,
)


def draw(n=5, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    # Rounded times, so that ties occur.
    time = np.ceil(rng.exponential(np.exp(-x[:, 0]) * 5)) + 1
    event = rng.random(n) < 0.7
    return x, time, event, x[:, 0] + 0.1 * rng.normal(size=n)


class TestLikelihoodAndBreslow(unittest.TestCase):
    def setUp(self):
        self.x, self.time, self.event, self.risk = draw()

    def test_likelihood_matches_loop(self):
        terms = [
            r - math.log(np.exp(self.risk[self.time >= t]).sum())
            for t, e, r in zip(self.time, self.event, self.risk)
            if e
        ]
        value = log_partial_likelihood(self.time, self.event, self.risk)
        self.assertAlmostEqual(value, np.mean(terms), places=10)
        shifted = log_partial_likelihood(self.time, self.event, self.risk + 900)
        self.assertAlmostEqual(shifted, value, places=8)

    def test_likelihood_without_events(self):
        self.assertTrue(math.isnan(log_partial_likelihood([1], [0], [0.0])))

    def test_breslow_matches_loop(self):
        times = np.array([0.0, 2.0, 4.5, 100.0])
        curves = breslow_survival(
            self.time, self.event, self.risk, self.risk[:3], times
        )
        for j, t in enumerate(times):
            h0 = sum(
                1 / np.exp(self.risk[self.time >= s]).sum()
                for s, e in zip(self.time, self.event)
                if e and s <= t
            )
            np.testing.assert_allclose(
                curves[:, j], np.exp(-h0 * np.exp(self.risk[:3]))
            )

    def test_breslow_ignores_a_common_shift(self):
        a = breslow_survival(self.time, self.event, self.risk, self.risk, [3.0])
        b = breslow_survival(
            self.time, self.event, self.risk + 800, self.risk + 800, [3.0]
        )
        np.testing.assert_allclose(a, b)


class TestBrierAndAUC(unittest.TestCase):
    def test_no_censoring_is_plain_brier(self):
        time, event = np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4)
        grid = np.array([1.5, 2.5, 3.5])
        curves = np.full((4, 3), 0.5)
        value = integrated_ipcw_brier_score(time, event, curves, grid)
        self.assertAlmostEqual(value, 0.25)

    def test_censoring_records_change_the_weights(self):
        time = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        event = np.array([1, 0, 1, 0, 1])
        risk = np.array([0.9, 0.4, 0.1, -0.3, -0.8])
        grid = np.linspace(1.5, 4.5, 4)
        curves = breslow_survival(time, event, risk, risk, grid)
        own = integrated_ipcw_brier_score(time, event, curves, grid)
        same = integrated_ipcw_brier_score(time, event, curves, grid, time, event)
        none = integrated_ipcw_brier_score(
            time, event, curves, grid, time, np.ones_like(event)
        )
        self.assertAlmostEqual(own, same)
        self.assertNotAlmostEqual(own, none)

    def test_brier_validates_inputs(self):
        curves = np.zeros((2, 2))
        with self.assertRaises(ValueError):
            integrated_ipcw_brier_score([1, 2], [1, 1], curves, [2, 1])
        with self.assertRaises(ValueError):
            integrated_ipcw_brier_score([1, 2], [1, 1], curves[:1], [1, 2])
        with self.assertRaises(ValueError):
            integrated_ipcw_brier_score([1, 2], [1, 1], curves, [1, 2], [1])

    def test_mean_auc_lies_between_horizons(self):
        _, time, event, risk = draw()
        horizons = [3.0, 5.0, 8.0]
        each = [cumulative_dynamic_auc(time, event, risk, t) for t in horizons]
        value = mean_cumulative_dynamic_auc(time, event, risk, horizons)
        self.assertTrue(min(each) <= value <= max(each))
        one = mean_cumulative_dynamic_auc(time, event, risk, [5.0])
        self.assertAlmostEqual(one, each[1])


class TestFairness(unittest.TestCase):
    def test_individual_matches_loop_for_any_chunk(self):
        x, _, _, risk = draw()
        n = len(x)
        total = sum(
            max(
                abs(math.exp(risk[i]) - math.exp(risk[j]))
                - 0.2 * np.linalg.norm(x[i] - x[j]),
                0,
            )
            for i in range(n)
            for j in range(i + 1, n)
        )
        for chunk in (1, 2, 1000):
            value = individual_fairness(risk, x, scale=0.2, chunk_size=chunk)
            self.assertAlmostEqual(value, total / (n * (n - 1)), places=10)

    def test_intersectional_uses_combinations(self):
        risk = np.log([1.0, 2.0, 4.0, 8.0])
        value = intersectional_fairness(risk, [[0, 0, 1, 1], ["a", "b", "a", "b"]])
        self.assertAlmostEqual(value, math.log(8))
        smooth = intersectional_fairness(risk, [[0, 0, 1, 1]], smoothing=1.0)
        self.assertAlmostEqual(smooth, math.log((12.5 / 3) / (3.5 / 3)))

    def test_one_subgroup_is_undefined(self):
        self.assertTrue(math.isnan(intersectional_fairness([0, 1], [[1, 1]])))
        with self.assertRaises(ValueError):
            intersectional_fairness([0, 1], [])


class TestCoxEvaluation(unittest.TestCase):
    def test_all_metrics(self):
        x, time, event, risk = draw()
        groups = {"sex": x[:, 1] > 0, "age": x[:, 2] > 0}
        out = cox_evaluation_fn(
            time, event, risk, time, event, risk, x, groups, smoothing=1.0
        )
        self.assertEqual(len(out), 12)
        self.assertTrue(all(np.isfinite(v) for v in out.values()))
        self.assertAlmostEqual(
            out["f_average_age"],
            (out["f_individual"] + out["f_group_age"] + out["f_intersectional"]) / 3,
        )
        unit = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.assertAlmostEqual(out["f_individual"], individual_fairness(risk, unit))


if __name__ == "__main__":
    unittest.main()
