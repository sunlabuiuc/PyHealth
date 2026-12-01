"""Tests for the GWAS discovery metrics (pyhealth.metrics.gwas_discovery)."""

import unittest

import numpy as np

from pyhealth.metrics.gwas_discovery import (
    correlation_decomposition,
    discovery_metrics,
    expected_discovery_bounds,
    marginal_association_pvalues,
)


class TestMarginalAssociation(unittest.TestCase):
    def test_strong_association_is_found(self):
        rng = np.random.default_rng(0)
        features = rng.integers(0, 3, size=(200, 4)).astype(float)
        y = 2.0 * features[:, 0] + rng.standard_normal(200)
        pvalues = marginal_association_pvalues(features, y)
        self.assertEqual(pvalues.shape, (4,))
        self.assertLess(pvalues[0], 1e-10)
        self.assertGreater(pvalues[1:].min(), 1e-4)

    def test_constant_feature_gets_pvalue_one(self):
        features = np.array([[0, 1], [1, 1], [2, 1], [0, 1], [2, 1]], dtype=float)
        y = np.array([0.0, 1.0, 2.1, 0.1, 1.9])
        pvalues = marginal_association_pvalues(features, y)
        self.assertEqual(pvalues[1], 1.0)

    def test_pvalues_between_zero_and_one(self):
        rng = np.random.default_rng(1)
        pvalues = marginal_association_pvalues(
            rng.standard_normal((50, 6)), rng.standard_normal(50)
        )
        self.assertTrue(((pvalues >= 0) & (pvalues <= 1)).all())

    def test_bad_shapes_raise(self):
        with self.assertRaises(ValueError):
            marginal_association_pvalues(np.zeros((5, 2)), np.zeros(4))
        with self.assertRaises(ValueError):
            marginal_association_pvalues(np.zeros(5), np.zeros(5))

    def test_too_few_samples_raises(self):
        with self.assertRaises(ValueError):
            marginal_association_pvalues(np.zeros((2, 2)), np.zeros(2))

    def test_nan_outcome_raises(self):
        y = np.array([1.0, 2.0, np.nan, 4.0])
        with self.assertRaises(ValueError):
            marginal_association_pvalues(np.ones((4, 2)), y)


class TestDiscoveryMetrics(unittest.TestCase):
    def test_counts_and_rates(self):
        pvalues = np.array([1e-9, 0.2, 1e-9, 0.9])
        truth = np.array([True, True, False, False])
        result = discovery_metrics(pvalues, truth)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["n_discoveries"], 2)
        self.assertAlmostEqual(result["tpr"], 0.5)
        self.assertAlmostEqual(result["fdr"], 0.5)

    def test_no_discoveries_gives_zero_fdr(self):
        result = discovery_metrics(np.array([0.5, 0.6]), np.array([True, False]))
        self.assertEqual(result["fdr"], 0.0)
        self.assertEqual(result["tpr"], 0.0)

    def test_no_causal_variants_gives_zero_tpr(self):
        result = discovery_metrics(np.array([1e-9, 0.5]), np.array([False, False]))
        self.assertEqual(result["tpr"], 0.0)
        self.assertEqual(result["fdr"], 1.0)

    def test_default_threshold_is_bonferroni(self):
        # 0.05 / 2 = 0.025, so a p-value of 0.03 is NOT a discovery.
        result = discovery_metrics(np.array([0.03, 0.9]), np.array([True, False]))
        self.assertEqual(result["n_discoveries"], 0)

    def test_custom_alpha(self):
        result = discovery_metrics(
            np.array([0.03, 0.9]), np.array([True, False]), alpha=0.05
        )
        self.assertEqual(result["tp"], 1)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            discovery_metrics(np.zeros(3), np.zeros(2, dtype=bool))

    def test_empty_or_nan_pvalues_raise(self):
        with self.assertRaises(ValueError):
            discovery_metrics(np.array([]), np.array([], dtype=bool))
        with self.assertRaises(ValueError):
            discovery_metrics(np.array([np.nan, 0.5]), np.array([True, False]))


class TestCorrelationDecomposition(unittest.TestCase):
    def test_keys_and_range(self):
        rng = np.random.default_rng(0)
        features = rng.standard_normal((300, 3))
        y = features[:, 0] + rng.standard_normal(300)
        result = correlation_decomposition(
            features, y, y + rng.standard_normal(300)
        )
        self.assertEqual(
            sorted(result), ["corr_genetic", "corr_residual", "corr_total"]
        )
        for value in result.values():
            self.assertTrue(-1.0 <= value <= 1.0)

    def test_environmental_proxy_has_low_genetic_correlation(self):
        rng = np.random.default_rng(1)
        features = rng.standard_normal((2000, 3))
        environment = rng.standard_normal(2000)
        true_y = features[:, 0] + environment
        proxy = environment + 0.1 * rng.standard_normal(2000)  # no genetics
        result = correlation_decomposition(features, true_y, proxy)
        self.assertGreater(result["corr_total"], 0.4)  # looks useful...
        self.assertLess(abs(result["corr_genetic"]), 0.3)  # ...but is not


class TestExpectedBounds(unittest.TestCase):
    def test_upstream_cap_is_mediated_fraction(self):
        causal_target = np.array([True, True, True, True, False])
        mediated = np.array([True, True, False, False, False])
        bounds = expected_discovery_bounds(
            causal_target, mediated, mediated, np.zeros(5, bool), True
        )
        self.assertAlmostEqual(bounds["tpr_upper"], 0.5)
        self.assertEqual(bounds["fdr_lower"], 0.0)

    def test_downstream_floor_is_bypass_fraction(self):
        causal_target = np.array([True, True, False, False])
        causal_biomarker = np.array([True, True, True, False])
        bypass = np.array([False, False, True, False])
        bounds = expected_discovery_bounds(
            causal_target, causal_biomarker, np.zeros(4, bool), bypass, False
        )
        self.assertEqual(bounds["tpr_upper"], 1.0)
        self.assertAlmostEqual(bounds["fdr_lower"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
