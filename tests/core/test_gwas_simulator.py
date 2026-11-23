"""Tests for the GWAS simulator (pyhealth.datasets.gwas_simulator).

These tests use only tiny simulated cohorts and run in milliseconds.
"""

import unittest

import numpy as np

from pyhealth.datasets.gwas_simulator import SCENARIOS, SimConfig, simulate


def small_config(scenario: str = "upstream") -> SimConfig:
    """A tiny, fast configuration used by all tests."""
    return SimConfig(
        scenario=scenario,
        n_variants=20,
        n_causal=6,
        n_extra=3,
        n_biomarkers=2,
        n_labeled=30,
        n_unlabeled=50,
    )


class TestSimConfig(unittest.TestCase):
    def test_defaults_are_valid(self):
        config = SimConfig()
        self.assertEqual(config.scenario, "upstream")
        self.assertEqual(config.maf, 0.25)

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(scenario="sideways")

    def test_too_many_causal_variants_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(n_variants=10, n_causal=8, n_extra=5)

    def test_variance_shares_must_stay_below_one(self):
        with self.assertRaises(ValueError):
            SimConfig(r2_med=0.7, r2_dir=0.4)
        with self.assertRaises(ValueError):
            SimConfig(r2_pb=0.6, r2_bypass=0.5)

    def test_bad_heritability_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(h2_b=1.0)

    def test_bad_maf_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(maf=0.0)

    def test_too_few_people_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(n_labeled=1)

    def test_to_dict_round_trip(self):
        config = small_config("downstream")
        self.assertEqual(SimConfig(**config.to_dict()), config)


class TestSimulate(unittest.TestCase):
    def test_shapes(self):
        data = simulate(small_config(), seed=0)
        self.assertEqual(data.genotypes.shape, (80, 20))
        self.assertEqual(data.biomarkers.shape, (80, 2))
        self.assertEqual(data.phenotype.shape, (80,))
        self.assertEqual(data.causal_target.shape, (20,))

    def test_genotypes_are_allele_counts(self):
        data = simulate(small_config(), seed=0)
        self.assertTrue(set(np.unique(data.genotypes)) <= {0, 1, 2})

    def test_same_seed_gives_same_data(self):
        first = simulate(small_config(), seed=7)
        second = simulate(small_config(), seed=7)
        np.testing.assert_array_equal(first.genotypes, second.genotypes)
        np.testing.assert_allclose(first.phenotype, second.phenotype)

    def test_different_seed_gives_different_data(self):
        first = simulate(small_config(), seed=1)
        second = simulate(small_config(), seed=2)
        self.assertFalse(np.allclose(first.phenotype, second.phenotype))

    def test_no_missing_values_in_any_scenario(self):
        for scenario in SCENARIOS:
            data = simulate(small_config(scenario), seed=3)
            self.assertTrue(np.isfinite(data.biomarkers).all(), scenario)
            self.assertTrue(np.isfinite(data.phenotype).all(), scenario)

    def test_random_allele_frequency_option(self):
        config = SimConfig(
            n_variants=10,
            n_causal=3,
            n_extra=2,
            n_biomarkers=2,
            n_labeled=20,
            n_unlabeled=20,
            maf=None,
        )
        data = simulate(config, seed=0)
        self.assertEqual(data.genotypes.shape, (40, 10))


class TestGroundTruth(unittest.TestCase):
    """The causal labels must match each scenario's definition."""

    def test_upstream(self):
        data = simulate(small_config("upstream"), seed=0)
        self.assertEqual(data.causal_target.sum(), 6)
        self.assertEqual(data.mediated.sum(), 6)
        self.assertEqual(data.bypass.sum(), 0)
        np.testing.assert_array_equal(data.causal_target, data.causal_biomarker)

    def test_upstream_direct(self):
        data = simulate(small_config("upstream_direct"), seed=0)
        self.assertEqual(data.causal_target.sum(), 6 + 3)  # main + direct
        self.assertEqual(data.mediated.sum(), 6)  # only the main ones use B
        self.assertEqual(data.causal_biomarker.sum(), 6)  # direct ones skip B
        self.assertEqual(data.bypass.sum(), 0)

    def test_downstream(self):
        data = simulate(small_config("downstream"), seed=0)
        self.assertEqual(data.causal_target.sum(), 6)
        self.assertEqual(data.mediated.sum(), 0)
        self.assertEqual(data.bypass.sum(), 0)

    def test_downstream_direct(self):
        data = simulate(small_config("downstream_direct"), seed=0)
        self.assertEqual(data.causal_target.sum(), 6)
        # Each biomarker gets 3 bypass variants, so the union has at least 3.
        self.assertGreaterEqual(data.bypass.sum(), 3)
        # A bypass variant affects a biomarker but is never causal for P.
        self.assertFalse((data.bypass & data.causal_target).any())
        self.assertTrue(data.causal_biomarker[data.bypass].all())


class TestSignal(unittest.TestCase):
    """Sanity check that a causal variant really shows up in the data."""

    def test_upstream_biomarker_tracks_causal_genotypes(self):
        config = SimConfig(
            scenario="upstream",
            n_variants=10,
            n_causal=3,
            n_extra=2,
            n_biomarkers=2,
            n_labeled=500,
            n_unlabeled=500,
            h2_b=0.8,
        )
        data = simulate(config, seed=0)

        def strength(variant: int) -> float:
            return abs(
                np.corrcoef(data.genotypes[:, variant], data.biomarkers[:, 0])[0, 1]
            )

        causal = np.flatnonzero(data.causal_biomarker)
        other = np.flatnonzero(~data.causal_biomarker)
        self.assertGreater(
            max(strength(j) for j in causal), max(strength(j) for j in other)
        )


if __name__ == "__main__":
    unittest.main()
