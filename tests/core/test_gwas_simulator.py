"""Tests for the GWAS simulator (pyhealth.datasets.gwas_simulator).

These tests use only tiny simulated cohorts and run in milliseconds.
"""

import unittest

import numpy as np

from pyhealth.datasets.gwas_simulator import SCENARIOS, SimConfig, simulate


def small_config(scenario: str = "upstream") -> SimConfig:
    """A tiny, fast configuration used by most tests."""
    return SimConfig(
        scenario=scenario,
        n_variants=20,
        n_causal=6,
        n_direct=3,
        n_biomarkers=2,
        n_labeled=30,
        n_unlabeled=50,
    )


class TestSimConfig(unittest.TestCase):
    def test_defaults_match_the_authors_notebooks(self):
        config = SimConfig()
        self.assertEqual(config.n_variants, 100)
        self.assertEqual(config.n_biomarkers, 5)
        self.assertEqual(config.n_causal, 50)
        self.assertEqual(config.n_direct, 25)
        self.assertEqual(config.maf, 0.25)
        self.assertEqual(config.n_labeled + config.n_unlabeled, 25000)

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(scenario="sideways")

    def test_too_many_causal_variants_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(
                scenario="downstream_direct", n_variants=10, n_causal=8, n_direct=5
            )
        with self.assertRaises(ValueError):
            SimConfig(scenario="upstream", n_variants=10, n_causal=11)

    def test_one_biomarker_allowed_outside_mixed(self):
        for scenario in SCENARIOS:
            if scenario == "downstream_mixed":
                continue
            config = SimConfig(scenario=scenario, n_biomarkers=1)
            self.assertEqual(config.n_biomarkers, 1)

    def test_bad_maf_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(maf=0.0)

    def test_bad_correlation_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(correlation=1.0)

    def test_bad_variance_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(effect_variance=0.0)

    def test_too_few_people_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(n_labeled=1)

    def test_negative_unlabeled_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(n_unlabeled=-1)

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

    def test_everyone_labeled_option(self):
        config = SimConfig(
            n_variants=10, n_causal=3, n_direct=2, n_biomarkers=2, n_labeled=40
        )
        data = simulate(config, seed=0)
        self.assertEqual(data.genotypes.shape, (40, 10))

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

    def test_downstream_mixed(self):
        config = SimConfig(
            scenario="downstream_mixed",
            n_variants=40,
            n_causal=6,
            n_direct=4,
            n_biomarkers=3,
            n_bypass_biomarkers=1,
            n_labeled=300,
            n_unlabeled=300,
            direct_variance=1.0,
        )
        data = simulate(config, seed=0)
        self.assertEqual(data.causal_target.sum(), 6)
        # Only biomarker 0 gets direct variants, so exactly 4 bypass variants.
        self.assertEqual(data.bypass.sum(), 4)
        self.assertFalse((data.bypass & data.causal_target).any())
        # The bypass variants move biomarker 0 much more than the clean ones.
        bypass = np.flatnonzero(data.bypass)
        strength = np.abs(
            [
                [np.corrcoef(data.genotypes[:, v], data.biomarkers[:, j])[0, 1]
                 for j in range(3)]
                for v in bypass
            ]
        ).mean(axis=0)
        self.assertGreater(strength[0], 3 * strength[1])
        self.assertGreater(strength[0], 3 * strength[2])

    def test_downstream_mixed_with_no_bypass_biomarkers_is_clean(self):
        config = small_config("downstream_mixed")
        config.n_bypass_biomarkers = 0
        data = simulate(config, seed=0)
        self.assertEqual(data.bypass.sum(), 0)

    def test_invalid_n_bypass_biomarkers_raises(self):
        with self.assertRaises(ValueError):
            SimConfig(scenario="downstream_mixed", n_bypass_biomarkers=6)
        with self.assertRaises(ValueError):
            SimConfig(scenario="downstream_mixed", n_bypass_biomarkers=-1)


class TestSignal(unittest.TestCase):
    """Sanity checks that the causal structure really shows up in the data."""

    @staticmethod
    def strength(data, variant: int, values: np.ndarray) -> float:
        """Absolute correlation between one variant and some values."""
        return abs(np.corrcoef(data.genotypes[:, variant], values)[0, 1])

    def test_upstream_biomarker_tracks_causal_genotypes(self):
        config = SimConfig(
            scenario="upstream",
            n_variants=10,
            n_causal=3,
            n_direct=2,
            n_biomarkers=2,
            n_labeled=500,
            n_unlabeled=500,
            effect_variance=1.0,
        )
        data = simulate(config, seed=0)
        causal = np.flatnonzero(data.causal_biomarker)
        other = np.flatnonzero(~data.causal_biomarker)
        causal_best = max(
            self.strength(data, j, data.biomarkers[:, 0]) for j in causal
        )
        other_best = max(
            self.strength(data, j, data.biomarkers[:, 0]) for j in other
        )
        self.assertGreater(causal_best, other_best)

    def test_downstream_biomarkers_follow_the_phenotype(self):
        # In downstream scenarios the biomarkers are built from the phenotype,
        # so each biomarker should correlate with it.
        config = SimConfig(
            scenario="downstream",
            n_variants=10,
            n_causal=3,
            n_biomarkers=2,
            n_direct=0,
            n_labeled=1000,
            correlation=0.5,
        )
        data = simulate(config, seed=0)
        corr = np.corrcoef(data.phenotype, data.biomarkers[:, 0])[0, 1]
        self.assertGreater(corr, 0.3)


if __name__ == "__main__":
    unittest.main()
