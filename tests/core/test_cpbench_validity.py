"""Coverage reference, patient bootstrap and the validity columns of a report."""

import math
import unittest
from unittest import mock

import numpy as np
from scipy.stats import betabinom

from pyhealth.benchmarks import Result
from pyhealth.benchmarks.cpbench.protocol import (
    aggregate,
    expand,
    parse_suite,
    validity,
)
from pyhealth.benchmarks.cpbench.protocol.validity import (
    coverage_reference,
    patient_bootstrap_interval,
)
from tests.core.cpbench_protocol_utils import BLOCKS, document


class TestCoverageReference(unittest.TestCase):
    def test_matches_scipy_beta_binomial(self):
        for n, m, alpha in ((50, 200, 0.1), (200, 37, 0.2), (999, 5000, 0.05)):
            k = math.ceil((1 - alpha) * (n + 1) - 1e-9)
            reference = betabinom(m, k, n + 1 - k)
            mean, sd = coverage_reference(n, m, alpha)
            self.assertAlmostEqual(mean, reference.mean() / m, places=10)
            self.assertAlmostEqual(sd, reference.std() / m, places=10)

    def test_matches_random_partitions_of_one_pool(self):
        rng = np.random.default_rng(0)
        pool = rng.normal(size=90)
        n, alpha = 39, 0.2
        covered = []
        for _ in range(20000):
            order = rng.permutation(len(pool))
            rank = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))  # the split conformal quantile
            q = np.sort(pool[order[:n]])[rank - 1]
            covered.append(np.mean(pool[order[n:]] <= q))
        mean, sd = coverage_reference(n, len(pool) - n, alpha)
        self.assertAlmostEqual(np.mean(covered), mean, delta=0.002)
        self.assertAlmostEqual(np.std(covered), sd, delta=0.002)

    def test_calibration_set_too_small_covers_everything(self):
        self.assertEqual(coverage_reference(8, 10, 0.1), (1.0, 0.0))
        self.assertLess(coverage_reference(9, 10, 0.1)[0], 1.0)

    def test_bad_arguments(self):
        for arguments in ((0, 10, 0.1), (10, 0, 0.1), (10, 10, 0.0), (10, 10, 1.0)):
            with self.assertRaises(ValueError):
                coverage_reference(*arguments)


class TestPatientBootstrap(unittest.TestCase):
    def test_clustered_samples_give_a_wider_interval_than_independent_ones(self):
        rng = np.random.default_rng(0)
        per_patient = (rng.uniform(size=60) < 0.8).astype(float)
        covered = np.repeat(per_patient, 20)  # 20 identical samples per patient
        clustered = patient_bootstrap_interval(covered, np.repeat(np.arange(60), 20))
        independent = patient_bootstrap_interval(covered, np.arange(len(covered)))
        self.assertGreater(clustered[1] - clustered[0], 3 * (independent[1] - independent[0]))
        self.assertLessEqual(clustered[0], covered.mean())
        self.assertGreaterEqual(clustered[1], covered.mean())

    def test_patients_of_different_sizes_are_pooled_by_samples(self):
        low, high = patient_bootstrap_interval([1] * 9 + [0], ["a"] * 9 + ["b"], n_resamples=4000)
        self.assertEqual((low, high), (0.0, 1.0))  # a draw can be all "b" or all "a"
        # Half of the draws hold both patients: 9 of their 10 samples are covered.
        middle = patient_bootstrap_interval([1] * 9 + [0], ["a"] * 9 + ["b"], n_resamples=4000, level=0.4)
        self.assertEqual(middle, (0.9, 0.9))

    def test_level_and_seed(self):
        covered = np.tile([1.0, 0.0, 1.0, 1.0], 25)
        ids = np.arange(100)
        wide = patient_bootstrap_interval(covered, ids, level=0.99)
        narrow = patient_bootstrap_interval(covered, ids, level=0.5)
        self.assertLess(wide[0], narrow[0])
        self.assertGreater(wide[1], narrow[1])
        self.assertEqual(patient_bootstrap_interval(covered, ids), patient_bootstrap_interval(covered, ids))
        self.assertNotEqual(
            patient_bootstrap_interval(covered, ids, n_resamples=50, seed=1),
            patient_bootstrap_interval(covered, ids, n_resamples=50, seed=2),
        )

    def test_bad_arguments(self):
        for covered, ids, level in (([], [], 0.95), ([1, 0], ["a"], 0.95), ([1], ["a"], 1.0)):
            with self.assertRaises(ValueError):
                patient_bootstrap_interval(covered, ids, level=level)


class TestReportColumns(unittest.TestCase):
    def setUp(self):
        self.runs = expand(
            parse_suite(document(metrics=["miscoverage_overall_ps"])), dataset_blocks=BLOCKS
        )  # 2 seeds, alpha 0.2

    def row(self, miscoverage, metadata=None, runs=None):
        runs = self.runs if runs is None else runs
        metadata = {"n_calibration": 99, "n_test": 100} if metadata is None else metadata
        results = {
            run.evaluation: Result("success", {"miscoverage_overall_ps": value}, metadata)
            for run, value in zip(runs, miscoverage)
        }
        return aggregate(runs, results)[0]

    def test_columns_follow_the_reference(self):
        row = self.row([0.1, 0.3])
        mean, sd = coverage_reference(99, 100, 0.2)
        self.assertAlmostEqual(row["coverage"], 0.8)
        self.assertAlmostEqual(row["reference_coverage"], mean)
        self.assertAlmostEqual(row["reference_sd"], sd)
        self.assertAlmostEqual(row["coverage_tolerance"], 2 * sd / math.sqrt(2))
        self.assertTrue(row["meets_target"])

    def test_the_tolerance_boundary(self):
        _, sd = coverage_reference(99, 100, 0.2)
        tolerance = 2 * sd / math.sqrt(2)
        self.assertTrue(self.row([0.2 + tolerance - 1e-6] * 2)["meets_target"])
        self.assertFalse(self.row([0.2 + tolerance + 1e-6] * 2)["meets_target"])

    def test_over_coverage_meets_the_target(self):
        self.assertTrue(self.row([0.0] * 2)["meets_target"])

    def test_no_columns_without_sizes_or_without_the_metric(self):
        self.assertNotIn("meets_target", self.row([0.2] * 2, metadata={"class_labels": [0, 1]}))
        results = {r.evaluation: Result("success", {"accuracy": 1.0}, {"n_calibration": 9, "n_test": 9}) for r in self.runs}
        self.assertNotIn("meets_target", aggregate(self.runs, results)[0])


class TestBootstrapBlocks(unittest.TestCase):
    def test_drawing_in_blocks_gives_the_same_interval(self):
        covered = np.random.default_rng(0).integers(0, 2, 500)
        ids = np.arange(500) // 2
        whole = patient_bootstrap_interval(covered, ids, n_resamples=300, seed=4)
        for at_once in (1, 250, 1000, 7 * 250):
            with self.subTest(at_once=at_once), mock.patch.object(validity, "_DRAWS_AT_ONCE", at_once):
                self.assertEqual(patient_bootstrap_interval(covered, ids, n_resamples=300, seed=4), whole)


if __name__ == "__main__":
    unittest.main()
