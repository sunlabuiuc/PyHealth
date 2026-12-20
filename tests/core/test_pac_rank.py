"""PAC (training-conditional) split conformal."""

import unittest

import numpy as np
from scipy.stats import beta

from pyhealth.calib.predictionset import PACConformal
from pyhealth.calib.predictionset.pac_conformal import pac_rank


class TestPacRank(unittest.TestCase):
    def test_rank_matches_the_beta_rule_by_hand(self):
        n, alpha, delta = 200, 0.1, 0.1
        k = pac_rank(n, alpha, delta)
        self.assertLessEqual(beta.cdf(1 - alpha, k, n + 1 - k), delta)
        self.assertGreater(beta.cdf(1 - alpha, k - 1, n + 2 - k), delta)        # k - 1 does not qualify
        self.assertGreater(k, int(np.ceil((n + 1) * (1 - alpha))))             # more conservative than split conformal

    def test_too_few_scores_give_no_rank(self):
        self.assertIsNone(pac_rank(5, 0.05, 0.05))
        self.assertIsNone(pac_rank(0, 0.1, 0.1))

    def test_smaller_delta_needs_a_higher_rank_and_rank_grows_towards_the_quantile(self):
        self.assertLess(pac_rank(500, 0.1, 0.2), pac_rank(500, 0.1, 0.01))
        for n in (1000, 10000):
            self.assertLess(abs(pac_rank(n, 0.1, 0.1) / n - 0.9), 0.05)

    def test_coverage_given_the_calibration_set_meets_the_guarantee(self):
        rng = np.random.default_rng(0)
        n, alpha, delta, reps = 150, 0.1, 0.1, 4000
        k = pac_rank(n, alpha, delta)
        hits = 0
        for _ in range(reps):
            scores = np.sort(rng.uniform(size=n))
            coverage = scores[k - 1]               # for Uniform(0, 1) scores the coverage of a threshold is the threshold itself
            hits += coverage >= 1 - alpha
        self.assertGreaterEqual(hits / reps, 1 - delta - 0.02)
        k_split = int(np.ceil((n + 1) * (1 - alpha)))
        split_hits = np.mean([np.sort(rng.uniform(size=n))[k_split - 1] >= 1 - alpha for _ in range(reps)])
        self.assertLess(split_hits, 1 - delta)       # split conformal does not give the training-conditional guarantee at this delta


class TestPacConformalClass(unittest.TestCase):

    def test_alpha_and_delta_are_checked(self):
        with self.assertRaises(TypeError):
            PACConformal(object(), alpha=np.array([0.1, 0.2]))
        with self.assertRaises(ValueError):
            PACConformal(object(), alpha=0.1, delta=1.5)


if __name__ == "__main__":
    unittest.main()
