# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""Synthetic tests for concordance imparity and group fairness."""

import math
import unittest

import numpy as np

from pyhealth.metrics import concordance_imparity, group_fairness


def algorithm_b1(time, event, risk, group):
    """Algorithm B.1 of the paper written as plain loops."""
    score = dict.fromkeys(group, 0.0)
    pairs = dict.fromkeys(group, 0)
    n = len(time)
    for i in range(n):
        for j in range(n):
            ti, tj, di, dj = time[i], time[j], event[i], event[j]
            fi, fj = risk[i], risk[j]
            if i == j:
                continue
            if (
                (ti < tj and not di)
                or (tj < ti and not dj)
                or (ti == tj and not di and not dj)
            ):
                continue
            pairs[group[i]] += 1
            if ti < tj:
                value = 1.0 if fi > fj else 0.5 if fi == fj else 0.0
            elif ti > tj:
                value = 1.0 if fi < fj else 0.5 if fi == fj else 0.0
            elif di and dj:
                value = 1.0 if fi == fj else 0.5
            elif (not di and dj and fi < fj) or (di and not dj and fi > fj):
                value = 1.0
            else:
                value = 0.5
            score[group[i]] += value
    fractions = [score[g] / pairs[g] for g in pairs if pairs[g]]
    return max(fractions) - min(fractions)


class TestConcordanceImparity(unittest.TestCase):
    def test_matches_loops_with_ties_and_three_groups(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            n = 5
            time = rng.integers(1, 6, size=n)
            event = rng.integers(0, 2, size=n)
            risk = rng.integers(0, 4, size=n).astype(float)
            group = rng.integers(0, 3, size=n)
            want = algorithm_b1(
                time.tolist(), event.tolist(), risk.tolist(), group.tolist()
            )
            for chunk in (2, 1024):
                got = concordance_imparity(time, event, risk, group, chunk)
                if math.isnan(got):
                    continue  # fewer than two comparable groups
                self.assertAlmostEqual(got, want, places=12)

    def test_equal_groups_are_fair(self):
        time = [1, 1, 2, 2]
        got = concordance_imparity(time, [1] * 4, [2, 2, 1, 1], [0, 1, 0, 1])
        self.assertEqual(got, 0.0)

    def test_group_labels_may_be_strings(self):
        got = concordance_imparity(
            [1, 2, 3, 4], [1, 1, 1, 1], [4.0, 3.0, 1.0, 2.0], ["a", "a", "b", "b"]
        )
        self.assertAlmostEqual(got, 1 / 3)

    def test_one_comparable_group_is_nan(self):
        self.assertTrue(
            math.isnan(concordance_imparity([1, 2], [1, 1], [2, 1], [0, 0]))
        )
        self.assertTrue(
            math.isnan(concordance_imparity([1, 2], [0, 0], [2, 1], [0, 1]))
        )

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "risk"):
            concordance_imparity([1, 2], [1, 1], [1.0], [0, 1])
        with self.assertRaisesRegex(ValueError, "group"):
            concordance_imparity([1, 2], [1, 1], [1.0, 2.0], [0])


class TestGroupFairness(unittest.TestCase):
    def test_matches_definition(self):
        rng = np.random.default_rng(1)
        risk = rng.normal(size=5)
        group = np.array([0, 1, 2, 0, 1])
        hazard = np.exp(risk)
        for smoothing in (0.0, 1.0):
            want = max(
                abs(
                    (hazard[group == g].sum() + smoothing / 2)
                    / ((group == g).sum() + smoothing)
                    - hazard.mean()
                )
                for g in range(3)
            )
            self.assertAlmostEqual(group_fairness(risk, group, smoothing), want)

    def test_identical_risks_are_fair(self):
        self.assertAlmostEqual(group_fairness([0.3] * 4, [0, 0, 1, 1]), 0.0)

    def test_errors(self):
        for args, message in (
            (([], []), "non-empty"),
            (([np.nan], [0]), "finite"),
            (([0.0], [0, 1]), "group"),
            (([0.0], [0], -1.0), "smoothing"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                group_fairness(*args)


if __name__ == "__main__":
    unittest.main()
