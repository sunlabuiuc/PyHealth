"""Tests for pyhealth.calib.predictionset.scores: the shared score module
implementing the "threshold" (LAC), "aps" (Adaptive Prediction Sets,
Romano/Sesia/Candes 2020), "raps" (Regularized Adaptive Prediction
Sets, Angelopoulos et al., ICLR 2021), and "saps" (Sorted Adaptive
Prediction Sets, Huang et al., ICML 2024) nonconformity/conformity
scores.
"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.calib.predictionset import (
    LABEL,
    RC3P,
    BaseConformal,
    ClusterLabel,
    CovariateLabel,
    GroupConditionalConformal,
    LabelShift,
    NeighborhoodLabel,
)
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_conformity_scores,
    all_class_nc_scores,
    true_class_conformity_scores,
    true_class_nc_scores,
)
from pyhealth.datasets import get_dataloader
from tests.core.label_shift_test_utils import make_sample_dataset_and_model


class TestScoresThreshold(unittest.TestCase):
    """"threshold" is just 1 - p (and its complement), regardless of rng."""

    def setUp(self):
        self.y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        self.y_true = np.array([0, 1])

    def test_all_class_nc_scores(self):
        np.testing.assert_allclose(
            all_class_nc_scores(self.y_prob, score_type="threshold"),
            1.0 - self.y_prob,
        )

    def test_all_class_conformity_scores(self):
        np.testing.assert_allclose(
            all_class_conformity_scores(self.y_prob, score_type="threshold"),
            self.y_prob,
        )

    def test_true_class_nc_scores(self):
        np.testing.assert_allclose(
            true_class_nc_scores(self.y_prob, self.y_true, score_type="threshold"),
            [0.3, 0.5],
        )

    def test_true_class_conformity_scores(self):
        np.testing.assert_allclose(
            true_class_conformity_scores(self.y_prob, self.y_true, score_type="threshold"),
            [0.7, 0.5],
        )

    def test_default_score_type_is_threshold(self):
        """Backward compatibility: omitting score_type must match the old,
        hardcoded 1 - p behavior every caller used before score_type
        existed."""
        np.testing.assert_allclose(
            all_class_nc_scores(self.y_prob),
            1.0 - self.y_prob,
        )


class TestScoresAPS(unittest.TestCase):
    """Verify the APS score formula: E(x,k) = [sum of probs ranked above k]
    + U * p(k), and its structural properties."""

    def test_non_randomized_matches_hand_computation(self):
        """With randomize=False (U=1), APS collapses to the cumulative sum
        of sorted probabilities -- hand-computable exactly."""
        y_prob = np.array([[0.5, 0.3, 0.15, 0.05]])
        rng = np.random.default_rng(0)
        scores = all_class_nc_scores(y_prob, score_type="aps", rng=rng, randomize=False)
        # sorted descending: 0.5, 0.3, 0.15, 0.05 -> cumsum 0.5, 0.8, 0.95, 1.0
        np.testing.assert_allclose(scores, [[0.5, 0.8, 0.95, 1.0]])

    def test_scores_bounded_in_unit_interval(self):
        rng = np.random.default_rng(1)
        n, k = 50, 6
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        scores = all_class_nc_scores(y_prob, score_type="aps", rng=rng)
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))

    def test_higher_probability_class_has_lower_or_equal_nc_score(self):
        """APS nonconformity score must be monotonically non-decreasing as
        predicted probability decreases (higher-probability classes are
        included in smaller/first-formed sets)."""
        rng = np.random.default_rng(2)
        y_prob = np.array([[0.6, 0.25, 0.1, 0.05]])
        scores = all_class_nc_scores(y_prob, score_type="aps", rng=rng, randomize=False)[0]
        order = np.argsort(-y_prob[0])
        sorted_scores = scores[order]
        self.assertTrue(np.all(np.diff(sorted_scores) >= -1e-12))

    def test_reproducible_with_seeded_rng(self):
        y_prob = np.array([[0.4, 0.35, 0.25]])
        s1 = all_class_nc_scores(y_prob, score_type="aps", rng=np.random.default_rng(42))
        s2 = all_class_nc_scores(y_prob, score_type="aps", rng=np.random.default_rng(42))
        np.testing.assert_allclose(s1, s2)

    def test_nc_and_conformity_are_complementary(self):
        rng = np.random.default_rng(3)
        y_prob = np.array([[0.5, 0.3, 0.2]])
        nc = all_class_nc_scores(y_prob, score_type="aps", rng=np.random.default_rng(3))
        conf = all_class_conformity_scores(y_prob, score_type="aps", rng=np.random.default_rng(3))
        np.testing.assert_allclose(nc, 1.0 - conf)

    def test_true_class_score_matches_all_class_indexing(self):
        rng = np.random.default_rng(4)
        y_prob = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
        y_true = np.array([1, 2])
        all_scores = all_class_nc_scores(y_prob, score_type="aps", rng=np.random.default_rng(4))
        true_scores = true_class_nc_scores(y_prob, y_true, score_type="aps", rng=np.random.default_rng(4))
        np.testing.assert_allclose(true_scores, all_scores[np.arange(2), y_true])


class TestScoresMargin(unittest.TestCase):
    """"margin" is Papadopoulos, Vovk, and Gammerman (2007)'s nonconformity
    measure for neural-network classifiers: alpha(x, k) = max_{j!=k} p(j)
    - p(k). Verified against the ICTAI 2007 paper's Section 4.2 formula
    (also restated verbatim in Papadopoulos's 2008 InTech chapter as "the
    natural nonconformity measure")."""

    def test_hand_computed_no_ties(self):
        y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        # Row 0: top1=0.7 (class 0), top2=0.2.
        #   class0 (is top): 0.2 - 0.7 = -0.5
        #   class1: 0.7 - 0.2 = 0.5
        #   class2: 0.7 - 0.1 = 0.6
        # Row 1: top1=0.5 (class 1), top2=0.3.
        #   class0: 0.5 - 0.3 = 0.2
        #   class1 (is top): 0.3 - 0.5 = -0.2
        #   class2: 0.5 - 0.2 = 0.3
        scores = all_class_nc_scores(y_prob, score_type="margin")
        np.testing.assert_allclose(scores, [[-0.5, 0.5, 0.6], [0.2, -0.2, 0.3]])

    def test_true_class_matches_all_class_indexing(self):
        y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        y_true = np.array([0, 1])
        np.testing.assert_allclose(
            true_class_nc_scores(y_prob, y_true, score_type="margin"),
            [-0.5, -0.2],
        )

    def test_conformity_is_one_minus_nonconformity(self):
        y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        nc = all_class_nc_scores(y_prob, score_type="margin")
        conf = all_class_conformity_scores(y_prob, score_type="margin")
        np.testing.assert_allclose(conf, 1.0 - nc)

    def test_tie_at_max_uses_max_as_max_others_for_both_tied_classes(self):
        """When two classes tie for the top probability, each tied class's
        "best other class" is still the max value (the other tied class),
        not the third-place value -- a naive "drop my own rank-1 slot"
        implementation would get this wrong."""
        y_prob = np.array([[0.45, 0.45, 0.1]])
        scores = all_class_nc_scores(y_prob, score_type="margin")[0]
        # Both tied classes: max_{j!=k} p_j = 0.45 (the other tied class).
        np.testing.assert_allclose(scores[0], 0.45 - 0.45)
        np.testing.assert_allclose(scores[1], 0.45 - 0.45)
        # Untied third class: max_{j!=k} p_j = 0.45 (either tied class).
        np.testing.assert_allclose(scores[2], 0.45 - 0.1)

    def test_true_class_with_highest_probability_has_lowest_score(self):
        """The true class being far ahead of its best competitor should
        yield a strongly negative (very conforming) margin score."""
        y_prob = np.array([[0.9, 0.06, 0.04]])
        y_true = np.array([0])
        score = true_class_nc_scores(y_prob, y_true, score_type="margin")[0]
        self.assertLess(score, 0)
        np.testing.assert_allclose(score, 0.06 - 0.9)

    def test_binary_classification_two_classes(self):
        """With K=2, each class's only "other" is the remaining class."""
        y_prob = np.array([[0.8, 0.2], [0.35, 0.65]])
        scores = all_class_nc_scores(y_prob, score_type="margin")
        np.testing.assert_allclose(
            scores, [[0.2 - 0.8, 0.8 - 0.2], [0.65 - 0.35, 0.35 - 0.65]]
        )

    def test_scores_sum_to_zero_within_row_for_binary(self):
        """For K=2 specifically, alpha(x,0) = -alpha(x,1) by construction."""
        rng = np.random.default_rng(8)
        y_prob = rng.dirichlet([1, 1], size=20)
        scores = all_class_nc_scores(y_prob, score_type="margin")
        np.testing.assert_allclose(scores[:, 0], -scores[:, 1], atol=1e-12)


class TestScoresCoverage(unittest.TestCase):
    """The core statistical property: both score types must achieve
    approximately the target marginal coverage under split conformal
    calibration, for both marginal and class-conditional targets."""

    def _query_quantile(self, nc_scores, alpha):
        nc_scores = np.sort(nc_scores)
        n = len(nc_scores)
        loc = int(np.ceil((1 - alpha) * (n + 1))) - 1
        if loc >= n:
            return np.inf
        return float(nc_scores[loc])

    def test_marginal_coverage_threshold_and_aps(self):
        rng = np.random.default_rng(5)
        n, k = 4000, 5
        logits = rng.normal(size=(n, k)) * 2
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])
        cal, test = slice(0, n // 2), slice(n // 2, n)
        alpha = 0.1

        for score_type in SUPPORTED_SCORE_TYPES:
            cal_rng = np.random.default_rng(6)
            nc_cal = true_class_nc_scores(
                y_prob[cal], y_true[cal], score_type=score_type, rng=cal_rng
            )
            t = self._query_quantile(nc_cal, alpha)
            test_rng = np.random.default_rng(7)
            nc_test = all_class_nc_scores(y_prob[test], score_type=score_type, rng=test_rng)
            predset = nc_test <= t
            covered = predset[np.arange(n // 2), y_true[test]]
            coverage = covered.mean()
            # Allow generous slack for finite-sample noise at N=2000.
            self.assertGreaterEqual(
                coverage, 1 - alpha - 0.05,
                f"{score_type} marginal coverage {coverage:.3f} too far below target",
            )


class TestScoresValidation(unittest.TestCase):
    def test_unknown_score_type_raises(self):
        y_prob = np.array([[0.5, 0.5]])
        with self.assertRaises(ValueError):
            all_class_nc_scores(y_prob, score_type="not_a_real_score_type")


class TestScoresRAPS(unittest.TestCase):
    """RAPS (Angelopoulos et al., ICLR 2021): S_RAPS(x, y, u) = S_APS(x, y, u)
    + lambda * (rank(x, y) - k_reg)^+, with rank 1-indexed descending,
    u ~ Uniform(0,1) drawn once per row (u=1 when randomize=False),
    lambda >= 0, k_reg >= 0. Defaults: raps_lambda=0.1, raps_kreg=1.
    """

    def setUp(self):
        self.y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        self.y_true = np.array([0, 1])

    def test_raps_in_supported_types(self):
        self.assertIn("raps", SUPPORTED_SCORE_TYPES)

    def test_hand_computed_lambda_0_1_kreg_1(self):
        # randomize=False so u=1. APS [0.7, 0.9, 1.0] plus penalties
        # [0, 0.1, 0.2] for ranks 1, 2, 3 with kreg=1.
        scores = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]),
            score_type="raps",
            randomize=False,
            raps_lambda=0.1,
            raps_kreg=1,
        )
        np.testing.assert_allclose(scores, [[0.7, 1.0, 1.2]])

    def test_hand_computed_two_rows(self):
        # Row 0: APS [0.7, 0.9, 1.0], penalties [0, 0, 0.2] at kreg=2.
        # Row 1: class order by prob 1, 0, 2; APS [0.8, 0.5, 1.0],
        # penalties [0, 0, 0.2].
        scores = all_class_nc_scores(
            self.y_prob,
            score_type="raps",
            randomize=False,
            raps_lambda=0.2,
            raps_kreg=2,
        )
        np.testing.assert_allclose(
            scores, [[0.7, 0.9, 1.2], [0.8, 0.5, 1.2]]
        )

    def test_reduces_to_aps_when_lambda_zero(self):
        # lambda=0 makes RAPS exactly APS: same APS computation, zero
        # penalty. Independently seeded RNGs (same seed) and exact
        # equality, including a tied-probability row, verify the shared
        # ranking convention (one rank order, one uniform draw).
        y_prob = np.array([[0.7, 0.2, 0.1], [0.4, 0.4, 0.2]])
        aps = all_class_nc_scores(
            y_prob, score_type="aps", rng=np.random.default_rng(3)
        )
        raps = all_class_nc_scores(
            y_prob,
            score_type="raps",
            rng=np.random.default_rng(3),
            raps_lambda=0,
            raps_kreg=1,
        )
        np.testing.assert_array_equal(raps, aps)

    def test_no_penalty_below_kreg(self):
        # With kreg=3 and K=3 no rank exceeds kreg, so RAPS equals APS.
        aps = all_class_nc_scores(
            self.y_prob, score_type="aps", randomize=False
        )
        raps = all_class_nc_scores(
            self.y_prob,
            score_type="raps",
            randomize=False,
            raps_lambda=0.1,
            raps_kreg=3,
        )
        np.testing.assert_array_equal(raps, aps)

    def test_penalty_monotone_in_rank(self):
        # The penalty is non-decreasing in rank; with lambda > 0 the total
        # score is strictly increasing in rank beyond kreg (distinct
        # probabilities, randomize=False so u=1).
        y_prob = np.array([[0.5, 0.3, 0.2], [0.2, 0.6, 0.15]])
        scores = all_class_nc_scores(
            y_prob,
            score_type="raps",
            randomize=False,
            raps_lambda=0.1,
            raps_kreg=1,
        )
        for i in range(2):
            sorted_scores = np.sort(scores[i])
            self.assertTrue(np.all(np.diff(sorted_scores) > 0))

    def test_randomized_bounds(self):
        # Each randomized score lies within [APS lower + penalty,
        # APS upper + penalty] for its rank (u in [0, 1]).
        y_prob = np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]])
        lam, kreg = 0.1, 1
        rng = np.random.default_rng(0)
        scores = all_class_nc_scores(
            y_prob, score_type="raps", rng=rng,
            raps_lambda=lam, raps_kreg=kreg,
        )
        for i in range(2):
            order = np.argsort(-y_prob[i])
            sorted_probs = y_prob[i][order]
            cumsum_excl = np.cumsum(sorted_probs) - sorted_probs
            for r in range(3):
                penalty = lam * max(r + 1 - kreg, 0)
                lo = cumsum_excl[r] + penalty
                hi = cumsum_excl[r] + sorted_probs[r] + penalty
                self.assertGreaterEqual(scores[i, order[r]], lo)
                self.assertLessEqual(scores[i, order[r]], hi)

    def test_lambda_effect(self):
        # A larger lambda leaves ranks <= kreg unchanged and strictly
        # increases ranks > kreg.
        kwargs = {"score_type": "raps", "randomize": False, "raps_kreg": 1}
        s_small = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]), raps_lambda=0.1, **kwargs
        )
        s_large = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]), raps_lambda=0.5, **kwargs
        )
        self.assertAlmostEqual(s_small[0, 0], s_large[0, 0])
        self.assertLess(s_small[0, 1], s_large[0, 1])
        self.assertLess(s_small[0, 2], s_large[0, 2])

    def test_kreg_effect(self):
        # A larger kreg lowers or leaves scores unchanged (fewer ranks
        # penalized).
        kwargs = {"score_type": "raps", "randomize": False, "raps_lambda": 0.1}
        s_small_kreg = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]), raps_kreg=1, **kwargs
        )
        s_large_kreg = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]), raps_kreg=3, **kwargs
        )
        np.testing.assert_allclose(s_small_kreg, [[0.7, 1.0, 1.2]])
        np.testing.assert_allclose(s_large_kreg, [[0.7, 0.9, 1.0]])
        self.assertTrue(np.all(s_large_kreg <= s_small_kreg))

    def test_lambda_validation(self):
        y_prob = np.array([[0.7, 0.2, 0.1]])
        for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                all_class_nc_scores(
                    y_prob, score_type="raps", raps_lambda=bad
                )
        for bad in ("0.1", True, False, None):
            with self.assertRaises(TypeError):
                all_class_nc_scores(
                    y_prob, score_type="raps", raps_lambda=bad
                )
        # Python int/float and NumPy scalars are accepted.
        for good in (1, 0.1, np.float64(0.2), np.int64(1)):
            scores = all_class_nc_scores(
                y_prob, score_type="raps", raps_lambda=good
            )
            self.assertEqual(scores.shape, (1, 3))

    def test_kreg_validation(self):
        y_prob = np.array([[0.7, 0.2, 0.1]])
        for bad in (True, False, "5", 1.5, 5.0, None):
            with self.assertRaises(TypeError):
                all_class_nc_scores(
                    y_prob, score_type="raps", raps_kreg=bad
                )
        for bad in (-1, -5):
            with self.assertRaises(ValueError):
                all_class_nc_scores(
                    y_prob, score_type="raps", raps_kreg=bad
                )
        # Python int and NumPy integer scalars are accepted.
        for good in (0, 1, 5, np.int64(2)):
            scores = all_class_nc_scores(
                y_prob, score_type="raps", raps_kreg=good
            )
            self.assertEqual(scores.shape, (1, 3))

    def test_true_class_nc_scores(self):
        scores = true_class_nc_scores(
            self.y_prob,
            np.array([2, 0]),
            score_type="raps",
            randomize=False,
            raps_lambda=0.1,
            raps_kreg=1,
        )
        np.testing.assert_allclose(scores, [1.2, 0.9])

    def test_conformity_complement(self):
        rng = np.random.default_rng(0)
        nc = all_class_nc_scores(
            self.y_prob, score_type="raps", rng=rng,
            raps_lambda=0.1, raps_kreg=1,
        )
        rng = np.random.default_rng(0)
        conformity = all_class_conformity_scores(
            self.y_prob, score_type="raps", rng=rng,
            raps_lambda=0.1, raps_kreg=1,
        )
        np.testing.assert_allclose(conformity, 1.0 - nc)

    def test_reproducible_with_seeded_rng(self):
        kwargs = {"score_type": "raps", "raps_lambda": 0.1, "raps_kreg": 1}
        s1 = all_class_nc_scores(
            self.y_prob, rng=np.random.default_rng(42), **kwargs
        )
        s2 = all_class_nc_scores(
            self.y_prob, rng=np.random.default_rng(42), **kwargs
        )
        np.testing.assert_array_equal(s1, s2)

    def test_aps_ignores_raps_params(self):
        # RAPS parameters must not change any other score type's behavior,
        # including when they are invalid (validation runs only for raps).
        for score_type in ("aps", "threshold"):
            kwargs = {"score_type": score_type, "rng": np.random.default_rng(3)}
            plain = all_class_nc_scores(self.y_prob, **kwargs)
            kwargs = {
                "score_type": score_type,
                "rng": np.random.default_rng(3),
                "raps_lambda": 0.5,
                "raps_kreg": 2,
            }
            with_params = all_class_nc_scores(self.y_prob, **kwargs)
            np.testing.assert_array_equal(plain, with_params)
            invalid = {
                "score_type": score_type,
                "rng": np.random.default_rng(3),
                "raps_lambda": -1,
                "raps_kreg": -1,
            }
            all_class_nc_scores(self.y_prob, **invalid)  # must not raise

    def test_marginal_coverage_raps(self):
        rng = np.random.default_rng(5)
        n, k = 4000, 5
        logits = rng.normal(size=(n, k)) * 2
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])
        cal, test = slice(0, n // 2), slice(n // 2, n)
        alpha = 0.1
        cal_rng = np.random.default_rng(6)
        nc_cal = true_class_nc_scores(
            y_prob[cal], y_true[cal], score_type="raps", rng=cal_rng,
            raps_lambda=0.1, raps_kreg=2,
        )
        nc_cal = np.sort(nc_cal)
        loc = int(np.ceil((1 - alpha) * (len(nc_cal) + 1))) - 1
        t = float(nc_cal[loc])
        test_rng = np.random.default_rng(7)
        nc_test = all_class_nc_scores(
            y_prob[test], score_type="raps", rng=test_rng,
            raps_lambda=0.1, raps_kreg=2,
        )
        predset = nc_test <= t
        coverage = predset[np.arange(n // 2), y_true[test]].mean()
        self.assertGreaterEqual(coverage, 1 - alpha - 0.05)

    def test_positional_random_state_compat(self):
        # Regression test: raps params were added after the pre-existing
        # parameters, so positional constructor calls from before RAPS
        # keep their meaning. BaseConformal(model, 0.1, "aps", 42) must
        # still bind 42 to random_state, not to a RAPS parameter.
        _, model = make_sample_dataset_and_model()
        c = BaseConformal(model, 0.1, "aps", 42)
        self.assertEqual(c.raps_lambda, 0.1)
        self.assertEqual(c.raps_kreg, 1)
        expected = np.random.default_rng(42).uniform()
        self.assertAlmostEqual(c.rng.uniform(), expected)

    def test_baseconformal_forwards_raps_params(self):
        # The public predictor path must actually use the RAPS params: a
        # larger lambda raises penalized-rank calibration scores, so the
        # calibrated threshold is monotone in lambda. kreg=1 is pinned
        # explicitly: with kreg=5 and 3 classes every penalty would be
        # zero and the test would be vacuous. Calibration uses synthetic
        # probabilities through the real calibrate() (the 6-sample
        # fixture gives inf thresholds at alpha=0.1 for any lambda, which
        # cannot show the forwarding).
        rng = np.random.default_rng(11)
        n, k = 2000, 3
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])
        cal_ds = object()

        def fake_prepare(model, dataset, keys, **kwargs):
            return {"y_prob": y_prob, "y_true": y_true}

        _, model = make_sample_dataset_and_model()
        c_small = BaseConformal(
            model=model,
            alpha=0.1,
            score_type="raps",
            raps_lambda=0.1,
            raps_kreg=1,
            random_state=0,
        )
        c_large = BaseConformal(
            model=model,
            alpha=0.1,
            score_type="raps",
            raps_lambda=0.5,
            raps_kreg=1,
            random_state=0,
        )
        with patch(
            "pyhealth.calib.predictionset.base_conformal"
            ".prepare_numpy_dataset",
            side_effect=fake_prepare,
        ):
            c_small.calibrate(cal_dataset=cal_ds)
            c_large.calibrate(cal_dataset=cal_ds)
        t_small = np.asarray(c_small.t, dtype=float)
        t_large = np.asarray(c_large.t, dtype=float)
        self.assertTrue(np.all(t_large >= t_small))
        self.assertFalse(np.allclose(t_small, t_large))
        dataset, _ = make_sample_dataset_and_model()
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        with torch.no_grad():
            out = c_large(**batch)
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, out["y_prob"].shape)

    def test_rc3p_forwards_raps_calibrate_and_inference(self):
        # Regression test: RC3P calibrates with its own
        # true_class_nc_scores() call and scores candidates through
        # LABEL.forward(), so the configured RAPS params must reach
        # both calls; otherwise the calibrated threshold and the
        # candidate scores would use different RAPS scores. (After
        # merged #1375 RC3P subclasses LABEL, so the inference spy
        # targets the label module, not the rc3p module.)
        import pyhealth.calib.predictionset.label as label_mod
        import pyhealth.calib.predictionset.rc3p as rc3p_mod

        rng = np.random.default_rng(21)
        n, k = 600, 3
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])

        def fake_prepare(model, dataset, keys, **kwargs):
            return {"y_prob": y_prob, "y_true": y_true}

        _, model = make_sample_dataset_and_model()
        rc3p = RC3P(
            model=model,
            alpha=0.2,
            score_type="raps",
            random_state=0,
            raps_lambda=0.5,
            raps_kreg=2,
        )

        seen = {}
        real_true = rc3p_mod.true_class_nc_scores
        real_all = label_mod.all_class_nc_scores

        def spy_true(*args, **kwargs):
            seen["calibrate"] = (
                kwargs.get("raps_lambda"),
                kwargs.get("raps_kreg"),
            )
            return real_true(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"] = (
                kwargs.get("raps_lambda"),
                kwargs.get("raps_kreg"),
            )
            return real_all(*args, **kwargs)

        class ProbStub(torch.nn.Module):
            def __init__(self, probs):
                super().__init__()
                self._probs = torch.as_tensor(probs, dtype=torch.float32)
                self.mode = "multiclass"
                self.device = torch.device("cpu")

            def forward(self, **kwargs):
                return {"y_prob": self._probs}

        with patch(
            "pyhealth.calib.predictionset.rc3p.prepare_numpy_dataset",
            side_effect=fake_prepare,
        ), patch.object(rc3p_mod, "true_class_nc_scores", spy_true), patch.object(
            label_mod, "all_class_nc_scores", spy_all
        ):
            rc3p.calibrate(cal_dataset=object())
            rc3p.model = ProbStub(y_prob)
            out = rc3p.forward()
        self.assertEqual(seen["calibrate"], (0.5, 2))
        self.assertEqual(seen["inference"], (0.5, 2))
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (n, k))


class TestPredictorRAPSForwarding(unittest.TestCase):
    """Each predictor must forward its configured raps_lambda and
    raps_kreg to both the calibration-time and inference-time score
    calls. The score functions are spied on in each predictor's own
    module (the conformity variants for CovariateLabel and
    NeighborhoodLabel), while calibration data comes from a stubbed
    prepare step and inference from a stub model, mirroring the RC3P
    test above."""

    def _synthetic_probs(self, seed=21, n=600, k=3):
        rng = np.random.default_rng(seed)
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])
        return y_prob, y_true

    def _check(
        self, make_predictor, calibrate_fn, true_target, all_target,
        prepare_target,
    ):
        import importlib

        y_prob, y_true = self._synthetic_probs()
        rng = np.random.default_rng(7)
        cal_emb = rng.normal(size=(600, 4))
        train_emb = rng.normal(size=(50, 4))

        def fake_prepare(model, dataset, keys, **kwargs):
            return {"y_prob": y_prob, "y_true": y_true}

        _, model = make_sample_dataset_and_model()
        predictor = make_predictor(model)
        seen = {"calibrate": [], "inference": []}

        true_mod_name, true_attr = true_target.rsplit(".", 1)
        all_mod_name, all_attr = all_target.rsplit(".", 1)
        real_true = getattr(
            importlib.import_module(true_mod_name), true_attr
        )
        real_all = getattr(importlib.import_module(all_mod_name), all_attr)

        def spy_true(*args, **kwargs):
            seen["calibrate"].append(
                (kwargs.get("raps_lambda"), kwargs.get("raps_kreg"))
            )
            return real_true(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"].append(
                (kwargs.get("raps_lambda"), kwargs.get("raps_kreg"))
            )
            return real_all(*args, **kwargs)

        class ProbStub(torch.nn.Module):
            def __init__(self, probs, embeddings):
                super().__init__()
                self._probs = torch.as_tensor(probs, dtype=torch.float32)
                self._embed = torch.as_tensor(
                    embeddings, dtype=torch.float64
                )
                self.mode = "multiclass"
                self.device = torch.device("cpu")

            def forward(self, **kwargs):
                return {"y_prob": self._probs, "embed": self._embed}

        with patch(true_target, spy_true), patch(all_target, spy_all), patch(
            prepare_target, side_effect=fake_prepare
        ):
            calibrate_fn(predictor, train_emb, cal_emb)
            predictor.model = ProbStub(y_prob, cal_emb)
            out = predictor.forward()
        self.assertTrue(seen["calibrate"], "no calibration score call seen")
        self.assertTrue(seen["inference"], "no inference score call seen")
        self.assertTrue(
            all(v == (0.5, 2) for v in seen["calibrate"]),
            f"calibration calls got RAPS params {seen['calibrate']}",
        )
        self.assertTrue(
            all(v == (0.5, 2) for v in seen["inference"]),
            f"inference calls got RAPS params {seen['inference']}",
        )
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (600, 3))

    def test_label_forwards_raps_params(self):
        self._check(
            lambda model: LABEL(
                model=model,
                alpha=0.2,
                score_type="raps",
                raps_lambda=0.5,
                raps_kreg=2,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object()
            ),
            "pyhealth.calib.predictionset.label.true_class_nc_scores",
            "pyhealth.calib.predictionset.label.all_class_nc_scores",
            "pyhealth.calib.predictionset.label.prepare_numpy_dataset",
        )

    def test_cluster_label_forwards_raps_params(self):
        self._check(
            lambda model: ClusterLabel(
                model=model,
                alpha=0.2,
                n_clusters=2,
                score_type="raps",
                raps_lambda=0.5,
                raps_kreg=2,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(),
                train_embeddings=train_emb,
                cal_embeddings=cal_emb,
            ),
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".true_class_nc_scores",
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".all_class_nc_scores",
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".prepare_numpy_dataset",
        )

    def test_neighborhood_label_forwards_raps_params(self):
        self._check(
            lambda model: NeighborhoodLabel(
                model=model,
                alpha=0.2,
                k_neighbors=50,
                score_type="raps",
                raps_lambda=0.5,
                raps_kreg=2,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(), cal_embeddings=cal_emb
            ),
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".true_class_conformity_scores",
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".all_class_conformity_scores",
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".prepare_numpy_dataset",
        )

    def test_covariate_label_forwards_raps_params(self):
        self._check(
            lambda model: CovariateLabel(
                model=model,
                alpha=0.2,
                score_type="raps",
                raps_lambda=0.5,
                raps_kreg=2,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(), cal_weights=np.ones(600)
            ),
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".true_class_conformity_scores",
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".all_class_conformity_scores",
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".prepare_numpy_dataset",
        )

    def test_label_shift_forwards_raps_params(self):
        # LabelShift calibrates with its own true_class_nc_scores call
        # and scores candidates through BaseConformal.forward, so the
        # inference spy targets the base_conformal module.
        self._check(
            lambda model: LabelShift(
                model=model,
                alpha=0.2,
                score_type="raps",
                raps_lambda=0.5,
                raps_kreg=2,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=[None] * 600,
                target_label_dist=[0.5, 0.3, 0.2],
            ),
            "pyhealth.calib.predictionset.label_shift.label_shift"
            ".true_class_nc_scores",
            "pyhealth.calib.predictionset.base_conformal"
            ".all_class_nc_scores",
            "pyhealth.calib.predictionset.label_shift.label_shift"
            ".prepare_numpy_dataset",
        )

    def test_group_conditional_forwards_raps_params(self):
        y_prob, y_true = self._synthetic_probs()
        groups = np.array(["a", "b"] * 300)
        _, model = make_sample_dataset_and_model()
        predictor = GroupConditionalConformal(
            model=model,
            alpha=0.2,
            score_type="raps",
            raps_lambda=0.5,
            raps_kreg=2,
            random_state=0,
        )
        seen = {"calibrate": [], "inference": []}

        def spy_true(*args, **kwargs):
            seen["calibrate"].append(
                (kwargs.get("raps_lambda"), kwargs.get("raps_kreg"))
            )
            return true_class_nc_scores(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"].append(
                (kwargs.get("raps_lambda"), kwargs.get("raps_kreg"))
            )
            return all_class_nc_scores(*args, **kwargs)

        with patch(
            "pyhealth.calib.predictionset.group_conditional"
            ".true_class_nc_scores",
            spy_true,
        ), patch(
            "pyhealth.calib.predictionset.group_conditional"
            ".all_class_nc_scores",
            spy_all,
        ):
            predictor.calibrate(scores=y_prob, labels=y_true, groups=groups)
            out = predictor.forward(
                y_prob=torch.as_tensor(y_prob, dtype=torch.float32),
                subgroup=groups,
            )

        self.assertEqual(seen["calibrate"], [(0.5, 2)])
        self.assertEqual(seen["inference"], [(0.5, 2)])
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (600, 3))


class TestScoresSAPS(unittest.TestCase):
    """SAPS (Huang et al., ICML 2024, Eq. 10): with pi_max the row's
    maximum probability, rank the 1-indexed descending rank,
    u ~ Uniform(0,1) drawn once per row (u=1 when randomize=False),
    and lambda >= 0,

        score = u * pi_max                     if rank == 1
        score = pi_max + (rank - 2 + u) * lambda  otherwise.
    """

    def setUp(self):
        self.y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        self.y_true = np.array([0, 1])

    def test_saps_in_supported_types(self):
        self.assertIn("saps", SUPPORTED_SCORE_TYPES)

    def test_hand_computed_lambda_0_1(self):
        # randomize=False so u=1: rank 1 -> 0.7; rank 2 ->
        # 0.7 + (0 + 1) * 0.1 = 0.8; rank 3 -> 0.7 + (1 + 1) * 0.1 = 0.9.
        scores = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]),
            score_type="saps",
            randomize=False,
            saps_lambda=0.1,
        )
        np.testing.assert_allclose(scores, [[0.7, 0.8, 0.9]])

    def test_hand_computed_lambda_0_2(self):
        # Row 0: pi_max 0.7, ranks 1,2,3 -> [0.7, 0.7+0.2, 0.7+0.4].
        # Row 1: pi_max 0.5, class order by prob 1,0,2 -> ranks 2,1,3 ->
        # [0.5+0.2, 0.5, 0.5+0.4].
        scores = all_class_nc_scores(
            self.y_prob, score_type="saps", randomize=False, saps_lambda=0.2
        )
        np.testing.assert_allclose(
            scores, [[0.7, 0.9, 1.1], [0.7, 0.5, 0.9]]
        )

    def test_discards_tail_probabilities(self):
        # The paper's key property: only pi_max matters, so two rows with
        # the same max but different tails score identically.
        y_prob = np.array([[0.6, 0.3, 0.1], [0.6, 0.25, 0.15]])
        scores = all_class_nc_scores(
            y_prob, score_type="saps", randomize=False, saps_lambda=0.1
        )
        np.testing.assert_allclose(
            scores, [[0.6, 0.7, 0.8], [0.6, 0.7, 0.8]]
        )

    def test_randomized_bounds(self):
        # With u in [0, 1]: rank-1 score in [0, pi_max]; rank r >= 2 in
        # [pi_max + (r-2)*lambda, pi_max + (r-1)*lambda].
        y_prob = np.array([[0.7, 0.2, 0.1], [0.4, 0.35, 0.25]])
        lam = 0.1
        rng = np.random.default_rng(0)
        scores = all_class_nc_scores(
            y_prob, score_type="saps", rng=rng, saps_lambda=lam
        )
        for i in range(2):
            pi_max = y_prob[i].max()
            ranks = np.argsort(np.argsort(-y_prob[i])) + 1
            for k in range(3):
                r = ranks[k]
                if r == 1:
                    self.assertGreaterEqual(scores[i, k], 0.0)
                    self.assertLessEqual(scores[i, k], pi_max)
                else:
                    self.assertGreaterEqual(
                        scores[i, k], pi_max + (r - 2) * lam
                    )
                    self.assertLessEqual(
                        scores[i, k], pi_max + (r - 1) * lam
                    )

    def test_nested_prefix_positive_lambda(self):
        # With lambda > 0 the scores are strictly increasing in rank, so
        # ascending score order matches descending probability order and
        # every prediction set is a prefix of the probability-sorted
        # classes.
        y_prob = np.array([[0.5, 0.3, 0.2], [0.2, 0.6, 0.15]])
        scores = all_class_nc_scores(
            y_prob, score_type="saps", randomize=False, saps_lambda=0.1
        )
        for i in range(2):
            self.assertListEqual(
                list(np.argsort(scores[i])), list(np.argsort(-y_prob[i]))
            )

    def test_lambda_effect(self):
        # A larger lambda leaves rank-1 scores unchanged and strictly
        # increases rank >= 2 scores.
        kwargs = {"score_type": "saps", "randomize": False}
        s_small = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]), saps_lambda=0.1, **kwargs
        )
        s_large = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1]]), saps_lambda=0.5, **kwargs
        )
        self.assertAlmostEqual(s_small[0, 0], s_large[0, 0])
        self.assertLess(s_small[0, 1], s_large[0, 1])
        self.assertLess(s_small[0, 2], s_large[0, 2])

    def test_zero_lambda_boundary(self):
        # At lambda=0 every non-top rank scores exactly pi_max (u=1 here),
        # so only the top class can beat the max-probability threshold.
        scores = all_class_nc_scores(
            np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]]),
            score_type="saps",
            randomize=False,
            saps_lambda=0,
        )
        np.testing.assert_allclose(
            scores, [[0.7, 0.7, 0.7], [0.5, 0.5, 0.5]]
        )

    def test_lambda_validation(self):
        y_prob = np.array([[0.7, 0.2, 0.1]])
        for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                all_class_nc_scores(
                    y_prob, score_type="saps", saps_lambda=bad
                )
        for bad in ("0.1", True, False, None):
            with self.assertRaises(TypeError):
                all_class_nc_scores(
                    y_prob, score_type="saps", saps_lambda=bad
                )
        # Python int/float and NumPy scalars are accepted.
        for good in (1, 0.1, np.float64(0.2), np.int64(1)):
            scores = all_class_nc_scores(
                y_prob, score_type="saps", saps_lambda=good
            )
            self.assertEqual(scores.shape, (1, 3))

    def test_true_class_nc_scores(self):
        scores = true_class_nc_scores(
            self.y_prob,
            self.y_true,
            score_type="saps",
            randomize=False,
            saps_lambda=0.2,
        )
        np.testing.assert_allclose(scores, [0.7, 0.5])

    def test_conformity_complement(self):
        rng = np.random.default_rng(0)
        nc = all_class_nc_scores(
            self.y_prob, score_type="saps", rng=rng, saps_lambda=0.1
        )
        rng = np.random.default_rng(0)
        conformity = all_class_conformity_scores(
            self.y_prob, score_type="saps", rng=rng, saps_lambda=0.1
        )
        np.testing.assert_allclose(conformity, 1.0 - nc)

    def test_reproducible_with_seeded_rng(self):
        kwargs = {"score_type": "saps", "saps_lambda": 0.1}
        s1 = all_class_nc_scores(
            self.y_prob, rng=np.random.default_rng(42), **kwargs
        )
        s2 = all_class_nc_scores(
            self.y_prob, rng=np.random.default_rng(42), **kwargs
        )
        np.testing.assert_array_equal(s1, s2)

    def test_aps_ignores_saps_lambda(self):
        # saps_lambda must not change any other score type's behavior.
        kwargs = {"score_type": "aps", "rng": np.random.default_rng(3)}
        plain = all_class_nc_scores(self.y_prob, **kwargs)
        kwargs = {
            "score_type": "aps",
            "rng": np.random.default_rng(3),
            "saps_lambda": 0.5,
        }
        with_lambda = all_class_nc_scores(self.y_prob, **kwargs)
        np.testing.assert_array_equal(plain, with_lambda)

    def test_positional_random_state_compat(self):
        # Regression test: saps_lambda was added after the pre-existing
        # parameters, so positional constructor calls from before SAPS
        # keep their meaning. BaseConformal(model, 0.1, "aps", 42) must
        # still bind 42 to random_state, not to saps_lambda.
        _, model = make_sample_dataset_and_model()
        c = BaseConformal(model, 0.1, "aps", 42)
        self.assertEqual(c.saps_lambda, 0.1)
        expected = np.random.default_rng(42).uniform()
        self.assertAlmostEqual(c.rng.uniform(), expected)

    def test_rc3p_forwards_lambda_calibrate_and_inference(self):
        # Regression test: RC3P calibrates with its own
        # true_class_nc_scores() call and scores candidates through
        # LABEL.forward(), so the configured lambda must reach both
        # calls; otherwise the calibrated threshold and the candidate
        # scores would use different SAPS scores. (After merged #1375
        # RC3P subclasses LABEL, so the inference spy targets the
        # label module, not the rc3p module.)
        import pyhealth.calib.predictionset.label as label_mod
        import pyhealth.calib.predictionset.rc3p as rc3p_mod

        rng = np.random.default_rng(21)
        n, k = 600, 3
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])

        def fake_prepare(model, dataset, keys, **kwargs):
            return {"y_prob": y_prob, "y_true": y_true}

        _, model = make_sample_dataset_and_model()
        rc3p = RC3P(
            model=model,
            alpha=0.2,
            score_type="saps",
            random_state=0,
            saps_lambda=0.5,
        )

        seen = {}
        real_true = rc3p_mod.true_class_nc_scores
        real_all = label_mod.all_class_nc_scores

        def spy_true(*args, **kwargs):
            seen["calibrate"] = kwargs.get("saps_lambda")
            return real_true(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"] = kwargs.get("saps_lambda")
            return real_all(*args, **kwargs)

        class ProbStub(torch.nn.Module):
            def __init__(self, probs):
                super().__init__()
                self._probs = torch.as_tensor(probs, dtype=torch.float32)
                self.mode = "multiclass"
                self.device = torch.device("cpu")

            def forward(self, **kwargs):
                return {"y_prob": self._probs}

        with patch(
            "pyhealth.calib.predictionset.rc3p.prepare_numpy_dataset",
            side_effect=fake_prepare,
        ), patch.object(rc3p_mod, "true_class_nc_scores", spy_true), patch.object(
            label_mod, "all_class_nc_scores", spy_all
        ):
            rc3p.calibrate(cal_dataset=object())
            rc3p.model = ProbStub(y_prob)
            out = rc3p.forward()
        self.assertEqual(seen["calibrate"], 0.5)
        self.assertEqual(seen["inference"], 0.5)
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (n, k))

    def test_baseconformal_forwards_lambda(self):
        # The public predictor path must actually use saps_lambda: a
        # larger lambda raises every non-top-rank calibration score, so
        # the calibrated threshold is monotone in lambda. Calibration
        # uses synthetic probabilities through the real calibrate()
        # (the 6-sample fixture gives inf thresholds at alpha=0.1 for
        # any lambda, which cannot show the forwarding).
        rng = np.random.default_rng(11)
        n, k = 2000, 3
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])
        cal_ds = object()

        def fake_prepare(model, dataset, keys, **kwargs):
            return {"y_prob": y_prob, "y_true": y_true}

        _, model = make_sample_dataset_and_model()
        c_small = BaseConformal(
            model=model,
            alpha=0.1,
            score_type="saps",
            saps_lambda=0.1,
            random_state=0,
        )
        c_large = BaseConformal(
            model=model,
            alpha=0.1,
            score_type="saps",
            saps_lambda=0.2,
            random_state=0,
        )
        with patch(
            "pyhealth.calib.predictionset.base_conformal"
            ".prepare_numpy_dataset",
            side_effect=fake_prepare,
        ):
            c_small.calibrate(cal_dataset=cal_ds)
            c_large.calibrate(cal_dataset=cal_ds)
        t_small = np.asarray(c_small.t, dtype=float)
        t_large = np.asarray(c_large.t, dtype=float)
        self.assertTrue(np.all(t_large >= t_small))
        self.assertFalse(np.allclose(t_small, t_large))
        dataset, _ = make_sample_dataset_and_model()
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        with torch.no_grad():
            out = c_large(**batch)
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, out["y_prob"].shape)


class TestPredictorSAPSForwarding(unittest.TestCase):
    """Each predictor must forward its configured saps_lambda to both
    the calibration-time and inference-time score calls. The score
    functions are spied on in each predictor's own module (the
    conformity variants for CovariateLabel and NeighborhoodLabel),
    while calibration data comes from a stubbed prepare step and
    inference from a stub model, mirroring the RC3P test above."""

    def _synthetic_probs(self, seed=21, n=600, k=3):
        rng = np.random.default_rng(seed)
        logits = rng.normal(size=(n, k))
        y_prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        y_true = np.array([rng.choice(k, p=y_prob[i]) for i in range(n)])
        return y_prob, y_true

    def _check(
        self, make_predictor, calibrate_fn, true_target, all_target,
        prepare_target,
    ):
        import importlib

        y_prob, y_true = self._synthetic_probs()
        rng = np.random.default_rng(7)
        cal_emb = rng.normal(size=(600, 4))
        train_emb = rng.normal(size=(50, 4))

        def fake_prepare(model, dataset, keys, **kwargs):
            return {"y_prob": y_prob, "y_true": y_true}

        _, model = make_sample_dataset_and_model()
        predictor = make_predictor(model)
        seen = {"calibrate": [], "inference": []}

        true_mod_name, true_attr = true_target.rsplit(".", 1)
        all_mod_name, all_attr = all_target.rsplit(".", 1)
        real_true = getattr(
            importlib.import_module(true_mod_name), true_attr
        )
        real_all = getattr(importlib.import_module(all_mod_name), all_attr)

        def spy_true(*args, **kwargs):
            seen["calibrate"].append(kwargs.get("saps_lambda"))
            return real_true(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"].append(kwargs.get("saps_lambda"))
            return real_all(*args, **kwargs)

        class ProbStub(torch.nn.Module):
            def __init__(self, probs, embeddings):
                super().__init__()
                self._probs = torch.as_tensor(probs, dtype=torch.float32)
                self._embed = torch.as_tensor(
                    embeddings, dtype=torch.float64
                )
                self.mode = "multiclass"
                self.device = torch.device("cpu")

            def forward(self, **kwargs):
                return {"y_prob": self._probs, "embed": self._embed}

        with patch(true_target, spy_true), patch(all_target, spy_all), patch(
            prepare_target, side_effect=fake_prepare
        ):
            calibrate_fn(predictor, train_emb, cal_emb)
            predictor.model = ProbStub(y_prob, cal_emb)
            out = predictor.forward()
        self.assertTrue(seen["calibrate"], "no calibration score call seen")
        self.assertTrue(seen["inference"], "no inference score call seen")
        self.assertTrue(
            all(v == 0.5 for v in seen["calibrate"]),
            f"calibration calls got saps_lambda {seen['calibrate']}",
        )
        self.assertTrue(
            all(v == 0.5 for v in seen["inference"]),
            f"inference calls got saps_lambda {seen['inference']}",
        )
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (600, 3))

    def test_label_forwards_lambda(self):
        self._check(
            lambda model: LABEL(
                model=model,
                alpha=0.2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object()
            ),
            "pyhealth.calib.predictionset.label.true_class_nc_scores",
            "pyhealth.calib.predictionset.label.all_class_nc_scores",
            "pyhealth.calib.predictionset.label.prepare_numpy_dataset",
        )

    def test_cluster_label_forwards_lambda(self):
        self._check(
            lambda model: ClusterLabel(
                model=model,
                alpha=0.2,
                n_clusters=2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(),
                train_embeddings=train_emb,
                cal_embeddings=cal_emb,
            ),
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".true_class_nc_scores",
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".all_class_nc_scores",
            "pyhealth.calib.predictionset.cluster.cluster_label"
            ".prepare_numpy_dataset",
        )

    def test_neighborhood_label_forwards_lambda(self):
        self._check(
            lambda model: NeighborhoodLabel(
                model=model,
                alpha=0.2,
                k_neighbors=50,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(), cal_embeddings=cal_emb
            ),
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".true_class_conformity_scores",
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".all_class_conformity_scores",
            "pyhealth.calib.predictionset.cluster.neighborhood_label"
            ".prepare_numpy_dataset",
        )

    def test_covariate_label_forwards_lambda(self):
        self._check(
            lambda model: CovariateLabel(
                model=model,
                alpha=0.2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=object(), cal_weights=np.ones(600)
            ),
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".true_class_conformity_scores",
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".all_class_conformity_scores",
            "pyhealth.calib.predictionset.covariate.covariate_label"
            ".prepare_numpy_dataset",
        )

    def test_label_shift_forwards_lambda(self):
        # LabelShift calibrates with its own true_class_nc_scores call
        # and scores candidates through BaseConformal.forward, so the
        # inference spy targets the base_conformal module.
        self._check(
            lambda model: LabelShift(
                model=model,
                alpha=0.2,
                score_type="saps",
                saps_lambda=0.5,
                random_state=0,
            ),
            lambda p, train_emb, cal_emb: p.calibrate(
                cal_dataset=[None] * 600,
                target_label_dist=[0.5, 0.3, 0.2],
            ),
            "pyhealth.calib.predictionset.label_shift.label_shift"
            ".true_class_nc_scores",
            "pyhealth.calib.predictionset.base_conformal"
            ".all_class_nc_scores",
            "pyhealth.calib.predictionset.label_shift.label_shift"
            ".prepare_numpy_dataset",
        )

    def test_group_conditional_forwards_lambda(self):
        y_prob, y_true = self._synthetic_probs()
        groups = np.array(["a", "b"] * 300)
        _, model = make_sample_dataset_and_model()
        predictor = GroupConditionalConformal(
            model=model,
            alpha=0.2,
            score_type="saps",
            saps_lambda=0.5,
            random_state=0,
        )
        seen = {"calibrate": [], "inference": []}

        def spy_true(*args, **kwargs):
            seen["calibrate"].append(kwargs.get("saps_lambda"))
            return true_class_nc_scores(*args, **kwargs)

        def spy_all(*args, **kwargs):
            seen["inference"].append(kwargs.get("saps_lambda"))
            return all_class_nc_scores(*args, **kwargs)

        with patch(
            "pyhealth.calib.predictionset.group_conditional"
            ".true_class_nc_scores",
            spy_true,
        ), patch(
            "pyhealth.calib.predictionset.group_conditional"
            ".all_class_nc_scores",
            spy_all,
        ):
            predictor.calibrate(scores=y_prob, labels=y_true, groups=groups)
            out = predictor.forward(
                y_prob=torch.as_tensor(y_prob, dtype=torch.float32),
                subgroup=groups,
            )

        self.assertEqual(seen["calibrate"], [0.5])
        self.assertEqual(seen["inference"], [0.5])
        self.assertEqual(out["y_predset"].dtype, torch.bool)
        self.assertEqual(out["y_predset"].shape, (600, 3))


if __name__ == "__main__":
    unittest.main()



class TestMarginScoreMatchesBruteForce(unittest.TestCase):
    def test_vectorised_margin_equals_the_definition_on_random_and_tied_rows(self):
        from pyhealth.calib.predictionset.scores import all_class_nc_scores

        rng = np.random.default_rng(0)
        for _ in range(500):
            k = int(rng.integers(2, 7))
            # Small integer weights make exact ties between classes common.
            raw = rng.integers(0, 4, size=(6, k)).astype(float)
            raw[raw.sum(axis=1) == 0] = 1.0
            probabilities = raw / raw.sum(axis=1, keepdims=True)

            expected = np.array([
                [max(row[j] for j in range(k) if j != c) - row[c] for c in range(k)]
                for row in probabilities
            ])
            np.testing.assert_allclose(
                all_class_nc_scores(probabilities, score_type="margin"),
                expected, atol=1e-12,
            )
