# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Deterministic checks for split, preprocessing, perturbation, and scoring."""

import unittest
from unittest.mock import patch

import numpy as np

from examples.whas500_survival_drlcox_utils import (
    fit_train_scaling,
    prepare_auc_design,
    shift_covariates,
    split_patients,
    strict_c_index,
)


class TestWHAS500Experiment(unittest.TestCase):
    """Check the split, scaling, nested perturbations, and metric conventions."""

    def test_paired_split_and_train_only_scaling(self) -> None:
        """Use disjoint splits and do not fit the scaler to held-out rows."""
        train, val, test = split_patients(60, 42)
        self.assertEqual((len(train), len(val), len(test)), (36, 12, 12))
        self.assertEqual(len(set(np.r_[train, val, test])), 60)
        np.testing.assert_array_equal(split_patients(60, 42)[0], train)
        training = np.array([[1.0, 0.0], [3.0, 1.0]])
        scaler = fit_train_scaling(
            training, np.array([2.0, 4.0]), ("age", "afb"), ("age",)
        )
        np.testing.assert_array_equal(
            scaler.features(training), [[0.0, 0.0], [1.0, 1.0]]
        )
        np.testing.assert_array_equal(
            scaler.features([[5.0, 1.0]]), [[2.0, 1.0]]
        )
        self.assertEqual(scaler.duration(np.array([1.0]))[0], 2.0)

    def test_shift_preserves_unselected_columns_and_is_nested(self) -> None:
        """Reuse the same random perturbations across shift levels."""
        x = np.arange(30, dtype=float).reshape(6, 5)
        original = x.copy()
        low = shift_covariates(x, 1, seed=9)
        high = shift_covariates(x, 3, seed=9)
        np.testing.assert_array_equal(low[:, 0], high[:, 0])
        np.testing.assert_array_equal(high[:, 3:], original[:, 3:])
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(shift_covariates(x, 0, seed=9), original)
        with self.assertRaisesRegex(ValueError, "shift level"):
            shift_covariates(x, 6, seed=9)

    def test_concordance_excludes_unobservable_and_same_time_pairs(self) -> None:
        """Give half credit for risk ties and ignore same-time outcomes."""
        t = np.array([1.0, 2.0, 3.0, 3.0])
        event = np.array([1, 0, 1, 0])
        self.assertEqual(strict_c_index(t, event, -t), 1.0)
        self.assertEqual(strict_c_index(t, event, t), 0.0)
        self.assertEqual(strict_c_index(t, event, np.ones(4)), 0.5)
        with self.assertRaisesRegex(ValueError, "no strictly comparable pairs"):
            strict_c_index(t, np.zeros(4), t)

    def test_auc_support_and_perfect_ranking(self) -> None:
        """Check valid follow-up support and AUC for a perfect ranking."""
        try:
            import sksurv  # noqa: F401
        except ImportError:
            self.skipTest("scikit-survival is optional; install the drlcox extra")
        train_t = np.arange(1.0, 9.0)
        train_e = np.array([1, 0, 1, 0, 1, 1, 0, 0])
        t = np.array([1.5, 2.5, 3.5, 5.0, 8.5])
        e = np.array([1, 1, 0, 1, 0])
        design = prepare_auc_design(train_t, train_e, t, e, "train")
        self.assertLess(design.horizon, train_t.max())
        self.assertAlmostEqual(design.score(-t), 1.0)
        reference = prepare_auc_design(train_t, train_e, t, e, "reference")
        self.assertAlmostEqual(reference.score(-t), 1.0)
        # Both protocols use the integrated scalar, not a mean over the array.
        with patch(
            "sksurv.metrics.cumulative_dynamic_auc",
            return_value=(np.array([0.25, 0.5]), 0.8),
        ):
            self.assertEqual(reference.score(-t), 0.8)
            self.assertEqual(design.score(-t), 0.8)
