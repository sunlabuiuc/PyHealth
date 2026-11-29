# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Deterministic checks for split, preprocessing, perturbation, and scoring."""

import numpy as np
import pytest

from examples.whas500_survival_drlcox_utils import (
    fit_train_scaling,
    prepare_auc_design,
    shift_covariates,
    split_patients,
    strict_c_index,
)


def test_paired_split_and_train_only_scaling() -> None:
    train, val, test = split_patients(60, 42)
    assert (len(train), len(val), len(test)) == (36, 12, 12)
    assert len(set(np.r_[train, val, test])) == 60
    np.testing.assert_array_equal(split_patients(60, 42)[0], train)
    training = np.array([[1.0, 0.0], [3.0, 1.0]])
    scaler = fit_train_scaling(training, np.array([2.0, 4.0]), ("age", "afb"), ("age",))
    np.testing.assert_array_equal(scaler.features(training), [[0.0, 0.0], [1.0, 1.0]])
    np.testing.assert_array_equal(scaler.features([[5.0, 1.0]]), [[2.0, 1.0]])
    assert scaler.duration(np.array([1.0]))[0] == 2.0


def test_shift_preserves_unselected_columns_and_is_nested() -> None:
    x = np.arange(30, dtype=float).reshape(6, 5)
    original = x.copy()
    low = shift_covariates(x, 1, seed=9)
    high = shift_covariates(x, 3, seed=9)
    np.testing.assert_array_equal(low[:, 0], high[:, 0])
    np.testing.assert_array_equal(high[:, 3:], original[:, 3:])
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(shift_covariates(x, 0, seed=9), original)
    with pytest.raises(ValueError, match="shift level"):
        shift_covariates(x, 6, seed=9)


def test_concordance_excludes_unobservable_and_same_time_pairs() -> None:
    t = np.array([1.0, 2.0, 3.0, 3.0])
    event = np.array([1, 0, 1, 0])
    assert strict_c_index(t, event, -t) == 1.0
    assert strict_c_index(t, event, t) == 0.0
    assert strict_c_index(t, event, np.ones(4)) == 0.5
    with pytest.raises(ValueError, match="no strictly comparable pairs"):
        strict_c_index(t, np.zeros(4), t)


def test_auc_support_and_perfect_ranking() -> None:
    pytest.importorskip("sksurv")
    train_t = np.arange(1.0, 9.0)
    train_e = np.array([1, 0, 1, 0, 1, 1, 0, 0])
    t = np.array([1.5, 2.5, 3.5, 5.0, 8.5])
    e = np.array([1, 1, 0, 1, 0])
    design = prepare_auc_design(train_t, train_e, t, e, "train")
    assert design.horizon < train_t.max()
    assert design.score(-t) == pytest.approx(1.0)
    reference = prepare_auc_design(train_t, train_e, t, e, "reference")
    assert reference.score(-t) == pytest.approx(1.0)
