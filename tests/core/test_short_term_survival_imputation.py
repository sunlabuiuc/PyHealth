# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Unit tests for laboratory imputation strategies.

"""Tests for short-term survival imputation methods."""

import numpy as np
import pytest

from examples.short_term_survival_imputation import (
    STRATEGIES,
    get_observed_feature_mask,
    impute_once,
    multiple_imputations,
)


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(100, 5))

    X[:, 1] = 0.8 * X[:, 0] + rng.normal(scale=0.3, size=100)

    X[rng.random(X.shape) < 0.3] = np.nan
    X[:80, 4] = np.nan

    groups = rng.integers(
        0,
        2,
        size=(100, 3),
    )

    train = np.arange(80)

    return X, groups, train


def test_mean_imputation():
    X = np.array([[1.0], [3.0], [np.nan], [100.0]])

    result = impute_once(
        X,
        np.array([0, 1, 2]),
        strategy="mean",
    )

    assert result[2, 0] == 2.0


def test_median_imputation():
    X = np.array([[1.0], [2.0], [100.0], [np.nan]])

    result = impute_once(
        X,
        np.array([0, 1, 2]),
        strategy="median",
    )

    assert result[3, 0] == 2.0


def test_unobserved_training_features(synthetic_data):
    X, _, train = synthetic_data

    mask = get_observed_feature_mask(X, train)

    assert mask.tolist() == [True, True, True, True, False]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_completed_matrix(strategy, synthetic_data):
    X, groups, train = synthetic_data

    result = impute_once(
        X,
        train,
        strategy,
        groups=groups,
        max_iter=3,
        seed=42,
    )

    expected = 8 if strategy == "group_mice_missing" else 4

    assert result.shape == (100, expected)
    assert np.isfinite(result).all()

    observed = np.isfinite(X[:, :4])

    np.testing.assert_allclose(
        result[:, :4][observed],
        X[:, :4][observed],
    )


def test_missingness_indicators(synthetic_data):
    X, groups, train = synthetic_data

    result = impute_once(
        X,
        train,
        "group_mice_missing",
        groups=groups,
        max_iter=3,
    )

    np.testing.assert_array_equal(
        result[:, 4:],
        np.isnan(X[:, :4]).astype(float),
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_seed_reproducibility(strategy, synthetic_data):
    X, groups, train = synthetic_data

    first = impute_once(
        X,
        train,
        strategy,
        groups=groups,
        max_iter=3,
        seed=42,
    )

    second = impute_once(
        X,
        train,
        strategy,
        groups=groups,
        max_iter=3,
        seed=42,
    )

    np.testing.assert_allclose(first, second)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_training_data_isolation(strategy, synthetic_data):
    X, groups, train = synthetic_data

    original = impute_once(
        X,
        train,
        strategy,
        groups=groups,
        max_iter=3,
        seed=42,
    )

    modified = X.copy()
    modified[80:] = 1000
    modified[80:, 1] = np.nan

    modified_groups = groups.copy()
    modified_groups[80:] = 1 - modified_groups[80:]

    comparison = impute_once(
        modified,
        train,
        strategy,
        groups=modified_groups,
        max_iter=3,
        seed=42,
    )

    np.testing.assert_allclose(
        original[train],
        comparison[train],
    )


def test_independent_imputation_draws(synthetic_data):
    X, _, train = synthetic_data

    draws = list(
        multiple_imputations(
            X,
            train,
            "mice",
            n_imputations=3,
            max_iter=3,
            seed=42,
        )
    )

    assert len(draws) == 3
    assert not np.allclose(draws[0], draws[1])


@pytest.mark.parametrize("strategy", ["mean", "median"])
def test_deterministic_single_draw(strategy, synthetic_data):
    X, _, train = synthetic_data

    draws = list(
        multiple_imputations(
            X,
            train,
            strategy,
            n_imputations=10,
        )
    )

    assert len(draws) == 1


def test_missing_demographic_covariates(synthetic_data):
    X, _, train = synthetic_data

    with pytest.raises(ValueError):
        impute_once(
            X,
            train,
            "group_mice",
        )


def test_no_observed_features():
    X = np.full((10, 2), np.nan)

    with pytest.raises(ValueError):
        impute_once(
            X,
            np.arange(8),
            "mean",
        )


def test_invalid_strategy(synthetic_data):
    X, _, train = synthetic_data

    with pytest.raises(ValueError):
        impute_once(
            X,
            train,
            "invalid",
        )


def test_duplicate_training_indices(synthetic_data):
    X, _, _ = synthetic_data

    with pytest.raises(ValueError):
        impute_once(
            X,
            np.array([0, 0, 1]),
            "mean",
        )
