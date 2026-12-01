# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Unit tests for performance and fairness evaluation.

"""Tests for survival prediction and fairness evaluation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from examples.short_term_survival_experiment import (
    bootstrap_metrics,
    calculate_gaps,
    calculate_metrics,
    evaluate_groups,
    fit_strategy,
    operating_thresholds,
    prioritize,
    risk_threshold,
    safe_auc,
    split_patients,
)


def test_perfect_auc():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    assert safe_auc(y, probabilities) == 1.0


def test_undefined_auc():
    y = np.array([0, 0, 0])
    probabilities = np.array([0.1, 0.2, 0.3])
    assert np.isnan(safe_auc(y, probabilities))


def test_prioritization():
    probabilities = np.arange(10, dtype=float)
    selected = prioritize(probabilities)
    assert selected.sum() == 3
    np.testing.assert_array_equal(
        np.flatnonzero(selected),
        [7, 8, 9],
    )


def test_prioritization_rounds_down():
    probabilities = np.arange(8, dtype=float)
    selected = prioritize(probabilities)
    assert selected.sum() == 2


def test_prioritization_includes_ties():
    probabilities = np.array([0.9, 0.8, 0.8, 0.1, 0.0])
    selected = prioritize(
        probabilities,
        fraction=0.4,
    )
    assert selected.sum() == 3
    np.testing.assert_array_equal(
        np.flatnonzero(selected),
        [0, 1, 2],
    )


def test_zero_prioritization_count():
    probabilities = np.array([0.2, 0.8])
    assert np.isinf(risk_threshold(probabilities))
    assert prioritize(probabilities).sum() == 0


def test_false_negative_and_positive_rates():
    y = np.array([1, 1, 0, 0])
    probabilities = np.array([0.9, 0.4, 0.8, 0.1])
    selected = np.array([True, False, True, False])
    metrics = calculate_metrics(
        y,
        probabilities,
        selected,
        np.ones(4, dtype=bool),
    )
    assert metrics["fnr"] == pytest.approx(0.5)
    assert metrics["fpr"] == pytest.approx(0.5)
    assert metrics["prioritization_rate"] == 0.5
    assert metrics["deaths"] == 2
    assert metrics["brier"] == pytest.approx(np.mean((probabilities - y) ** 2))


def test_no_positive_outcomes():
    y = np.array([0, 0])
    probabilities = np.array([0.2, 0.8])
    selected = np.array([False, True])
    metrics = calculate_metrics(
        y,
        probabilities,
        selected,
        np.ones(2, dtype=bool),
    )
    assert np.isnan(metrics["auc"])
    assert np.isnan(metrics["fnr"])
    assert metrics["fpr"] == 0.5
    assert metrics["prioritization_rate"] == 0.5


def test_empty_group():
    y = np.array([0, 1])
    probabilities = np.array([0.2, 0.8])
    metrics = calculate_metrics(
        y,
        probabilities,
        np.array([False, True]),
        np.zeros(2, dtype=bool),
    )
    assert metrics["n"] == 0
    assert np.isnan(metrics["auc"])
    assert np.isnan(metrics["fnr"])
    assert np.isnan(metrics["prioritization_rate"])


def test_patient_partitions():
    y = np.array([0, 1] * 50)

    train, validation, internal, external = split_patients(
        y,
        seed=0,
    )
    assert len(train) == 64
    assert len(validation) == 8
    assert len(internal) == 8
    assert len(external) == 20
    combined = np.concatenate([train, validation, internal, external])
    assert len(combined) == 100
    assert len(np.unique(combined)) == 100
    assert set(combined) == set(range(100))


def test_partition_reproducibility():
    y = np.array([0, 1] * 50)
    first = split_patients(y, seed=0)
    second = split_patients(y, seed=0)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


@pytest.fixture
def evaluation_data():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    probabilities = np.array([0.9, 0.2, 0.8, 0.3, 0.7, 0.1, 0.6, 0.4])
    groups = pd.DataFrame(
        {
            "Black": [
                True,
                True,
                False,
                False,
                True,
                True,
                False,
                False,
            ],
            "Male": [
                True,
                True,
                False,
                False,
                False,
                False,
                True,
                True,
            ],
            "Private": [
                True,
                True,
                False,
                False,
                False,
                False,
                True,
                True,
            ],
        }
    )
    return y, probabilities, groups


def test_group_evaluation(evaluation_data):
    y, probabilities, groups = evaluation_data

    metrics = pd.DataFrame(
        evaluate_groups(
            y,
            probabilities,
            groups,
            "median",
        )
    )
    assert len(metrics) == 7
    overall = metrics.loc[metrics["attribute"] == "Overall"].iloc[0]
    assert overall["n"] == 8
    assert overall["auc"] == 1.0
    assert overall["fnr"] == 0.5
    assert overall["prioritization_rate"] == 0.25


def test_roc_operating_thresholds(evaluation_data):
    y, probabilities, _ = evaluation_data
    thresholds = operating_thresholds(
        y,
        probabilities,
    )
    assert np.isfinite(thresholds).all()


def test_fairness_gap(evaluation_data):
    y, probabilities, groups = evaluation_data

    metrics = pd.DataFrame(
        evaluate_groups(
            y,
            probabilities,
            groups,
            "median",
        )
    )
    gaps = calculate_gaps(metrics)
    assert len(gaps) == 3
    racial_gap = gaps.loc[gaps["attribute"] == "Ethnicity"].iloc[0]
    assert racial_gap["auc_gap"] == 0.0
    assert racial_gap["fnr_gap"] == pytest.approx(0.0)


def test_bootstrap_intervals(evaluation_data):
    y, probabilities, groups = evaluation_data

    intervals = pd.DataFrame(
        bootstrap_metrics(
            y,
            probabilities,
            groups,
            strategy="median",
            repetitions=10,
            seed=42,
        )
    )
    assert not intervals.empty
    assert intervals["valid_bootstraps"].between(0, 10).all()
    valid = intervals.dropna(subset=["lower_95", "upper_95"])
    assert (valid["lower_95"] <= valid["upper_95"]).all()
    assert "fnr_gap" in intervals["metric"].values
    assert "auc_gap" in intervals["metric"].values
    assert "prioritization_rate_gap" in intervals["metric"].values
    assert "bootstrap_mean" in intervals.columns
    assert "bootstrap_std" in intervals.columns
    assert "authors_mean_lower_95" in intervals.columns
    assert "authors_mean_upper_95" in intervals.columns


def test_fixed_threshold_bootstrap(evaluation_data):
    y, probabilities, groups = evaluation_data
    intervals = pd.DataFrame(
        bootstrap_metrics(
            y,
            probabilities,
            groups,
            strategy="median",
            repetitions=20,
            seed=42,
        )
    )
    overall = intervals.loc[
        (intervals["attribute"] == "Overall")
        & (intervals["metric"] == "prioritization_rate")
    ].iloc[0]
    assert overall["bootstrap_std"] > 0


def test_disabled_bootstrap(evaluation_data):
    y, probabilities, groups = evaluation_data

    assert (
        bootstrap_metrics(
            y,
            probabilities,
            groups,
            strategy="median",
            repetitions=0,
        )
        == []
    )


@pytest.mark.parametrize("strategy", ["median", "mice"])
def test_model_training(strategy):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 4))
    y = np.array([0, 1] * 100)
    X[:, 0] += y
    X[rng.random(X.shape) < 0.2] = np.nan
    groups = pd.DataFrame(
        rng.integers(0, 2, size=(200, 3)),
        columns=["Black", "Male", "Private"],
    ).astype(bool)
    train, validation, internal, external = split_patients(
        y,
        seed=0,
    )
    test = np.sort(np.concatenate([internal, external]))
    args = SimpleNamespace(
        seed=0,
        imputations=2,
        iterations=2,
        selection_metric="accuracy",
    )
    probabilities, cs, val_auc, pred_std = fit_strategy(
        X,
        y,
        groups,
        train,
        validation,
        test,
        strategy,
        args,
    )
    assert probabilities.shape == (len(test),)
    assert pred_std.shape == (len(test),)
    assert np.isfinite(probabilities).all()
    assert np.isfinite(pred_std).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.isfinite(val_auc)
    expected_models = 1 if strategy == "median" else 2
    assert len(cs) == expected_models
    assert all(c in (0.01, 0.1, 1.0, 10.0) for c in cs)
    if strategy == "median":
        assert np.allclose(pred_std, 0)
