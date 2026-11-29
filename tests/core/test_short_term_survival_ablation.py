# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Integration tests for the PyHealth ablation experiment.

"""Integration tests for the PyHealth survival ablation."""

from types import SimpleNamespace

import numpy as np
import torch

from examples.mimic3_short_term_survival_lr import (
    fit_pyhealth_model,
    preprocess_features,
)


def test_preprocessing_training_isolation():
    """Held-out observations cannot affect training preprocessing."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 5))
    X[rng.random(X.shape) < 0.3] = np.nan
    train = np.arange(80)
    keep = np.ones(5, dtype=bool)
    original = preprocess_features(
        X,
        train,
        keep,
    )
    modified = X.copy()
    modified[80:] = 1000
    comparison = preprocess_features(
        modified,
        train,
        keep,
    )
    np.testing.assert_allclose(
        original[train],
        comparison[train],
    )
    assert np.isfinite(original).all()


def test_pyhealth_logistic_regression_integration():
    """Train the existing PyHealth model on synthetic lab data."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 10))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    X[rng.random(X.shape) < 0.3] = np.nan
    train = np.arange(140)
    validation = np.arange(140, 170)
    test = np.arange(170, 200)
    keep = np.ones(
        X.shape[1],
        dtype=bool,
    )
    Z = preprocess_features(
        X,
        train,
        keep,
    )
    args = SimpleNamespace(
        seed=0,
        epochs=1,
        batch_size=32,
        learning_rate=0.001,
        weight_decay=0.001,
    )
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)

        probabilities, epoch, val_auc = fit_pyhealth_model(
            Z,
            y,
            train,
            validation,
            test,
            args,
        )
    finally:
        torch.set_num_threads(previous_threads)
    assert probabilities.shape == (30,)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
    assert 1 <= epoch <= args.epochs
    assert 0 <= val_auc <= 1
