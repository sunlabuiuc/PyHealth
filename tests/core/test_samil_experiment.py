import numpy as np
import torch

from examples.samil_view_supervision import training_scores, validation_threshold


def test_training_score_permutation_keeps_per_bag_score_distribution():
    relevance = torch.arange(32, dtype=torch.float32).view(8, 4)
    corrupted = training_scores(relevance, "half_permuted", seed=7)
    torch.testing.assert_close(corrupted.sort(dim=1).values, relevance)
    assert 0 < (corrupted != relevance).any(dim=1).sum() <= 4
    torch.testing.assert_close(
        training_scores(relevance, "half_permuted", seed=7), corrupted
    )


def test_threshold_maximizes_validation_balanced_accuracy():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.51, 0.52, 0.53, 0.54])
    assert validation_threshold(labels, scores) == 0.53
    assert validation_threshold(labels, np.full(4, 0.6)) == 0.5
