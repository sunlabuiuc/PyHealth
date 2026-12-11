import numpy as np
import torch

from examples.camus_phase_ablation import phase_differences, train_normalize


def test_random_phase_order_preserves_difference_magnitudes():
    cells = torch.arange(8 * 2 * 2 * 3, dtype=torch.float32).reshape(8, 2, 2, 3)
    signed = phase_differences(cells, "ordered")
    randomized = phase_differences(cells, "random_order")
    torch.testing.assert_close(signed, cells[:, :, 0] - cells[:, :, 1])
    torch.testing.assert_close(randomized.abs(), signed.abs())
    assert (signed[:, :, 0] != randomized[:, :, 0]).any()
    assert (signed[:, :, 0] == randomized[:, :, 0]).any()
    assert not phase_differences(cells, "zero").any()


def test_feature_normalization_is_unchanged_by_test_data():
    fit = np.array([0, 1])
    first = torch.tensor([[0.0], [2.0], [1.0]])
    second = torch.tensor([[0.0], [2.0], [999.0]])
    torch.testing.assert_close(
        train_normalize(first, fit)[:2], train_normalize(second, fit)[:2]
    )
