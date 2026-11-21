import numpy as np
import pytest
import torch

from pyhealth.models.keep import KEEP, KEEPConfig, fit_keep


def test_shapes_initialization_and_export():
    initial = np.ones((4, 3), dtype=np.float32)
    model = KEEP(4, KEEPConfig(embedding_dim=3), initial)
    np.testing.assert_allclose(model.export_embeddings(), initial)
    assert model.export_embeddings().shape == (4, 3)
    assert not model.initial.requires_grad


def test_loss_and_gradients():
    model = KEEP(4, KEEPConfig(embedding_dim=3, regularization="none"))
    loss = model(torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([3., 4.]))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.target.weight.grad is not None
    assert model.context_bias.weight.grad is not None


def test_regularization_increases_loss_after_perturbation():
    init = torch.randn(4, 3)
    base = KEEPConfig(embedding_dim=3, regularization="l2", lambda_reg=1.0)
    model = KEEP(4, base, init)
    rows, cols, counts = torch.tensor([0]), torch.tensor([1]), torch.tensor([2.])
    with torch.no_grad():
        model.target.weight[0] += 1
    loss_reg = model(rows, cols, counts)
    model.config.lambda_reg = 0
    loss_no_reg = model(rows, cols, counts)
    assert loss_reg > loss_no_reg


def test_sparse_training():
    model = KEEP(3, KEEPConfig(embedding_dim=4, epochs=3, batch_size=2))
    losses = fit_keep(model, np.array([0, 1, 2]), np.array([1, 2, 0]), np.array([4., 3., 2.]))
    assert len(losses) == 3
    assert np.isfinite(losses).all()


def test_reject_nonpositive_counts():
    model = KEEP(2, KEEPConfig(embedding_dim=3))
    with pytest.raises(ValueError):
        fit_keep(model, np.array([0]), np.array([1]), np.array([0.]))
