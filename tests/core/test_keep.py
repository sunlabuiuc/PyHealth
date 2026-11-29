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

def test_batch_scope_and_uniform_init():
    init = torch.randn(4, 3)
    cfg = KEEPConfig(embedding_dim=3, regularization="cosine", lambda_reg=1.0,
                     regularization_scope="batch", random_init="uniform")
    m = KEEP(4, cfg, init)
    loss = m(torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([3., 4.]))
    assert torch.isfinite(loss)
    loss.backward()
    assert m.target.weight.grad is not None

def test_batch_scope_only_penalizes_batch_codes():
    init = torch.randn(4, 3)
    cfg = KEEPConfig(embedding_dim=3, regularization="l2", lambda_reg=1.0,
                     regularization_scope="batch")
    m = KEEP(4, cfg, init)
    r, c, x = torch.tensor([0]), torch.tensor([1]), torch.tensor([2.])
    base = m(r, c, x).item()
    with torch.no_grad():
        m.target.weight[3] += 5      # code 3 is not in the batch
        m.context.weight[3] += 5
    assert abs(m(r, c, x).item() - base) < 1e-6


@pytest.mark.parametrize('scope', ['batch', 'full'])
@pytest.mark.parametrize('regularization', ['cosine', 'l2'])
def test_missing_ontology_rows_train_without_anchoring(scope, regularization):
    initial = np.array([[1., 2., 3.], [0., 0., 0.], [0., 0., 0.]], dtype=np.float32)
    model = KEEP(3, KEEPConfig(embedding_dim=3, random_init='uniform',
                 regularization_scope=scope, regularization=regularization,
                 lambda_reg=1.), initial)
    assert model.ontology_mask.tolist() == [True, False, False]
    assert torch.count_nonzero(model.target.weight[1:]) == 6
    assert torch.count_nonzero(model.context.weight[1:]) == 6
    r, c, x = torch.tensor([1]), torch.tensor([2]), torch.tensor([5.])
    loss = model(r, c, x)
    model.config.lambda_reg = 0
    torch.testing.assert_close(loss, model(r, c, x))
    loss.backward()
    assert model.target.weight.grad[1].abs().sum() > 0
    assert model.context.weight.grad[2].abs().sum() > 0


def test_constructor_preserves_global_rng_and_is_reproducible():
    before = torch.random.get_rng_state().clone()
    first = KEEP(4, KEEPConfig(embedding_dim=3, seed=7))
    assert torch.equal(before, torch.random.get_rng_state())
    second = KEEP(4, KEEPConfig(embedding_dim=3, seed=7))
    third = KEEP(4, KEEPConfig(embedding_dim=3, seed=8))
    torch.testing.assert_close(first.target.weight, second.target.weight)
    assert not torch.equal(first.target.weight, third.target.weight)
    assert torch.equal(before, torch.random.get_rng_state())


def test_reject_nonfinite_reference():
    with pytest.raises(ValueError, match='finite'):
        KEEP(1, KEEPConfig(embedding_dim=2), np.array([[np.nan, 0.]]))


@pytest.mark.parametrize("rows, cols, counts", [
    ([[0]], [1], [2.]),
    ([0, 1], [1], [2.]),
    ([0], [1], [[2.]]),
])
def test_fit_keep_rejects_invalid_shapes(rows, cols, counts):
    model = KEEP(2, KEEPConfig(embedding_dim=3))
    with pytest.raises(ValueError, match="equally sized 1D arrays"):
        fit_keep(model, np.array(rows), np.array(cols), np.array(counts))


@pytest.mark.parametrize("rows, cols", [
    ([-1], [0]), ([0], [-1]), ([2], [0]), ([0], [2]),
])
def test_fit_keep_rejects_out_of_range_indices(rows, cols):
    model = KEEP(2, KEEPConfig(embedding_dim=3))
    with pytest.raises(ValueError, match="Code index out of vocabulary range"):
        fit_keep(model, np.array(rows), np.array(cols), np.array([2.]))


@pytest.mark.parametrize("counts", [[], [np.nan], [np.inf], [-1.]])
def test_fit_keep_rejects_empty_or_invalid_counts(counts):
    model = KEEP(2, KEEPConfig(embedding_dim=3))
    indices = np.zeros(len(counts), dtype=np.int64)
    with pytest.raises(ValueError, match="finite, positive co-occurrence counts"):
        fit_keep(model, indices, indices, np.array(counts))


@pytest.mark.parametrize("vocab_size, embedding_dim", [(0, 3), (2, 0)])
def test_reject_invalid_dimensions(vocab_size, embedding_dim):
    with pytest.raises(ValueError, match="must be positive"):
        KEEP(vocab_size, KEEPConfig(embedding_dim=embedding_dim))


def test_reject_invalid_initial_shape():
    with pytest.raises(ValueError, match="Expected initial_embeddings shape"):
        KEEP(2, KEEPConfig(embedding_dim=3), np.ones((2, 2)))


def test_reject_negative_regularization_weight():
    with pytest.raises(ValueError, match="lambda_reg cannot be negative"):
        KEEP(2, KEEPConfig(embedding_dim=3, lambda_reg=-1.0))


@pytest.mark.parametrize("rows, cols, counts, message", [
    ([], [], [], "At least one nonzero pair"),
    ([0, 1], [1], [2.], "must have matching shapes"),
    ([0], [1], [0.], "must be positive"),
])
def test_forward_rejects_invalid_inputs(rows, cols, counts, message):
    model = KEEP(2, KEEPConfig(embedding_dim=3))
    with pytest.raises(ValueError, match=message):
        model(torch.tensor(rows, dtype=torch.long),
              torch.tensor(cols, dtype=torch.long),
              torch.tensor(counts, dtype=torch.float32))


@pytest.mark.parametrize("field, message", [
    ("regularization_scope", "Unknown regularization scope"),
    ("regularization", "Unknown regularization:"),
])
def test_forward_rejects_unknown_regularization_settings(field, message):
    config = KEEPConfig(embedding_dim=3, lambda_reg=1.0)
    model = KEEP(2, config, np.ones((2, 3), dtype=np.float32))
    setattr(config, field, "invalid")
    with pytest.raises(ValueError, match=message):
        model(torch.tensor([0]), torch.tensor([1]), torch.tensor([2.]))
