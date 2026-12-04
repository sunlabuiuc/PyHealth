# Anish Cheraku (cheraku2) and Dev A. Patel (devap3)
# Agarwal et al., Representing visual classification as a linear combination of words
# https://proceedings.mlr.press/v225/agarwal23a.html
"""Check linear probe fitting, forward pass and global explanations."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pyhealth.models import CLIPWordProbe
from pyhealth.processors import BinaryLabelProcessor, TensorProcessor


@pytest.fixture
def model() -> CLIPWordProbe:
    """Build fitted PyHealth processors without touching a disk cache."""
    examples = [{"embedding": [i, 1 - i, 0], "malignant": i} for i in (0, 1)]
    x, y = TensorProcessor(), BinaryLabelProcessor()
    x.fit(examples, "embedding")
    y.fit(examples, "malignant")
    ds = SimpleNamespace(
        input_schema={"embedding": "tensor"},
        output_schema={"malignant": "binary"},
        input_processors={"embedding": x},
        output_processors={"malignant": y},
    )
    return CLIPWordProbe(ds)


def test_forward_and_backward(model: CLIPWordProbe) -> None:
    assert model.head.bias is None and model.mode == "binary"
    x = torch.eye(3, requires_grad=True)
    prediction = model(x)
    assert set(prediction) == {"logit", "y_prob"}
    out = model(x, torch.tensor([1, 0, 1]))
    for name in ["logit", "y_prob", "y_true"]:
        assert out[name].shape == (3, 1)
    torch.testing.assert_close(out["logit"].sigmoid(), out["y_prob"])
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert torch.isfinite(x.grad).all()
    assert model.head.weight.grad.abs().sum() > 0


def test_sklearn_parity(model: CLIPWordProbe) -> None:
    x = torch.tensor(
        [[2.0, 0.0, 1.0], [-2.0, 0.0, 1.0], [3.0, 1.0, 1.0], [-3.0, 1.0, 1.0]]
    )
    fit = model.fit_probe(x, torch.tensor([[1], [0], [1], [0]]))
    assert not fit.fit_intercept
    np.testing.assert_allclose(
        model(x)["y_prob"].detach().numpy().ravel(),
        fit.predict_proba(x.numpy())[:, 1],
        atol=1e-6,
    )


def test_known_projection(model: CLIPWordProbe) -> None:
    with torch.no_grad():
        model.head.weight.copy_(torch.tensor([[3.0, -4.0, 0.0]]))
    before = model(torch.eye(3))["logit"]
    coeff, cosine = model.explain(torch.eye(3)[:2])
    np.testing.assert_allclose(coeff, [3.0, -4.0])
    assert cosine == pytest.approx(1.0)
    assert model.explain(torch.eye(3)[:1])[1] == pytest.approx(0.6)
    assert model.explain(torch.eye(3)[2:])[1] == pytest.approx(0.0)
    torch.testing.assert_close(model(torch.eye(3))["logit"], before)
    with torch.no_grad():
        model.head.weight.zero_()
    with pytest.raises(ValueError, match="zero classifier"):
        model.explain(torch.eye(3))


def test_residuals_orthogonal_to_other_words(model: CLIPWordProbe) -> None:
    x = torch.tensor([[0, 1, 0], [1, 1, 1], [2, 4, 0], [3, 8, 1], [4, 3, 1]])
    scores = model.prototype_scores(x, torch.eye(3)[:2])
    assert scores.shape == (5, 2)
    np.testing.assert_allclose(scores.mean(0), 0, atol=1e-12)
    for j in range(2):
        assert abs(scores[:, j] @ x[:, 1 - j].numpy()) < 1e-10
    assert np.linalg.norm(scores) > 0


def test_invalid_inputs(model: CLIPWordProbe) -> None:
    x = torch.eye(3)
    for bad in (x[0], x[:, :2], x[:0], x * float("nan")):
        with pytest.raises(ValueError):
            model(bad)
    for y in (torch.tensor([1, 0]), torch.tensor([0, 1, 2])):
        with pytest.raises(ValueError):
            model(x, y)
    with pytest.raises(ValueError):
        model.fit_probe(x, torch.ones(3))
    with pytest.raises(ValueError):
        model.fit_probe(x, torch.tensor([1, 0, 1]), c=0.0)
    with pytest.raises(ValueError):
        model.prototype_scores(x, x)
    with pytest.raises(ValueError):
        model.prototype_scores(x, x[:1])
    model.dataset.output_processors = {}
    with pytest.raises(ValueError):
        CLIPWordProbe(model.dataset)
