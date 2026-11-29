"""Synthetic correctness tests, without downloads or model fitting loops."""

import numpy as np
import pytest
import torch

from pyhealth.models import GRAFT, BaseModel
from pyhealth.models.graft import LocalKMImputer, soft_rank


def test_model_forward_backward_and_deterministic_inference():
    torch.manual_seed(7)
    model = GRAFT(None, 3, hidden_dim=4, num_imputations=2)
    assert isinstance(model, BaseModel)
    x = torch.randn(4, 3)
    targets = torch.tensor([[1.0, 3.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
    out = model(features=x, imputed_log_times=targets)
    assert out["score"].shape == (4,)
    assert out["logit"].shape == (4, 1)
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    out["loss"].backward()
    for name, parameter in model.named_parameters():
        if name != "_dummy_param":
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert model.beta.grad.abs().sum() > 0
    model.eval()
    assert torch.equal(model(features=x)["score"], model(features=x)["score"])
    assert torch.equal(out["risk"], -out["score"])


def test_soft_rank_known_projection_and_symmetry():
    x = torch.tensor([3.0, 1.0, 2.0])
    assert torch.allclose(soft_rank(x, 0.01), torch.tensor([3.0, 1.0, 2.0]))
    assert torch.allclose(soft_rank(torch.zeros(4)), torch.full((4,), 2.5))
    assert torch.allclose(soft_rank(x + 5), soft_rank(x), atol=1e-5)
    assert soft_rank(x).sum() == pytest.approx(6)


def test_soft_rank_numerical_gradient():
    x = torch.tensor([0.15, 0.01, 0.09, 0.06], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: soft_rank(z, 1.0), (x,))


def test_monte_carlo_loss_is_average():
    x = torch.randn(4, 2)
    model = GRAFT(None, 2, num_imputations=2).eval()
    targets = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 2.0, 1.0, 3.0]])
    combined = model(x, imputed_log_times=targets)["ranking_loss"]
    model.num_imputations = 1
    separate = [model(x, imputed_log_times=t[None])["ranking_loss"] for t in targets]
    assert torch.allclose(combined, torch.stack(separate).mean())


def test_conditional_km_known_mass_and_reproducibility():
    imputer = LocalKMImputer(1, 3, 4).fit(
        np.zeros((4, 2)), np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 1, 1, 1])
    )
    support, cdf = imputer.distributions[0]
    assert np.array_equal(support, [2.0, 3.0, 4.0])
    assert np.allclose(cdf, [1 / 3, 2 / 3, 1])
    first = imputer.sample(np.arange(4), 10, np.random.default_rng(3))
    second = imputer.sample(np.arange(4), 10, np.random.default_rng(3))
    assert torch.equal(first, second)
    assert torch.all(first[:, 0] > 0)
    assert torch.allclose(
        first[:, 1:], torch.tensor([2.0, 3.0, 4.0]).log().expand(10, -1)
    )
    assert imputer.fallback_fraction == 0


@pytest.mark.parametrize("events", [[0, 0, 0, 0], [1, 1, 1, 1]])
def test_all_censored_or_all_observed(events):
    imputer = LocalKMImputer(1, 2, 3).fit(
        np.eye(4), np.arange(1.0, 5.0), np.array(events)
    )
    target = imputer.sample(np.arange(4), 1, np.random.default_rng(0))
    model = GRAFT(None, 4, num_imputations=1)
    out = model(
        torch.eye(4),
        duration=torch.arange(1.0, 5.0),
        event=events,
        imputed_log_times=target,
    )
    assert torch.isfinite(out["loss"])
    assert imputer.fallback_fraction == (1.0 if events[0] == 0 else 0.0)


@pytest.mark.parametrize(
    "config",
    [
        {"input_dim": 0},
        {"num_imputations": 0},
        {"num_imputations": 1.5},
        {"dropout": 1},
        {"gate_sigma": 0},
        {"rank_strength": float("nan")},
        {"gate_penalty": -1},
    ],
)
def test_invalid_configuration(config):
    options = {"dataset": None, "input_dim": 3}
    options.update(config)
    with pytest.raises(ValueError):
        GRAFT(**options)


def test_invalid_inputs_and_censoring_constraints():
    model = GRAFT(None, 2, num_imputations=1)
    x = torch.zeros(2, 2)
    for labels in [
        {"duration": [0, 1], "event": [1, 0]},
        {"duration": [1, 2], "event": [1, 2]},
        {"duration": [1, 2], "event": [1, 0]},
        {"imputed_log_times": torch.zeros(2, 2)},
        {
            "duration": [1, 2],
            "event": [1, 0],
            "imputed_log_times": torch.tensor([[0.0, 0.0]]),
        },
    ]:
        with pytest.raises(ValueError):
            model(x, **labels)


def test_state_dict_round_trip(tmp_path):
    model = GRAFT(None, 2).eval()
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    other = GRAFT(None, 2).eval()
    other.load_state_dict(torch.load(path, weights_only=True))
    x = torch.randn(4, 2)
    assert torch.equal(model(x)["score"], other(x)["score"])


def test_pyhealth_sample_dataset_interface():
    from pyhealth.datasets import create_sample_dataset

    dataset = create_sample_dataset(
        samples=[
            {
                "patient_id": str(i),
                "features": [float(i), 1.0],
                "duration": [float(i + 1)],
                "event": [1.0],
            }
            for i in range(3)
        ],
        input_schema={"features": "tensor"},
        output_schema={"duration": "tensor", "event": "tensor"},
        in_memory=True,
    )
    model = GRAFT(dataset, input_dim=2, num_imputations=1)
    assert model.feature_keys == ["features"]
    assert set(model.label_keys) == {"duration", "event"}
    assert model.mode is None
