# Author: Trustan Price (NetID: tpric5).
# Let the Experts Speak, Morrill et al., ML4H 2025.
# https://proceedings.mlr.press/v297/morrill26a.html
"""Adjustable survival MoE head on tiny synthetic tensors."""

import math

import pytest
import torch

from pyhealth.models import (
    AdjustableSurvivalMoE,
    BaseModel,
    PersonalizedSurvivalMoE,
)
from pyhealth.models.adjustable_survival_moe import (
    censored_nll,
    increments_to_log_pmf,
    invert_warp,
    normalized_warp,
)

HEADS = [AdjustableSurvivalMoE]
BATCH, FEATURES, BINS, EXPERTS = 4, 3, 6, 2


def make(cls, **kwargs):
    torch.manual_seed(0)
    return cls(None, FEATURES, BINS, hidden_dim=8, num_experts=EXPERTS, **kwargs)


def labels():
    return {"time_bin": torch.tensor([0, 2, 5, 3]), "event": torch.tensor([1, 0, 1, 0])}


@pytest.mark.parametrize("cls", HEADS)
def test_instantiation(cls):
    model = make(cls)
    assert isinstance(model, BaseModel)
    assert model.mode is None
    assert model.label_processors == {}
    assert (model.input_dim, model.num_time_bins, model.num_experts) == (3, 6, 2)


@pytest.mark.parametrize("cls", HEADS)
def test_output_shapes_and_distributions(cls):
    out = make(cls)(features=torch.randn(BATCH, FEATURES), **labels())
    assert out["pmf"].shape == (BATCH, BINS)
    assert out["logit"].shape == (BATCH, BINS)
    assert out["survival"].shape == (BATCH, BINS - 1)
    assert out["expert_pmf"].shape == (BATCH, EXPERTS, BINS)
    assert out["mixture_weights"].shape == (BATCH, EXPERTS)
    assert out["y_true"].shape == (BATCH, 2)
    for key in ("pmf", "mixture_weights"):
        assert torch.allclose(out[key].sum(-1), torch.ones(BATCH), atol=1e-5)
    assert torch.allclose(out["expert_pmf"].sum(-1), torch.ones(BATCH, EXPERTS))
    survival = out["survival"]
    assert torch.all(survival[:, 1:] <= survival[:, :-1] + 1e-6)
    expected = 1 - out["pmf"].cumsum(-1)[:, :-1]
    assert torch.allclose(survival, expected, atol=1e-5)


@pytest.mark.parametrize("cls", HEADS)
def test_loss_matches_censored_likelihood(cls):
    model = make(cls, load_balance_weight=0.5)
    out = model(features=torch.randn(BATCH, FEATURES), **labels())
    pmf = out["pmf"]
    manual = -torch.stack(
        [
            pmf[0, 0].log(),
            pmf[1, 2:].sum().log(),
            pmf[2, 5].log(),
            pmf[3, 3:].sum().log(),
        ]
    ).mean()
    assert torch.allclose(out["nll"], manual, atol=1e-5)
    assert out["load_balance"] >= 1 - 1e-6  # 1 means perfectly balanced
    assert torch.allclose(out["loss"], out["nll"] + 0.5 * out["load_balance"])


@pytest.mark.parametrize("cls", HEADS)
def test_gradients_reach_every_parameter(cls):
    model = make(cls)
    model(features=torch.randn(BATCH, FEATURES), **labels())["loss"].backward()
    for name, param in model.named_parameters():
        if name == "_dummy_param":
            continue
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize("cls", HEADS)
def test_categorical_embeddings(cls):
    model = make(cls, categorical_cardinalities=(3, 2), embedding_dim=2)
    out = model(
        features=torch.randn(2, FEATURES),
        categories=torch.tensor([[0, 1], [2, 0]]),
    )
    assert out["pmf"].shape == (2, BINS)
    with pytest.raises(ValueError, match="vocabulary"):
        model(features=torch.randn(1, FEATURES), categories=torch.tensor([[3, 0]]))
    with pytest.raises(ValueError, match="required"):
        model(features=torch.randn(1, FEATURES))


@pytest.mark.parametrize("cls", HEADS)
def test_invalid_inputs_raise(cls):
    model = make(cls)
    with pytest.raises(ValueError, match="Missing"):
        model()
    with pytest.raises(ValueError, match="shape"):
        model(features=torch.randn(2, FEATURES + 1))
    with pytest.raises(ValueError, match="finite"):
        model(features=torch.tensor([[math.nan, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="together"):
        model(features=torch.randn(1, FEATURES), time_bin=[0])
    with pytest.raises(ValueError, match="outside"):
        model(features=torch.randn(1, FEATURES), time_bin=[BINS], event=[1])
    for bad in (
        {"num_time_bins": 1},
        {"num_experts": 0},
        {"dropout": 1.0},
        {"load_balance_weight": -1.0},
    ):
        kwargs = {"input_dim": FEATURES, "num_time_bins": BINS, **bad}
        with pytest.raises(ValueError):
            cls(None, **kwargs)


def test_warp_parameters_respect_constraints():
    model = make(AdjustableSurvivalMoE, slope_min=0.5, slope_max=3.0)
    w, a, c = model.warp_parameters(torch.randn(BATCH, 8) * 5)
    assert w.shape == a.shape == c.shape == (BATCH, EXPERTS, 2)
    assert torch.allclose(w.sum(-1), torch.ones(BATCH, EXPERTS))
    assert torch.all((a >= 0.5) & (a <= 3.0))
    assert torch.all((0 < c[..., 0]) & (c[..., 0] <= c[..., 1]) & (c[..., 1] <= 1))


def test_identity_like_warp_keeps_prototype_shape():
    model = make(AdjustableSurvivalMoE)
    t = model.time_grid.view(1, 1, -1).expand(1, EXPERTS, -1)
    assert torch.allclose(model._resample_prototypes(t)[0], model.prototypes)


def test_adjustable_experts_vary_by_patient():
    model = make(AdjustableSurvivalMoE)
    with torch.no_grad():
        model.prototypes.copy_(torch.randn_like(model.prototypes))
    out = model(features=torch.randn(BATCH, FEATURES) * 3)
    assert not torch.allclose(out["expert_pmf"][0], out["expert_pmf"][1])


def test_adjustable_rejects_bad_warp_settings():
    with pytest.raises(ValueError):
        AdjustableSurvivalMoE(None, 3, 6, slope_min=5.0, slope_max=1.0)
    with pytest.raises(ValueError):
        AdjustableSurvivalMoE(None, 3, 6, bisection_steps=0)


def test_heads_share_personalized_moe_interface():
    features = torch.randn(BATCH, FEATURES)
    torch.manual_seed(0)
    reference = PersonalizedSurvivalMoE(
        None, FEATURES, BINS, hidden_dim=8, num_experts=EXPERTS
    )
    expected = set(reference(features=features, **labels()))
    for cls in HEADS:
        assert expected <= set(make(cls)(features=features, **labels()))


def test_increments_to_log_pmf_normalizes():
    log_pmf = increments_to_log_pmf(torch.zeros(2, 5))
    assert torch.allclose(log_pmf.exp(), torch.full((2, 5), 0.2))


def test_warp_inverse_round_trip_and_endpoints():
    w = torch.tensor([[[0.3, 0.7]]])
    a = torch.tensor([[[4.0, 12.0]]])
    c = torch.tensor([[[0.2, 0.6]]])
    t = torch.linspace(0, 1, 7).view(1, 1, 7)
    tau = invert_warp(t, w, a, c)
    assert torch.allclose(normalized_warp(tau, w, a, c), t, atol=1e-5)
    assert tau[..., 0].item() == pytest.approx(0.0, abs=1e-5)
    assert tau[..., -1].item() == pytest.approx(1.0, abs=1e-5)
    assert torch.all(tau[..., 1:] >= tau[..., :-1])


def test_warp_inverse_is_stable_for_steep_float32_warps():
    w = torch.tensor([[[0.5, 0.5]]])
    a = torch.tensor([[[40.0, 40.0]]])
    c = torch.tensor([[[0.40, 0.51]]])
    t = torch.linspace(0, 1, 11).view(1, 1, 11)
    tau = invert_warp(t, w, a, c)
    assert tau[..., 0].item() == 0.0
    assert tau[..., -1].item() == 1.0
    exact = invert_warp(t.double(), w.double(), a.double(), c.double())
    assert torch.allclose(tau.double(), exact, atol=1e-4)


def test_warp_inverse_gradient_matches_finite_differences():
    torch.manual_seed(1)
    raw = torch.randn(1, 2, 6, dtype=torch.double, requires_grad=True)
    t = torch.linspace(0, 1, 5, dtype=torch.double).view(1, 1, 5).expand(1, 2, 5)

    def tau_of(raw):
        w = raw[..., :2].softmax(-1)
        a = 0.5 + 5 * torch.sigmoid(raw[..., 2:4])
        c1 = torch.sigmoid(raw[..., 4])
        c2 = c1 + (1 - c1) * torch.sigmoid(raw[..., 5])
        tau = invert_warp(t, w, a, torch.stack([c1, c2], -1), iterations=60)
        return tau[..., 1:-1]

    assert torch.autograd.gradcheck(tau_of, (raw,), eps=1e-6, atol=1e-4)


def test_censored_nll_matches_personalized_moe():
    torch.manual_seed(2)
    log_pmf = torch.randn(6, BINS).log_softmax(-1)
    time_bin = torch.tensor([0, 1, 2, 3, 4, 5])
    event = torch.tensor([1, 0, 1, 0, 1, 0])
    expected = PersonalizedSurvivalMoE.negative_log_likelihood(log_pmf, time_bin, event)
    assert torch.allclose(censored_nll(log_pmf, time_bin, event), expected)
    with pytest.raises(ValueError, match="0 or 1"):
        censored_nll(log_pmf, time_bin, torch.full((6,), 2))
