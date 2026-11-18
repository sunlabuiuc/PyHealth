"""Fast synthetic contract, objective and lifecycle tests for GRAFT.

Contributors (UIUC CS598 Deep Learning for Healthcare):
Shiyuan Wang (NetID: shiyuan8; GitHub: Saran-Wang).
Kyle Cruz (NetID: kcruz27; GitHub: kcruz27).
Dangelo Feliciano (NetID: dfeli3; GitHub: dangelofeli).

Paper: GRAFT: Decoupling Ranking and Calibration for Survival Analysis.
https://proceedings.mlr.press/v340/ashhad26a.html
"""

import copy
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import GRAFT
from pyhealth.trainer import Trainer


def dataset(n=16, prefix="p", all_events=False):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, 3)).astype(np.float32)
    times = rng.uniform(0.5, 5, n)
    return create_sample_dataset(
        [
            {
                "patient_id": f"{prefix}{i}",
                "features": row.tolist(),
                "duration": [float(times[i])],
                "event": [float(all_events or i % 3 != 0)],
            }
            for i, row in enumerate(x)
        ],
        {"features": "tensor"},
        {"duration": "tensor", "event": "tensor"},
        in_memory=True,
    )


def batch(ds):
    return next(iter(get_dataloader(ds, batch_size=len(ds), shuffle=False)))


def model(ds, **kwargs):
    pytest.importorskip(
        "lifelines", reason="Install the graft extra for training tests"
    )
    pytest.importorskip(
        "torchsort", reason="Install the graft extra for training tests"
    )
    torch.manual_seed(13)
    return GRAFT(
        ds, hidden_dim=4, k_min=3, min_events=1, max_neighbors=8, dropout=0, **kwargs
    ).prepare_training_data(ds)


def test_export_forward_gradients_and_embedding():
    ds = dataset()
    net = model(ds)
    net.eval()
    data = batch(ds)
    out = net(**data)
    assert net.mode is None
    assert out["score"].shape == (len(ds), 1)
    assert torch.equal(out["risk_score"], -out["score"])
    assert out["duration"].shape == out["event"].shape == (len(ds), 1)
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    torch.testing.assert_close(out["loss"], out["ranking_loss"] + out["sparsity_loss"])
    out["loss"].backward()
    for param in [
        net.beta,
        net.stochastic_gates.mu,
        net.f_mlp[0].weight,
        net.f_mlp[3].weight,
    ]:
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0
    embedded = net.forward_from_embedding(
        data["features"], **{k: v for k, v in data.items() if k != "features"}
    )
    torch.testing.assert_close(out["loss"], embedded["loss"])


def test_architecture_and_linear_ablation_by_hand():
    ds = dataset()
    x = batch(ds)["features"]
    for residual in [False, True]:
        net = model(ds, use_residual=residual)
        net.eval()
        gated = x * net.stochastic_gates.mu.clamp(0, 1)
        features = gated + net.f_mlp(gated) if residual else gated
        expected = (features * net.beta).sum(1, keepdim=True) + net.mu
        torch.testing.assert_close(net(features=x)["score"], expected)
        torch.testing.assert_close(net.predict_risk(x), -expected)


def test_rank_objective_values_and_gradients_match_reference():
    torchsort = pytest.importorskip("torchsort")

    net = GRAFT(dataset())
    scores = torch.tensor([0.04, 0.01, 0.06, 0.02, 0.03, 0.05], requires_grad=True)
    targets = torch.tensor(
        [[2.0, 5.0, 1.0, 4.0, 6.0, 3.0], [2.0, 2.0, 1.0, 4.0, 3.0, 6.0]]
    )
    losses = []
    for target in targets:
        ranks = torchsort.soft_rank(scores[None], regularization_strength=0.1)[0]
        truth = torch.argsort(torch.argsort(target)).float() + 1
        a, b = ranks - ranks.mean(), truth - truth.mean()
        losses.append(-torch.dot(a, b) / (a.norm() * b.norm() + 1e-8))
    expected = torch.stack(losses).mean()
    actual = net.ranking_loss(scores, targets)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual, scores, retain_graph=True)[0]
    b = torch.autograd.grad(expected, scores)[0]
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    zero = net.ranking_loss(scores, torch.ones(2, 6))
    assert zero.item() == 0
    assert torch.autograd.grad(zero, scores)[0].abs().sum() == 0


def test_gate_regularization_and_modes():
    net = GRAFT(dataset(), reg_weight=0.2)
    gate = net.stochastic_gates
    gate.eval()
    torch.testing.assert_close(gate(), torch.full((3,), 0.5))
    expected = torch.distributions.Normal(0, 1).cdf(gate.mu / gate.sigma)
    torch.testing.assert_close(gate.activation_probability(), expected)
    gate.train()
    torch.manual_seed(1)
    a = gate()
    torch.manual_seed(1)
    torch.testing.assert_close(a, gate())
    assert ((a >= 0) & (a <= 1)).all()
    importance = net.get_feature_importance()
    assert set(importance) == {"gate_values", "activation_probabilities"}
    assert all(value.shape == (3,) for value in importance.values())


def test_targets_censoring_fallback_and_reference_isolation():
    ds = dataset()
    net = model(ds, n_imputations=10)
    data = batch(ds)
    t, e = net._outcomes(data["duration"], data["event"], len(ds))
    targets = net._targets(data["features"], t, e, data["patient_id"])
    observed = e.bool()
    torch.testing.assert_close(
        targets[:, observed], torch.log(t[observed] + 1e-8).float()[None].expand(10, -1)
    )
    assert (targets[:, ~observed].exp() > t[~observed]).all()
    support, p, fallback = net._distribution(np.zeros(3, np.float32), 100.0, "new")
    assert fallback and support[0] == pytest.approx(110.0) and p[0] == 1
    reference = net.reference_features.clone()
    rng_state = copy.deepcopy(net._rng.bit_generator.state)
    net.eval()
    heldout = batch(dataset(prefix="v"))
    first = net(**heldout)
    second = net(**heldout)
    torch.testing.assert_close(first["loss"], second["loss"], rtol=0, atol=0)
    torch.testing.assert_close(net.reference_features, reference, rtol=0, atol=0)
    assert net._rng.bit_generator.state == rng_state
    heldout["event"] = 1 - heldout["event"]
    net(**heldout)
    torch.testing.assert_close(net.reference_features, reference, rtol=0, atol=0)
    net.train()
    with pytest.raises(ValueError, match="absent"):
        net(**heldout)


def test_local_km_matches_reference_and_excludes_self():
    pytest.importorskip("lifelines")
    from lifelines import KaplanMeierFitter
    from sklearn.neighbors import NearestNeighbors

    ds = dataset()
    net = model(ds)
    x = net.reference_features.numpy()
    t, e = net.reference_duration.numpy(), net.reference_event.numpy()
    i = 0
    candidate = (
        NearestNeighbors(n_neighbors=8).fit(x).kneighbors(x, return_distance=False)[i]
    )
    selected, events = [], 0
    for j in candidate:
        if j == i:
            continue
        selected.append(j)
        events += e[j]
        if len(selected) >= 3 and events >= 1:
            break
    assert i not in selected
    km = KaplanMeierFitter().fit(t[selected], e[selected])
    knots = km.survival_function_.index.to_numpy()
    sf = km.survival_function_.values.ravel()
    mask = knots > t[i]
    at = np.interp(t[i], knots, sf)
    support, probabilities, fallback = net._distribution(x[i], t[i], net._ids[i])
    if at >= 1e-6 and mask.any():
        mass = np.maximum(-np.diff(np.r_[1.0, sf[mask] / at]), 0)
        if mass.sum() > 0:
            assert not fallback
            np.testing.assert_array_equal(support, knots[mask])
            np.testing.assert_allclose(probabilities, mass / mass.sum())


@pytest.mark.parametrize(
    "config",
    [
        {"hidden_dim": 0},
        {"sigma": 0},
        {"sigma": float("nan")},
        {"dropout": 1},
        {"reg_weight": -1},
        {"rank_regularization": 0},
        {"n_imputations": 0},
        {"k_min": 0},
        {"min_events": 0},
        {"max_neighbors": 0},
        {"seed": -1},
        {"feature_key": "unknown"},
        {"duration_key": "missing"},
        {"id_key": "event"},
    ],
)
def test_invalid_configuration(config):
    with pytest.raises(ValueError):
        GRAFT(dataset(), **config)


def test_bad_batches_and_preparation():
    pytest.importorskip("lifelines")
    ds = dataset()
    net = GRAFT(ds)
    data = batch(ds)
    with pytest.raises(RuntimeError, match="prepare"):
        net(**data)
    net.prepare_training_data(ds)
    for key, value, message in [
        ("features", torch.zeros(16, 4), "shape"),
        ("features", torch.full((16, 3), float("nan")), "finite"),
        ("duration", torch.zeros(16, 1), "positive"),
        ("event", torch.full((16, 1), 2.0), "0/1"),
    ]:
        with pytest.raises(ValueError, match=message):
            net(**{**data, key: value})
    with pytest.raises(ValueError, match="both"):
        net(features=data["features"], duration=data["duration"])
    with pytest.raises(ValueError, match="batch size"):
        net(
            features=data["features"][:1],
            duration=[1.0],
            event=[1.0],
            patient_id=["p0"],
        )
    with pytest.raises(ValueError, match="differs"):
        net(**{**data, "features": data["features"] + 1})
    assert net(features=data["features"][:1])["score"].shape == (1, 1)
    with pytest.raises(RuntimeError, match="calibration"):
        net.predict_survival(data["features"], torch.tensor([0.0, 1.0]))
    censored = create_sample_dataset(
        [
            {
                "patient_id": str(i),
                "features": [0.0, 1.0, 2.0],
                "duration": [1.0],
                "event": [0.0],
            }
            for i in range(3)
        ],
        {"features": "tensor"},
        {"duration": "tensor", "event": "tensor"},
    )
    with pytest.raises(ValueError, match="observed"):
        GRAFT(censored).prepare_training_data(censored)


def test_calibration_matches_lifelines_and_state_roundtrip(tmp_path):
    pytest.importorskip("lifelines")
    from lifelines import CoxPHFitter

    ds = dataset(32)
    net = model(ds)
    data = batch(ds)
    net.fit_calibration(ds)
    assert net.training  # helper restores caller's mode
    scores = net.predict_score(data["features"]).numpy().ravel()
    frame = pd.DataFrame(
        {
            "score": scores,
            "duration": data["duration"].numpy().ravel(),
            "event": data["event"].numpy().ravel(),
        }
    )
    cox = CoxPHFitter().fit(frame, "duration", "event")
    times = torch.tensor([0.0, 1.0, 2.0, 3.0, 5.0], dtype=torch.float64)
    actual = net.predict_survival(data["features"], times)
    assert torch.equal(actual[:, 0], torch.ones(32, dtype=torch.float64))
    assert (torch.diff(actual, dim=1) <= 0).all()
    expected = (
        cox.predict_survival_function(frame[["score"]], times=times.numpy()[1:])
        .to_numpy()
        .T
    )
    np.testing.assert_allclose(actual[:, 1:].numpy(), expected, rtol=1e-10, atol=1e-12)
    path = tmp_path / "graft.pt"
    torch.save(net.state_dict(), path)
    restored = GRAFT(
        ds, hidden_dim=4, dropout=0, k_min=3, min_events=1, max_neighbors=8
    )
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(
        restored.predict_survival(data["features"], times), actual, rtol=0, atol=0
    )
    assert restored._ids == net._ids
    # RNG continuation is part of the checkpoint; gates use global torch RNG.
    t, e = net._outcomes(data["duration"], data["event"], len(ds))
    torch.testing.assert_close(
        net._targets(data["features"], t, e, data["patient_id"]),
        restored._targets(data["features"], t, e, data["patient_id"]),
    )
    for invalid in [[1.0, 0.0], [-1.0, 1.0], [float("nan")], []]:
        with pytest.raises(ValueError, match="times"):
            net.predict_survival(data["features"], torch.tensor(invalid))
    with pytest.raises(ValueError, match="cohort"):
        net.fit_calibration(dataset(32, prefix="v"))
    net.fit_calibration(ds)
    net(**data)
    assert not net.calibrated


def test_all_observed_and_zero_penalty():
    ds = dataset(all_events=True)
    net = model(ds, reg_weight=0)
    assert not net._conditional_cache
    out = net(**batch(ds))
    assert out["sparsity_loss"].item() == 0
    assert torch.isfinite(out["loss"])


def test_standard_trainer_smoke_and_checkpoint(tmp_path):
    ds = dataset()
    valid = dataset(prefix="v")
    net = model(ds)
    before = net.beta.detach().clone()
    trainer = Trainer(net, device="cpu", enable_logging=False)
    trainer.train(
        get_dataloader(ds, batch_size=8, shuffle=False),
        get_dataloader(valid, batch_size=16, shuffle=False),
        epochs=2,
        monitor="loss",
        monitor_criterion="min",
        patience=2,
    )
    assert not torch.equal(before, net.beta)
    assert np.isfinite(trainer.evaluate(get_dataloader(valid, batch_size=16))["loss"])
    net.fit_calibration(ds)
    predictions = net.predict_survival(
        batch(ds)["features"], torch.tensor([0.0, 1.0, 3.0])
    )
    trainer.save_ckpt(str(tmp_path / "trainer.pt"))
    trainer.load_ckpt(str(tmp_path / "trainer.pt"))
    torch.testing.assert_close(
        predictions,
        net.predict_survival(batch(ds)["features"], torch.tensor([0.0, 1.0, 3.0])),
        rtol=0,
        atol=0,
    )


def test_lazy_optional_dependencies(monkeypatch):
    ds = dataset()
    net = GRAFT(ds)
    monkeypatch.setitem(sys.modules, "torchsort", None)
    assert net.predict_score(torch.zeros(1, 3)).shape == (1, 1)
    with pytest.raises(ImportError, match="torchsort"):
        net.ranking_loss(torch.arange(3.0).requires_grad_(), torch.arange(3.0)[None])
    monkeypatch.setitem(sys.modules, "lifelines", None)
    with pytest.raises(ImportError, match="lifelines"):
        net.prepare_training_data(ds)
