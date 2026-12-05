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
from types import ModuleType
from unittest.mock import Mock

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
        "lifelines", reason="Install lifelines for fitting integration tests"
    )
    pytest.importorskip(
        "torchsort", reason="Install torchsort for ranking integration tests"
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
    # Independently evaluate the documented release convention by a weighted
    # average of its enclosing knots, rather than calling the model's helper.
    upper = np.searchsorted(knots, t[i], side="right")
    if upper == 0:
        at = sf[0]
    elif upper == len(knots):
        at = sf[-1]
    else:
        left, right = knots[upper - 1], knots[upper]
        weight = (t[i] - left) / (right - left)
        at = (1 - weight) * sf[upper - 1] + weight * sf[upper]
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
    assert net.cox_center.item() == pytest.approx(
        float(cox._norm_mean["score"]), abs=1e-14, rel=0
    )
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


@pytest.fixture
def fitting_stubs(monkeypatch):
    """Replace optional package boundaries, not GRAFT's own model methods.

    Fixed KM/Cox outputs make imputation, calibration plumbing and inference
    independently checkable. The differentiable rank stand-in only exercises
    loss plumbing; the reference test above checks real torchsort numerics.
    """
    fit_calls = []

    class KaplanMeierStub:
        def fit(self, durations, events):
            fit_calls.append((np.array(durations), np.array(events)))
            self.survival_function_ = pd.DataFrame(
                {"survival": [1.0, 0.8, 0.6, 0.3, 0.0]},
                index=[0.0, 1.0, 2.0, 4.0, 8.0],
            )
            return self

    class CoxStub:
        def fit(self, frame, duration_col, event_col):
            assert duration_col == "duration" and event_col == "event"
            self.params_ = pd.Series({"score": -0.7})
            self.baseline_cumulative_hazard_ = pd.DataFrame(
                {"hazard": [0.0, 0.2, 0.8]}, index=[1.0, 2.0, 4.0]
            )
            return self

    lifelines = ModuleType("lifelines")
    lifelines.KaplanMeierFitter = KaplanMeierStub
    lifelines.CoxPHFitter = CoxStub
    torchsort = ModuleType("torchsort")
    torchsort.soft_rank = Mock(
        side_effect=lambda values, regularization_strength: (
            values / regularization_strength
        )
    )
    monkeypatch.setitem(sys.modules, "lifelines", lifelines)
    monkeypatch.setitem(sys.modules, "torchsort", torchsort)
    return fit_calls, torchsort.soft_rank


@pytest.fixture
def tiny_cohort():
    """Five fabricated records, including represented and unsupported tails."""
    rows = [
        {
            "patient_id": f"tiny{i}",
            "features": [float(i), float(i % 2)],
            "duration": [time],
            "event": [event],
        }
        for i, (time, event) in enumerate(
            [(0.5, 1.0), (1.5, 0.0), (3.0, 1.0), (9.0, 0.0), (5.0, 1.0)]
        )
    ]
    return create_sample_dataset(
        rows,
        {"features": "tensor"},
        {"duration": "tensor", "event": "tensor"},
        in_memory=True,
    )


def test_imputation_and_loss_without_optional_packages(fitting_stubs, tiny_cohort):
    calls, soft_rank = fitting_stubs
    torch.manual_seed(13)
    net = GRAFT(
        tiny_cohort,
        hidden_dim=3,
        dropout=0,
        k_min=2,
        min_events=1,
        max_neighbors=5,
        n_imputations=3,
    ).prepare_training_data(tiny_cohort)
    data = batch(tiny_cohort)
    # Preparation must exclude the censored query's own record.
    assert calls and all(1.5 not in times for times, _ in calls[:1])
    x = data["features"]
    support, p, fallback = net._distribution(x[1].numpy(), 1.5, "tiny1")
    np.testing.assert_array_equal(support, [2.0, 4.0, 8.0])
    # Released interpolation gives S(1.5)=0.7, not the step-KM value 0.8.
    # Conditional masses are hand-calculated, not derived with np.interp.
    np.testing.assert_allclose(p, [1 / 7, 3 / 7, 3 / 7])
    assert not fallback
    fits_before = len(calls)
    cached_support, cached_p, _ = net._distribution(x[1].numpy(), 1.5, "tiny1")
    np.testing.assert_array_equal(cached_support, support)
    np.testing.assert_array_equal(cached_p, p)
    assert len(calls) == fits_before
    tail, p, fallback = net._distribution(x[3].numpy(), 9.0, "tiny3")
    assert fallback and tail[0] == pytest.approx(9.9) and p[0] == 1
    net.eval()
    out = net(**data)
    soft_rank.assert_called_once()
    assert soft_rank.call_args.kwargs["regularization_strength"] == 0.1
    assert out["score"].shape == (5, 1)
    torch.testing.assert_close(out["risk_score"], -out["score"])
    torch.testing.assert_close(out["loss"], out["ranking_loss"] + out["sparsity_loss"])
    out["loss"].backward()
    for parameter in [net.beta, net.stochastic_gates.mu, net.f_mlp[0].weight]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    torch.testing.assert_close(
        net.forward_from_embedding(
            x, **{k: v for k, v in data.items() if k != "features"}
        )["loss"],
        out["loss"],
    )
    first = net(**data)["loss"]
    torch.testing.assert_close(first, net(**data)["loss"], rtol=0, atol=0)
    net.train()
    net(**data)
    assert net.fallback_count == 3
    with pytest.raises(ValueError, match="differs"):
        net(**{**data, "features": x + 1})
    with pytest.raises(ValueError, match="absent"):
        net(**{**data, "patient_id": [f"heldout{i}" for i in range(5)]})
    scores = torch.tensor([0.2, 0.1, 0.4], requires_grad=True)
    loss = net.ranking_loss(scores, torch.ones(2, 3))
    assert loss.item() == 0 and torch.autograd.grad(loss, scores)[0].abs().sum() == 0


def test_calibration_and_reload_without_optional_packages(
    fitting_stubs, tiny_cohort, tmp_path, monkeypatch
):
    net = GRAFT(
        tiny_cohort, hidden_dim=3, dropout=0, k_min=2, min_events=1
    ).prepare_training_data(tiny_cohort)
    data = batch(tiny_cohort)
    net.fit_calibration(tiny_cohort)
    assert net.training and net.calibrated
    expected_center = net.predict_score(data["features"]).double().mean()
    torch.testing.assert_close(net.cox_center, expected_center, rtol=0, atol=0)
    grid = torch.tensor([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0])
    curves = net.predict_survival(data["features"], grid)
    hazard = torch.tensor([0, 0, 0, 0.2, 0.5, 0.8, 0.8], dtype=torch.float64)
    scores = net.predict_score(data["features"]).double()
    expected = torch.exp(-torch.exp(-0.7 * (scores - scores.mean())) * hazard)
    torch.testing.assert_close(curves, expected)
    assert curves.shape == (5, 7) and (torch.diff(curves, dim=1) <= 0).all()
    assert torch.equal(curves[:, 0], torch.ones(5, dtype=torch.float64))
    path = tmp_path / "model.pt"
    torch.save(net.state_dict(), path)
    saved_state = torch.load(path, weights_only=True)
    restored = GRAFT(tiny_cohort, hidden_dim=3, dropout=0)
    restored.load_state_dict(saved_state)
    assert restored._ids == net._ids
    assert restored.get_extra_state() == net.get_extra_state()
    # Restoring fitted state and predicting must not import either fitter.
    monkeypatch.setitem(sys.modules, "lifelines", None)
    monkeypatch.setitem(sys.modules, "torchsort", None)
    torch.testing.assert_close(
        restored.predict_survival(data["features"], grid), curves, rtol=0, atol=0
    )
    torch.testing.assert_close(restored.predict_risk(data["features"]), -scores.float())
    for invalid in [[1.0, 0.0], [-1.0, 1.0], [float("nan")], []]:
        with pytest.raises(ValueError, match="times"):
            restored.predict_survival(data["features"], torch.tensor(invalid))


def test_preparation_and_batch_errors_without_optional_packages(
    fitting_stubs, tiny_cohort
):
    net = GRAFT(tiny_cohort, use_residual=False, reg_weight=0)
    data = batch(tiny_cohort)
    with pytest.raises(RuntimeError, match="prepare"):
        net(**data)
    net.prepare_training_data(tiny_cohort)
    for key, value, message in [
        ("features", torch.zeros(5, 3), "shape"),
        ("features", torch.full((5, 2), float("nan")), "finite"),
        ("duration", torch.zeros(5, 1), "positive"),
        ("duration", torch.ones(4), "shape"),
        ("event", torch.full((5, 1), 2.0), "0/1"),
        ("event", torch.full((5, 1), float("nan")), "finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            net(**{**data, key: value})
    with pytest.raises(KeyError, match="features"):
        net()
    with pytest.raises(KeyError, match="patient_id"):
        net(features=data["features"], duration=data["duration"], event=data["event"])
    with pytest.raises(ValueError, match="both"):
        net(features=data["features"], duration=data["duration"])
    with pytest.raises(ValueError, match="unique"):
        net(**{**data, "patient_id": ["same"] * 5})
    with pytest.raises(ValueError, match="batch size"):
        net(features=data["features"][:1], duration=[1.0], event=[1.0])
    with pytest.raises(RuntimeError, match="calibration"):
        net.predict_survival(data["features"], torch.tensor([0.0, 1.0]))
    net.eval()
    torch.testing.assert_close(net(**data)["sparsity_loss"], torch.tensor(0.0))
    scores = net.predict_score(data["features"])
    expected = (data["features"] * net.stochastic_gates.mu.clamp(0, 1) * net.beta).sum(
        1, keepdim=True
    ) + net.mu
    torch.testing.assert_close(scores, expected)
    assert all(v.shape == (2,) for v in net.get_feature_importance().values())


@pytest.mark.parametrize(
    "censor_time,expected_support,expected_mass,fallback",
    [
        (1.0, [2.0, 4.0, 8.0], [1 / 4, 3 / 8, 3 / 8], False),
        (1.5, [2.0, 4.0, 8.0], [1 / 7, 3 / 7, 3 / 7], False),
        (2.0, [4.0, 8.0], [1 / 2, 1 / 2], False),
        (3.0, [4.0, 8.0], [1 / 3, 2 / 3], False),
        (4.0, [8.0], [1.0], False),
        (9.0, [9.9], [1.0], True),
    ],
)
def test_released_imputation_convention_by_hand(
    fitting_stubs,
    tiny_cohort,
    censor_time,
    expected_support,
    expected_mass,
    fallback,
):
    """Distinguish release interpolation from step KM, including boundaries.

    The fixed fitter returns knots (0, 1, 2, 4, 8) and survival
    (1, .8, .6, .3, 0). The between-knot values are S(1.5)=.7 and
    S(3)=.45. Expected masses above are calculated by hand from those values.
    Step KM would instead give S(1.5)=.8 and masses (.25, .375, .375).
    """
    net = GRAFT(tiny_cohort, k_min=2, min_events=1)
    net.prepare_training_data(tiny_cohort)
    support, mass, actual_fallback = net._distribution(
        np.array([0.0, 0.0], dtype=np.float32), censor_time, "heldout"
    )
    np.testing.assert_allclose(support, expected_support)
    np.testing.assert_allclose(mass, expected_mass)
    assert actual_fallback is fallback
    assert np.all(support > censor_time) and mass.sum() == pytest.approx(1)
    if censor_time == 1.5:
        assert not np.allclose(mass, [1 / 4, 3 / 8, 3 / 8])
