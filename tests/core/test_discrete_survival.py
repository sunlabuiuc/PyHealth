"""LogisticHazard and DeepHitSingleRisk: discrete-time neural survival models with the SurvivalMDN interface."""

import math

import numpy as np
import pytest
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import DeepHitSingleRisk, LogisticHazard

INPUT = {"features": "tensor"}
OUTPUT = {"duration": "tensor", "event": "tensor"}


def _dataset(durations, events, dim=2):
    samples = [
        {"patient_id": f"p{i}", "features": [float(i % 3)] * dim, "duration": [float(d)], "event": [float(e)]}
        for i, (d, e) in enumerate(zip(durations, events))
    ]
    return create_sample_dataset(samples, INPUT, OUTPUT)


def _batch(durations, events, dim=2):
    n = len(durations)
    return {
        "features": torch.zeros(n, dim),
        "duration": torch.tensor(durations, dtype=torch.float32).reshape(n, 1),
        "event": torch.tensor(events, dtype=torch.float32).reshape(n, 1),
    }


def _zeroed(model):
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    return model.eval()


# the cuts are the 1/4, 1/2, 3/4 and 1 quantiles of the event times below: 1.875, 2.75, 3.625, 4.0
DURATIONS = [1, 2, 3, 4, 1.5, 2.5, 3.5, 4]
EVENTS = [1, 1, 1, 1, 1, 1, 1, 1]


def test_cuts_are_event_time_quantiles_ending_at_the_longest_time():
    model = LogisticHazard(_dataset(DURATIONS + [6.0], EVENTS + [0]), hidden_dims=(), num_intervals=4)
    assert model.cuts[-1] == pytest.approx(6.0)               # a censored time past the events extends the last cut
    assert len(model.cuts) == 4 and (model.cuts[1:] > model.cuts[:-1]).all()


def test_logistic_hazard_loss_by_hand_with_constant_hazard_half():
    model = _zeroed(LogisticHazard(_dataset(DURATIONS, EVENTS), hidden_dims=(), num_intervals=4))
    cuts = model.cuts.tolist()
    durations = [cuts[0] - 0.1, cuts[1] - 0.1, cuts[2] - 0.1, cuts[3]]        # intervals 0, 1, 2, 3
    events = [1, 0, 1, 0]
    out = model(**_batch(durations, events))
    expected = np.mean([1 * math.log(0.5),                                    # event in interval 0: log h
                        1 * math.log(0.5),                                    # censored in interval 1: one survived interval
                        3 * math.log(0.5),                                    # event in interval 2: two survived + log h
                        3 * math.log(0.5)])                                   # censored in interval 3: three survived
    assert float(out["loss"]) == pytest.approx(-expected, rel=1e-5)


def test_logistic_hazard_curve_matches_the_cumulative_hazard_at_the_cuts_and_is_monotone():
    cuts = LogisticHazard(_dataset(DURATIONS, EVENTS), hidden_dims=(), num_intervals=4).cuts.tolist()
    model = _zeroed(LogisticHazard(_dataset(DURATIONS, EVENTS), hidden_dims=(), num_intervals=4,
                                   time_grid=cuts + [cuts[-1] + 1.0]))
    survival = model(**_batch([2.0], [1]))["y_prob"][0].tolist()
    assert survival[:4] == pytest.approx([0.5, 0.25, 0.125, 0.0625], rel=1e-5)
    assert survival[4] == pytest.approx(0.0625, rel=1e-5)                    # flat after the last cut
    curve = _zeroed(LogisticHazard(_dataset(DURATIONS, EVENTS), hidden_dims=(), num_intervals=4))(**_batch([2.0], [1]))["y_prob"][0]
    assert (curve[1:] <= curve[:-1] + 1e-7).all() and 0 < float(curve[0]) <= 1


def test_output_contract_matches_the_survival_mdn():
    model = LogisticHazard(_dataset(DURATIONS, EVENTS), hidden_dims=(8,), num_intervals=4, time_grid=[0.5, 1.0, 2.0]).eval()
    out = model(**_batch(DURATIONS, EVENTS))
    assert set(out) == {"loss", "logit", "y_prob", "y_true"}
    assert tuple(out["y_prob"].shape) == (8, 3) and tuple(out["y_true"].shape) == (8, 2)
    assert tuple(out["logit"].shape) == (8, 4)
    assert model.label_processors == {} and tuple(model.time_grid.shape) == (3,)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def _simulate(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    rate = 0.5 * np.exp(0.8 * x)
    t = rng.exponential(1.0 / rate)
    c = rng.exponential(1.0 / 0.3, size=n)
    return x, np.minimum(t, c), (t <= c).astype(float), rate


def _fit(model, x, duration, event, steps=400, lr=0.05):
    batch = {"features": torch.tensor(x, dtype=torch.float32).reshape(-1, 1),
             "duration": torch.tensor(duration, dtype=torch.float32).reshape(-1, 1),
             "event": torch.tensor(event, dtype=torch.float32).reshape(-1, 1)}
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        optimiser.zero_grad()
        model(**batch)["loss"].backward()
        optimiser.step()
    return model.eval()


def _samples(x, duration, event):
    return create_sample_dataset(
        [{"patient_id": f"p{i}", "features": [float(a)], "duration": [float(d)], "event": [float(e)]} for i, (a, d, e) in enumerate(zip(x, duration, event))],
        INPUT, OUTPUT)


def _recover(cls, **kwargs):
    x, duration, event, rate = _simulate(1500, seed=0)
    model = cls(_samples(x, duration, event), time_grid=torch.tensor([0.5, 1.0, 2.0]), hidden_dims=(), num_intervals=12, **kwargs)
    _fit(model, x, duration, event)
    test_x, _, _, test_rate = _simulate(800, seed=1)
    with torch.no_grad():
        survival = model(**{"features": torch.tensor(test_x, dtype=torch.float32).reshape(-1, 1),
                            "duration": torch.ones(800, 1), "event": torch.ones(800, 1)})["y_prob"].numpy()
    truth = np.exp(-test_rate[:, None] * np.array([0.5, 1.0, 2.0])[None, :])
    return survival, truth


@pytest.mark.parametrize("cls, kwargs", [(LogisticHazard, {}), (DeepHitSingleRisk, {"alpha": 1.0})])
def test_likelihood_training_recovers_an_exponential_hazard_with_censoring(cls, kwargs):
    survival, truth = _recover(cls, **kwargs)
    assert np.abs(survival.mean(0) - truth.mean(0)).max() < 0.1                 # average curve
    assert np.corrcoef(survival[:, 1], truth[:, 1])[0, 1] > 0.8                 # ordering of patients


def test_deephit_with_the_default_ranking_weight_orders_patients_correctly():
    # the ranking term buys discrimination, not calibrated probabilities (a known trait of DeepHit)
    survival, truth = _recover(DeepHitSingleRisk)
    assert np.corrcoef(survival[:, 1], truth[:, 1])[0, 1] > 0.8
    assert (survival[:, 1:] <= survival[:, :-1] + 1e-6).all()                   # still a non-increasing curve


def test_deephit_nll_by_hand_with_a_uniform_outcome_distribution():
    model = _zeroed(DeepHitSingleRisk(_dataset(DURATIONS, EVENTS), hidden_dims=(), num_intervals=4, alpha=1.0))
    cuts = model.cuts.tolist()
    out = model(**_batch([cuts[0] - 0.1, cuts[1] - 0.1, cuts[2]], [1, 0, 1]))
    K = 4                                                                       # intervals; K + 1 outcomes, each 1 / (K + 1)
    expected = np.mean([math.log(1 / (K + 1)),                                  # event in interval 0
                        math.log((K - 1) / (K + 1)),                            # censored in interval 1: outcomes 2, 3 and beyond
                        math.log(1 / (K + 1))])                                 # event in interval 2
    assert float(out["loss"]) == pytest.approx(-expected, rel=1e-5)


def test_deephit_ranking_term_prefers_the_right_ordering():
    ds = _dataset(DURATIONS, EVENTS, dim=1)
    durations, events = [1.0, 4.0], [1, 1]
    batch = {"features": torch.tensor([[0.0], [1.0]]), "duration": torch.tensor(durations).reshape(2, 1),
             "event": torch.tensor(events, dtype=torch.float32).reshape(2, 1)}
    losses = {}
    for sign in (+1.0, -1.0):
        model = DeepHitSingleRisk(ds, hidden_dims=(), num_intervals=4, alpha=0.0, sigma=0.1).eval()
        for p in model.parameters():
            torch.nn.init.zeros_(p)
        with torch.no_grad():
            model.input_norm.weight.fill_(1.0)             # the zeroed input scaling would hide the feature
            model.head.weight[0, 0] = sign * 5.0           # feature 1.0 moves probability mass into the first interval or away from it
        losses[sign] = float(model(**batch)["loss"])
    # +5 gives the later-event patient the higher incidence (the wrong order), so its loss must be the larger one
    assert losses[-1.0] < losses[1.0]


def test_input_validation():
    ds = _dataset(DURATIONS, EVENTS)
    with pytest.raises(ValueError, match="num_intervals"):
        LogisticHazard(ds, num_intervals=1)
    with pytest.raises(ValueError, match="dropout"):
        LogisticHazard(ds, dropout=1.0)
    with pytest.raises(ValueError, match="alpha"):
        DeepHitSingleRisk(ds, alpha=1.5)
    with pytest.raises(ValueError, match="sigma"):
        DeepHitSingleRisk(ds, sigma=0.0)
    model = LogisticHazard(ds, hidden_dims=(), num_intervals=4)
    with pytest.raises(KeyError, match="Missing"):
        model(features=torch.zeros(2, 2))
    with pytest.raises(ValueError, match="features must have shape"):
        model(**_batch([1.0, 2.0], [1, 0], dim=3))
    bad = _batch([1.0, 2.0], [1, 0])
    bad["features"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model(**bad)
    with pytest.raises(ValueError, match="duration_key|output key"):
        LogisticHazard(ds, duration_key="missing")
    with pytest.raises(ValueError, match="positive"):
        LogisticHazard(ds, time_grid=[0.0, 1.0])


@pytest.mark.parametrize("cls", [LogisticHazard, DeepHitSingleRisk])
def test_training_on_a_last_batch_of_one_patient(cls):
    ds = _dataset([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 1])
    model = cls(ds, hidden_dims=(4,), num_intervals=3).train()
    before = model.input_norm.running_mean.clone()
    out = model(features=torch.ones(1, 2), duration=torch.tensor([[2.0]]), event=torch.tensor([[1.0]]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and torch.equal(model.input_norm.running_mean, before)


@pytest.mark.parametrize("cls", [LogisticHazard, DeepHitSingleRisk])
def test_a_duration_beyond_the_last_cut_is_scored_in_the_last_interval(cls):
    model = cls(_dataset(DURATIONS, EVENTS), hidden_dims=(), num_intervals=4).eval()
    last = float(model.cuts[-1])
    beyond = model(**_batch([last + 100.0], [1]))["loss"]
    assert float(beyond) == pytest.approx(float(model(**_batch([last], [1]))["loss"]))


@pytest.mark.parametrize("cls", [LogisticHazard, DeepHitSingleRisk])
def test_forward_from_embedding_matches_forward(cls):
    model = cls(_dataset(DURATIONS, EVENTS), hidden_dims=(4,), num_intervals=4).eval()
    batch = _batch([1.0, 3.0], [1, 0])
    features = batch.pop("features")
    direct = model(features=features, **batch)
    torch.testing.assert_close(model.forward_from_embedding(features, **batch)["y_prob"], direct["y_prob"])
