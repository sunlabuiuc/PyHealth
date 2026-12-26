"""LearnThenTestDDI: drug recommendation sets with a joint missed-drug and interaction guarantee."""

import warnings

import numpy as np
import pytest
import torch

import pyhealth.calib.predictionset.ddi_risk as module
from pyhealth.calib.predictionset import LearnThenTestDDI
from pyhealth.calib.predictionset.ddi_risk import interaction_rate


class _Probs(torch.nn.Module):
    def __init__(self, probs, mode="multilabel"):
        super().__init__()
        self.mode = mode
        self.register_buffer("_device", torch.empty(0))
        self._probs = torch.as_tensor(probs, dtype=torch.float64)

    @property
    def device(self):
        return self._device.device

    def forward(self, rows=None, **_):
        return {"y_prob": self._probs[torch.as_tensor(rows, dtype=torch.long)]}


K = 12
RNG = np.random.default_rng(0)
ADJ = np.zeros((K, K))
for i, j in [(0, 1), (0, 2), (3, 4), (5, 6), (7, 8), (9, 10), (2, 11), (4, 8)]:
    ADJ[i, j] = ADJ[j, i] = 1


def _world(n, seed):
    """Labels drawn independently from known probabilities; the model reports them exactly."""
    rng = np.random.default_rng(seed)
    p = rng.beta(0.6, 2.0, size=(n, K))
    y = (rng.random((n, K)) < p).astype(float)
    return p, y


def _fit(monkeypatch, p, y, **kwargs):
    monkeypatch.setattr(
        module, "prepare_numpy_dataset", lambda model, ds, keys, **kw: {"y_prob": p, "y_true": y}
    )
    predictor = LearnThenTestDDI(_Probs(p), **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predictor.calibrate(object(), ddi_adjacency=ADJ)
    return predictor


def test_interaction_rate_by_hand():
    A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    sets = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=bool)
    assert interaction_rate(sets, A).round(4).tolist() == [1.0, 0.3333, 0.0, 0.0]


def test_certified_threshold_meets_both_targets_on_new_data(monkeypatch):
    cal_p, cal_y = _world(4000, seed=1)
    test_p, test_y = _world(20000, seed=2)
    predictor = _fit(monkeypatch, cal_p, cal_y, alpha=0.45, ddi_target=0.2, delta=0.1)
    assert predictor.certified
    sets = test_p >= float(predictor.t)
    fnr = np.mean(((test_y > 0.5) & ~sets).sum(1) / np.maximum((test_y > 0.5).sum(1), 1))
    assert fnr <= 0.45 and interaction_rate(sets, ADJ).mean() <= 0.2


def test_both_risks_hold_with_the_promised_frequency(monkeypatch):
    violations = 0
    trials = 40
    test_p, test_y = _world(20000, seed=99)
    positive = test_y > 0.5
    for seed in range(trials):
        cal_p, cal_y = _world(600, seed=1000 + seed)
        predictor = _fit(monkeypatch, cal_p, cal_y, alpha=0.5, ddi_target=0.15, delta=0.2)
        if not predictor.certified:
            continue
        sets = test_p >= float(predictor.t)
        fnr = np.mean((positive & ~sets).sum(1) / np.maximum(positive.sum(1), 1))
        if fnr > 0.5 or interaction_rate(sets, ADJ).mean() > 0.15:
            violations += 1
    assert violations / trials <= 0.2 + 0.1       # delta plus Monte Carlo slack (the bound is conservative)


def test_stricter_interaction_target_never_lowers_the_threshold(monkeypatch):
    cal_p, cal_y = _world(4000, seed=3)
    loose = _fit(monkeypatch, cal_p, cal_y, alpha=0.5, ddi_target=0.3)
    tight = _fit(monkeypatch, cal_p, cal_y, alpha=0.5, ddi_target=0.15)
    if loose.certified and tight.certified:
        assert float(tight.t) >= float(loose.t)


def test_infeasible_targets_fall_back_to_every_label_with_a_warning(monkeypatch):
    cal_p, cal_y = _world(2000, seed=4)
    monkeypatch.setattr(
        module, "prepare_numpy_dataset", lambda model, ds, keys, **kw: {"y_prob": cal_p, "y_true": cal_y}
    )
    predictor = LearnThenTestDDI(_Probs(cal_p), alpha=0.01, ddi_target=0.001)
    with pytest.warns(UserWarning, match="no threshold could be certified"):
        predictor.calibrate(object(), ddi_adjacency=ADJ)
    assert predictor.certified is False and float(predictor.t) == 0.0
    assert predictor(rows=[0, 1])["y_predset"].all()


def test_sets_are_thresholded_probabilities(monkeypatch):
    cal_p, cal_y = _world(3000, seed=5)
    predictor = _fit(monkeypatch, cal_p, cal_y, alpha=0.5, ddi_target=0.3)
    predictor.model._probs = torch.as_tensor(cal_p[:5])
    out = predictor(rows=[0, 1, 2, 3, 4])["y_predset"].numpy()
    assert np.array_equal(out, cal_p[:5] >= float(predictor.t))


def test_adjacency_is_symmetrised_and_validated():
    model = _Probs(np.zeros((2, 3)))
    directed = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
    predictor = LearnThenTestDDI(model, alpha=0.1, ddi_adjacency=directed)
    assert predictor.adjacency[1, 0] == 1 and np.trace(predictor.adjacency) == 0
    with pytest.raises(ValueError, match="square"):
        LearnThenTestDDI(model, alpha=0.1, ddi_adjacency=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="only 0 and 1"):
        LearnThenTestDDI(model, alpha=0.1, ddi_adjacency=np.full((3, 3), 0.5))


def test_needs_an_adjacency_and_the_right_label_count(monkeypatch):
    p, y = _world(100, seed=6)
    monkeypatch.setattr(module, "prepare_numpy_dataset", lambda m, d, k, **kw: {"y_prob": p, "y_true": y})
    with pytest.raises(ValueError, match="drug-interaction matrix"):
        LearnThenTestDDI(_Probs(p), alpha=0.1).calibrate(object())
    with pytest.raises(ValueError, match="covers"):
        LearnThenTestDDI(_Probs(p), alpha=0.1).calibrate(object(), ddi_adjacency=np.zeros((3, 3)))


def test_must_be_calibrated_and_rejects_bad_arguments():
    model = _Probs(np.zeros((2, 3)))
    with pytest.raises(RuntimeError, match="calibrated"):
        LearnThenTestDDI(model, alpha=0.1)(rows=[0])
    with pytest.raises(NotImplementedError):
        LearnThenTestDDI(_Probs(np.zeros((2, 3)), mode="multiclass"), alpha=0.1)
    for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"alpha": 0.1, "ddi_target": 1.5}, {"alpha": 0.1, "delta": 0.0}):
        with pytest.raises(ValueError):
            LearnThenTestDDI(model, **bad)
    with pytest.raises(TypeError):
        LearnThenTestDDI(model, alpha="0.1")
    with pytest.raises(ValueError, match="n_thresholds"):
        LearnThenTestDDI(model, alpha=0.1, n_thresholds=1)


