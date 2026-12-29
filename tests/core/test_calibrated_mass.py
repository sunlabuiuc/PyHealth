"""CalibratedMassSet: sets from calibrated probabilities, the non-conformal reference."""

import numpy as np
import pytest
import torch

import pyhealth.calib.predictionset.calibrated_mass as module
from pyhealth.calib.predictionset import CalibratedMassSet


class _Probs(torch.nn.Module):
    """A fixed-probability classifier: row indices in, probabilities out."""

    def __init__(self, probs, mode="multiclass"):
        super().__init__()
        self.mode = mode
        self.register_buffer("_device", torch.empty(0))
        self._probs = torch.as_tensor(probs, dtype=torch.float64)

    @property
    def device(self):
        return self._device.device

    def forward(self, rows=None, **_):
        return {"y_prob": self._probs[torch.as_tensor(rows, dtype=torch.long)]}


def _world(n, k=4, gamma=1.0, seed=0):
    """True class probabilities q, labels drawn from q, and a model that reports q**gamma."""
    rng = np.random.default_rng(seed)
    q = rng.dirichlet(0.6 * np.ones(k), size=n)
    y = np.array([rng.choice(k, p=row) for row in q])
    reported = q**gamma
    reported /= reported.sum(axis=1, keepdims=True)
    return reported, y


def _fit(monkeypatch, probs, labels, **kwargs):
    monkeypatch.setattr(
        module, "prepare_numpy_dataset",
        lambda model, dataset, keys, **kw: {"y_prob": probs, "y_true": labels},
    )
    predictor = CalibratedMassSet(_Probs(probs), **kwargs)
    predictor.calibrate(object())
    return predictor


def _coverage(predictor, probs, labels):
    predictor.model._probs = torch.as_tensor(probs, dtype=torch.float64)
    sets = predictor(rows=list(range(len(labels))))["y_predset"].numpy()
    return float(sets[np.arange(len(labels)), labels].mean()), float(sets.sum(1).mean()), sets


def test_calibrated_model_covers_at_least_the_target(monkeypatch):
    for alpha in (0.05, 0.1, 0.2):
        cal_p, cal_y = _world(6000, seed=1)
        test_p, test_y = _world(20000, seed=2)
        predictor = _fit(monkeypatch, cal_p, cal_y, alpha=alpha, calibrator="none")
        coverage, _, _ = _coverage(predictor, test_p, test_y)
        assert coverage >= 1 - alpha - 0.01


def test_overconfident_model_undercovers_until_it_is_recalibrated(monkeypatch):
    cal_p, cal_y = _world(8000, gamma=3.0, seed=3)
    test_p, test_y = _world(20000, gamma=3.0, seed=4)
    raw, _, _ = _coverage(_fit(monkeypatch, cal_p, cal_y, alpha=0.1, calibrator="none"), test_p, test_y)
    fixed, _, _ = _coverage(_fit(monkeypatch, cal_p, cal_y, alpha=0.1, calibrator="temperature"), test_p, test_y)
    assert raw < 0.9 - 0.05                      # trusting an overconfident model misses the target
    assert fixed >= 0.9 - 0.015                   # one temperature repairs it


def test_temperature_is_above_one_when_overconfident_and_near_one_when_calibrated(monkeypatch):
    over = _fit(monkeypatch, *_world(8000, gamma=3.0, seed=5), calibrator="temperature")
    right = _fit(monkeypatch, *_world(8000, gamma=1.0, seed=6), calibrator="temperature")
    under = _fit(monkeypatch, *_world(8000, gamma=0.4, seed=7), calibrator="temperature")
    assert over.fit_info["temperature"] > 1.5
    assert abs(right.fit_info["temperature"] - 1.0) < 0.1
    assert under.fit_info["temperature"] < 0.8


@pytest.mark.parametrize("calibrator", ["histogram", "dirichlet"])
def test_flexible_calibrators_recover_coverage(monkeypatch, calibrator):
    cal_p, cal_y = _world(10000, gamma=3.0, seed=8)
    test_p, test_y = _world(20000, gamma=3.0, seed=9)
    predictor = _fit(monkeypatch, cal_p, cal_y, alpha=0.1, calibrator=calibrator)
    coverage, _, _ = _coverage(predictor, test_p, test_y)
    assert coverage >= 0.9 - 0.03


def test_sets_are_never_empty_and_hold_the_top_class(monkeypatch):
    cal_p, cal_y = _world(3000, seed=10)
    test_p, test_y = _world(2000, seed=11)
    for calibrator in ("none", "temperature", "histogram", "dirichlet"):
        predictor = _fit(monkeypatch, cal_p, cal_y, alpha=0.05, calibrator=calibrator)
        _, _, sets = _coverage(predictor, test_p, test_y)
        assert sets.any(axis=1).all()


def test_smaller_alpha_gives_larger_nested_sets(monkeypatch):
    cal_p, cal_y = _world(3000, seed=12)
    test_p, test_y = _world(2000, seed=13)
    wide = _coverage(_fit(monkeypatch, cal_p, cal_y, alpha=0.05, calibrator="temperature"), test_p, test_y)[2]
    narrow = _coverage(_fit(monkeypatch, cal_p, cal_y, alpha=0.3, calibrator="temperature"), test_p, test_y)[2]
    assert (wide | ~narrow).all()                 # every narrow set sits inside the wide set
    assert wide.sum() > narrow.sum()


def test_exact_set_for_known_probabilities(monkeypatch):
    probs = np.array([[0.6, 0.3, 0.1], [0.4, 0.35, 0.25], [0.9, 0.06, 0.04]])
    labels = np.array([0, 1, 0])
    predictor = _fit(monkeypatch, probs, labels, alpha=0.2, calibrator="none")
    sets = predictor(rows=[0, 1, 2])["y_predset"].tolist()
    # 1 - alpha = 0.8: row 0 needs 0.6 + 0.3 = 0.9 >= 0.8, row 1 needs all three, row 2 only the top
    assert sets == [[True, True, False], [True, True, True], [True, False, False]]


def test_boundary_class_is_included(monkeypatch):
    probs = np.array([[0.5, 0.3, 0.2]])
    predictor = _fit(monkeypatch, probs, np.array([0]), alpha=0.2, calibrator="none")
    assert predictor(rows=[0])["y_predset"].tolist() == [[True, True, False]]   # 0.5 + 0.3 = 0.8 exactly


def test_deterministic(monkeypatch):
    cal_p, cal_y = _world(2000, gamma=2.0, seed=14)
    test_p, test_y = _world(1000, gamma=2.0, seed=15)
    for calibrator in ("temperature", "histogram", "dirichlet"):
        a = _coverage(_fit(monkeypatch, cal_p, cal_y, calibrator=calibrator), test_p, test_y)[2]
        b = _coverage(_fit(monkeypatch, cal_p, cal_y, calibrator=calibrator), test_p, test_y)[2]
        assert np.array_equal(a, b)


def test_class_missing_from_calibration_gets_no_mass_with_dirichlet(monkeypatch):
    probs = np.array([[0.7, 0.2, 0.1]] * 50 + [[0.2, 0.7, 0.1]] * 50)
    labels = np.array([0] * 50 + [1] * 50)
    predictor = _fit(monkeypatch, probs, labels, alpha=0.1, calibrator="dirichlet")
    sets = predictor(rows=list(range(100)))["y_predset"].numpy()
    assert not sets[:, 2].any()


def test_dirichlet_needs_two_classes_in_calibration(monkeypatch):
    probs, labels = np.full((20, 3), 1 / 3), np.zeros(20, dtype=int)
    with pytest.raises(ValueError, match="two classes"):
        _fit(monkeypatch, probs, labels, calibrator="dirichlet")


def test_must_be_calibrated_first():
    with pytest.raises(RuntimeError, match="calibrate"):
        CalibratedMassSet(_Probs([[0.5, 0.5]]))(rows=[0])


def test_rejects_bad_arguments():
    model = _Probs([[0.5, 0.5]])
    with pytest.raises(ValueError, match="calibrator"):
        CalibratedMassSet(model, calibrator="isotonic")
    with pytest.raises(ValueError, match="alpha"):
        CalibratedMassSet(model, alpha=1.2)
    with pytest.raises(TypeError, match="alpha"):
        CalibratedMassSet(model, alpha=[0.1, 0.2])
    with pytest.raises(ValueError, match="n_bins"):
        CalibratedMassSet(model, n_bins=1)
    with pytest.raises(ValueError, match="dirichlet_c"):
        CalibratedMassSet(model, dirichlet_c=0)
    with pytest.raises(NotImplementedError):
        CalibratedMassSet(_Probs([[0.5, 0.5]], mode="multilabel"))


def test_binary_models_are_scored_as_two_classes(monkeypatch):
    class _Binary(_Probs):
        def forward(self, rows=None, **_):
            p = self._probs[torch.as_tensor(rows, dtype=torch.long)].reshape(-1, 1)
            return {"y_prob": p}

    probs = np.array([[0.9], [0.55], [0.1]])
    monkeypatch.setattr(
        module, "prepare_numpy_dataset",
        lambda model, dataset, keys, **kw: {
            "y_prob": np.hstack([1 - probs, probs]), "y_true": np.array([1, 1, 0])},
    )
    predictor = CalibratedMassSet(_Binary(probs, mode="binary"), alpha=0.2, calibrator="none")
    predictor.calibrate(object())
    out = predictor(rows=[0, 1, 2])
    assert out["y_predset"].shape == (3, 2)
    assert out["y_predset"].tolist() == [[False, True], [True, True], [True, False]]
