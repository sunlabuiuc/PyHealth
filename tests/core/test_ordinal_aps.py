"""OrdinalAPS: contiguous conformal sets for ordered classes (Lu, Angelopoulos, Pomerantz 2022)."""

import numpy as np
import pytest
import torch

import pyhealth.calib.predictionset.ordinal as module
from pyhealth.calib.predictionset import OrdinalAPS
from pyhealth.calib.predictionset.ordinal import ordinal_scores


class _Probs(torch.nn.Module):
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


def _released_algorithm(prob, lam):
    """The authors' set construction, one grade at a time (q includes the top grade)."""
    k = len(prob)
    start = int(np.argmax(prob))
    members = {start}
    q = prob[start]
    while q <= lam and len(members) < k:
        lo, hi = min(members) - 1, max(members) + 1
        candidates = [c for c in (lo, hi) if 0 <= c < k]
        best = max(candidates, key=lambda c: (prob[c], -c))     # a tie: the lower grade
        q += prob[best]
        members.add(best)
    return members


def _world(n, k=5, seed=0, sharpen=1.0):
    """Ordered labels from a unimodal distribution; the model reports it (optionally sharpened)."""
    rng = np.random.default_rng(seed)
    centre = rng.uniform(0, k - 1, size=n)
    grades = np.arange(k)
    p = np.exp(-((grades[None] - centre[:, None]) ** 2) / 1.2)
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in p])
    reported = p**sharpen
    reported /= reported.sum(1, keepdims=True)
    return reported, y


def _fit(monkeypatch, p, y, alpha):
    monkeypatch.setattr(module, "prepare_numpy_dataset", lambda m, d, keys, **kw: {"y_prob": p, "y_true": y})
    predictor = OrdinalAPS(_Probs(p), alpha=alpha)
    predictor.calibrate(object())
    return predictor


def _sets(predictor, p):
    predictor.model._probs = torch.as_tensor(p, dtype=torch.float64)
    return predictor(rows=list(range(len(p))))["y_predset"].numpy()


def test_scores_by_hand():
    out = ordinal_scores(np.array([[0.1, 0.5, 0.3, 0.1]]))
    # start at grade 1; 0.3 beats 0.1 so grade 2 joins first (score 0.5), then the tie 0 vs 3 goes to the lower grade
    assert out.round(3).tolist() == [[0.8, 0.0, 0.5, 0.9]]


def test_sets_match_the_released_algorithm_for_every_threshold():
    rng = np.random.default_rng(1)
    for k in (2, 3, 4, 6, 9):
        prob = rng.dirichlet(np.ones(k) * 0.7, size=200)
        prob[:5] = np.round(prob[:5], 1) + 1e-9          # force ties among probabilities
        prob /= prob.sum(1, keepdims=True)
        scores = ordinal_scores(prob)
        for lam in (0.0, 0.05, 0.2, 0.5, 0.8, 1.2):
            for i in range(len(prob)):
                expected = _released_algorithm(prob[i], lam)
                assert {j for j in range(k) if scores[i, j] <= lam} == expected


def test_sets_are_contiguous_nested_and_hold_the_top_grade():
    prob, _ = _world(500, k=6, seed=2)
    scores = ordinal_scores(prob)
    previous = None
    for lam in np.linspace(0, 1.5, 16):
        sets = scores <= lam
        for row in sets:
            idx = np.flatnonzero(row)
            assert idx.size and idx[-1] - idx[0] + 1 == idx.size       # no gaps
        assert sets[np.arange(len(prob)), prob.argmax(1)].all()
        if previous is not None:
            assert (sets | ~previous).all()                              # nested in lam
        previous = sets


def test_ordinal_sets_fill_the_gap_between_two_likely_grades():
    prob = np.array([[0.4, 0.1, 0.4, 0.1]])          # bimodal
    assert (prob >= 0.3)[0].tolist() == [True, False, True, False]     # a LAC-style set has a gap
    assert (ordinal_scores(prob) <= 0.5)[0].tolist() == [True, True, True, False]


def test_a_confident_prediction_gives_a_single_grade():
    prob = np.array([[0.02, 0.9, 0.05, 0.03]])
    assert (ordinal_scores(prob) <= 0.8)[0].tolist() == [False, True, False, False]


def test_marginal_coverage_holds_even_for_an_overconfident_model(monkeypatch):
    test_p, test_y = _world(20000, seed=10, sharpen=3.0)
    for alpha in (0.05, 0.1, 0.2):
        coverages = []
        for seed in range(15):
            cal_p, cal_y = _world(300, seed=100 + seed, sharpen=3.0)
            sets = _sets(_fit(monkeypatch, cal_p, cal_y, alpha), test_p)
            coverages.append(sets[np.arange(len(test_y)), test_y].mean())
        assert np.mean(coverages) >= 1 - alpha - 0.01


def test_too_few_calibration_points_give_the_full_set(monkeypatch):
    cal_p, cal_y = _world(5, seed=3)
    predictor = _fit(monkeypatch, cal_p, cal_y, alpha=0.05)       # rank ceil(6 * 0.95) = 6 > 5
    assert predictor.t == float("inf")
    assert _sets(predictor, cal_p).all()


def test_calibrated_threshold_is_the_kth_smallest_score(monkeypatch):
    cal_p, cal_y = _world(40, seed=4)
    predictor = _fit(monkeypatch, cal_p, cal_y, alpha=0.1)
    s = np.sort(ordinal_scores(cal_p)[np.arange(40), cal_y])
    assert predictor.t == s[int(np.ceil(41 * 0.9)) - 1]


def test_smaller_alpha_gives_larger_sets(monkeypatch):
    cal_p, cal_y = _world(2000, seed=5)
    test_p, _ = _world(500, seed=6)
    wide = _sets(_fit(monkeypatch, cal_p, cal_y, 0.05), test_p)
    narrow = _sets(_fit(monkeypatch, cal_p, cal_y, 0.3), test_p)
    assert (wide | ~narrow).all() and wide.sum() >= narrow.sum()


def test_must_be_calibrated_and_rejects_bad_arguments():
    model = _Probs([[0.5, 0.5]])
    with pytest.raises(RuntimeError, match="calibrate"):
        OrdinalAPS(model)(rows=[0])
    with pytest.raises(ValueError, match="alpha"):
        OrdinalAPS(model, alpha=1.0)
    with pytest.raises(TypeError, match="alpha"):
        OrdinalAPS(model, alpha=[0.1])
    with pytest.raises(NotImplementedError):
        OrdinalAPS(_Probs([[0.5, 0.5]], mode="multilabel"))
