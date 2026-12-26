"""No-guarantee baselines."""

import numpy as np
import pytest
import torch

from pyhealth.calib.predictionset import FixedTopK, FullSet, TrivialRandomized


class _Probs(torch.nn.Module):
    """A model that returns fixed probabilities, so every set is known exactly."""

    mode = "multiclass"

    def __init__(self, probs):
        super().__init__()
        self.register_buffer("_device", torch.empty(0))
        self._probs = torch.as_tensor(probs, dtype=torch.float64)

    @property
    def device(self):
        return self._device.device

    def forward(self, rows=None, **_):
        idx = torch.as_tensor(rows, dtype=torch.long)
        return {"y_prob": self._probs[idx]}


def _make(cls, probs, **kw):
    predictor = cls(_Probs(probs), **kw)
    predictor.calibrate(None)
    return predictor


PROBS = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.4, 0.4, 0.2], [0.05, 0.9, 0.05]])


def test_full_set_contains_every_class():
    out = _make(FullSet, PROBS, alpha=0.1)(rows=[0, 1, 2, 3])["y_predset"]
    assert out.dtype == torch.bool and out.shape == (4, 3) and bool(out.all())


@pytest.mark.parametrize("k,sizes", [(1, [1, 1, 1, 1]), (2, [2, 2, 2, 2]), (3, [3, 3, 3, 3]), (7, [3, 3, 3, 3])])
def test_fixed_topk_has_k_classes(k, sizes):
    out = _make(FixedTopK, PROBS, alpha=0.1, k=k)(rows=[0, 1, 2, 3])["y_predset"]
    assert out.sum(1).tolist() == sizes


def test_fixed_topk_keeps_the_most_probable_classes():
    out = _make(FixedTopK, PROBS, alpha=0.1, k=2)(rows=[0, 1])["y_predset"]
    assert out.tolist() == [[True, True, False], [False, True, True]]


def test_fixed_topk_rejects_k_below_one():
    with pytest.raises(ValueError):
        FixedTopK(_Probs(PROBS), alpha=0.1, k=0)


def test_trivial_randomized_rows_are_all_or_nothing():
    probs = np.full((5000, 4), 0.25)
    out = _make(TrivialRandomized, probs, alpha=0.2, random_state=3)(rows=list(range(5000)))["y_predset"]
    per_row = out.sum(1)
    assert set(per_row.tolist()) <= {0, 4}


def test_trivial_randomized_coverage_matches_one_minus_alpha():
    probs = np.full((20000, 3), 1 / 3)
    for alpha in (0.05, 0.1, 0.5):
        out = _make(TrivialRandomized, probs, alpha=alpha, random_state=1)(rows=list(range(20000)))["y_predset"]
        full = (out.sum(1) == 3).float().mean().item()
        assert abs(full - (1 - alpha)) < 0.01


def test_trivial_randomized_same_sets_whatever_the_batch_size():
    probs = np.full((1000, 3), 1 / 3)
    a = _make(TrivialRandomized, probs, alpha=0.3, random_state=5)
    whole = a(rows=list(range(1000)))["y_predset"]
    b = _make(TrivialRandomized, probs, alpha=0.3, random_state=5)
    parts = torch.cat([b(rows=list(range(i, min(i + 64, 1000))))["y_predset"] for i in range(0, 1000, 64)])
    assert torch.equal(whole, parts)


def test_trivial_randomized_rejects_bad_alpha():
    with pytest.raises(ValueError):
        TrivialRandomized(_Probs(PROBS), alpha=1.5)


@pytest.mark.parametrize("cls", [FullSet, FixedTopK, TrivialRandomized])
def test_inference_before_calibrate_raises(cls):
    with pytest.raises(RuntimeError):
        cls(_Probs(PROBS), alpha=0.1)(rows=[0])


def test_trivial_randomized_repeats_after_eval_only():
    probs = np.tile([0.5, 0.5], (500, 1))
    predictor = _make(TrivialRandomized, probs, alpha=0.5, random_state=2)
    rows = list(range(500))
    predictor.eval()
    first = predictor(rows=rows)["y_predset"]
    second = predictor(rows=rows)["y_predset"]
    predictor.eval()
    third = predictor(rows=rows)["y_predset"]
    assert torch.equal(first, third)
    assert not torch.equal(first, second)
