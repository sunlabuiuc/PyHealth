"""Conformal factuality: the guarantee holds in simulation and the edge cases behave."""

import numpy as np
import pytest

from pyhealth.calib.generation.factuality import (
    ConformalFactuality,
    FixedClaimThreshold,
    KeepAllClaims,
    factuality_metrics,
)


def _texts(rng, n, informative=2.0):
    scores, labels = [], []
    for _ in range(n):
        m = int(rng.integers(1, 7))
        y = rng.random(m) < 0.7                                  # 70% of claims are true
        s = rng.normal(0.0, 1.0, m) + informative * y            # true claims score higher on average
        scores.append(s.tolist()); labels.append(y.tolist())
    return scores, labels


@pytest.mark.parametrize("alpha", [0.1, 0.3])
def test_factuality_is_at_least_one_minus_alpha(alpha):
    rng = np.random.default_rng(0); ok = trials = 0
    for _ in range(300):
        cs, cl = _texts(rng, 60); ts, tl = _texts(rng, 40)
        cf = ConformalFactuality(alpha); cf.calibrate(cs, cl)
        ok += factuality_metrics(cf.filter(ts), tl)["factuality"] * len(ts); trials += len(ts)
    assert ok / trials >= 1 - alpha - 0.01


def test_a_better_score_keeps_more_claims_at_the_same_level():
    rng = np.random.default_rng(1); kept = {}
    for name, info in (("weak", 0.5), ("strong", 3.0)):
        cs, cl = _texts(rng, 400, info); ts, tl = _texts(rng, 400, info)
        cf = ConformalFactuality(0.2); cf.calibrate(cs, cl)
        kept[name] = factuality_metrics(cf.filter(ts), tl)["true_claims_kept"]
    assert kept["strong"] > kept["weak"]


def test_smaller_alpha_keeps_fewer_claims():
    rng = np.random.default_rng(2); cs, cl = _texts(rng, 500); ts, tl = _texts(rng, 500); kept = []
    for alpha in (0.4, 0.2, 0.05):
        cf = ConformalFactuality(alpha); cf.calibrate(cs, cl); kept.append(factuality_metrics(cf.filter(ts), tl)["mean_kept"])
    assert kept[0] >= kept[1] >= kept[2]


def test_too_few_calibration_texts_keeps_nothing():
    cf = ConformalFactuality(0.05); cf.calibrate([[0.9, 0.1]] * 5, [[True, False]] * 5)
    assert cf.threshold == np.inf and not any(m.any() for m in cf.filter([[0.99, 0.5]]))


def test_no_false_claims_keeps_everything():
    cf = ConformalFactuality(0.1); cf.calibrate([[0.2], [0.4]] * 20, [[True], [True]] * 20)
    assert cf.threshold == -np.inf and cf.filter([[0.01, 0.02]])[0].all()


def test_threshold_is_the_kth_smallest_conformity_score():
    # five texts, false-claim maxima 0.1 0.3 0.5 0.7 0.9; alpha 0.4 -> k = ceil(6 * 0.6) = 4 -> 0.7
    cf = ConformalFactuality(0.4)
    cf.calibrate([[0.1], [0.3], [0.5], [0.7], [0.9]], [[False]] * 5)
    assert cf.threshold == pytest.approx(0.7)
    assert cf.filter([[0.7, 0.71]])[0].tolist() == [False, True]       # strictly above


def test_must_calibrate_first_and_validates_inputs():
    with pytest.raises(RuntimeError):
        ConformalFactuality(0.1).filter([[0.5]])
    with pytest.raises(ValueError):
        ConformalFactuality(1.0)
    with pytest.raises(ValueError):
        ConformalFactuality(0.1).calibrate([[0.5, 0.6]], [[True]])
    with pytest.raises(ValueError):
        ConformalFactuality(0.1).calibrate([], [])


def test_baselines_and_metrics():
    assert [m.tolist() for m in KeepAllClaims().filter([[0.1, 0.2], []])] == [[True, True], []]
    assert [m.tolist() for m in FixedClaimThreshold(0.5).filter([[0.9, 0.2]])] == [[True, False]]
    m = factuality_metrics([np.array([True, True]), np.array([False, False])], [[True, False], [True, True]])
    assert m["factuality"] == 0.5 and m["empty_rate"] == 0.5 and m["claims_kept"] == 0.5
    assert m["true_claims_kept"] == pytest.approx(1 / 3) and m["false_claim_rate"] == 0.5
