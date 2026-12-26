"""Conformal forecast intervals and their baselines."""

import numpy as np
import pytest

from pyhealth.calib.predictioninterval.forecast import (
    ConformalForecastIntervals,
    conformal_quantile,
)

L, H, C = 8, 3, 2


def test_conformal_quantile():
    assert conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.25) == 4.0
    assert conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.5) == 3.0
    assert conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), 0.1) == float("inf")


def _world(n, seed, noise=1.0):
    rng = np.random.default_rng(seed)
    forecast = rng.normal(size=(n, H, C))
    steps = (1.0 + np.arange(H))[None, :, None]
    truth = forecast + noise * rng.normal(size=(n, H, C)) * steps          # errors grow with the horizon
    return forecast, truth


@pytest.mark.parametrize("mode", ["step", "joint"])
def test_coverage_guarantees_hold_on_fresh_windows(mode):
    rng_seeds = range(20)
    coverage, joint = [], []
    test_f, test_t = _world(4000, seed=99)
    for seed in rng_seeds:
        cal_f, cal_t = _world(150, seed=seed)
        lower, upper = ConformalForecastIntervals(alpha=0.2, mode=mode).calibrate(cal_f, cal_t).intervals(test_f)
        inside = (test_t >= lower) & (test_t <= upper)
        coverage.append(inside.mean())
        joint.append(inside.all(axis=(1, 2)).mean())
    if mode == "step":
        assert np.mean(coverage) >= 0.8 - 0.015
        assert np.mean(joint) < 0.8                                         # whole-window coverage is lower
    else:
        assert np.mean(joint) >= 0.8 - 0.015


def test_step_intervals_widen_with_the_horizon_and_joint_ones_do_not():
    cal_f, cal_t = _world(500, seed=1)
    lower, upper = ConformalForecastIntervals(alpha=0.2, mode="step").calibrate(cal_f, cal_t).intervals(cal_f[:3])
    w = (upper - lower)[0, :, 0]
    assert w[0] < w[1] < w[2]
    lower, upper = ConformalForecastIntervals(alpha=0.2, mode="joint").calibrate(cal_f, cal_t).intervals(cal_f[:3])
    assert np.ptp(upper - lower) == 0


def test_normalized_intervals_follow_the_context_volatility():
    n = 600
    rng = np.random.default_rng(3)
    scale = np.where(rng.random(n) < 0.5, 0.2, 2.0)
    context = rng.normal(size=(n, 10, C)) * scale[:, None, None]
    forecast = np.zeros((n, H, C))
    truth = rng.normal(size=(n, H, C)) * scale[:, None, None]
    model = ConformalForecastIntervals(alpha=0.1, mode="normalized").calibrate(forecast, truth, context=context)
    lower, upper = model.intervals(forecast, context=context)
    wide = (upper - lower)[scale > 1].mean()
    narrow = (upper - lower)[scale < 1].mean()
    assert wide > 5 * narrow
    inside = (truth >= lower) & (truth <= upper)
    assert abs(inside[scale > 1].mean() - inside[scale < 1].mean()) < 0.06   # similar coverage in both regimes
    with pytest.raises(ValueError, match="context"):
        ConformalForecastIntervals(mode="normalized").calibrate(forecast, truth)


def test_aci_keeps_the_long_run_coverage_when_the_errors_grow():
    rng = np.random.default_rng(4)
    cal_f = np.zeros((300, 2, 1))
    cal_t = rng.normal(size=cal_f.shape)
    n = 3000
    scale = np.linspace(1.0, 3.0, n)[:, None, None]
    truth = rng.normal(size=(n, 2, 1)) * scale
    forecast = np.zeros_like(truth)
    adaptive = ConformalForecastIntervals(alpha=0.1, mode="aci", gamma=0.02).calibrate(cal_f, cal_t)
    lower, upper = adaptive.intervals(forecast, truth=truth)
    aci_cover = ((truth >= lower) & (truth <= upper)).mean()
    lower, upper = ConformalForecastIntervals(alpha=0.1, mode="step").calibrate(cal_f, cal_t).intervals(forecast)
    static_cover = ((truth >= lower) & (truth <= upper)).mean()
    assert static_cover < 0.8 and abs(aci_cover - 0.9) < 0.03
    with pytest.raises(ValueError, match="truth"):
        adaptive.intervals(forecast)


def test_method_validation_and_shapes():
    for bad in ({"alpha": 0.0}, {"alpha": 1.0}, {"mode": "other"}, {"gamma": 0.0}, {"scale_floor": 0.0}):
        with pytest.raises(ValueError):
            ConformalForecastIntervals(**bad)
    with pytest.raises(TypeError):
        ConformalForecastIntervals(alpha="0.1")
    with pytest.raises(RuntimeError, match="calibrated"):
        ConformalForecastIntervals().intervals(np.zeros((1, H, C)))
    model = ConformalForecastIntervals()
    with pytest.raises(ValueError, match="shape"):
        model.calibrate(np.zeros((3, H, C)), np.zeros((3, H, C + 1)))
    with pytest.raises(ValueError, match="empty"):
        model.calibrate(np.zeros((0, H, C)), np.zeros((0, H, C)))
    model.calibrate(np.zeros((10, H, C)), np.ones((10, H, C)))
    with pytest.raises(ValueError, match="like the calibration"):
        model.intervals(np.zeros((2, H + 1, C)))


def test_too_few_calibration_windows_give_unbounded_intervals():
    model = ConformalForecastIntervals(alpha=0.05).calibrate(np.zeros((5, H, C)), np.ones((5, H, C)))
    lower, upper = model.intervals(np.zeros((2, H, C)))
    assert np.isinf(upper).all()


def test_gaussian_and_uncorrected_baselines_by_hand():
    forecast = np.zeros((5, 2, 1))
    truth = np.array([1.0, -1.0, 2.0, 0.0, 3.0]).reshape(5, 1, 1).repeat(2, axis=1)
    gaussian = ConformalForecastIntervals(alpha=0.1, mode="gaussian").calibrate(forecast, truth)
    from scipy.stats import norm

    signed = truth[:, 0, 0]
    assert gaussian.bias[0, 0] == pytest.approx(signed.mean())
    assert gaussian.width[0, 0] == pytest.approx(norm.ppf(0.95) * signed.std(ddof=1))
    lower, upper = gaussian.intervals(np.zeros((1, 2, 1)))
    assert (lower + upper)[0, 0, 0] / 2 == pytest.approx(signed.mean())
    plain = ConformalForecastIntervals(alpha=0.2, mode="uncorrected").calibrate(forecast, truth)
    assert plain.width[0, 0] == pytest.approx(np.quantile(np.abs(signed), 0.8))
    conformal = ConformalForecastIntervals(alpha=0.2, mode="step").calibrate(forecast, truth)
    assert plain.width[0, 0] <= conformal.width[0, 0] + 1e-12


def test_gaussian_baseline_ignores_unobserved_targets():
    forecast = np.zeros((6, 1, 1))
    truth = np.array([1.0, np.nan, 2.0, -1.0, np.nan, 0.5]).reshape(6, 1, 1)
    model = ConformalForecastIntervals(alpha=0.1, mode="gaussian").calibrate(forecast, truth)
    observed = truth[np.isfinite(truth)]
    assert model.bias[0, 0] == pytest.approx(observed.mean())
    assert np.isfinite(model.width).all()


def test_aci_does_not_learn_from_unobserved_values():
    cal_f, cal_t = _world(200, seed=1)
    test_f, test_t = _world(60, seed=2)
    model = ConformalForecastIntervals(alpha=0.2, mode="aci", gamma=0.05).calibrate(cal_f, cal_t)
    lower, upper = ConformalForecastIntervals(alpha=0.2, mode="step").calibrate(cal_f, cal_t).intervals(test_f)
    start = (upper - lower) / 2
    nothing = np.full(test_t.shape, np.nan)
    for forecast, truth in ((test_f, nothing), (nothing, test_t)):
        np.testing.assert_allclose(model._aci(forecast, truth), start)
    # with every other window missing, the observed windows get the widths they would get on their own
    gaps = test_t.copy()
    gaps[::2] = np.nan
    np.testing.assert_allclose(model._aci(test_f, gaps)[1::2], model._aci(test_f[1::2], test_t[1::2]))
