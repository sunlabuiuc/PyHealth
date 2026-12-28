import unittest

import numpy as np
import torch

from pyhealth.calib.predictioninterval import ConformalizedSurvivalDistribution
from pyhealth.calib.predictioninterval.survival import (
    _curves,
    _kaplan_meier,
    _percentile_times,
    _sample_beyond,
)
from pyhealth.datasets import create_sample_dataset

GRID = np.linspace(0.05, 40.0, 800)


class Exponential(torch.nn.Module):
    """Predicts an exponential event time with rate ``scale * exp(x)``."""

    def __init__(self, scale=1.0, grid=GRID):
        super().__init__()
        self.scale = scale
        self.register_buffer("time_grid", torch.tensor(grid, dtype=torch.float64))
        self.weight = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return self.weight.device

    def forward(self, x, duration, event, **kwargs):
        rate = self.scale * torch.exp(x.double())  # (batch, 1)
        return {
            "y_prob": torch.exp(-rate * self.time_grid),
            "y_true": torch.stack([duration.reshape(-1), event.reshape(-1)], dim=1),
        }


def simulate(n, seed, censor_rate=0.3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, 0.5, n)
    t = rng.exponential(1.0 / np.exp(x))
    c = rng.exponential(1.0 / censor_rate, n) if censor_rate else np.full(n, np.inf)
    return x, t, np.minimum(t, c), (t <= c).astype(float)


def dataset(x, duration, event):
    samples = [
        {"patient_id": f"p{i}", "x": [float(a)], "duration": [float(d)], "event": [float(e)]}
        for i, (a, d, e) in enumerate(zip(x, duration, event))
    ]
    return create_sample_dataset(
        samples, {"x": "tensor"}, {"duration": "tensor", "event": "tensor"}
    )


def predict(predictor, x, duration, event):
    return predictor(
        x=torch.tensor(x, dtype=torch.float32)[:, None],
        duration=torch.tensor(duration, dtype=torch.float32)[:, None],
        event=torch.tensor(event, dtype=torch.float32)[:, None],
    )


class TestPieces(unittest.TestCase):
    def test_percentile_times_invert_the_curve(self):
        grid = np.array([1.0, 2.0, 3.0, 4.0])
        survival = np.array([[0.75, 0.5, 0.25, 0.25]])
        out = _percentile_times(survival, grid, np.array([0.25, 0.5, 0.75, 0.9]))
        np.testing.assert_allclose(out[0, :3], [1.0, 2.0, 3.0])
        # beyond the curve: the line from the origin through (4, F=0.75)
        self.assertAlmostEqual(out[0, 3], 0.9 * 4.0 / 0.75)

    def test_a_flat_curve_gets_the_end_of_the_grid(self):
        grid = np.array([1.0, 2.0, 4.0])
        levels = np.array([0.25, 0.5, 0.9])
        out = _percentile_times(np.ones((1, 3)), grid, levels)
        np.testing.assert_array_equal(out, np.full((1, 3), 4.0))

    def test_a_flat_curve_leaves_every_other_curve_unchanged(self):
        grid = np.linspace(1.0, 10.0, 10)
        levels = np.array([0.1, 0.5, 0.9])
        rng = np.random.default_rng(0)
        rates = rng.uniform(0.05, 0.6, size=(6, 1))
        survival = np.exp(-rates * grid[None, :])
        alone = _percentile_times(survival, grid, levels)
        mixed = np.concatenate([survival[:3], np.ones((1, 10)), survival[3:]])
        together = _percentile_times(mixed, grid, levels)
        np.testing.assert_array_equal(np.delete(together, 3, axis=0), alone)
        np.testing.assert_array_equal(together[3], np.full(3, grid[-1]))

    def test_a_wrong_grid_is_refused(self):
        with self.assertRaisesRegex(ValueError, "per time_grid"):
            _percentile_times(np.ones((1, 3)), np.array([1.0, 2.0]), np.array([0.5]))

    def test_kaplan_meier_by_hand(self):
        times, survival = _kaplan_meier(np.array([3.0, 1.0, 2.0, 2.0, 4.0]), np.array([1, 1, 1, 0, 0], bool))
        np.testing.assert_array_equal(times, [1, 2, 3, 4])
        np.testing.assert_allclose(survival, [0.8, 0.8 * 0.75, 0.6 * 0.5, 0.3])

    def test_draws_follow_the_conditional_curve(self):
        times, survival = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.8, 0.6, 0.3, 0.3])
        draws = _sample_beyond(np.array([1.5]), times, survival, 200_000, np.random.default_rng(0))[0]
        # S(1.5) = 0.8: P(T=2 | T>1.5) = 0.25, P(T=3) = 0.375, the rest is the tail
        self.assertAlmostEqual((draws == 2).mean(), 0.25, delta=0.01)
        self.assertAlmostEqual((draws == 3).mean(), 0.375, delta=0.01)
        tail = draws[(draws != 2) & (draws != 3)]
        end = 4.0 / 0.7
        self.assertTrue(((tail >= 4.0) & (tail <= end)).all())
        self.assertAlmostEqual(tail.mean(), (4.0 + end) / 2, delta=0.02)
        self.assertFalse((draws == 1).any())
        # censored exactly at an event time: that death is behind this patient
        tied = _sample_beyond(np.array([2.0]), times, survival, 200_000, np.random.default_rng(1))[0]
        self.assertFalse((tied <= 2).any())
        self.assertAlmostEqual((tied == 3).mean(), 0.5, delta=0.01)

    def test_censoring_after_the_curve_ends(self):
        times, survival = np.array([1.0, 2.0]), np.array([0.5, 0.5])
        rng = np.random.default_rng(0)
        late = _sample_beyond(np.array([3.0, 9.0]), times, survival, 100, rng)
        self.assertTrue(((late[0] >= 3.0) & (late[0] <= 4.0)).all())  # end of the line is 4
        np.testing.assert_array_equal(late[1], 9.0)
        dead = _sample_beyond(np.array([5.0]), times, np.array([0.5, 0.0]), 10, rng)
        np.testing.assert_array_equal(dead, 5.0)
        with self.assertRaisesRegex(ValueError, "observed event"):
            _sample_beyond(np.array([1.0]), times, np.array([1.0, 1.0]), 10, rng)

    def test_curves_pass_through_the_quantiles(self):
        grid = np.array([0.5, 1.0, 2.0, 3.0, 10.0])
        out = _curves(np.array([[1.0, 2.0]]), np.array([0.25, 0.5]), grid)[0]
        np.testing.assert_allclose(out, [0.875, 0.75, 0.5, 0.25, 0.0])
        tied = _curves(np.array([[0.0, 0.0, 2.0]]), np.array([0.1, 0.4, 0.6]), np.array([1.0]))[0]
        np.testing.assert_allclose(tied, [0.5])  # from F(0)=0.4 to F(2)=0.6


class TestMethod(unittest.TestCase):
    def test_without_censoring_the_shift_is_the_split_conformal_quantile(self):
        x, t, duration, event = simulate(19, seed=1, censor_rate=0)
        model = Exponential()
        predictor = ConformalizedSurvivalDistribution(model, alpha=0.1, levels=[0.5, 0.7], repeats=7)
        predictor.calibrate(dataset(x, duration, event))
        np.testing.assert_allclose(predictor.levels, [0.1, 0.5, 0.7])
        q = _percentile_times(
            np.exp(-np.exp(x.astype(np.float32).astype(float))[:, None] * GRID), GRID, predictor.levels
        )
        # ranks ceil((1 - tau) * 20) of 19; (1 - 0.7) * 20 is 6.000000000000001 in floats
        for j, rank in enumerate((18, 10, 6)):
            expected = np.sort(q[:, j] - duration.astype(np.float32))[rank - 1]
            self.assertAlmostEqual(predictor.shifts[j], expected, places=4)

    def test_lower_bounds_cover_where_the_model_does_not(self):
        model = Exponential(scale=0.3)  # predicts events far too late
        x, t, duration, event = simulate(1500, seed=2)
        self.assertGreater(1 - event.mean(), 0.15)  # censoring matters here
        predictor = ConformalizedSurvivalDistribution(model, alpha=0.2, repeats=100)
        predictor.calibrate(dataset(x, duration, event), dataset(*_train()))
        x, t, duration, event = simulate(4000, seed=3)
        out = predict(predictor, x, duration, event)
        lower = out["y_lower"].numpy()
        coverage = (t >= lower).mean()
        raw = _percentile_times(
            model(torch.tensor(x)[:, None], torch.tensor(duration), torch.tensor(event))["y_prob"].numpy(),
            GRID, np.array([0.2]),
        )[:, 0]
        self.assertLess((t >= raw).mean(), 0.6)
        self.assertAlmostEqual(coverage, 0.8, delta=0.04)
        quantiles = out["y_quantiles"].numpy()
        self.assertTrue((np.diff(quantiles, axis=1) >= 0).all())
        self.assertTrue((quantiles >= 0).all())
        np.testing.assert_array_equal(lower, quantiles[:, 1])  # levels 0.1, 0.2, ...
        curves = out["y_prob"].numpy()
        self.assertEqual(curves.shape, (4000, GRID.size))
        self.assertTrue((np.diff(curves, axis=1) <= 1e-6).all())
        # the calibrated curve puts the median where half the patients are still alive
        median = quantiles[:, 4]
        self.assertAlmostEqual((t >= median).mean(), 0.5, delta=0.05)
        # the returned curve is the one through the calibrated times, not the model's
        np.testing.assert_allclose(curves, _curves(quantiles, predictor.levels, GRID), atol=1e-6)

    def test_the_kaplan_meier_curve_comes_from_the_training_data_when_given(self):
        x, t, duration, event = simulate(200, seed=4)
        model = Exponential()
        plain = ConformalizedSurvivalDistribution(model, repeats=50)
        plain.calibrate(dataset(x, duration, event))
        late = ConformalizedSurvivalDistribution(model, repeats=50)
        late.calibrate(dataset(x, duration, event), dataset(x, duration * 10, event))
        # later training events push the censored draws out, so scores fall
        self.assertTrue((late.shifts <= plain.shifts).all())
        self.assertLess(late.shifts.sum(), plain.shifts.sum())
        again = ConformalizedSurvivalDistribution(model, repeats=50)
        again.calibrate(dataset(x, duration, event))
        np.testing.assert_array_equal(again.shifts, plain.shifts)

    def test_too_few_patients_give_a_bound_of_zero(self):
        x, t, duration, event = simulate(5, seed=5, censor_rate=0)
        predictor = ConformalizedSurvivalDistribution(Exponential(), alpha=0.05, repeats=3)
        predictor.calibrate(dataset(x, duration, event))
        self.assertEqual(predictor.shifts[0], np.inf)
        out = predict(predictor, x, duration, event)
        np.testing.assert_array_equal(out["y_lower"].numpy(), 0.0)
        self.assertTrue(torch.isfinite(out["y_prob"]).all())

    def test_bad_arguments_and_use(self):
        model = Exponential()
        for kwargs, error in (
            ({"alpha": 0}, ValueError), ({"alpha": True}, TypeError), ({"levels": [0.5, 1.0]}, ValueError),
            ({"repeats": 0}, ValueError), ({"repeats": 1.5}, ValueError), ({"time_grid": [2.0, 1.0]}, ValueError),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                ConformalizedSurvivalDistribution(model, **kwargs)
        predictor = ConformalizedSurvivalDistribution(model)
        with self.assertRaisesRegex(RuntimeError, "calibrated"):
            predict(predictor, np.zeros(1), np.ones(1), np.ones(1))
        with self.assertRaisesRegex(ValueError, "0 or 1"):
            predictor.calibrate(dataset(np.zeros(3), np.ones(3), np.array([0, 1, 2])))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            predictor.calibrate(dataset(np.zeros(3), np.array([1.0, -1.0, 2.0]), np.ones(3)))

    def test_works_with_survival_mdn(self):
        from pyhealth.models import SurvivalMDN

        rng = np.random.default_rng(0)
        samples = [
            {"patient_id": f"p{i}", "features": rng.normal(size=3).tolist(),
             "duration": [float(rng.exponential() + 0.01)], "event": [float(i % 3 > 0)]}
            for i in range(60)
        ]
        data = create_sample_dataset(
            samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"}
        )
        predictor = ConformalizedSurvivalDistribution(SurvivalMDN(data, hidden_dim=8), repeats=20)
        predictor.calibrate(data)
        batch = {k: torch.stack([data[i][k] for i in range(8)]) for k in ("features", "duration", "event")}
        out = predictor(**batch)
        self.assertEqual(tuple(out["y_lower"].shape), (8,))
        self.assertEqual(out["y_prob"].shape[1], predictor.time_grid.size)


def _train():
    x, t, duration, event = simulate(2000, seed=11)
    return x, duration, event


if __name__ == "__main__":
    unittest.main()
