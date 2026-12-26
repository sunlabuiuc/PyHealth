import unittest

import numpy as np
import torch

from pyhealth.calib.predictioninterval import DRCOSARC
from pyhealth.calib.predictioninterval.drcosarc import (
    _adaptive_level,
    _impute_censoring,
    _probability_beyond,
    _weighted_shift,
)
from pyhealth.datasets import create_sample_dataset
from tests.core.test_conformalized_survival import Exponential, dataset, predict


class Censoring(Exponential):
    """Censoring time with a constant rate, whatever the features."""

    def forward(self, x, duration, event, **kwargs):
        out = super().forward(x, duration, event)
        out["y_prob"] = torch.exp(-self.scale * self.time_grid).expand(len(x), -1)
        return out


def simulate(n, seed, censor_rate=0.3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, 0.5, n)
    t = rng.exponential(1.0 / np.exp(x))
    c = rng.exponential(1.0 / censor_rate, n)
    return x, t, np.minimum(t, c), (t <= c).astype(float)


def coverage(survival_scale, censoring_scale, cutoff, alpha=0.2, **kwargs):
    x, _, duration, event = simulate(3000, seed=1)
    predictor = DRCOSARC(
        Exponential(survival_scale), Censoring(censoring_scale), alpha=alpha,
        cutoff=cutoff, **kwargs,
    )
    predictor.calibrate(dataset(x, duration, event))
    x, t, duration, event = simulate(4000, seed=2)
    lower = predict(predictor, x, duration, event)["y_lower"].numpy()
    return (t >= lower).mean(), lower


class TestDoubleRobustness(unittest.TestCase):
    def test_either_accurate_model_gives_coverage(self):
        for cutoff in ("adaptive", "fixed"):
            with self.subTest(cutoff=cutoff, case="both right"):
                covered, lower = coverage(1.0, 0.3, cutoff)
                self.assertGreaterEqual(covered, 0.78)
                self.assertGreater(np.median(lower), 0.05)  # not trivially zero
            with self.subTest(cutoff=cutoff, case="survival model wrong"):
                # predicts events about three times too late
                covered, _ = coverage(0.3, 0.3, cutoff)
                self.assertGreaterEqual(covered, 0.76)
            with self.subTest(cutoff=cutoff, case="censoring model wrong"):
                covered, _ = coverage(1.0, 2.0, cutoff)
                self.assertGreaterEqual(covered, 0.78)

    def test_calibration_moves_a_wrong_bound(self):
        x, t, duration, event = simulate(4000, seed=2)
        raw = -np.log(0.8) / (0.3 * np.exp(x))  # the wrong model's own 0.2-quantile
        self.assertLess((t >= raw).mean(), 0.6)
        for cutoff in ("adaptive", "fixed"):
            with self.subTest(cutoff=cutoff):
                covered, lower = coverage(0.3, 0.3, cutoff)
                self.assertLess(np.median(lower), 0.6 * np.median(raw))
                self.assertLess(covered, 0.92)

    def test_the_bound_never_exceeds_the_models_own_quantile(self):
        x, t, duration, event = simulate(500, seed=3)
        for cutoff in ("adaptive", "fixed"):
            # a pessimistic model: calibration alone would raise its bounds
            predictor = DRCOSARC(Exponential(4.0), Censoring(0.3), alpha=0.2, cutoff=cutoff)
            predictor.calibrate(dataset(x, duration, event))
            lower = predict(predictor, x, duration, event)["y_lower"].numpy()
            own = -np.log(0.8) / (4.0 * np.exp(x.astype(np.float32).astype(float)))
            self.assertTrue((lower <= own + 1e-3).all(), cutoff)
            self.assertTrue((lower >= 0).all())
        self.assertGreater(predictor.cutoff_time, 0)

    def test_default_cutoff_is_the_median_censoring_time(self):
        x, t, duration, event = simulate(400, seed=4)
        predictor = DRCOSARC(Exponential(), Censoring(0.3), cutoff="fixed")
        predictor.calibrate(dataset(x, duration, event))
        durations = duration.astype(np.float32).astype(float)
        self.assertAlmostEqual(predictor.cutoff_time, np.median(durations[event == 0]), places=5)
        predictor.calibrate(dataset(x, duration, event), dataset(x, duration * 2, event))
        self.assertAlmostEqual(predictor.cutoff_time, 2 * np.median(durations[event == 0]), places=4)
        given = DRCOSARC(Exponential(), Censoring(0.3), cutoff="fixed", c0=0.7)
        given.calibrate(dataset(x, duration, event))
        self.assertEqual(given.cutoff_time, 0.7)
        self.assertLessEqual(float(predict(given, x, duration, event)["y_lower"].max()), 0.7)
        with self.assertRaisesRegex(ValueError, "pass c0"):
            predictor.calibrate(dataset(x, duration, np.ones_like(event)))

    def test_fixed_cutoff_scores_and_weights_by_hand(self):
        x, t, duration, event = simulate(60, seed=6)
        x32 = x.astype(np.float32).astype(float)
        d32 = duration.astype(np.float32).astype(float)
        # never censored by its model: every event is followed for ever
        predictor = DRCOSARC(Exponential(), Censoring(0.0), alpha=0.2, cutoff="fixed", c0=0.7)
        predictor.calibrate(dataset(x, duration, event))
        keep = (event == 1) | (d32 >= 0.7)
        own = -np.log(0.8) / np.exp(x32)
        np.testing.assert_allclose(
            np.sort(predictor._scores), np.sort((own - np.minimum(d32, 0.7))[keep]), atol=1e-3
        )
        np.testing.assert_allclose(predictor._weights, 1.0)

        class ByFeature(Censoring):
            def forward(self, x, duration, event, **kwargs):
                out = Exponential.forward(self, x, duration, event)
                return out  # censoring rate scale * exp(x)

        weighted = DRCOSARC(Exponential(), ByFeature(0.5), alpha=0.2, cutoff="fixed", c0=0.7)
        weighted.calibrate(dataset(x, duration, event))
        weights = np.exp(0.5 * np.exp(x32) * 0.7)  # 1 / P(C >= c0 | x)
        self.assertEqual(len(weighted._weights), len(weighted._scores))
        for value in weighted._weights:
            self.assertLess(np.abs(weights / value - 1).min(), 1e-3)

    def test_a_low_cutoff_caps_the_bound(self):
        x, t, duration, event = simulate(500, seed=7)
        predictor = DRCOSARC(Exponential(), Censoring(0.3), alpha=0.1, cutoff="fixed", c0=0.05)
        predictor.calibrate(dataset(x, duration, event))
        lower = predict(predictor, x, duration, event)["y_lower"].numpy()
        self.assertLessEqual(lower.max(), 0.05)
        self.assertTrue((lower == 0.05).any())

    def test_seeded(self):
        x, t, duration, event = simulate(200, seed=5)
        bounds = []
        for seed in (0, 0, 1):
            predictor = DRCOSARC(Exponential(), Censoring(0.3), cutoff="fixed", c0=1.0, random_state=seed)
            predictor.calibrate(dataset(x, duration, event))
            bounds.append((len(predictor._scores), predictor._scores.sum()))
        self.assertEqual(bounds[0], bounds[1])
        self.assertNotEqual(bounds[0], bounds[2])


class TestPieces(unittest.TestCase):
    def test_probability_of_follow_up(self):
        grid = np.array([1.0, 2.0])
        out = _probability_beyond(np.array([[0.5, 0.0]]), grid, np.array([[0.0, 0.5, 1.5, 9.0]]))
        np.testing.assert_allclose(out[0], [1.0, 0.75, 0.25, 1e-6])

    def test_imputed_censoring_times_follow_the_conditional_curve(self):
        grid = np.linspace(0.01, 30, 3000)
        n = 4000
        curves = np.tile(np.exp(-0.5 * grid), (n, 1))
        durations = np.full(n, 2.0)
        events = np.arange(n) % 2 == 0
        out = _impute_censoring(curves, grid, durations, events, np.random.default_rng(0))
        np.testing.assert_array_equal(out[~events], 2.0)  # censored: observed
        extra = out[events] - 2.0
        self.assertTrue((extra >= 0).all())
        self.assertAlmostEqual(extra.mean(), 2.0, delta=0.1)  # memoryless: Exp(0.5)
        self.assertAlmostEqual(np.median(extra), np.log(2) / 0.5, delta=0.1)

    def test_imputation_past_the_grid(self):
        grid = np.array([1.0, 2.0])
        rng = np.random.default_rng(0)
        curves = np.array([[1.0, 1.0]] * 3 + [[0.9, 0.8]] * 2000)
        out = _impute_censoring(curves, grid, np.full(2003, 0.5), np.ones(2003, bool), rng)
        self.assertTrue(np.isinf(out[:3]).all())
        far = out[3:][out[3:] > 2.0]
        # S(0.5) = 0.95, so past the grid with probability 0.8 / 0.95
        self.assertAlmostEqual(len(far) / 2000, 0.8 / 0.95, delta=0.03)
        self.assertTrue((far >= 2.0).all())
        self.assertLessEqual(far.max(), 1.0 * 2.0 / 0.2 + 1e-9)

    def test_adaptive_level_by_hand(self):
        bounds = np.array([[0.0, 1.0, 2.0, 3.0]] * 4)
        durations = np.array([0.5, 5.0, 1.0, 2.5])
        censor = np.array([9.0, 9.0, 1.5, 9.0])
        ones = np.ones_like(bounds)
        # rates per level: 0, 1/4, 1/3, 2/3. The third patient (event at 1.0, censoring
        # at 1.5) is not followed to 2, so is not counted as missed there.
        for alpha, column in ((0.7, 3), (0.5, 2), (1 / 3, 2), (0.3, 1), (0.1, 0)):
            with self.subTest(alpha=alpha):
                self.assertEqual(_adaptive_level(bounds, durations, censor, ones, alpha), column)
        weights = ones.copy()
        weights[0] = 3.0  # the missed patient counts three times: 1/2 at level 1
        self.assertEqual(_adaptive_level(bounds, durations, censor, weights, 0.4), 0)
        # nobody followed up to the second level: stop before it
        self.assertEqual(
            _adaptive_level(bounds, durations, np.full(4, 0.5), ones, 0.5), 0
        )
        # a later dip below alpha does not count once the rate has exceeded it
        dip = np.array([[0.0, 1.0, 2.0]] * 2)
        self.assertEqual(
            _adaptive_level(dip, np.array([0.5, 9.0]), np.array([1.5, 9.0]), np.ones_like(dip), 0.4), 0
        )

    def test_weighted_quantile_by_hand(self):
        scores = np.array([3.0, 1.0, 2.0])
        weights = np.array([1.0, 1.0, 2.0])  # sorted: 1 (w1), 2 (w2), 3 (w1)
        out = _weighted_shift(scores, weights, np.array([1.0, 0.0, 100.0]), 0.4)
        # need 0.6 * 5 = 3 -> score 2; 0.6 * 4 = 2.4 -> 2; far more than 4 -> infinity
        np.testing.assert_array_equal(out, [2.0, 2.0, np.inf])
        np.testing.assert_array_equal(_weighted_shift(scores, weights, np.array([1.0]), 0.2), [3.0])
        np.testing.assert_array_equal(_weighted_shift(np.empty(0), np.empty(0), np.array([1.0]), 0.2), [np.inf])
        # nine equal weights: (1 - 0.7) * 10 is 3.0000000000000004 in floats; the 3rd score
        np.testing.assert_array_equal(
            _weighted_shift(np.arange(9.0), np.ones(9), np.array([1.0]), 0.7), [2.0]
        )

    def test_bad_arguments(self):
        survival, censoring = Exponential(), Censoring(0.3)
        for kwargs, error in (
            ({"alpha": 1.0}, ValueError), ({"alpha": True}, TypeError), ({"cutoff": "none"}, ValueError),
            ({"c0": 0}, ValueError), ({"grid_points": 1}, ValueError), ({"time_grid": [2.0, 1.0]}, ValueError),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                DRCOSARC(survival, censoring, **kwargs)
        with self.assertRaisesRegex(RuntimeError, "calibrated"):
            predict(DRCOSARC(survival, censoring), np.zeros(1), np.ones(1), np.ones(1))

    def test_works_with_survival_mdn(self):
        from pyhealth.models import SurvivalMDN

        rng = np.random.default_rng(0)
        samples = [
            {"patient_id": f"p{i}", "features": rng.normal(size=3).tolist(),
             "duration": [float(rng.exponential() + 0.01)], "event": [float(i % 3 > 0)]}
            for i in range(40)
        ]
        data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        for cutoff in ("adaptive", "fixed"):
            predictor = DRCOSARC(
                SurvivalMDN(data, hidden_dim=8), SurvivalMDN(data, hidden_dim=8), cutoff=cutoff, grid_points=50
            )
            predictor.calibrate(data)
            batch = {k: torch.stack([data[i][k] for i in range(8)]) for k in ("features", "duration", "event")}
            self.assertEqual(tuple(predictor(**batch)["y_lower"].shape), (8,))


if __name__ == "__main__":
    unittest.main()
