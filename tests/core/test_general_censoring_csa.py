"""GeneralCensoringCSA: naive, focused and fused calibration for general right-censored data."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.calib.predictioninterval import GeneralCensoringCSA
from pyhealth.calib.predictioninterval.general_censoring import (
    _fit_selection,
    _last_level,
    _miscoverage_rates,
)
from pyhealth.calib.predictioninterval.survival import _percentile_times
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import SurvivalMDN
from tests.core.test_conformalized_survival import GRID, Exponential, dataset, predict


def simulate(n, seed, dependent=False):
    """Exponential event times; the censoring rate depends on the feature when ``dependent``."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, 0.5, n)
    t = rng.exponential(1.0 / np.exp(x))
    rate = 0.3 * np.exp(-3 * x) if dependent else 0.3
    c = rng.exponential(1.0 / rate, n)
    return x, t, np.minimum(t, c), (t <= c).astype(float)


def run(calibration, scale=1.0, dependent=False, alpha=0.2, **kwargs):
    x, _, duration, event = simulate(3000, 1, dependent)
    train_x, _, train_duration, train_event = simulate(3000, 3, dependent)
    predictor = GeneralCensoringCSA(
        Exponential(scale), alpha=alpha, calibration=calibration, grid_points=50,
        selection_levels=8, **kwargs,
    )
    predictor.calibrate(dataset(x, duration, event), dataset(train_x, train_duration, train_event))
    x, t, duration, event = simulate(4000, 2, dependent)
    lower = predict(predictor, x, duration, event)["y_lower"].numpy()
    return predictor, (t >= lower).mean(), lower


class TestCoverage(unittest.TestCase):
    def test_every_calibration_covers_whether_or_not_the_model_is_right(self):
        # Theorem A.1 / 3.1: coverage of at least 1 - alpha up to a small finite-sample slack
        for calibration in ("naive", "focused", "fused"):
            for scale, label in ((1.0, "accurate model"), (0.3, "events predicted far too late")):
                for dependent in (False, True):
                    with self.subTest(calibration=calibration, model=label, dependent_censoring=dependent):
                        _, covered, lower = run(calibration, scale, dependent)
                        self.assertGreaterEqual(covered, 0.8 - 0.04)
                        self.assertGreater(np.median(lower), 0.0)

    def test_calibration_moves_a_wrong_bound(self):
        x, t, _, _ = simulate(4000, 2)
        raw = -np.log(0.8) / (0.3 * np.exp(x))      # the wrong model's own 0.2-quantile
        self.assertLess((t >= raw).mean(), 0.6)
        for calibration in ("naive", "focused", "fused"):
            with self.subTest(calibration=calibration):
                _, covered, lower = run(calibration, 0.3)
                self.assertLess(np.median(lower), 0.6 * np.median(raw))

    def test_fused_is_less_conservative_than_naive_when_censoring_depends_on_the_features(self):
        _, naive_cover, naive = run("naive", dependent=True)
        _, fused_cover, fused = run("fused", dependent=True)
        self.assertGreaterEqual(np.median(fused), 0.95 * np.median(naive))
        self.assertLessEqual(fused_cover, naive_cover + 0.01)


class TestBehaviour(unittest.TestCase):
    def test_the_bound_is_the_models_own_quantile_at_the_chosen_level(self):
        predictor, _, lower = run("fused")
        x, _, duration, event = simulate(50, 9)
        out = predict(predictor, x, duration, event)
        survival = out["y_prob"].numpy()
        expected = _percentile_times(survival, GRID, np.array([predictor.level]))[:, 0]
        np.testing.assert_allclose(out["y_lower"].numpy(), np.clip(expected, 0, None))

    def test_classifier_calibrations_need_the_training_data(self):
        x, _, duration, event = simulate(500, 1)
        for calibration in ("focused", "fused"):
            with self.subTest(calibration=calibration):
                predictor = GeneralCensoringCSA(Exponential(), calibration=calibration, grid_points=20)
                with self.assertRaisesRegex(ValueError, "train_dataset"):
                    predictor.calibrate(dataset(x, duration, event))
        naive = GeneralCensoringCSA(Exponential(), calibration="naive", grid_points=20)
        naive.calibrate(dataset(x, duration, event))     # needs no classifier
        self.assertTrue(naive.calibrated)

    def test_must_be_calibrated_before_use(self):
        predictor = GeneralCensoringCSA(Exponential())
        x, _, duration, event = simulate(5, 1)
        with self.assertRaisesRegex(RuntimeError, "calibrated"):
            predict(predictor, x, duration, event)

    def test_seeded(self):
        levels = []
        for seed in (0, 0, 1):
            predictor, _, _ = run("fused", dependent=True, random_state=seed)
            levels.append(predictor.level)
        self.assertEqual(levels[0], levels[1])

    def test_rejects_bad_arguments(self):
        for kwargs in ({"alpha": 0.0}, {"alpha": 1.0}, {"alpha": "0.1"}, {"calibration": "other"},
                       {"grid_points": 1}, {"selection_levels": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    GeneralCensoringCSA(Exponential(), **kwargs)

    def test_works_with_survival_mdn_and_a_debug_read(self):
        rng = np.random.default_rng(0)
        samples = [
            {"patient_id": f"p{i}", "features": rng.normal(size=3).tolist(),
             "duration": [float(rng.exponential() + 0.01)], "event": [float(i % 3 > 0)]}
            for i in range(60)
        ]
        data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"})
        batch = {k: torch.stack([data[i][k] for i in range(8)]) for k in ("features", "duration", "event")}
        model = SurvivalMDN(data, hidden_dim=8)
        for calibration in ("naive", "focused", "fused"):
            for debug in (False, True):
                with self.subTest(calibration=calibration, debug=debug):
                    predictor = GeneralCensoringCSA(model, calibration=calibration, grid_points=20, selection_levels=4, debug=debug)
                    predictor.calibrate(data, data)
                    self.assertEqual(tuple(predictor(**batch)["y_lower"].shape), (8,))

    def test_a_model_without_a_time_grid_needs_one(self):
        class Bare(torch.nn.Module):
            device = torch.device("cpu")
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

        with self.assertRaisesRegex(ValueError, "time grid"):
            GeneralCensoringCSA(Bare())


class TestPieces(unittest.TestCase):
    BOUNDS = np.array([[1.0, 3.0], [2.0, 4.0], [5.0, 6.0]])
    DURATIONS = np.array([2.0, 3.0, 7.0])

    def test_naive_rates_by_hand(self):
        # time < bound: row 0 misses level 1 only, row 1 misses level 1 only, row 2 neither
        rate = _miscoverage_rates(self.BOUNDS, self.DURATIONS, np.ones((3, 1), bool), np.ones((3, 1)))
        np.testing.assert_allclose(rate, [0.0, 2 / 3])

    def test_weighted_selection_by_hand(self):
        selected = np.array([[True], [True], [False]])
        weights = np.array([[1.0], [3.0], [100.0]])           # the unselected row never counts
        rate = _miscoverage_rates(self.BOUNDS, self.DURATIONS, selected, weights)
        np.testing.assert_allclose(rate, [0.0, 1.0])

    def test_a_level_nobody_is_selected_for_has_no_evidence(self):
        selected = np.array([[False, True], [False, True], [False, False]])
        rate = _miscoverage_rates(self.BOUNDS, self.DURATIONS, selected, np.ones((3, 1)))
        np.testing.assert_allclose(rate, [1.0, 1.0])

    def test_fused_reduces_to_focused_and_to_naive(self):
        events = np.array([True, False, True])
        weights = np.array([[2.0], [5.0], [3.0]])
        focused = _miscoverage_rates(self.BOUNDS, self.DURATIONS, events[:, None], weights)
        nothing_selected_by_s = _miscoverage_rates(
            self.BOUNDS, self.DURATIONS, np.zeros((3, 2), bool) | events[:, None], np.where(np.zeros((3, 2), bool), 1.0, weights)
        )
        np.testing.assert_allclose(focused, nothing_selected_by_s)               # s = 0 everywhere
        everything_selected = _miscoverage_rates(
            self.BOUNDS, self.DURATIONS, np.ones((3, 2), bool) | events[:, None], np.where(np.ones((3, 2), bool), 1.0, weights)
        )
        naive = _miscoverage_rates(self.BOUNDS, self.DURATIONS, np.ones((3, 1), bool), np.ones((3, 1)))
        np.testing.assert_allclose(everything_selected, naive)                   # s = 1 everywhere

    def test_the_level_is_the_last_one_under_a_running_maximum(self):
        rate = np.array([0.0, 0.1, 0.05, 0.3, 0.1])
        self.assertEqual(_last_level(rate, 0.1), 2)      # 0.3 stops the search, later dips do not count
        self.assertEqual(_last_level(rate, 0.0), 0)
        self.assertEqual(_last_level(rate, 0.5), 4)
        self.assertEqual(_last_level(np.array([0.9, 0.9]), 0.1), 0)

class TestSelection(unittest.TestCase):
    """Which censored patients the fused calibration takes in (the paper's s_tau)."""

    def test_a_censored_patient_is_taken_when_their_chance_is_the_lower_one(self):
        class Stub:  # rows are (feature, e, level); e raises the chance for a positive feature and lowers it otherwise
            def predict_proba(self, rows):
                chance = np.where(rows[:, 0] > 0, 0.2 + 0.5 * rows[:, 1], 0.7 - 0.5 * rows[:, 1])
                return np.column_stack([1 - chance, chance])

        levels = np.array([0.1, 0.2, 0.3])
        with patch("pyhealth.calib.predictioninterval.general_censoring._classifier", return_value=Stub()):
            selection = _fit_selection(np.ones((4, 1)), np.ones(4, bool), np.ones(4), np.ones((4, 3)), levels, 3, 0)
        flag = selection(np.array([[1.0], [-1.0]]), levels)
        np.testing.assert_array_equal(flag, [[True] * 3, [False] * 3])

    def test_the_fused_path_is_focused_with_nobody_selected_and_naive_with_everybody(self):
        def level(calibration, take=None):
            if take is None:
                return run(calibration, 0.3, dependent=True)[0].level
            chosen = lambda new, grid: np.full((len(new), len(grid)), take)
            with patch("pyhealth.calib.predictioninterval.general_censoring._fit_selection", return_value=chosen):
                return run(calibration, 0.3, dependent=True)[0].level

        self.assertEqual(level("fused", take=False), level("focused"))
        self.assertEqual(level("fused", take=True), level("naive"))


if __name__ == "__main__":
    unittest.main()
