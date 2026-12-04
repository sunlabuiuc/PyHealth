"""Synthetic tests for the fixed-expert SUPPORT2 example's preprocessing/metrics.

Author: Shuxian Xu (NetID: sx30).
Paper: Let the Experts Speak: Improving Survival Prediction & Calibration
via Mixture-of-Experts Heads, https://proceedings.mlr.press/v297/morrill26a.html.
"""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pandas as pd

from examples.support2_experiment import (
    _bin_durations,
    _censoring_kaplan_meier,
    _censoring_probability,
    _evaluation_times,
    _ipcw_equal_mass_ece,
    _score_predictions,
    _survival_from_pmf,
    prepare_split,
)


def _tied_duration_data() -> pd.DataFrame:
    durations = np.tile(np.arange(1, 301), 2)
    return pd.DataFrame(
        {
            "sno": [f"patient-{index}" for index in range(len(durations))],
            "age": np.linspace(20, 90, len(durations)),
            "d.time": durations,
            "death": np.tile([0, 1], 300),
        }
    )


class Support2SurvivalMoEExampleTest(unittest.TestCase):
    def test_time_grid_preserves_requested_bin_count_with_ties(self):
        split = prepare_split(_tied_duration_data(), seed=11, num_time_bins=100)
        self.assertEqual(len(split.time_grid), 100)
        self.assertTrue(np.all(np.diff(split.time_grid) > 0))

    def test_censored_time_on_grid_point_maps_to_next_bin(self):
        bins = _bin_durations(
            np.array([20.0, 20.0, 15.0, 35.0]),
            np.array([1, 0, 0, 0]),
            np.array([10.0, 20.0, 30.0]),
        )
        np.testing.assert_array_equal(bins, [1, 2, 1, 2])

    def test_ece_times_do_not_depend_on_time_grid(self):
        data = _tied_duration_data()
        coarse = _evaluation_times(prepare_split(data, seed=11, num_time_bins=25))
        fine = _evaluation_times(prepare_split(data, seed=11, num_time_bins=200))
        np.testing.assert_array_equal(coarse[1], fine[1])

    def test_survival_conversion_at_and_between_bin_boundaries(self):
        survival = _survival_from_pmf(
            np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]]),
            np.array([10.0, 20.0, 30.0]),
            np.array([0.0, 10.0, 15.0, 20.0, 30.0, 40.0]),
        )
        np.testing.assert_allclose(
            survival,
            [[1.0, 0.8, 0.8, 0.5, 0.0, 0.0],
             [1.0, 0.4, 0.4, 0.1, 0.0, 0.0]],
        )

    def test_censoring_kaplan_meier_handles_ties_and_left_limits(self):
        times, survival = _censoring_kaplan_meier(
            np.array([3.0, 1.0, 2.0, 2.0]),
            np.array([False, True, False, True]),
        )
        np.testing.assert_array_equal(times, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(survival, [1.0, 2 / 3, 0.0])
        query = np.array([0.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(
            _censoring_probability(times, survival, query, left_limit=True),
            [1.0, 1.0, 2 / 3, 1e-6],
        )
        np.testing.assert_allclose(
            _censoring_probability(times, survival, query, left_limit=False),
            [1.0, 2 / 3, 1e-6, 1e-6],
        )

    def test_ipcw_ece_matches_hand_calculated_weighted_outcome(self):
        # At t=2 the event gets weight 1, the survivor gets weight 1.5,
        # and the patient censored at t=1 is excluded: outcome rate = 0.6.
        ece = _ipcw_equal_mass_ece(
            durations_train=np.array([1.0, 2.0, 3.0, 4.0]),
            events_train=np.array([True, False, True, False]),
            durations_test=np.array([1.0, 3.0, 1.0]),
            events_test=np.array([True, True, False]),
            prediction_times=np.array([2.0]),
            predicted_survival=np.full((3, 1), 0.5),
            num_groups=1,
        )
        self.assertAlmostEqual(ece, 0.1)

    def test_ipcw_ece_is_zero_for_perfect_uncensored_predictions(self):
        durations = np.array([1.0, 3.0, 4.0])
        events = np.ones(3, dtype=bool)
        ece = _ipcw_equal_mass_ece(
            durations, events, durations, events,
            np.array([2.0]), np.array([[0.0], [1.0], [1.0]]),
        )
        self.assertEqual(ece, 0.0)

    def test_uncensored_ipcw_weights_and_equal_mass_ece_by_hand(self):
        durations = np.array([1.0, 3.0, 4.0, 2.0])
        events = np.ones(4, dtype=bool)
        times, survival = _censoring_kaplan_meier(durations, events)
        np.testing.assert_array_equal(survival, np.ones(4))
        for left_limit in (True, False):
            np.testing.assert_array_equal(
                _censoring_probability(
                    times, survival, np.array([0.0, 1.0, 1.5, 2.5, 5.0]),
                    left_limit=left_limit,
                ),
                np.ones(5),
            )
        ece = _ipcw_equal_mass_ece(
            durations, events, durations, events,
            np.array([1.5, 2.5]),
            np.array([[0.2, 0.1], [0.8, 0.6], [0.6, 0.4], [0.4, 0.2]]),
            num_groups=2,
        )
        # With weights 1, sorted pairs at t=1.5 have predicted means 0.3/0.7
        # and observed means 0.5/1. At t=2.5 the means are 0.15/0.5 and 0/1.
        self.assertAlmostEqual(ece, (0.2 + 0.3 + 0.15 + 0.5) / 4)

    @unittest.skipUnless(find_spec("sksurv"), "requires example scikit-survival")
    def test_score_predictions_uncensored_c_index_brier_and_ece_by_hand(self):
        split = SimpleNamespace(
            duration_train=np.array([1.0, 2.0, 3.0, 5.0]),
            event_train=np.ones(4, dtype=bool),
            duration_test=np.array([1.0, 2.0, 4.0]),
            event_test=np.ones(3, dtype=bool),
        )
        scores = _score_predictions(
            split,
            risk=np.array([3.0, 1.0, 2.0]),
            predicted_survival=np.array([
                [0.4, 0.3, 0.2, 0.15, 0.1],
                [0.8, 0.7, 0.4, 0.3, 0.2],
                [0.95, 0.9, 0.8, 0.7, 0.6],
            ]),
            all_times=np.array([1.25, 1.5, 2.5, 3.0, 3.5]),
            brier_times=np.array([1.5, 2.5, 3.5]),
            ece_times=np.array([1.25, 3.0]),
        )
        # Two of the three patient pairs are concordant; report percent.
        self.assertAlmostEqual(scores["c_index"], 100 * 2 / 3)
        # Uncensored Brier scores are mean squared errors against I(T > t).
        self.assertAlmostEqual(scores["brier_25"], (0.3**2 + 0.3**2 + 0.1**2) / 3)
        self.assertAlmostEqual(scores["brier_50"], (0.2**2 + 0.4**2 + 0.2**2) / 3)
        self.assertAlmostEqual(scores["brier_75"], (0.1**2 + 0.2**2 + 0.4**2) / 3)
        # Each patient is its own ECE group; use only the two ECE columns.
        self.assertAlmostEqual(scores["ece"], (0.4 + 0.2 + 0.05 + 0.15 + 0.3 + 0.3) / 6)

    @unittest.skipUnless(find_spec("sksurv"), "requires example scikit-survival")
    def test_score_predictions_censored_brier_and_ece_by_hand(self):
        split = SimpleNamespace(
            duration_train=np.array([1.0, 2.0, 3.0, 5.0]),
            event_train=np.array([True, False, True, True]),
            duration_test=np.array([1.0, 1.5, 4.0]),
            event_test=np.array([True, False, True]),
        )
        horizons = np.array([2.5, 3.0, 3.5])
        scores = _score_predictions(
            split,
            risk=np.array([3.0, 2.0, 1.0]),
            predicted_survival=np.array([
                [0.3, 0.2, 0.1], [0.6, 0.5, 0.4], [0.9, 0.8, 0.7],
            ]),
            all_times=horizons, brier_times=horizons, ece_times=horizons,
        )
        # Training G(t)=2/3 at all horizons. Test weights are 1 for the
        # event at t=1, 0 for censoring at t=1.5, and 1.5 for the survivor.
        # Brier averages over all three patients, including the zero weight.
        self.assertAlmostEqual(scores["c_index"], 100.0)
        self.assertAlmostEqual(scores["brier_25"], (0.3**2 + 1.5 * 0.1**2) / 3)
        self.assertAlmostEqual(scores["brier_50"], (0.2**2 + 1.5 * 0.2**2) / 3)
        self.assertAlmostEqual(scores["brier_75"], (0.1**2 + 1.5 * 0.3**2) / 3)
        self.assertAlmostEqual(scores["ece"], (0.3 + 0.1 + 0.2 + 0.2 + 0.1 + 0.3) / 6)

    def test_ipcw_ece_rejects_horizon_without_observable_outcomes(self):
        with self.assertRaisesRegex(ValueError, "could not be estimated"):
            _ipcw_equal_mass_ece(
                np.array([1.0, 3.0]), np.array([True, True]),
                np.array([1.0]), np.array([False]),
                np.array([2.0]), np.array([[0.5]]),
            )


if __name__ == "__main__":
    unittest.main()
