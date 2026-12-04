"""Synthetic tests for the fixed-expert SUPPORT2 example's preprocessing/metrics.

Author: Shuxian Xu (NetID: sx30).
Paper: Let the Experts Speak: Improving Survival Prediction & Calibration
via Mixture-of-Experts Heads, https://proceedings.mlr.press/v297/morrill26a.html.
"""

import unittest

import numpy as np
import pandas as pd

from examples.support2_experiment import (
    _bin_durations,
    _censoring_kaplan_meier,
    _censoring_probability,
    _evaluation_times,
    _ipcw_equal_mass_ece,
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

    def test_ipcw_ece_rejects_horizon_without_observable_outcomes(self):
        with self.assertRaisesRegex(ValueError, "could not be estimated"):
            _ipcw_equal_mass_ece(
                np.array([1.0, 3.0]), np.array([True, True]),
                np.array([1.0]), np.array([False]),
                np.array([2.0]), np.array([[0.5]]),
            )


if __name__ == "__main__":
    unittest.main()
