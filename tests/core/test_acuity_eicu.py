"""Tests of the eICU acuity task's therapy periods, on synthetic records."""

import unittest

from pyhealth.tasks.acuity_eicu import (
    VASOPRESSOR_GAP_MINUTES,
    observation_periods,
    state_periods,
)


class TestObservationPeriods(unittest.TestCase):
    def test_a_day_without_records_splits_the_period(self):
        gap = VASOPRESSOR_GAP_MINUTES
        self.assertEqual(observation_periods([0, gap - 1], gap), [(0, gap - 1)])
        self.assertEqual(observation_periods([0, gap], gap), [(0, 0), (gap, gap)])

    def test_order_and_empty(self):
        self.assertEqual(observation_periods([30, 10, 20], 60), [(10, 30)])
        self.assertEqual(observation_periods([], 60), [])


class TestStatePeriods(unittest.TestCase):
    def test_ends_at_the_next_off_observation(self):
        observations = [(90, False), (0, True), (60, True), (120, False)]
        self.assertEqual(state_periods(observations), [(0, 90)])

    def test_open_period_ends_at_the_last_observation(self):
        self.assertEqual(state_periods([(0, False), (5, True), (50, True)]), [(5, 50)])

    def test_on_wins_at_the_same_time(self):
        for pair in ([(0, True), (0, False)], [(0, False), (0, True)]):
            self.assertEqual(state_periods([*pair, (10, False)]), [(0, 10)])

    def test_never_on(self):
        self.assertEqual(state_periods([(0, False)]), [])


if __name__ == "__main__":
    unittest.main()
