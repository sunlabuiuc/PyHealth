import unittest

from pyhealth.tasks.nutrisight import rolling_targets


class RollingTargetsTest(unittest.TestCase):
    def test_prediction_schedule_and_strict_threshold(self):
        targets = rolling_targets(
            {3: 699, 4: 700, 5: 701, 6: 0, 7: 600},
            1000,
            last_complete_day=7,
            observed_bins=36,
        )
        self.assertEqual(len(targets), 36)
        self.assertEqual(
            sum(target is not None for row in targets for target in row), 120
        )
        for index, expected in {
            0: (1, 0, 0, 1, 1),
            11: (1, 0, 0, 1, 1),
            12: (None, 0, 0, 1, 1),
            18: (None, None, 0, 1, 1),
            24: (None, None, None, 1, 1),
            30: (None, None, None, None, 1),
            35: (None, None, None, None, 1),
        }.items():
            with self.subTest(index=index):
                self.assertEqual(targets[index], expected)

    def test_missing_outcome_and_censoring(self):
        targets = rolling_targets(
            {3: 0, 5: 500, 6: 400},
            1000,
            last_complete_day=4,
            observed_bins=13,
        )
        self.assertEqual(targets[0], (1, None, None, None, None))
        self.assertEqual(targets[12], (None,) * 5)

    def test_padding_masks_otherwise_valid_targets(self):
        targets = rolling_targets(
            {7: 500}, 1000, last_complete_day=7, observed_bins=35
        )
        self.assertEqual(targets[34], (None, None, None, None, 1))
        self.assertEqual(targets[35], (None,) * 5)

    def test_rejects_invalid_energy_values(self):
        with self.assertRaises(ValueError):
            rolling_targets({}, 0, last_complete_day=7, observed_bins=36)
        with self.assertRaises(ValueError):
            rolling_targets(
                {3: float("nan")}, 1000, last_complete_day=7, observed_bins=36
            )
