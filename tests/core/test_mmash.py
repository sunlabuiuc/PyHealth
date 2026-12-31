import unittest

import pandas as pd

from pyhealth.datasets.mmash import build_timestamps


class TestMMASHTimestamps(unittest.TestCase):
    def test_negative_day_is_second_day(self):
        result = build_timestamps(
            pd.Series([1, -29]), pd.Series(["23:59:59", "00:00:00"])
        )
        self.assertEqual(result[0], pd.Timestamp("2000-01-01 23:59:59"))
        self.assertEqual(result[1], pd.Timestamp("2000-01-02 00:00:00"))

    def test_unknown_day_raises(self):
        with self.assertRaises(ValueError):
            build_timestamps(pd.Series([5]), pd.Series(["10:00:00"]))


if __name__ == "__main__":
    unittest.main()
