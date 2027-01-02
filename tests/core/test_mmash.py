import unittest
import tempfile
from pathlib import Path

import pandas as pd

from pyhealth.datasets.mmash import (
    MMASHDataset,
    build_timestamps,
    load_actigraph,
    load_sleep,
)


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


class TestMMASHActigraph(unittest.TestCase):
    def test_bad_heart_rate_becomes_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Actigraph.csv"
            pd.DataFrame(
                {
                    "HR": [3, 70, 251],
                    "Steps": [0, 1, 2],
                    "Vector Magnitude": [0.0, 1.0, 2.0],
                    "day": [1, 1, 1],
                    "time": ["10:00:00", "10:00:01", "10:00:02"],
                }
            ).to_csv(path, index=False)
            result = load_actigraph(path)
        self.assertEqual(result["heart_rate"].isna().tolist(), [True, False, True])
        self.assertEqual(result["steps"].tolist(), [0, 1, 2])


class TestMMASHSleep(unittest.TestCase):
    def test_multiple_sleep_periods_are_combined(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sleep.csv"
            pd.DataFrame(
                {
                    "Onset Date": [2, 2],
                    "Onset Time": ["03:00", "00:30"],
                    "Total Minutes in Bed": [100, 100],
                    "Total Sleep Time (TST)": [80, 90],
                }
            ).to_csv(path, index=False)
            result = load_sleep(path)
        self.assertEqual(result["onset"], pd.Timestamp("2000-01-02 00:30:00"))
        self.assertEqual(result["sleep_minutes"], 170)
        self.assertAlmostEqual(result["efficiency"], 85.0)


class TestMMASHDataset(unittest.TestCase):
    def test_loads_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            user = Path(tmp) / "user_1"
            user.mkdir()
            pd.DataFrame(
                {
                    "HR": [70, 72],
                    "Steps": [0, 1],
                    "Vector Magnitude": [0.0, 1.0],
                    "day": [1, 1],
                    "time": ["10:00:00", "10:00:01"],
                }
            ).to_csv(user / "Actigraph.csv", index=False)
            pd.DataFrame(
                {
                    "Onset Date": [2],
                    "Onset Time": ["00:30"],
                    "Total Minutes in Bed": [100],
                    "Total Sleep Time (TST)": [90],
                }
            ).to_csv(user / "sleep.csv", index=False)
            dataset = MMASHDataset(root=tmp, cache_dir=Path(tmp) / "cache")
            patient = dataset.get_patient("user_1")
            self.assertEqual(len(patient.get_events(event_type="actigraph")), 2)
            self.assertEqual(len(patient.get_events(event_type="sleep")), 1)


if __name__ == "__main__":
    unittest.main()
