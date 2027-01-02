import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from pyhealth.datasets.mmash import MMASHDataset
from pyhealth.tasks.mmash_sleep_efficiency import MMASHSleepEfficiency


class FakePatient:
    patient_id = "user_1"

    def __init__(self, events):
        self.events = events

    def get_events(self, event_type, end=None):
        return self.events.get(event_type, [])


def reading(hour, heart_rate, steps):
    return SimpleNamespace(
        timestamp=datetime(2000, 1, 1, hour),
        heart_rate=heart_rate,
        steps=steps,
        vector_magnitude=1.0,
    )


class TestMMASHSleepEfficiency(unittest.TestCase):
    def test_ignores_data_after_onset(self):
        sleep = SimpleNamespace(
            timestamp=datetime(2000, 1, 1, 22), efficiency=90.0
        )
        patient = FakePatient(
            {
                "sleep": [sleep],
                "actigraph": [reading(10, 70, 2), reading(23, 200, 50)],
            }
        )
        samples = MMASHSleepEfficiency()(patient)
        self.assertEqual(samples[0]["features"], [70.0, 2.0, 1.0])
        self.assertEqual(samples[0]["efficiency"], 90.0)

    def test_skips_missing_steps(self):
        sleep = SimpleNamespace(
            timestamp=datetime(2000, 1, 1, 22), efficiency=90.0
        )
        patient = FakePatient(
            {
                "sleep": [sleep],
                "actigraph": [reading(10, 70, 2), reading(11, 80, None)],
            }
        )
        samples = MMASHSleepEfficiency()(patient)
        self.assertEqual(samples[0]["features"], [70.0, 2.0, 1.0])

    def test_no_sleep_gives_no_sample(self):
        self.assertEqual(MMASHSleepEfficiency()(FakePatient({})), [])


class TestMMASHSetTask(unittest.TestCase):
    def test_set_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["user_1", "user_2"]:
                user = Path(tmp) / name
                user.mkdir()
                pd.DataFrame(
                    {
                        "HR": [70, 72, 251],
                        "Steps": [0, 1, 0],
                        "Vector Magnitude": [0.0, 1.0, 0.5],
                        "day": [1, 1, 1],
                        "time": ["10:00:00", "10:00:01", "10:00:02"],
                    }
                ).to_csv(user / "Actigraph.csv", index=False)
            columns = [
                "Onset Date",
                "Onset Time",
                "Total Minutes in Bed",
                "Total Sleep Time (TST)",
            ]
            pd.DataFrame([[2, "00:30", 100, 90]], columns=columns).to_csv(
                Path(tmp) / "user_1" / "sleep.csv", index=False
            )
            pd.DataFrame(columns=columns).to_csv(
                Path(tmp) / "user_2" / "sleep.csv", index=False
            )
            dataset = MMASHDataset(root=tmp, cache_dir=Path(tmp) / "cache")
            samples = dataset.set_task(MMASHSleepEfficiency())
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["patient_id"], "user_1")
            self.assertEqual(samples[0]["features"].tolist(), [71.0, 1.0, 0.5])
            self.assertEqual(samples[0]["efficiency"].tolist(), [90.0])


if __name__ == "__main__":
    unittest.main()
