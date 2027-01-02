import unittest
from datetime import datetime
from types import SimpleNamespace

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


if __name__ == "__main__":
    unittest.main()
