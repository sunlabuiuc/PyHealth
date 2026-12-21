"""MedNLIClassification tests with fake records."""

import unittest
from types import SimpleNamespace

from pyhealth.tasks import MedNLIClassification


class FakeRecord:
    def __init__(self, label):
        self.patient_id = "train:p1"
        self.event = SimpleNamespace(
            pair_id="p1", split="train", premise="He has a fever.",
            hypothesis="He is febrile.", gold_label=label,
        )  # fmt: skip

    def get_events(self, event_type):
        return [self.event]


class TestMedNLIClassification(unittest.TestCase):
    def test_sample(self):
        samples = MedNLIClassification()(FakeRecord("entailment"))
        self.assertEqual(
            samples,
            [{"patient_id": "train:p1", "pair_id": "p1", "split": "train",
              "premise": "He has a fever.", "hypothesis": "He is febrile.",
              "label": "entailment"}],
        )  # fmt: skip

    def test_unlabeled_pair_skipped(self):
        self.assertEqual(MedNLIClassification()(FakeRecord("-")), [])


if __name__ == "__main__":
    unittest.main()
