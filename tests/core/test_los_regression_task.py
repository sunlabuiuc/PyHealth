"""Length of stay in days on MIMIC-IV."""

import unittest
from datetime import datetime
from types import SimpleNamespace

from pyhealth.datasets import create_sample_dataset
from pyhealth.tasks import LengthOfStayPredictionMIMIC4, LengthOfStayRegressionMIMIC4

FORMAT = "%Y-%m-%d %H:%M:%S"


class Patient:
    patient_id = "p1"

    def __init__(self, visits):
        self.admissions = [
            SimpleNamespace(
                hadm_id=hadm,
                timestamp=datetime.strptime(admit, FORMAT),
                dischtime=discharge,
            )
            for hadm, admit, discharge, _ in visits
        ]
        self.codes = {hadm: has_codes for hadm, _, _, has_codes in visits}

    def get_events(self, event_type, filters=None):
        if event_type == "admissions":
            return self.admissions
        hadm = filters[0][2]
        if not self.codes[hadm]:
            return []
        return [SimpleNamespace(icd_version=10, icd_code="I10", ndc="0001")]


VISITS = [
    ("a", "2150-01-01 00:00:00", "2150-01-04 12:00:00", True),   # 3.5 days
    ("b", "2150-02-01 08:00:00", "2150-02-01 20:00:00", True),   # half a day
    ("c", "2150-03-01 00:00:00", "2150-03-25 00:00:00", True),   # 24 days
    ("d", "2150-04-02 00:00:00", "2150-04-01 00:00:00", True),   # discharge before admission
    ("e", "2150-05-01 00:00:00", "2150-05-02 00:00:00", False),  # no codes
]


class TestLengthOfStayRegression(unittest.TestCase):
    def test_labels_are_days_and_bad_or_empty_visits_are_left_out(self):
        samples = LengthOfStayRegressionMIMIC4()(Patient(VISITS))
        self.assertEqual([s["visit_id"] for s in samples], ["a", "b", "c"])
        self.assertEqual([s["los"] for s in samples], [3.5, 0.5, 24.0])

    def test_inputs_match_the_classification_task(self):
        patient = Patient(VISITS[:3])
        regression = LengthOfStayRegressionMIMIC4()(patient)
        classification = LengthOfStayPredictionMIMIC4()(patient)
        strip = lambda samples: [{k: v for k, v in s.items() if k != "los"} for s in samples]
        self.assertEqual(strip(regression), strip(classification))
        self.assertEqual(LengthOfStayRegressionMIMIC4.input_schema, LengthOfStayPredictionMIMIC4.input_schema)

    def test_a_patient_without_admissions_gives_nothing(self):
        self.assertEqual(LengthOfStayRegressionMIMIC4()(Patient([])), [])

    def test_the_label_is_a_normalized_regression_target(self):
        task = LengthOfStayRegressionMIMIC4()
        dataset = create_sample_dataset(task(Patient(VISITS)), task.input_schema, task.output_schema)
        processor = dataset.output_processors["los"]
        self.assertEqual(processor.mode, "regression")
        self.assertAlmostEqual(processor.center, (3.5 + 0.5 + 24.0) / 3, places=5)
        self.assertGreater(processor.scale, 0)


if __name__ == "__main__":
    unittest.main()
