"""Length of stay in days on MIMIC-III and eICU."""

import unittest
from datetime import datetime
from types import SimpleNamespace

from pyhealth.datasets import create_sample_dataset
from pyhealth.tasks import (
    LengthOfStayPredictioneICU,
    LengthOfStayPredictionMIMIC3,
    LengthOfStayRegressioneICU,
    LengthOfStayRegressionMIMIC3,
)

FORMAT = "%Y-%m-%d %H:%M:%S"


class Mimic3Patient:
    patient_id = "p1"

    def __init__(self, visits):
        self.admissions = [
            SimpleNamespace(hadm_id=hadm, timestamp=datetime.strptime(admit, FORMAT), dischtime=discharge)
            for hadm, admit, discharge, _ in visits
        ]
        self.codes = {hadm: has_codes for hadm, _, _, has_codes in visits}

    def get_events(self, event_type, filters=None):
        if event_type == "admissions":
            return self.admissions
        if not self.codes[filters[0][2]]:
            return []
        return [SimpleNamespace(icd9_code="4019", ndc="0001")]


VISITS = [
    ("a", "2150-01-01 00:00:00", "2150-01-04 12:00:00", True),   # 3.5 days
    ("b", "2150-02-01 08:00:00", "2150-02-01 20:00:00", True),   # half a day
    ("c", "2150-03-01 00:00:00", "2150-03-25 00:00:00", True),   # 24 days
    ("d", "2150-04-02 00:00:00", "2150-04-01 00:00:00", True),   # discharge before admission
    ("e", "2150-05-01 00:00:00", "2150-05-02 00:00:00", False),  # no codes
]


class EicuPatient:
    patient_id = "p1"

    def __init__(self, stays):
        self.stays = [SimpleNamespace(patientunitstayid=sid, unitdischargeoffset=off) for sid, off, _ in stays]
        self.codes = {sid: has for sid, _, has in stays}

    def get_events(self, event_type, filters=None):
        if event_type == "patient":
            return self.stays
        if not self.codes[filters[0][2]]:
            return []
        return [SimpleNamespace(diagnosisstring="x", physicalexamvalue="y", drugname="z")]


STAYS = [
    ("1", 3 * 1440 + 720, True),    # 3.5 days
    ("2", 720, True),               # half a day
    ("3", -60, True),               # negative duration
    ("4", None, True),              # missing duration
    ("5", 1440, False),             # no codes
]


class TestMimic3Regression(unittest.TestCase):
    def test_labels_are_days_and_bad_or_empty_visits_are_left_out(self):
        samples = LengthOfStayRegressionMIMIC3()(Mimic3Patient(VISITS))
        self.assertEqual([s["visit_id"] for s in samples], ["a", "b", "c"])
        self.assertEqual([s["los"] for s in samples], [3.5, 0.5, 24.0])

    def test_inputs_match_the_classification_task(self):
        patient = Mimic3Patient(VISITS[:3])
        strip = lambda samples: [{k: v for k, v in s.items() if k != "los"} for s in samples]
        self.assertEqual(strip(LengthOfStayRegressionMIMIC3()(patient)), strip(LengthOfStayPredictionMIMIC3()(patient)))
        self.assertEqual(LengthOfStayRegressionMIMIC3.input_schema, LengthOfStayPredictionMIMIC3.input_schema)

    def test_the_label_is_a_normalized_regression_target(self):
        task = LengthOfStayRegressionMIMIC3()
        dataset = create_sample_dataset(task(Mimic3Patient(VISITS)), task.input_schema, task.output_schema)
        processor = dataset.output_processors["los"]
        self.assertEqual(processor.mode, "regression")
        self.assertAlmostEqual(processor.center, (3.5 + 0.5 + 24.0) / 3, places=5)


class TestEicuRegression(unittest.TestCase):
    def test_labels_are_days_and_bad_or_empty_stays_are_left_out(self):
        samples = LengthOfStayRegressioneICU()(EicuPatient(STAYS))
        self.assertEqual([s["visit_id"] for s in samples], ["1", "2"])
        self.assertEqual([s["los"] for s in samples], [3.5, 0.5])

    def test_inputs_match_the_classification_task(self):
        patient = EicuPatient(STAYS[:2])
        strip = lambda samples: [{k: v for k, v in s.items() if k != "los"} for s in samples]
        self.assertEqual(strip(LengthOfStayRegressioneICU()(patient)), strip(LengthOfStayPredictioneICU()(patient)))
        self.assertEqual(LengthOfStayRegressioneICU.input_schema, LengthOfStayPredictioneICU.input_schema)

    def test_the_label_is_a_normalized_regression_target(self):
        task = LengthOfStayRegressioneICU()
        dataset = create_sample_dataset(task(EicuPatient(STAYS[:2])), task.input_schema, task.output_schema)
        self.assertEqual(dataset.output_processors["los"].mode, "regression")


if __name__ == "__main__":
    unittest.main()
