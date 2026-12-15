"""Synthetic tests for temporal clinical outcome prediction."""
import unittest
from datetime import UTC, datetime, timedelta

import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks import (
    BaseTask,
    TemporalClinicalOutcomePredictionMIMIC4,
)

def dt(day):
    return datetime(2100, 1, 1, tzinfo=UTC) + timedelta(days=day)


def make_patient(admissions=(), diagnoses=(), procedures=(), labs=(),
                 drugs=(), dod=None):
    """Build a synthetic Patient using the native event representation."""
    rows = []

    def add(table, day, **fields):
        rows.append({"event_type": table, "timestamp": dt(day),
                     **{f"{table}/{k}": v for k, v in fields.items()}})

    add("patients", 0, dod=None if dod is None else dt(dod))
    for visit, start, end in admissions:
        add("admissions", start, hadm_id=visit, admittime=dt(start),
            dischtime=dt(end), deathtime=None)
    for table, records in (("diagnoses_icd", diagnoses),
                           ("procedures_icd", procedures)):
        for visit, day, code, version in records:
            add(table, day, hadm_id=visit, icd_code=code, icd_version=version)
    for visit, day, item, value, lower, upper, stored in labs:
        add("labevents", day, hadm_id=visit, itemid=item, charttime=dt(day),
            valuenum=value, ref_range_lower=lower, ref_range_upper=upper,
            storetime=dt(stored))
    for visit, start, drug, end in drugs:
        add("prescriptions", start, hadm_id=visit, drug=drug,
            starttime=dt(start), stoptime=None if end is None else dt(end))
    return Patient(patient_id="p1", data_source=pl.DataFrame(
        rows, infer_schema_length=None))


class TestTemporalOutcomePrediction(unittest.TestCase):
    def setUp(self):
        self.patient = make_patient(
            admissions=[("old", -40, -35), ("history", -25, -24),
                        ("anchor", 3, 5), ("future", 15, 17)],
            diagnoses=[("old", -40, "E785", "10"),
                       ("history", -25, "E119", "10"),
                       ("anchor", 3, "I10", "10"),
                       ("future", 15, "N179", "10")],
            procedures=[("anchor", 4, "0016070", "10")] * 2
            + [("future", 16, "0026070", "10")],
            labs=[("anchor", 4, "1", 2.5, 3.5, 5.0, 4),
                  ("anchor", 4, "2", 4.0, 3.5, 5.0, 4),
                  ("anchor", 4, "3", 6.0, 3.5, 5.0, 4),
                  ("anchor", 4, "4", float("nan"), 3.5, 5.0, 4),
                  ("anchor", 4, "5", 4.0, 3.5, 5.0, 6),
                  ("future", 15, "6", 4.0, 3.5, 5.0, 15)],
            drugs=[("old", -40, "overlap", -24),
                   ("old", -40, "expired", -26),
                   ("anchor", 3, " aspirin ", None),
                   ("anchor", 4, "ASPIRIN", None),
                   ("future", 15, "future drug", None)],
        )
        self.negative = make_patient(
            [("anchor", 3, 5), ("later", 50, 52)],
            [("later", 50, "N179", "10")],
        )
        self.prior = make_patient(
            [("history", 0, 2), ("anchor", 3, 5), ("future", 15, 17)],
            [("history", 0, "N179", "10"), ("future", 15, "N179", "10")],
        )
        self.single = make_patient([("anchor", 3, 5)])

    def task(self, **kwargs):
        return TemporalClinicalOutcomePredictionMIMIC4(**(
            {"outcome_code": "N179", "prediction_days": 30} | kwargs))

    def sample(self, patient=None, **kwargs):
        samples = self.task(**kwargs)(self.patient if patient is None else patient)
        matches = [s for s in samples if s["visit_id"] == "anchor"]
        self.assertEqual(len(matches), 1)
        return matches[0]

    def test_structure(self):
        self.assertIsInstance(self.task(), BaseTask)
        for mode, keys in {
            "cond_proc": ["conditions", "procedures"], "labs": ["labs"],
            "drugs": ["drugs"],
            "all": ["conditions", "procedures", "labs", "drugs"],
        }.items():
            with self.subTest(mode=mode):
                task = self.task(feature_set=mode)
                self.assertEqual(task.input_schema, dict.fromkeys(keys, "sequence"))
                self.assertEqual(task.output_schema, {"label": "binary"})

    def test_invalid_parameters(self):
        for kwargs in ({"outcome_code": "I.50"}, {"icd_version": 9},
                       {"lookback_days": 0}, {"prediction_days": -1},
                       {"feature_set": "invalid"},
                       {"min_recorded_history_days": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.task(**kwargs)

    def test_positive_and_negative_labels(self):
        sample = self.sample()
        self.assertEqual(sample["patient_id"], "p1")
        self.assertEqual(sample["label"], 1)
        self.assertEqual(self.sample(self.negative)["label"], 0)

    def test_multiple_anchors(self):
        samples = self.task()(self.patient)
        self.assertCountEqual([s["visit_id"] for s in samples],
                              ["old", "history", "anchor"])

    def test_prior_outcome(self):
        self.assertEqual(self.task()(self.prior), [])
        self.assertEqual(self.sample(self.prior, exclude_prior_outcome=False)["label"], 1)

    def test_icd_matching(self):
        self.assertEqual(self.sample(outcome_code=" n17.9 ")["label"], 1)
        for code, version in [("N179", "9"), ("N178", "10"), (None, "10")]:
            with self.subTest(code=code, version=version):
                patient = make_patient(
                    [("anchor", 3, 5), ("future", 15, 17), ("later", 50, 52)],
                    [("future", 15, code, version)],
                )
                self.assertEqual(self.sample(patient)["label"], 0)

    def test_prediction_boundary(self):
        for day, label in [(5, 0), (35, 1), (36, 0)]:
            with self.subTest(day=day):
                patient = make_patient(
                    [("anchor", 3, 5), ("target", day, day + 2), ("later", 50, 52)],
                    [("target", day, "N179", "10")],
                )
                self.assertEqual(self.sample(patient)["label"], label)

    def test_followup(self):
        self.assertEqual(self.task()(self.single), [])
        self.assertEqual(self.sample(self.single, require_followup=False)["label"], 0)

    def test_condition_procedure_features(self):
        sample = self.sample()
        self.assertCountEqual(sample["conditions"], ["ICD10:E119", "ICD10:I10"])
        self.assertEqual(sample["procedures"], ["ICD10:0016070"])

    def test_lab_features(self):
        self.assertCountEqual(self.sample(feature_set="labs")["labs"], [
            "LAB_1_MEASURED", "LAB_1_LOW", "LAB_2_MEASURED", "LAB_2_NORMAL",
            "LAB_3_MEASURED", "LAB_3_HIGH", "LAB_4_MEASURED",
        ])

    def test_drug_features(self):
        self.assertCountEqual(self.sample(feature_set="drugs")["drugs"],
                              ["DRUG_OVERLAP", "DRUG_ASPIRIN"])

    def test_all_features(self):
        sample = self.sample(feature_set="all")
        self.assertEqual(set(sample), {"patient_id", "visit_id", "label",
                                       "conditions", "procedures", "labs", "drugs"})
        for mode in ("cond_proc", "labs", "drugs"):
            for key, value in self.sample(feature_set=mode).items():
                self.assertEqual(sample[key], value)

    def test_empty_features(self):
        sample = self.sample(self.single, feature_set="all", require_followup=False)
        for key in ("conditions", "procedures", "labs", "drugs"):
            self.assertEqual(sample[key], [f"__NO_{key.upper()}__"])

    def test_death_exclusion(self):
        patient = make_patient(
            [("anchor", 3, 5), ("future", 15, 17)],
            [("future", 15, "N179", "10")], dod=20,
        )
        self.assertEqual(self.task()(patient), [])
        self.assertEqual(self.sample(patient, exclude_death_during_followup=False)["label"], 1)

    def test_minimum_history(self):
        self.assertEqual(self.task(min_recorded_history_days=365)(self.patient), [])
        self.assertEqual(self.sample(min_recorded_history_days=30)["label"], 1)

    def test_empty_or_invalid_admissions(self):
        for patient in (make_patient(), make_patient([("bad", 5, 3)])):
            self.assertEqual(self.task(require_followup=False)(patient), [])


if __name__ == "__main__":
    unittest.main()
