"""Tests for SEERSurvivalPrediction.

All data are synthetic (see ``seer_test_utils``).
"""

import math
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from pyhealth.datasets import SEERDataset, SubjectSplit
from pyhealth.tasks import SEERSurvivalPrediction
from pyhealth.tasks.seer_survival_prediction import (
    SEER_CONTINUOUS_FEATURES,
    SEER_DEFAULT_FEATURES,
    SEER_OUTCOME_COLUMNS,
)
from tests.core.seer_test_utils import CANCER_DEATH, NO_CANCER_DEATH, write_export

CAUSE = "seer_cause_specific_death_classification"
VITAL = "vital_status_recode_study_cutoff_used"


def record(months, cause=NO_CANCER_DEATH, vital="Alive"):
    return {"survival_months": months, CAUSE: cause, VITAL: vital}


class TestSEERSurvivalLabel(unittest.TestCase):
    """The label rule of Algorithm 1 and its all-cause variant."""

    def test_survived_at_or_after_horizon(self):
        task = SEERSurvivalPrediction(horizon_months=12)
        self.assertEqual(task.label(record("0012")), 1)
        self.assertEqual(task.label(record("0200", CANCER_DEATH, "Dead")), 1)
        # Death at exactly the horizon counts as survived.
        self.assertEqual(task.label(record("0012", CANCER_DEATH, "Dead")), 1)

    def test_cancer_death_before_horizon(self):
        task = SEERSurvivalPrediction(horizon_months=12)
        self.assertEqual(task.label(record("0011", CANCER_DEATH, "Dead")), 0)
        self.assertEqual(task.label(record("0000", CANCER_DEATH, "Dead")), 0)

    def test_other_cause_death_before_horizon(self):
        other = record("0005", NO_CANCER_DEATH, "Dead")
        unknown_cause = record("0005", "Dead (missing/unknown COD)", "Dead")
        drop = SEERSurvivalPrediction(horizon_months=12)
        negative = SEERSurvivalPrediction(horizon_months=12, competing_risk="negative")
        self.assertIsNone(drop.label(other))
        self.assertIsNone(drop.label(unknown_cause))
        self.assertEqual(negative.label(other), 0)
        self.assertEqual(negative.label(unknown_cause), 0)

    def test_censored_before_horizon(self):
        for rule in ("drop", "negative"):
            task = SEERSurvivalPrediction(horizon_months=12, competing_risk=rule)
            self.assertIsNone(task.label(record("0003")))
            self.assertIsNone(task.label(record("0003", vital="Unknown")))

    def test_unknown_survival_time(self):
        task = SEERSurvivalPrediction(horizon_months=12, competing_risk="negative")
        for months in ("Unknown", "", None):
            self.assertIsNone(task.label(record(months, CANCER_DEATH, "Dead")))

    def test_horizon_changes_label(self):
        late_death = record("0030", CANCER_DEATH, "Dead")
        self.assertEqual(SEERSurvivalPrediction(horizon_months=12).label(late_death), 1)
        self.assertEqual(SEERSurvivalPrediction(horizon_months=60).label(late_death), 0)

    def test_all_cause_label_needs_vital_status(self):
        task = SEERSurvivalPrediction(horizon_months=12, competing_risk="negative")
        with self.assertRaisesRegex(KeyError, "Vital status"):
            task.label({"survival_months": "0005", CAUSE: NO_CANCER_DEATH})


class TestSEERSurvivalOptions(unittest.TestCase):
    def test_schema(self):
        task = SEERSurvivalPrediction()
        self.assertEqual(task.task_name, "SEERSurvivalPrediction")
        self.assertEqual(task.output_schema, {"survived": "binary"})
        self.assertEqual(set(task.input_schema), {"numeric", "categorical"})
        self.assertEqual(task.input_schema["numeric"][0], "tensor")
        self.assertEqual(task.input_schema["categorical"], "sequence")
        numeric = SEERSurvivalPrediction(encoding="numeric")
        self.assertEqual(set(numeric.input_schema), {"numeric"})

    def test_invalid_options(self):
        for kwargs in (
            {"horizon_months": 0},
            {"horizon_months": -12},
            {"encoding": "embedding"},
            {"competing_risk": "censor"},
            {"diagnosis_years": (2009, 2004)},
            {"feature_columns": []},
            {"feature_columns": ["sex", "survival_months"]},
            {"feature_columns": ["sex"], "continuous_columns": ["age"]},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                SEERSurvivalPrediction(**kwargs)
        for horizon in (12.5, "12", True):
            with self.assertRaises(TypeError, msg=str(horizon)):
                SEERSurvivalPrediction(horizon_months=horizon)

    def test_default_features_exclude_outcomes(self):
        self.assertFalse(set(SEER_DEFAULT_FEATURES) & SEER_OUTCOME_COLUMNS)
        self.assertLessEqual(set(SEER_CONTINUOUS_FEATURES), set(SEER_DEFAULT_FEATURES))
        self.assertEqual(len(set(SEER_DEFAULT_FEATURES)), len(SEER_DEFAULT_FEATURES))


class TestSEERSurvivalSamples(unittest.TestCase):
    """Samples, encodings and cohort filters on the synthetic patients."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        write_export(cls.root)
        cls.cache = Path(tempfile.mkdtemp())
        cls.dataset = SEERDataset(root=str(cls.root), cache_dir=str(cls.cache))
        # Load events once; keeps tests fast.
        cls.dataset.get_patient("1001")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.cache)

    def samples(self, task, patient_id):
        return task(self.dataset.get_patient(patient_id))

    def labels(self, task):
        return {
            sample["record_id"]: sample["survived"]
            for patient_id in ("1001", "1002", "1003", "1004", "1005")
            for sample in self.samples(task, patient_id)
        }

    def test_labels_and_exclusions(self):
        self.assertEqual(
            self.labels(SEERSurvivalPrediction(horizon_months=12)),
            {"1001_0": 1, "1001_1": 1, "1002_0": 0},
        )
        self.assertEqual(
            self.labels(
                SEERSurvivalPrediction(horizon_months=12, competing_risk="negative")
            ),
            {"1001_0": 1, "1001_1": 1, "1002_0": 0, "1003_0": 0},
        )
        self.assertEqual(
            self.labels(SEERSurvivalPrediction(horizon_months=60)),
            {"1001_1": 0, "1002_0": 0},
        )

    def test_onehot_sample(self):
        sample = self.samples(SEERSurvivalPrediction(), "1002")[0]
        self.assertEqual(sample["patient_id"], "1002")
        # Default order: age (85+ -> 85), year, tumor size.
        self.assertEqual(sample["numeric"], [85.0, 2005.0, 60.0])
        self.assertEqual(
            sample["categorical"],
            [
                "age_recode_with_single_ages_and_85=<number>",
                "sex=Male",
                "year_of_diagnosis=<number>",
                "summary_stage_2000_1998_2017=Distant",
                "cs_tumor_size_2004_2015=<number>",
            ],
        )
        # Outcome and cohort columns never become features.
        text = " ".join(sample["categorical"])
        for name in ("survival", "death", "vital", "site_recode"):
            self.assertNotIn(name, text)

    def test_special_code_is_missing_number_and_token(self):
        # 1001's second record: tumor size 999 (unknown).
        sample = self.samples(SEERSurvivalPrediction(), "1001")[1]
        self.assertTrue(math.isnan(sample["numeric"][2]))
        self.assertEqual(sample["numeric"][:2], [68.0, 2008.0])
        self.assertIn("cs_tumor_size_2004_2015=999", sample["categorical"])

    def test_numeric_sample(self):
        task = SEERSurvivalPrediction(
            encoding="numeric", category_codes=self.dataset.category_codes()
        )
        sample = self.samples(task, "1001")[1]
        self.assertNotIn("categorical", sample)
        # age, sex (Female=0), year, stage (Regional=3), size 999.
        self.assertEqual(sample["numeric"], [68.0, 0.0, 2008.0, 3.0, 999.0])

    def test_numeric_needs_codes_for_text(self):
        with self.assertRaisesRegex(ValueError, "category_codes"):
            self.samples(SEERSurvivalPrediction(encoding="numeric"), "1002")

    def test_feature_columns(self):
        task = SEERSurvivalPrediction(
            feature_columns=["sex", "cs_tumor_size_2004_2015"],
        )
        sample = self.samples(task, "1002")[0]
        self.assertEqual(sample["numeric"], [60.0])
        self.assertEqual(
            sample["categorical"], ["sex=Male", "cs_tumor_size_2004_2015=<number>"]
        )
        absent = SEERSurvivalPrediction(feature_columns=["sex", "laterality"])
        with self.assertRaisesRegex(KeyError, "laterality"):
            self.samples(absent, "1002")
        no_number = SEERSurvivalPrediction(feature_columns=["sex"])
        with self.assertRaisesRegex(ValueError, "continuous"):
            self.samples(no_number, "1002")

    def test_site_and_year_filters(self):
        lung = SEERSurvivalPrediction(site="lung and bronchus")
        self.assertEqual(
            [s["record_id"] for s in self.samples(lung, "1001")], ["1001_0"]
        )
        late = SEERSurvivalPrediction(diagnosis_years=(2006, 2009))
        self.assertEqual(
            [s["record_id"] for s in self.samples(late, "1001")], ["1001_1"]
        )
        self.assertEqual(self.samples(late, "1002"), [])

    def test_patient_without_label_gives_no_sample(self):
        task = SEERSurvivalPrediction()
        for patient_id in ("1003", "1004", "1005"):
            self.assertEqual(self.samples(task, patient_id), [])

    def test_set_task_fits_on_training_patients(self):
        task = SEERSurvivalPrediction(competing_risk="negative")
        split = SubjectSplit(subjects=(("1001", "1002"), ("1003",)))
        train, test = self.dataset.set_task(task, split=split)
        self.assertEqual((len(train), len(test)), (3, 1))
        item = test[0]
        self.assertIsInstance(item["numeric"], torch.Tensor)
        self.assertEqual(tuple(item["numeric"].shape), (3,))
        # Training range: ages 64-85, years 2004-2008.
        self.assertAlmostEqual(item["numeric"][0].item(), (71 - 64) / 21, places=5)
        self.assertAlmostEqual(item["numeric"][1].item(), 0.5, places=5)
        # Size 990 is special: missing, zero after scaling.
        self.assertEqual(item["numeric"][2].item(), 0.0)
        # Unseen token maps to <unk> (index 1).
        self.assertEqual(item["categorical"].dtype, torch.long)
        self.assertEqual(tuple(item["categorical"].shape), (5,))
        self.assertEqual(item["categorical"][4].item(), 1)
        self.assertTrue((item["categorical"][:4] > 1).all())
        self.assertEqual(float(item["survived"]), 0.0)
        self.assertEqual(
            sorted(float(train[i]["survived"]) for i in range(3)), [0.0, 1.0, 1.0]
        )


if __name__ == "__main__":
    unittest.main()
