"""The per-label EHRSHOT task classes."""

import unittest

from pyhealth.tasks import (
    BenchmarkEHRShot,
    EHRShotGuoICU,
    EHRShotGuoLOS,
    EHRShotGuoReadmission,
    EHRShotLabAnemia,
    EHRShotNewHyperlipidemia,
    EHRShotNewHypertension,
)


class TestEHRShotTasks(unittest.TestCase):
    CASES = [
        (EHRShotGuoLOS, "guo_los", "binary"),
        (EHRShotGuoReadmission, "guo_readmission", "binary"),
        (EHRShotGuoICU, "guo_icu", "binary"),
        (EHRShotNewHypertension, "new_hypertension", "binary"),
        (EHRShotNewHyperlipidemia, "new_hyperlipidemia", "binary"),
        (EHRShotLabAnemia, "lab_anemia", "multiclass"),
    ]

    def test_each_class_fixes_its_label_and_schema(self):
        for cls, label, mode in self.CASES:
            with self.subTest(cls=cls.__name__):
                task = cls()
                self.assertIsInstance(task, BenchmarkEHRShot)
                self.assertEqual(task.task, label)
                self.assertEqual(task.output_schema, {"label": mode})
                self.assertEqual(task.input_schema, {"feature": "sequence"})
                self.assertEqual(task.task_name, f"BenchmarkEHRShot/{label}")

    def test_the_classes_have_distinct_names(self):
        self.assertEqual(len({cls.__name__ for cls, _, _ in self.CASES}), len(self.CASES))

    def test_omop_filter_is_passed_through(self):
        self.assertEqual(EHRShotGuoLOS(omop_tables=["condition_occurrence"]).omop_tables, ["condition_occurrence"])


if __name__ == "__main__":
    unittest.main()
