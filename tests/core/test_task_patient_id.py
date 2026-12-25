"""Tasks keep patient_id on their samples, which patient splits need."""

import unittest
from types import SimpleNamespace

from pyhealth.datasets import PatientSplit, SampleBuilder
from pyhealth.tasks import COVID19CXRClassification
from pyhealth.tasks.covid19_cxr_generation import COVID19CXRImageGeneration


class FakePatient:
    def __init__(self, patient_id, label="COVID"):
        self.patient_id = patient_id
        self.event = SimpleNamespace(path=f"/img/{patient_id}.png", label=label)

    def get_events(self, event_type=None, **kwargs):
        return [self.event]


class TestPatientId(unittest.TestCase):
    def test_covid_tasks(self):
        for task in (COVID19CXRClassification(), COVID19CXRImageGeneration()):
            with self.subTest(task=type(task).__name__):
                (sample,) = task(FakePatient("7"))
                self.assertEqual(sample["patient_id"], "7")
                self.assertEqual(sample["image"], "/img/7.png")

    def test_a_patient_split_is_not_empty(self):
        task = COVID19CXRClassification()
        samples = [s for i in range(10) for s in task(FakePatient(str(i), ["COVID", "Normal"][i % 2]))]
        builder = SampleBuilder({"image": "raw"}, task.output_schema)
        builder.fit(samples, split=PatientSplit(ratios=[0.6, 0.2, 0.2], seed=0))
        self.assertEqual([len(rows) for rows in builder.split_indices], [6, 2, 2])

    def test_ehrshot(self):
        from datetime import datetime

        import polars as pl

        from pyhealth.tasks.benchmark_ehrshot import BenchmarkEHRShot

        class Patient:
            patient_id = "42"

            def get_events(self, event_type, end=None, return_df=False, filters=None):
                if return_df:
                    return pl.DataFrame({"ehrshot/code": ["A", "B"]})
                if event_type == "splits":
                    return [SimpleNamespace(split="train")]
                return [SimpleNamespace(timestamp=datetime(2020, 1, 1), value="True")]

        task = BenchmarkEHRShot(task="guo_los")
        samples = task(Patient())
        self.assertTrue(samples)
        self.assertEqual({s["patient_id"] for s in samples}, {"42"})

    def test_ehrshot_label_kinds_and_table_filter(self):
        from datetime import datetime

        import polars as pl

        from pyhealth.tasks.benchmark_ehrshot import BenchmarkEHRShot

        def patient(value):
            def get_events(event_type, end=None, return_df=False, filters=None):
                if return_df:
                    return pl.DataFrame({"ehrshot/code": ["A"]})
                if event_type == "splits":
                    return [SimpleNamespace(split="test")]
                return [SimpleNamespace(timestamp=datetime(2020, 1, 1), value=value)]

            return SimpleNamespace(patient_id="42", get_events=get_events)

        for task, mode in (("lab_anemia", "multiclass"), ("new_celiac", "binary"), ("chexpert", "multilabel")):
            self.assertEqual(BenchmarkEHRShot(task=task).output_schema, {"label": mode})
        (sample,) = BenchmarkEHRShot(task="lab_anemia")(patient("2"))
        self.assertEqual((sample["label"], sample["patient_id"]), ("2", "42"))
        # chexpert packs 14 findings into one integer, the first finding in the highest bit
        (sample,) = BenchmarkEHRShot(task="chexpert")(patient(str((1 << 13) | (1 << 2))))
        self.assertEqual(sample["label"], [0, 11])

        events = pl.LazyFrame(
            {"event_type": ["ehrshot", "ehrshot", "splits"], "ehrshot/omop_table": ["condition", "drug", None]}
        )
        self.assertEqual(BenchmarkEHRShot(task="guo_los").pre_filter(events).collect().height, 3)
        kept = BenchmarkEHRShot(task="guo_los", omop_tables=["drug"]).pre_filter(events).collect()
        self.assertEqual(kept["ehrshot/omop_table"].to_list(), ["drug", None])


if __name__ == "__main__":
    unittest.main()
