"""Leakage checks: planted leaks are found, clean tasks pass.

Contributor: Paul Greenwood (https://github.com/poglesbyg)
"""

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl
import torch

from pyhealth.benchmarks import (
    YAIB_VALUE_COLUMNS,
    LeakageFinding,
    LeakageReport,
    Prediction,
    check_future_inputs,
    check_patient_overlap,
    check_processor_fit,
    check_task,
    yaib_mimic4_predictions,
)
from pyhealth.benchmarks.leakage import _same
from pyhealth.data import Patient
from pyhealth.datasets import BaseDataset, PatientSplit, Split
from pyhealth.datasets.sample_dataset import SampleBuilder
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.tasks import BaseTask, YAIBLengthOfStayMIMIC4, YAIBMortalityMIMIC4

T0 = datetime(2150, 1, 1)
CUT = T0 + timedelta(hours=24)


def _labs(values, patient_id="p1"):
    """A patient with one lab value per (hour, value)."""
    return Patient(
        patient_id,
        pl.DataFrame(
            {
                "event_type": ["patients"] + ["labs"] * len(values),
                "timestamp": [None] + [T0 + timedelta(hours=h) for h, _ in values],
                "labs/value": [None] + [str(float(v)) for _, v in values],
                "patients/age": ["60"] + [None] * len(values),
            },
            schema_overrides={"timestamp": pl.Datetime("ms")},
        ),
    )


def _at_cut(patient, sample):
    yield Prediction("only", CUT, {k: v for k, v in sample.items() if k != "label"})


def _status(report):
    return {f.field: f.status for f in report.findings}


def _values(patient, end=None):
    return [
        float(e.value)
        for e in patient.get_events("labs")
        if end is None or e.timestamp < end
    ]


class TestFutureInputs(unittest.TestCase):
    def test_clean_input_passes_and_labels_are_not_checked(self):
        def task(patient):
            return [
                {"mean": np.mean(_values(patient, CUT)), "label": _values(patient)[-1]}
            ]

        report = check_future_inputs(task, [_labs([(1, 4), (30, 9)])], _at_cut)
        self.assertEqual(_status(report), {"mean": "pass"})
        self.assertTrue(report.passed)

    def test_event_at_the_prediction_time_is_the_future(self):
        def task(patient):
            return [{"n": sum(e.timestamp <= CUT for e in patient.get_events("labs"))}]

        report = check_future_inputs(task, [_labs([(1, 4), (24, 9)])], _at_cut)
        self.assertEqual(_status(report), {"n": "leak"})

    def test_missingness_is_a_leak(self):
        def task(patient):
            return [{"last": (_values(patient) or [float("nan")])[-1]}]

        report = check_future_inputs(task, [_labs([(30, 9)])], _at_cut)
        self.assertEqual(_status(report), {"last": "leak"})

    def test_untimed_events_are_kept(self):
        def task(patient):
            return [{"age": float(patient.get_events("patients")[0].age)}]

        report = check_future_inputs(task, [_labs([(30, 9)])], _at_cut)
        self.assertEqual(_status(report), {"age": "pass"})

    def _needs_later_events(self, patient):
        """A leaky input, for a cohort that requires two days of data."""
        if patient.data_source["timestamp"].max() < T0 + timedelta(hours=48):
            return []
        return [{"median": float(np.median(_values(patient)))}]

    def test_cohort_that_needs_the_future_is_not_a_pass(self):
        patient = _labs([(1, 4), (30, 5), (50, 6)])
        report = check_future_inputs(self._needs_later_events, [patient], _at_cut)
        self.assertEqual(_status(report), {"median": "not_checked"})
        self.assertFalse(report.passed)
        self.assertIn("1 of 1 predictions were not reproduced", report.notes[0])

    def test_perturbing_values_checks_such_cohorts(self):
        patient = _labs([(1, 4), (30, 5), (50, 6)])
        report = check_future_inputs(
            self._needs_later_events, [patient], _at_cut, {"labs": ["value"]}
        )
        self.assertEqual(_status(report), {"median": "leak"})

    def test_both_directions_are_needed(self):
        # The minimum only moves when the later, higher value is lowered.
        def task(patient):
            return (
                [{"min": min(_values(patient))}] if len(_values(patient)) == 2 else []
            )

        patient = _labs([(1, 4.0), (30, 4.1)])
        report = check_future_inputs(task, [patient], _at_cut, {"labs": ["value"]})
        self.assertEqual(_status(report), {"min": "leak"})

    def test_task_errors_on_altered_records_are_noted_without_details(self):
        def task(patient):
            if len(_values(patient)) < 2:
                raise ValueError("secret patient value")
            return [{"first": _values(patient)[0]}]

        report = check_future_inputs(task, [_labs([(1, 4), (30, 9)])], _at_cut)
        self.assertEqual(_status(report), {"first": "not_checked"})
        self.assertIn("ValueError on 1", report.notes[1])
        self.assertNotIn("secret", json.dumps(report.to_dict()))

    def test_duplicate_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "same key"):
            check_future_inputs(
                lambda p: [{"x": 1}, {"x": 2}], [_labs([(1, 4)])], _at_cut
            )


def _stay(weights, hours=60):
    """A MIMIC-IV stay with hourly heart rates and the given (hour, kg) weights."""

    def event(event_type, time, **attrs):
        return {
            "event_type": event_type,
            "timestamp": time,
            **{
                f"{event_type}/{k}": None if v is None else str(v)
                for k, v in attrs.items()
            },
        }

    def chart(hour, itemid, value):
        time = T0 + timedelta(hours=hour, minutes=5)
        return event(
            "chartevents",
            time,
            stay_id=10,
            hadm_id=1,
            itemid=itemid,
            valuenum=value,
            valueuom="",
        )

    end = T0 + timedelta(hours=hours)
    rows = [
        event("patients", None, anchor_age=60, gender="F"),
        event("admissions", T0, hadm_id=1, hospital_expire_flag=0, deathtime=None),
        event(
            "icustays",
            T0,
            stay_id=10,
            hadm_id=1,
            outtime=end.strftime("%Y-%m-%d %H:%M:%S"),
        ),
        *(chart(h, 220045, 80 + h % 7) for h in range(hours)),
        *(chart(h, 226512, kg) for h, kg in weights),
    ]
    events = pl.from_dicts(rows, infer_schema_length=None)
    return Patient(
        "p1",
        events.with_columns(
            pl.col("timestamp").cast(pl.Datetime("ms")),
            *(pl.col(c).cast(pl.String) for c in events.columns if "/" in c),
        ),
    )


class TestYAIBTasks(unittest.TestCase):
    """The YAIB tasks take the median weight of the whole stay."""

    def _check(self, task, weights):
        return check_future_inputs(
            task, [_stay(weights)], yaib_mimic4_predictions(), YAIB_VALUE_COLUMNS
        )

    def test_later_weight_leaks_into_mortality_inputs(self):
        report = self._check(YAIBMortalityMIMIC4(), [(1, 80), (40, 90)])
        self.assertEqual([f.field for f in report.leaks], ["static/weight"])

    def test_mortality_without_later_weight_passes(self):
        report = self._check(YAIBMortalityMIMIC4(), [(1, 80)])
        self.assertTrue(report.passed)
        self.assertEqual(len(report.findings), 52)

    def test_hourly_task_is_checked_at_several_hours(self):
        report = self._check(YAIBLengthOfStayMIMIC4(), [(1, 80), (20, 90)])
        (leak,) = report.leaks
        # Hours 6, 12, 24 and 48; the weight of hour 20 is the future of two.
        self.assertEqual(
            (leak.field, leak.n_checked, leak.n_leaking), ("static/weight", 4, 2)
        )


class TestPatientOverlap(unittest.TestCase):
    def test_overlap_is_counted_per_pair(self):
        report = check_patient_overlap(
            {"train": ["1", "2"], "val": ["3"], "test": [2, 4]}
        )
        self.assertEqual(
            {f.field: f.n_leaking for f in report.findings},
            {"train/val": 0, "train/test": 1, "val/test": 0},
        )

    def test_empty_part_is_not_a_pass(self):
        self.assertFalse(check_patient_overlap({"train": ["1"], "test": []}).passed)


class Center(FeatureProcessor):
    """Subtracts the mean it learned."""

    def fit(self, samples, field):
        self.mean = float(np.mean([s[field] for s in samples]))

    def process(self, value):
        return torch.tensor([float(value) - self.mean])


class LabTask(BaseTask):
    task_name = "leakage_lab_task"
    input_schema: ClassVar = {"lab": Center}
    output_schema: ClassVar = {"label": "binary"}

    def __call__(self, patient):
        events = patient.get_events("labs")
        return [
            {
                "patient_id": patient.patient_id,
                "lab": float(events[0].value),
                "label": int(float(events[-1].value) > 5),
            }
        ]


class OverlapSplit(Split):
    def split_indices(self, patient_to_index):
        everything = np.arange(len(patient_to_index))
        return [everything, everything[:2]]

    def to_dict(self):
        return {"kind": "overlap"}


class TestProcessorFit(unittest.TestCase):
    samples: ClassVar = [
        {"patient_id": f"p{i}", "lab": float(i), "label": i % 2} for i in range(6)
    ]

    def _builder(self):
        return SampleBuilder(LabTask.input_schema, LabTask.output_schema)

    def test_fitted_on_everything_leaks(self):
        builder = self._builder()
        builder.fit(self.samples)
        report = check_processor_fit(self.samples, [0, 1, 2, 3], builder)
        self.assertEqual(_status(report), {"lab": "leak", "label": "pass"})

    def test_fitted_on_training_samples_passes(self):
        split = PatientSplit((0.7, 0.3), seed=1)
        builder = self._builder()
        builder.fit(self.samples, split=split)
        report = check_processor_fit(self.samples, builder.split_indices[0], builder)
        self.assertTrue(report.passed)

    def test_label_seen_only_in_test_is_not_a_leak(self):
        samples = [{**s, "label": "abc"[i // 2]} for i, s in enumerate(self.samples)]
        builder = SampleBuilder({"lab": Center}, {"label": "multiclass"})

        class TrainFirst(Split):
            def split_indices(self, patient_to_index):
                return [np.arange(4), np.arange(4, 6)]

            def to_dict(self):
                return {}

        builder.fit(samples, split=TrainFirst())
        self.assertTrue(check_processor_fit(samples, range(4), builder).passed)


class TestCheckTask(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rows = [
            f"p{i},{T0 + timedelta(hours=h):%Y-%m-%d %H:%M:%S},{v}"
            for i in range(10)
            for h, v in ((1, i), (30, 10 * (i % 2)))
        ]
        (root / "labs.csv").write_text(
            "patient_id,time,value\n" + "\n".join(rows) + "\n"
        )
        (root / "config.yaml").write_text(
            'version: "1.0"\ntables:\n  labs:\n    file_path: "labs.csv"\n'
            '    patient_id: "patient_id"\n    timestamp: "time"\n    attributes: ["value"]\n'
        )
        self.dataset = BaseDataset(
            root=str(root),
            tables=["labs"],
            dataset_name="leakage",
            config_path=str(root / "config.yaml"),
            cache_dir=str(root / "cache"),
            num_workers=1,
        )

    def test_clean_task_passes_all_checks(self):
        split = PatientSplit((0.6, 0.2, 0.2), seed=0)
        report = check_task(self.dataset, LabTask(), split, _at_cut_lab)
        self.assertTrue(report.passed, report.to_dict())
        self.assertEqual(
            {f.check for f in report.findings},
            {"future_inputs", "patient_overlap", "processor_fit"},
        )
        json.dumps(report.to_dict())

    def test_overlapping_split_is_flagged(self):
        report = check_task(
            self.dataset, LabTask(), OverlapSplit(), part_names=("train", "test")
        )
        self.assertEqual(
            [(f.check, f.field) for f in report.leaks],
            [("patient_overlap", "train/test")],
        )
        self.assertIn("skipped", report.notes[0])

    def _assert_only_the_future_is_unchecked(self, report):
        others = [f for f in report.findings if f.check != "future_inputs"]
        self.assertEqual(
            {f.check for f in others}, {"patient_overlap", "processor_fit"}
        )
        self.assertEqual({f.status for f in others}, {"pass"})
        self.assertFalse(report.passed)
        future = [f for f in report.findings if f.check == "future_inputs"]
        self.assertEqual([f.status for f in future], ["not_checked"])

    def test_skipped_future_check_is_not_a_pass(self):
        split = PatientSplit((0.6, 0.2, 0.2), seed=0)
        report = check_task(self.dataset, LabTask(), split, predictions=None)
        self._assert_only_the_future_is_unchecked(report)
        self.assertIn("skipped", report.notes[0])

    def test_future_check_without_any_prediction_is_not_a_pass(self):
        split = PatientSplit((0.6, 0.2, 0.2), seed=0)
        report = check_task(self.dataset, LabTask(), split, lambda p, s: [])
        self._assert_only_the_future_is_unchecked(report)

    def test_future_check_can_sample_patients(self):
        split = PatientSplit((0.6, 0.2, 0.2), seed=0)
        report = check_task(
            self.dataset, LabTask(), split, _at_cut_lab, n_patients=3, seed=1
        )
        self.assertTrue(report.passed, report.to_dict())
        future = [f for f in report.findings if f.check == "future_inputs"]
        self.assertTrue(future)
        self.assertTrue(all(f.n_checked <= 3 for f in future))

    def test_part_names_must_match_the_split(self):
        split = PatientSplit((0.6, 0.2, 0.2), seed=0)
        with self.assertRaisesRegex(ValueError, "part_names"):
            check_task(self.dataset, LabTask(), split, part_names=("train", "test"))


def _at_cut_lab(patient, sample):
    yield Prediction("only", CUT, {"lab": sample["lab"]})


class TestSame(unittest.TestCase):
    """Value comparison used by the future check."""

    def test_tensor_against_array(self):
        self.assertTrue(_same(np.array([1.0, 2.0]), torch.tensor([1.0, 2.0])))

    def test_mappings_compare_keys_and_values(self):
        self.assertTrue(_same({"a": [1, 2]}, {"a": (1, 2)}))
        self.assertFalse(_same({"a": 1}, {"b": 1}))
        self.assertFalse(_same({"a": 1.0}, {"a": 2.0}))

    def test_shape_change_differs(self):
        self.assertFalse(_same(np.zeros(2), np.zeros(3)))

    def test_float_against_none_differs(self):
        self.assertFalse(_same(1.0, None))


class TestReport(unittest.TestCase):
    def test_empty_report_does_not_pass(self):
        self.assertFalse(LeakageReport([]).passed)

    def test_status(self):
        self.assertEqual(LeakageFinding("future_inputs", "x", 3, 0).status, "pass")


if __name__ == "__main__":
    unittest.main()
