"""Tests for the next-visit heart failure prediction tasks.

Contributor: Derek Jiu (GitHub: DerekJiu)
Paper: "Context-aware Health Event Prediction via Transition Functions on
    Dynamic Disease Graphs" (CHET; Lu, Han and Ning, AAAI 2022),
    https://arxiv.org/abs/2112.05195

All patients are small synthetic in-memory records; no MIMIC data is read.
"""

import itertools
import pickle
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import BaseDataset, create_sample_dataset, get_dataloader
from pyhealth.models import CHET
from pyhealth.tasks import (
    NextVisitHeartFailurePredictionMIMIC3,
    NextVisitHeartFailurePredictionMIMIC4,
)

# (hadm_id, admittime, codes); for MIMIC-IV each code is (code, icd_version).
Visit = tuple[Any, datetime | None, list[Any]]

T1 = datetime(2100, 1, 1, tzinfo=UTC)
T2 = datetime(2100, 1, 11, tzinfo=UTC)
T3 = datetime(2100, 1, 11, 12, tzinfo=UTC)  # half a day after T2
T4 = datetime(2100, 3, 1, tzinfo=UTC)
# PyHealth gives diagnosis rows the discharge time. It is the same for all rows
# here, so only the admission times can tell a task the order of the visits.
DISCHARGE = datetime(2100, 12, 31, tzinfo=UTC)

BOTH_TASKS = (
    NextVisitHeartFailurePredictionMIMIC3,
    NextVisitHeartFailurePredictionMIMIC4,
)


def make_patient(
    visits: list[Visit], mimic4: bool = False, patient_id: str = "p1"
) -> Patient:
    """Builds a synthetic Patient with admissions and diagnoses_icd events."""
    rows: list[dict[str, Any]] = []
    for hadm_id, admittime, codes in visits:
        rows.append(
            {
                "event_type": "admissions",
                "timestamp": admittime,
                "admissions/hadm_id": hadm_id,
            }
        )
        for code in codes:
            row = {
                "event_type": "diagnoses_icd",
                "timestamp": DISCHARGE,
                "diagnoses_icd/hadm_id": hadm_id,
            }
            if mimic4:
                row["diagnoses_icd/icd_code"] = code[0]
                row["diagnoses_icd/icd_version"] = code[1]
            else:
                row["diagnoses_icd/icd9_code"] = code
            rows.append(row)
    return Patient(patient_id=patient_id, data_source=pl.DataFrame(rows))


def run_mimic3(visits: list[Visit], **settings: Any) -> list[dict[str, Any]]:
    """Returns the samples of the MIMIC-III task for one synthetic patient."""
    return NextVisitHeartFailurePredictionMIMIC3(**settings)(make_patient(visits))


def run_mimic4(visits: list[Visit], **settings: Any) -> list[dict[str, Any]]:
    """Returns the samples of the MIMIC-IV task for one synthetic patient."""
    task = NextVisitHeartFailurePredictionMIMIC4(**settings)
    return task(make_patient(visits, mimic4=True))


def sample(conditions: list[list[str]], label: int, **extra: Any) -> dict[str, Any]:
    """Returns the complete sample that a task should give for patient p1."""
    return {
        "patient_id": "p1",
        "conditions": conditions,
        "heart_failure": label,
        **extra,
    }


class TestNextVisitHeartFailurePredictionMIMIC3(unittest.TestCase):
    def test_label_says_whether_next_visit_has_heart_failure(self):
        for codes, label in [
            (["5849", "4280"], 1),
            (["42823", "5849"], 1),
            (["5849"], 0),
        ]:
            with self.subTest(codes=codes):
                samples = run_mimic3([("h1", T1, ["4019"]), ("h2", T2, codes)])
                self.assertEqual(samples, [sample([["4019"]], label)])
                self.assertIs(type(samples[0]["heart_failure"]), int)

    def test_earlier_heart_failure_is_input_not_label(self):
        visits = [("h1", T1, ["4280", "4019"]), ("h2", T2, ["25000"])]
        self.assertEqual(run_mimic3(visits), [sample([["4280", "4019"]], 0)])

    def test_other_codes_are_not_heart_failure(self):
        # The first two contain 428, the third is atrial fibrillation, and the
        # others are heart failure that the paper's 428* rule leaves out.
        for code in ["V4280", "64281", "42731", "40291", "39891"]:
            with self.subTest(code=code):
                samples = run_mimic3([("h1", T1, ["4019"]), ("h2", T2, [code])])
                self.assertEqual(samples, [sample([["4019"]], 0)])

    def test_single_visit_gives_no_sample(self):
        self.assertEqual(run_mimic3([("h1", T1, ["4280"])]), [])

    def test_admissions_are_sorted_by_time(self):
        visits = [("h3", T3, ["4280"]), ("h1", T1, ["4019"]), ("h2", T2, ["25000"])]
        self.assertEqual(run_mimic3(visits), [sample([["4019"], ["25000"]], 1)])

    def test_time_ties_are_broken_by_hadm_id_whatever_the_row_order(self):
        # As strings, "10" comes before "9".
        visits = [(9, T2, ["4280"]), (10, T2, ["25000"]), (11, T1, ["4019"])]
        for ordered in (visits, visits[::-1]):
            with self.subTest(first=ordered[0][0]):
                self.assertEqual(
                    run_mimic3(ordered), [sample([["4019"], ["25000"]], 1)]
                )

    def test_repeated_last_admission_does_not_leak_into_inputs(self):
        for repeat_time in (T2, T3):
            with self.subTest(repeat_time=repeat_time):
                visits = [("h1", T1, ["4019"]), ("h2", T2, ["4280"])]
                samples = run_mimic3(
                    [*visits, ("h2", repeat_time, [])], include_visit_gaps=True
                )
                self.assertEqual(samples, [sample([["4019"]], 1, visit_gaps=[0.0])])

    def test_repeated_admission_is_placed_at_its_earliest_time(self):
        # h1 is listed at T3, T1 and without a time, so it comes before h2.
        visits = [
            ("h1", T3, ["4019"]),
            ("h2", T2, ["4280"]),
            ("h1", T1, []),
            ("h1", None, []),
        ]
        self.assertEqual(run_mimic3(visits), [sample([["4019"]], 1)])

    def test_hadm_id_matches_across_column_types(self):
        rows = make_patient([(100, T1, ["4019"]), (200, T2, ["4280"])]).data_source
        types = (pl.Int64, pl.Float64, pl.String)
        for admission_type, diagnosis_type in itertools.product(types, types):
            with self.subTest(admissions=admission_type, diagnoses=diagnosis_type):
                typed = rows.with_columns(
                    pl.col("admissions/hadm_id").cast(admission_type),
                    pl.col("diagnoses_icd/hadm_id").cast(diagnosis_type),
                )
                task = NextVisitHeartFailurePredictionMIMIC3()
                self.assertEqual(task(Patient("p1", typed)), [sample([["4019"]], 1)])

    def test_unusable_admissions_are_not_visits(self):
        # Each would change the target or the inputs if it counted as a visit.
        for name, unusable in [
            ("no admission time", ("h3", None, ["4280"])),
            ("no hadm_id", (None, T3, ["4280"])),
            ("no diagnosis rows", ("h3", T3, [])),
            ("only missing codes", ("h3", T3, [None, "", "  "])),
        ]:
            with self.subTest(name):
                visits = [("h1", T1, ["4019"]), ("h2", T2, ["5849"]), unusable]
                self.assertEqual(run_mimic3(visits), [sample([["4019"]], 0)])

    def test_messy_codes_are_cleaned(self):
        # Each code is used in the history and in the target visit.
        for raw, cleaned, label in [
            ("428.0", "4280", 1),
            ("  4280 ", "4280", 1),
            (4280, "4280", 1),
            ("v42.80", "V4280", 0),
            ("038.9", "0389", 0),
            ("e880.9", "E8809", 0),
        ]:
            with self.subTest(raw=raw):
                samples = run_mimic3([("h1", T1, [raw]), ("h2", T2, [raw])])
                self.assertEqual(samples, [sample([[cleaned]], label)])

    def test_missing_and_repeated_codes_are_dropped_within_a_visit(self):
        codes = [None, "4280", "", "4019", "428.0", "4280"]
        samples = run_mimic3([("h1", T1, codes), ("h2", T2, ["25000"])])
        self.assertEqual(samples, [sample([["4280", "4019"]], 0)])

    def test_three_digit_codes_shorten_inputs_and_keep_the_label(self):
        history = ("h1", T1, ["4280", "4289", "E8809", "V5861"])
        for target, label in [("42823", 1), ("V4280", 0)]:
            with self.subTest(target=target):
                samples = run_mimic3(
                    [history, ("h2", T2, [target])], code_level="3digit"
                )
                self.assertEqual(samples, [sample([["428", "E880", "V58"]], label)])

    def test_all_prefixes_labels_each_sample_from_its_own_next_visit(self):
        visits = [
            ("h1", T1, ["4019"]),
            ("h2", T2, ["4280", "4019"]),
            ("h3", T3, ["25000"]),
            ("h4", T4, ["4289"]),
        ]
        samples = run_mimic3(
            visits, sample_mode="all_prefixes", max_visits=2, include_visit_gaps=True
        )
        self.assertEqual(
            samples,
            [
                sample([["4019"]], 1, visit_gaps=[0.0]),
                sample([["4019"], ["4280", "4019"]], 0, visit_gaps=[0.0, 10.0]),
                sample([["4280", "4019"], ["25000"]], 1, visit_gaps=[0.0, 0.5]),
            ],
        )

    def test_min_visits_counts_the_target_visit(self):
        visits = [("h1", T1, ["4019"]), ("h2", T2, ["5849"]), ("h3", T3, ["4280"])]
        self.assertEqual(len(run_mimic3(visits, min_visits=3)), 1)
        self.assertEqual(run_mimic3(visits, min_visits=4), [])
        # It counts all visits of the patient, not those before each target.
        samples = run_mimic3(visits, min_visits=3, sample_mode="all_prefixes")
        self.assertEqual(len(samples), 2)

    def test_max_visits_and_visit_gaps(self):
        # h3 and h2 are on the same day; the time decides, not the hadm_id.
        visits = [
            ("h1", T1, ["4019"]),
            ("h3", T2, ["5849"]),
            ("h2", T3, ["25000"]),
            ("h4", T4, ["4280"]),
        ]
        for max_visits, conditions, gaps in [
            (None, [["4019"], ["5849"], ["25000"]], [0.0, 10.0, 0.5]),
            (4, [["4019"], ["5849"], ["25000"]], [0.0, 10.0, 0.5]),
            (2, [["5849"], ["25000"]], [0.0, 0.5]),
            (1, [["25000"]], [0.0]),
        ]:
            with self.subTest(max_visits=max_visits):
                samples = run_mimic3(
                    visits, max_visits=max_visits, include_visit_gaps=True
                )
                self.assertEqual(samples, [sample(conditions, 1, visit_gaps=gaps)])


class TestNextVisitHeartFailurePredictionMIMIC4(unittest.TestCase):
    def test_label_rule_depends_on_the_icd_version(self):
        # The code is the target visit's only one. If a target without a mapped
        # code were dropped, h2 would become the target.
        history = [("h1", T1, [(" 401.9", 9)]), ("h2", T2, [("25000", 9)])]
        for code, version, label in [
            ("42823", 9, 1),
            (" 428.0", 9, 1),
            ("V4280", 9, 0),
            ("42731", 9, 0),
            ("40291", 9, 0),  # hypertensive heart disease with heart failure
            ("39891", 9, 0),  # rheumatic heart failure
            ("I509", 10, 1),
            ("I50810", 10, 1),  # not in the mapping
            ("I5084", 10, 1),  # not in the mapping
            ("i50.810 ", 10, 1),
            ("I110", 10, 0),  # the same two kinds in ICD-10
            ("I130", 10, 0),
            ("I132", 10, 0),
            ("I0981", 10, 0),
            ("I97130", 10, 0),  # heart failure after surgery
            ("I519", 10, 0),
            ("4280", 10, 0),  # not an ICD-10 code
            ("I509", 9, 0),  # not an ICD-9 code
        ]:
            with self.subTest(code=code, version=version):
                visits = [*history, ("h3", T3, [(code, version)])]
                self.assertEqual(
                    run_mimic4(visits), [sample([["4019"], ["25000"]], label)]
                )

    def test_icd10_history_codes_become_undotted_icd9(self):
        for icd10, full, three_digit in [
            ("I509", "4289", "428"),
            (" i50.20", "42820", "428"),
            ("E119", "25000", "250"),  # an ICD-10 E code is not an ICD-9 E code
            ("W19XXXA", "E8889", "E888"),
        ]:
            visits = [("h1", T1, [(icd10, 10)]), ("h2", T2, [("4019", 9)])]
            for code_level, expected in [("full", full), ("3digit", three_digit)]:
                with self.subTest(icd10=icd10, code_level=code_level):
                    self.assertEqual(
                        run_mimic4(visits, code_level=code_level),
                        [sample([[expected]], 0)],
                    )

    def test_codes_that_cannot_be_mapped_are_left_out_of_inputs(self):
        # CrossMap returns nothing for the first two and "NoD.x" for Y95, because
        # the icd-mappings table has "NoDx" there.
        for code in ["I50810", "U071", "Y95"]:
            with self.subTest(code=code):
                visits = [
                    ("h1", T1, [(code, 10), ("I10", 10)]),
                    ("h2", T2, [("25000", 9)]),
                ]
                self.assertEqual(run_mimic4(visits), [sample([["4019"]], 0)])

    def test_history_visit_without_input_codes_is_left_out(self):
        # h2 still counts for min_visits, but not for max_visits or the gaps.
        visits = [
            ("h1", T1, [("4019", 9)]),
            ("h2", T2, [("I50810", 10)]),
            ("h3", T3, [("25000", 9)]),
            ("h4", T4, [("I509", 10)]),
        ]
        self.assertEqual(
            run_mimic4(visits, min_visits=4, max_visits=2, include_visit_gaps=True),
            [sample([["4019"], ["25000"]], 1, visit_gaps=[0.0, 10.5])],
        )

    def test_target_without_usable_history_gives_no_sample(self):
        visits = [
            ("h1", T1, [("I50810", 10)]),
            ("h2", T2, [("4280", 9)]),
            ("h3", T3, [("4019", 9)]),
        ]
        self.assertEqual(run_mimic4(visits[:2]), [])
        # The target h2 has no usable history, the target h3 has h2.
        self.assertEqual(
            run_mimic4(visits, sample_mode="all_prefixes"), [sample([["4280"]], 0)]
        )

    def test_icd_version_may_be_int_float_or_string(self):
        for nine, ten in [(9, 10), (9.0, 10.0), ("9", "10"), ("9.0", "10.0")]:
            with self.subTest(nine=nine, ten=ten):
                # I509 becomes 4289, so h1 has that code twice.
                visits = [
                    ("h1", T1, [("I509", ten), ("4019", nine), ("4289", nine)]),
                    ("h2", T2, [("I50810", ten)]),
                ]
                self.assertEqual(run_mimic4(visits), [sample([["4289", "4019"]], 1)])

    def test_rows_without_a_code_are_ignored(self):
        for code, version in itertools.product([None, ""], [9, 10]):
            with self.subTest(code=code, version=version):
                visits = [
                    ("h1", T1, [("4019", 9)]),
                    ("h2", T2, [("25000", 9)]),
                    ("h3", T3, [(code, version)]),  # not a visit
                ]
                self.assertEqual(run_mimic4(visits), [sample([["4019"]], 0)])

    def test_rows_with_unknown_icd_version_are_ignored(self):
        for nine, unknown in [(9, 11), (9, None), (9.0, float("nan")), ("9", "")]:
            with self.subTest(unknown=unknown):
                visits = [
                    ("h1", T1, [("4280", unknown), ("4019", nine)]),
                    ("h2", T2, [("I509", unknown), ("25000", nine)]),
                    ("h3", T3, [("4280", unknown)]),  # not a visit
                ]
                self.assertEqual(run_mimic4(visits), [sample([["4019"]], 0)])


class TestBothTasks(unittest.TestCase):
    """What the two tasks share: settings, schemas, pickling, cache keys and training."""

    def setUp(self):
        codes = {
            NextVisitHeartFailurePredictionMIMIC3: ("4289", "4280"),
            NextVisitHeartFailurePredictionMIMIC4: (("I509", 10), ("I50810", 10)),
        }
        self.patients = {
            task_class: make_patient(
                [("h1", T1, [history]), ("h2", T2, [target])],
                mimic4=task_class is NextVisitHeartFailurePredictionMIMIC4,
            )
            for task_class, (history, target) in codes.items()
        }

    def test_name_and_schemas(self):
        for task_class in BOTH_TASKS:
            with self.subTest(task=task_class.__name__):
                with_gaps = task_class(include_visit_gaps=True)
                default = task_class()  # made second: must not inherit the gaps
                self.assertEqual(default.task_name, task_class.__name__)
                self.assertIsNone(default.max_visits)
                self.assertEqual(
                    with_gaps.input_schema,
                    {"conditions": "nested_sequence", "visit_gaps": "tensor"},
                )
                self.assertEqual(
                    default.input_schema, {"conditions": "nested_sequence"}
                )
                self.assertEqual(default.output_schema, {"heart_failure": "binary"})

    def test_invalid_settings_are_rejected(self):
        for task_class, (name, value) in itertools.product(
            BOTH_TASKS,
            [
                ("min_visits", 1),
                ("max_visits", 0),
                ("code_level", "chapter"),
                ("sample_mode", "random"),
            ],
        ):
            with (
                self.subTest(task=task_class.__name__, setting=name),
                self.assertRaises(ValueError),
            ):
                task_class(**{name: value})

    def test_pickled_task_gives_the_same_samples(self):
        expected = [sample([["428"]], 1, visit_gaps=[0.0])]
        for task_class, patient in self.patients.items():
            task = task_class(code_level="3digit", include_visit_gaps=True)
            for state in ("before use", "after use"):
                with self.subTest(task=task_class.__name__, state=state):
                    restored = pickle.loads(pickle.dumps(task))
                    self.assertEqual(restored(patient), expected)
                    self.assertEqual(task(patient), expected)  # now it is used

    def test_cache_directory_depends_only_on_the_settings(self):
        # The method only reads the dataset's cache_dir and creates nothing.
        dataset = SimpleNamespace(cache_dir=Path("cache"))
        settings = [
            {},
            {"min_visits": 3},
            {"max_visits": 5},
            {"code_level": "3digit"},
            {"sample_mode": "all_prefixes"},
            {"include_visit_gaps": True},
        ]
        directories = set()
        for task_class, kwargs in itertools.product(BOTH_TASKS, settings):
            with self.subTest(task=task_class.__name__, settings=kwargs):
                used = task_class(**kwargs)
                used(self.patients[task_class])
                directory = BaseDataset._task_cache_dir(dataset, used)
                unused = task_class(**kwargs)
                self.assertEqual(
                    directory, BaseDataset._task_cache_dir(dataset, unused)
                )
                self.assertNotIn(directory, directories)
                directories.add(directory)

    def test_samples_of_several_patients_train_chet(self):
        torch.manual_seed(0)
        task = NextVisitHeartFailurePredictionMIMIC4()
        samples = []
        for patient_id, second_visit, target in [
            ("a", [("I509", 10), ("4019", 9)], "I50810"),
            ("b", [("5849", 9)], "I110"),
            ("c", [("4280", 9), ("E119", 10)], "I509"),
        ]:
            visits = [
                ("h1", T1, [("4019", 9), ("25000", 9)]),
                ("h2", T2, second_visit),
                ("h3", T3, [(target, 10)]),
            ]
            samples += task(make_patient(visits, mimic4=True, patient_id=patient_id))
        labels = {s["patient_id"]: s["heart_failure"] for s in samples}
        self.assertEqual(labels, {"a": 1, "b": 0, "c": 1})

        dataset = create_sample_dataset(samples, task.input_schema, task.output_schema)
        model = CHET(dataset, code_size=4, graph_size=4, hidden_dim=8, dropout=0.0)
        batch = next(iter(get_dataloader(dataset, batch_size=len(samples))))
        loss = model(**batch)["loss"]
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        gradient = model.c_embeddings.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
