"""In-hospital mortality from the first ICU day on eICU."""

import shutil
import tempfile
import unittest
from pathlib import Path

import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, eICUDataset, get_dataloader
from pyhealth.models import RNN, Transformer
from pyhealth.tasks import (
    InHospitalMortality6hEICU,
    InHospitalMortality12hEICU,
    InHospitalMortality24hEICU,
    InHospitalMortality48hEICU,
    InHospitalMortality72hEICU,
)

EICU_ROOT = Path(__file__).parent.parent.parent / "test-resources" / "core" / "eicudemo"


def _patient(rows, patient_id="p1"):
    """Builds a patient from ``(event_type, attributes)`` rows."""
    columns = sorted({f"{kind}/{key}" for kind, attrs in rows for key in attrs})
    data = {"event_type": [kind for kind, _ in rows], "timestamp": [None] * len(rows)}
    for column in columns:
        kind, key = column.split("/", 1)
        data[column] = [attrs.get(key) if row_kind == kind else None for row_kind, attrs in rows]
    schema = {column: pl.String for column in columns}
    schema.update({"event_type": pl.String, "timestamp": pl.Datetime("ms")})
    return Patient(patient_id, pl.DataFrame(data, schema=schema))


def _stay(stay="s1", hospitalization="h1", visit="1", **overrides):
    attrs = {
        "patientunitstayid": stay, "patienthealthsystemstayid": hospitalization,
        "unitvisitnumber": visit, "age": "64", "unitdischargeoffset": "3000",
        "hospitaldischargestatus": "Alive",
    }
    attrs.update(overrides)
    return ("patient", attrs)


def _dx(code, offset="10", stay="s1"):
    return ("diagnosis", {"patientunitstayid": stay, "diagnosisoffset": offset, "icd9code": code})


def _exam(path, offset="10", stay="s1"):
    return ("physicalexam", {"patientunitstayid": stay, "physicalexamoffset": offset, "physicalexampath": path})


def _drug(name, offset="10", stay="s1", cancelled="No"):
    return ("medication", {"patientunitstayid": stay, "drugstartoffset": offset, "drugname": name,
                           "drugordercancelled": cancelled})


def run(*rows):
    return InHospitalMortality24hEICU()(_patient(list(rows)))


class TestCohort(unittest.TestCase):
    def test_label_and_inputs(self):
        (sample,) = run(_stay(hospitaldischargestatus="Expired"), _dx("518.81"), _exam("a|b"), _drug("ASPIRIN"))
        self.assertEqual(
            (sample["mortality"], sample["conditions"], sample["procedures"], sample["drugs"], sample["visit_id"]),
            (1, ["518.81"], ["a|b"], ["ASPIRIN"], "s1"),
        )
        (sample,) = run(_stay(), _dx("401.9"))
        self.assertEqual(sample["mortality"], 0)

    def test_only_the_first_day_is_seen(self):
        (sample,) = run(
            _stay(), _dx("before", "-600"), _dx("at", "1440"), _dx("after", "1441"), _dx("unknown", None),
            _exam("late", "2000"), _drug("late", "1500"), _drug("cancelled", "5", cancelled="Yes"),
        )
        self.assertEqual(sorted(sample["conditions"]), ["at", "before"])
        self.assertEqual((sample["procedures"], sample["drugs"]), (["none_recorded"], ["none_recorded"]))

    def test_one_sample_per_hospitalization_from_its_first_icu_stay(self):
        samples = run(
            _stay("s2", "h1", "2"), _stay("s1", "h1", "1"), _stay("s3", "h2", "1", hospitaldischargestatus="Expired"),
            _dx("first", stay="s1"), _dx("second", stay="s2"), _dx("other", stay="s3"),
        )
        got = {s["visit_id"]: (s["conditions"], s["mortality"]) for s in samples}
        self.assertEqual(got, {"s1": (["first"], 0), "s3": (["other"], 1)})

    def test_who_is_left_out(self):
        for override in (
            {"age": "17"}, {"age": ""}, {"age": None}, {"unitdischargeoffset": "1439"},
            {"unitdischargeoffset": None}, {"hospitaldischargestatus": ""}, {"hospitaldischargestatus": None},
        ):
            with self.subTest(override=override):
                self.assertEqual(run(_stay(**override), _dx("x")), [])
        for override in ({"age": "18"}, {"age": "> 89"}, {"unitdischargeoffset": "1440"}):
            with self.subTest(override=override):
                self.assertEqual(len(run(_stay(**override), _dx("x"))), 1)
        self.assertEqual(run(_stay()), [])  # nothing recorded


class TestLandmarkVariants(unittest.TestCase):
    CASES = (
        (InHospitalMortality6hEICU, 6), (InHospitalMortality12hEICU, 12),
        (InHospitalMortality48hEICU, 48), (InHospitalMortality72hEICU, 72),
    )

    def test_each_variant_has_its_window_and_name(self):
        for task, hours in self.CASES:
            with self.subTest(hours=hours):
                self.assertEqual(task.WINDOW_MINUTES, hours * 60)
                self.assertEqual(task.task_name, f"InHospitalMortality{hours}hEICU")
                self.assertEqual(task.__name__, task.task_name)
                self.assertTrue(issubclass(task, InHospitalMortality24hEICU))

    def test_records_and_stays_are_cut_at_each_landmark(self):
        for task, hours in self.CASES:
            end = hours * 60
            with self.subTest(hours=hours):
                rows = [_stay(unitdischargeoffset=str(end)), _dx("inside", str(end)), _dx("outside", str(end + 1))]
                (sample,) = task()(_patient(rows))
                self.assertEqual(sample["conditions"], ["inside"])
                rows = [_stay(unitdischargeoffset=str(end - 1)), _dx("inside")]
                self.assertEqual(task()(_patient(rows)), [])  # left the ICU before the landmark


class TestOnData(unittest.TestCase):
    def test_the_demo_dataset_and_sequence_models(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        dataset = eICUDataset(
            root=str(EICU_ROOT), tables=["diagnosis", "medication", "physicalExam"], cache_dir=directory
        )
        task = InHospitalMortality24hEICU()
        samples = [s for patient in dataset.iter_patients() for s in task(patient)]
        self.assertGreater(len(samples), 0)
        stays = pl.read_csv(EICU_ROOT / "patient.csv", infer_schema_length=0)
        status = dict(zip(stays["patientunitstayid"], stays["hospitaldischargestatus"]))
        for sample in samples:
            self.assertEqual(sample["mortality"], int(status[sample["visit_id"]] == "Expired"))
        # a stay with a single kind of record still trains the usual models
        filler = {"patient_id": "x", "visit_id": "x", "conditions": ["a"], "procedures": ["none_recorded"],
                  "drugs": ["none_recorded"], "mortality": 1}
        built = create_sample_dataset(
            [filler, {**filler, "patient_id": "y", "visit_id": "y", "mortality": 0}],
            task.input_schema, task.output_schema,
        )
        for model in (RNN(built), Transformer(built)):
            out = model(**next(iter(get_dataloader(built, 2))))
            self.assertEqual(tuple(out["y_prob"].shape), (2, 1))


if __name__ == "__main__":
    unittest.main()
