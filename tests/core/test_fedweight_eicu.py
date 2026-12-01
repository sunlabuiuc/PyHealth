import math
import shutil
import tempfile
import unittest
from pathlib import Path

import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import eICUDataset
from pyhealth.tasks import FedWeightMortalityEICU

EICU_ROOT = Path(__file__).parent.parent.parent / "test-resources" / "core" / "eicudemo"


def _patient(rows, patient_id="p1"):
    """Builds a patient from ``(event_type, attributes)`` rows."""
    columns = sorted({f"{kind}/{key}" for kind, attrs in rows for key in attrs})
    data = {"event_type": [kind for kind, _ in rows], "timestamp": [None] * len(rows)}
    for column in columns:
        kind, key = column.split("/", 1)
        data[column] = [
            attrs.get(key) if row_kind == kind else None for row_kind, attrs in rows
        ]
    schema = {column: pl.String for column in columns}
    schema.update({"event_type": pl.String, "timestamp": pl.Datetime("ms")})
    return Patient(patient_id, pl.DataFrame(data, schema=schema))


def _stay(stay_id="s1", **overrides):
    attrs = {
        "patientunitstayid": stay_id,
        "hospitalid": "167",
        "age": "64",
        "gender": "Female",
        "ethnicity": "Caucasian",
        "admissionweight": "70",
        "admissionheight": "170",
        "unitdischargeoffset": "3000",
        "unitdischargestatus": "Expired",
    }
    attrs.update(overrides)
    return ("patient", attrs)


def _drug(stay_id, hicl, start, cancelled="No"):
    return (
        "medication",
        {
            "patientunitstayid": stay_id,
            "drughiclseqno": hicl,
            "drugstartoffset": start,
            "drugordercancelled": cancelled,
        },
    )


def _lab(stay_id, name, value, offset):
    return (
        "lab",
        {
            "patientunitstayid": stay_id,
            "labname": name,
            "labresult": value,
            "labresultoffset": offset,
        },
    )


def _samples(rows, labs=("BUN", "lactate")):
    return FedWeightMortalityEICU(labs=labs)(_patient(rows))


class TestFedWeightMortalityEICU(unittest.TestCase):
    def test_builds_the_features_of_the_first_48_hours(self):
        rows = [
            _stay(),
            _drug("s1", "2812.0", "10"),
            _drug("s1", "1000", "2879"),
            _drug("s1", "2812", "100"),
            _drug("s1", "3000", "2880"),
            _drug("s1", "4000", "-5"),
            _drug("s1", "5000", "20", cancelled="Yes"),
            _drug("s1", None, "20"),
            _drug("other", "6000", "20"),
            _lab("s1", "BUN", "20", "0"),
            _lab("s1", "BUN", "30", "60"),
            _lab("s1", "BUN", "90", "3000"),
            _lab("s1", "creatinine", "1.0", "60"),
        ]
        (sample,) = _samples(rows)
        self.assertEqual(
            sample["codes"],
            [
                "age:4",
                "sex:Female",
                "bmi:1",
                "ethnicity:Caucasian",
                "drug:1000",
                "drug:2812",
            ],
        )
        self.assertEqual(sample["labs"][0], 25.0)
        self.assertTrue(math.isnan(sample["labs"][1]))
        self.assertEqual(
            (sample["visit_id"], sample["hospital_id"], sample["mortality"]),
            ("s1", "167", 1),
        )

    def test_window_edges(self):
        rows = [
            _stay(unitdischargeoffset="2880"),
            _drug("s1", "1", "0"),
            _drug("s1", "2", "2880"),
            _lab("s1", "BUN", "10", "2879"),
            _lab("s1", "BUN", "50", "2880"),
        ]
        (sample,) = _samples(rows)
        self.assertEqual(sample["codes"][-1], "drug:1")
        self.assertNotIn("drug:2", sample["codes"])
        self.assertEqual(sample["labs"][0], 10.0)

    def test_demographic_bins(self):
        cases = {
            ("29", "Male", "40", "170"): ["age:0", "sex:Male", "bmi:0"],
            ("> 89", "Male", "100", "170"): ["age:7", "sex:Male", "bmi:3"],
            ("89", "Female", "", "170"): ["age:6", "sex:Female"],
            ("30", "Female", "70", "0"): ["age:1", "sex:Female"],
        }
        for (age, sex, weight, height), expected in cases.items():
            with self.subTest(age=age, weight=weight):
                stay = _stay(
                    age=age,
                    gender=sex,
                    admissionweight=weight,
                    admissionheight=height,
                    ethnicity="Other/Unknown",
                )
                (sample,) = _samples([stay])
                self.assertEqual(sample["codes"], expected)

    def test_label_and_eligibility(self):
        (alive,) = _samples([_stay(unitdischargestatus="Alive")])
        self.assertEqual(alive["mortality"], 0)
        dropped = {
            "short stay": _stay(unitdischargeoffset="2879"),
            "no status": _stay(unitdischargestatus=None),
            "no hospital": _stay(hospitalid=None),
            "no age": _stay(age=""),
            "unknown sex": _stay(gender="Unknown"),
            "no stay id": _stay(stay_id=None),
        }
        for name, stay in dropped.items():
            with self.subTest(name):
                self.assertEqual(_samples([stay]), [])

    def test_one_sample_per_stay_with_its_own_events(self):
        rows = [
            _stay("s1"),
            _stay("s2", hospitalid="420", unitdischargestatus="Alive"),
            _drug("s1", "1", "0"),
            _drug("s2", "2", "0"),
            _lab("s2", "lactate", "3.5", "10"),
        ]
        first, second = _samples(rows)
        self.assertEqual(first["codes"][-1], "drug:1")
        self.assertEqual(second["codes"][-1], "drug:2")
        self.assertEqual(second["hospital_id"], "420")
        self.assertEqual(second["labs"][1], 3.5)
        self.assertTrue(math.isnan(first["labs"][1]))

    def test_rejects_bad_lab_lists(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            FedWeightMortalityEICU(labs=())
        with self.assertRaisesRegex(ValueError, "repeated"):
            FedWeightMortalityEICU(labs=("BUN", "BUN"))


class TestFedWeightMortalityEICUDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache_dir = tempfile.mkdtemp()
        dataset = eICUDataset(
            root=str(EICU_ROOT),
            tables=["medication", "lab"],
            cache_dir=cls.cache_dir,
            num_workers=1,
        )
        cls.samples = dataset.set_task(FedWeightMortalityEICU(), num_workers=1)

    @classmethod
    def tearDownClass(cls):
        cls.samples.close()
        shutil.rmtree(cls.cache_dir, ignore_errors=True)

    def test_samples_are_standardized_and_carry_their_site(self):
        self.assertGreater(len(self.samples), 0)
        labs = [self.samples[i]["labs"] for i in range(len(self.samples))]
        self.assertTrue(all(len(row) == 12 for row in labs))
        self.assertFalse(any(math.isnan(v) for row in labs for v in row.tolist()))
        self.assertTrue(
            all(self.samples[i]["hospital_id"] for i in range(len(self.samples)))
        )
        vocab = self.samples.input_processors["codes"].label_vocab
        self.assertTrue(any(str(token).startswith("drug:") for token in vocab))
        labels = {int(self.samples[i]["mortality"]) for i in range(len(self.samples))}
        self.assertTrue(labels <= {0, 1})


if __name__ == "__main__":
    unittest.main()
