import shutil
import tempfile
import unittest
from pathlib import Path

import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import eICUDataset
from pyhealth.tasks import DiffmvLengthOfStayEICU

EICU_ROOT = Path(__file__).parent.parent.parent / "test-resources" / "core" / "eicudemo"
DAY = 24 * 60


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


def _stay(stay_id, year="2014", system="1", number="1", minutes=str(2 * DAY)):
    return (
        "patient",
        {
            "patientunitstayid": stay_id,
            "hospitaldischargeyear": year,
            "patienthealthsystemstayid": system,
            "unitvisitnumber": number,
            "unitdischargeoffset": minutes,
        },
    )


def _diagnosis(stay_id, text):
    return ("diagnosis", {"patientunitstayid": stay_id, "diagnosisstring": text})


def _exam(stay_id, path):
    return ("physicalexam", {"patientunitstayid": stay_id, "physicalexampath": path})


def _drug(stay_id, hicl, cancelled="No"):
    return (
        "medication",
        {
            "patientunitstayid": stay_id,
            "drughiclseqno": hicl,
            "drugordercancelled": cancelled,
        },
    )


def _samples(rows):
    return DiffmvLengthOfStayEICU()(_patient(rows))


class TestDiffmvLengthOfStayEICU(unittest.TestCase):
    def test_builds_views_and_history_in_stay_order(self):
        rows = [
            _stay("late", year="2015", minutes=str(3 * DAY)),
            _stay("second", system="1", number="2", minutes="100"),
            _stay("first", system="1", number="1"),
            _diagnosis("first", "sepsis"),
            _diagnosis("first", "sepsis"),
            _diagnosis("first", "ards"),
            _exam("first", "notes/GCS"),
            _drug("first", "2812.0"),
            _drug("second", "100"),
            _exam("late", "notes/HR"),
        ]
        first, second, late = _samples(rows)
        self.assertEqual(
            [first["visit_id"], second["visit_id"], late["visit_id"]],
            ["first", "second", "late"],
        )
        self.assertEqual(first["conditions"], [["ards", "sepsis"]])
        self.assertEqual(first["procedures"], [["notes/GCS"]])
        self.assertEqual(first["drugs"], [["2812"]])
        self.assertEqual(second["conditions"], [["ards", "sepsis"], []])
        self.assertEqual(second["drugs"], [["2812"], ["100"]])
        self.assertEqual(late["procedures"], [["notes/GCS"], [], ["notes/HR"]])
        self.assertEqual([s["los"] for s in (first, second, late)], [2, 0, 3])
        self.assertTrue(all(s["patient_id"] == "p1" for s in (first, second, late)))

    def test_views_stay_aligned_and_missing_views_are_empty(self):
        rows = [_stay("a"), _stay("b", number="2"), _drug("a", "1"), _exam("b", "x")]
        for sample in _samples(rows):
            lengths = {
                len(sample[key]) for key in ("conditions", "procedures", "drugs")
            }
            self.assertEqual(len(lengths), 1)
        self.assertEqual(_samples(rows)[1]["drugs"], [["1"], []])

    def test_stays_without_codes_are_skipped_everywhere(self):
        rows = [_stay("empty"), _stay("coded", number="2"), _diagnosis("coded", "x")]
        (sample,) = _samples(rows)
        self.assertEqual(sample["visit_id"], "coded")
        self.assertEqual(sample["conditions"], [["x"]])

    def test_stay_without_length_is_history_only(self):
        rows = [
            _stay("a", minutes=None),
            _stay("b", number="2", minutes="-5"),
            _stay("c", number="3"),
            _diagnosis("a", "x"),
            _diagnosis("b", "y"),
            _diagnosis("c", "z"),
        ]
        (sample,) = _samples(rows)
        self.assertEqual(sample["visit_id"], "c")
        self.assertEqual(sample["conditions"], [["x"], ["y"], ["z"]])

    def test_drug_codes(self):
        rows = [
            _stay("a"),
            _drug("a", "7.0"),
            _drug("a", "8", cancelled="Yes"),
            _drug("a", None),
            _drug("a", "nan"),
            _drug("a", "inf"),
            _drug("a", "0"),
            _drug("other", "9"),
        ]
        (sample,) = _samples(rows)
        self.assertEqual(sample["drugs"], [["7"]])

    def test_length_of_stay_classes(self):
        cases = {
            "0": 0,
            str(DAY - 1): 0,
            str(DAY): 1,
            str(8 * DAY): 8,
            str(15 * DAY): 9,
        }
        for minutes, label in cases.items():
            with self.subTest(minutes=minutes):
                (sample,) = _samples(
                    [_stay("a", minutes=minutes), _diagnosis("a", "x")]
                )
                self.assertEqual(sample["los"], label)

    def test_stay_without_id_is_skipped(self):
        rows = [_stay(None), _stay("b", number="2"), _diagnosis("b", "x")]
        (sample,) = _samples(rows)
        self.assertEqual(sample["visit_id"], "b")


class TestDiffmvLengthOfStayEICUDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache_dir = tempfile.mkdtemp()
        dataset = eICUDataset(
            root=str(EICU_ROOT),
            tables=["diagnosis", "physicalexam", "medication"],
            cache_dir=cls.cache_dir,
            num_workers=1,
        )
        cls.samples = dataset.set_task(DiffmvLengthOfStayEICU(), num_workers=1)

    @classmethod
    def tearDownClass(cls):
        cls.samples.close()
        shutil.rmtree(cls.cache_dir, ignore_errors=True)

    def test_samples_have_aligned_views_with_some_missing(self):
        self.assertGreater(len(self.samples), 0)
        keys = ("conditions", "procedures", "drugs")
        missing = 0
        for i in range(len(self.samples)):
            sample = self.samples[i]
            self.assertEqual(len({sample[key].shape[0] for key in keys}), 1)
            present = [bool(sample[key][-1].any()) for key in keys]
            self.assertTrue(any(present))
            missing += not all(present)
            self.assertIn(int(sample["los"]), range(10))
        self.assertGreater(missing, 0)


if __name__ == "__main__":
    unittest.main()
