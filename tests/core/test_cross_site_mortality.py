"""Pooling datasets and the shared MIMIC-IV / eICU mortality task."""

import datetime
import shutil
import tempfile
import unittest
from pathlib import Path

import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import PooledDataset
from pyhealth.tasks import CrossSiteNextAdmissionMortality

RESOURCES = Path(__file__).parent.parent.parent / "test-resources" / "core"


def _patient(rows, patient_id="mimic4:1"):
    """Builds a patient from ``(event_type, timestamp, attributes)`` rows."""
    columns = sorted({f"{kind}/{key}" for kind, _, attrs in rows for key in attrs})
    data = {"event_type": [r[0] for r in rows], "timestamp": [r[1] for r in rows]}
    for column in columns:
        kind, key = column.split("/", 1)
        data[column] = [attrs.get(key) if k == kind else None for k, _, attrs in rows]
    schema = {column: pl.String for column in columns}
    schema.update({"event_type": pl.String, "timestamp": pl.Datetime("ms")})
    return Patient(patient_id, pl.DataFrame(data, schema=schema))


def year(value):
    return datetime.datetime(value, 1, 1)


def mimic(admissions, diagnoses, age="60", anchor="2150", gender="F"):
    rows = [("patients", None, {"anchor_age": age, "anchor_year": anchor, "gender": gender})]
    rows += [("admissions", year(y), {"hadm_id": h, "hospital_expire_flag": f, "race": "WHITE"})
             for h, y, f in admissions]
    rows += [("diagnoses_icd", year(2150), {"hadm_id": h, "icd_code": c, "icd_version": v})
             for h, c, v in diagnoses]
    return CrossSiteNextAdmissionMortality()(_patient(rows))


def eicu(stays, diagnoses):
    base = {"age": "70", "gender": "Male", "ethnicity": "Asian", "hospitaldischargestatus": "Alive"}
    rows = [("patient", None, {**base, "patientunitstayid": s, "patienthealthsystemstayid": h,
                               "hospitaldischargeyear": y, **extra})
            for s, h, y, extra in stays]
    rows += [("diagnosis", None, {"patientunitstayid": s, "icd9code": c}) for s, c in diagnoses]
    return CrossSiteNextAdmissionMortality()(_patient(rows, "eicu:9"))


class TestMIMIC4(unittest.TestCase):
    def test_next_admission_gives_the_label(self):
        samples = mimic(
            [("a", 2150, "0"), ("b", 2152, "0"), ("c", 2153, "1")],
            [("a", "4019", "9"), ("a", "I10", "10"), ("b", "E119", "10"), ("c", "J9600", "10")],
        )
        got = [(s["visit_id"], s["mortality"], s["conditions"], s["demographics"]) for s in samples]
        self.assertEqual(got, [
            ("a", 0, ["98"], ["sex:F", "age:60-69"]),  # hypertension in both versions
            ("b", 1, ["49"], ["sex:F", "age:60-69"]),
        ])
        self.assertEqual((samples[0]["sex"], samples[0]["age"], samples[0]["race"]), ("F", 60.0, "WHITE"))

    def test_who_is_left_out(self):
        pair = [("a", 2150, "0"), ("b", 2151, "1")]
        codes = [("a", "I10", "10")]
        self.assertEqual(len(mimic(pair, codes)), 1)
        self.assertEqual(mimic(pair, []), [])
        self.assertEqual(mimic(pair, codes, age="17"), [])
        self.assertEqual(mimic([("a", 2150, "0")], codes), [])
        self.assertEqual(mimic([("a", 2150, "0"), ("b", 2151, None)], codes), [])
        (sample,) = mimic(pair, codes, age="88", anchor="2147")  # age at the admission
        self.assertEqual((sample["age"], sample["demographics"][1]), (91.0, "age:90+"))


class TestEICU(unittest.TestCase):
    def test_a_pair_needs_a_certain_order(self):
        codes = [("s1", "401.9, I10"), ("s2", "518.81, J96.00")]
        (sample,) = eicu([("s2", "h2", "2015", {"hospitaldischargestatus": "Expired"}),
                          ("s1", "h1", "2014", {})], codes)
        self.assertEqual(
            (sample["visit_id"], sample["mortality"], sample["conditions"], sample["sex"], sample["race"]),
            ("h1", 1, ["98"], "M", "Asian"),
        )
        self.assertEqual(sample["demographics"], ["sex:M", "age:70-79"])
        for stays in (
            [("s1", "h1", "2014", {}), ("s2", "h2", "2014", {})],  # same year
            [("s1", "h1", "2014", {}), ("s2", "h2", "2015", {}), ("s3", "h3", "2015", {})],
            [("s1", "h1", "2014", {}), ("s3", "h3", "2014", {}), ("s2", "h2", "2015", {})],
            [("s1", "h1", "2014", {})],
        ):
            with self.subTest(stays=[(s[1], s[2]) for s in stays]):
                self.assertEqual(eicu(stays, codes), [])

    def test_every_icd9_code_counts_and_icd10_only_restates_them(self):
        stays = [("s1", "h1", "2014", {}), ("s2", "h2", "2015", {})]
        for field, expected in (
            ("038.9, 518.81, R65.20, J96.0", ["131", "2"]),  # septicaemia and respiratory failure
            ("790.6, R73.9", ["259"]),  # the ICD-10 twin maps elsewhere: not added
            ("038.9, E878.8, A41.9", ["2", "2616"]),  # a later ICD-9 E code has three digits
            ("518.81, V58.61, J96.0", ["131", "257"]),  # a later V code that ICD-9 knows
            ("790.6, E11.9", ["259"]),  # two digits: an ICD-10 E code
            ("999999, I10", ["98"]),  # no ICD-9 code maps: ICD-10 is used
            ("486, 486, J18.9", ["122"]),  # a repeated code counts once
        ):
            with self.subTest(field=field):
                (sample,) = eicu(stays, [("s1", field)])
                self.assertEqual(sample["conditions"], expected)

    def test_two_icu_stays_of_one_hospitalization_are_one_visit(self):
        (sample,) = eicu(
            [("s1", "h1", "2014", {}), ("s1b", "h1", "2014", {}), ("s2", "h2", "2015", {})],
            [("s1", "401.9, I10"), ("s1b", "E87.1"), ("s2", "518.81, J96.00")],
        )
        self.assertEqual(sample["conditions"], sorted(["98", "55"]))

    def test_exclusions(self):
        later = ("s2", "h2", "2015", {})
        codes = [("s1", "401.9")]
        for extra in ({"age": "17"}, {"age": ""}):
            self.assertEqual(eicu([("s1", "h1", "2014", extra), later], codes), [])
        (sample,) = eicu([("s1", "h1", "2014", {"age": "> 89"}), later], codes)
        self.assertEqual(sample["age"], 90.0)
        self.assertEqual(eicu([("s1", "h1", "2014", {}), later], []), [])
        unknown = ("s2", "h2", "2015", {"hospitaldischargestatus": ""})
        self.assertEqual(eicu([("s1", "h1", "2014", {}), unknown], codes), [])


class TestPooled(unittest.TestCase):
    def test_changing_a_member_argument_changes_the_pooled_cache(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)

        def cache_of(tables, **extra):
            sources = {
                "mimic4": {"dataset": "MIMIC4EHRDataset", "root": str(RESOURCES / "mimic4demo"), "tables": tables},
                "eicu": {"dataset": "eICUDataset", "root": str(RESOURCES / "eicudemo"), "tables": ["diagnosis"], **extra},
            }
            return PooledDataset(sources, cache_dir=directory).cache_dir

        base = cache_of(["diagnoses_icd"])
        self.assertEqual(base, cache_of(["diagnoses_icd"]))
        self.assertNotEqual(base, cache_of(["diagnoses_icd", "procedures_icd"]))
        self.assertNotEqual(base, cache_of(["diagnoses_icd"], dataset_name="renamed"))

    def test_two_demo_datasets_become_one(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        dataset = PooledDataset(
            {
                "mimic4": {"dataset": "MIMIC4EHRDataset", "root": str(RESOURCES / "mimic4demo"),
                           "tables": ["diagnoses_icd"]},
                "eicu": {"dataset": "eICUDataset", "root": str(RESOURCES / "eicudemo"),
                         "tables": ["diagnosis"]},
            },
            cache_dir=directory,
        )
        sites = {}
        task = CrossSiteNextAdmissionMortality()
        samples = []
        for patient in dataset.iter_patients():
            site = patient.patient_id.split(":")[0]
            sites.setdefault(site, set()).add(patient.patient_id)
            made = task(patient)
            self.assertTrue(all(s["patient_id"].startswith(site + ":") for s in made))
            samples += made
        self.assertEqual(sorted(sites), ["eicu", "mimic4"])
        expected = pl.read_csv(RESOURCES / "eicudemo" / "patient.csv", infer_schema_length=0)["uniquepid"].drop_nulls()
        self.assertEqual(sites["eicu"], {f"eicu:{p}" for p in expected})
        self.assertEqual({s["patient_id"].split(":")[0] for s in samples}, {"eicu", "mimic4"})

    def test_dev_keeps_both_sites(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        dataset = PooledDataset(
            {
                "mimic4": {"dataset": "MIMIC4EHRDataset", "root": str(RESOURCES / "mimic4demo"),
                           "tables": ["diagnoses_icd"]},
                "eicu": {"dataset": "eICUDataset", "root": str(RESOURCES / "eicudemo"), "tables": ["diagnosis"]},
            },
            cache_dir=directory,
            dev=True,
        )
        sites = [patient.patient_id.split(":")[0] for patient in dataset.iter_patients()]
        self.assertEqual(set(sites), {"eicu", "mimic4"})
        self.assertLessEqual(max(sites.count("eicu"), sites.count("mimic4")), 500)

    def test_bad_sources(self):
        good = {"dataset": "eICUDataset", "root": "x"}
        unknown = {"dataset": "NoSuchDataset", "root": "x"}
        for sources in ({"a": good}, {"a:b": good, "c": good}, {"a": good, "b": {"root": "x"}}, {"a": good, "b": unknown}):
            with self.subTest(sources=sorted(sources)), self.assertRaises(ValueError):
                PooledDataset(sources)


if __name__ == "__main__":
    unittest.main()
