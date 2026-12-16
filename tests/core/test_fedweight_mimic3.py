import math
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset
from pyhealth.datasets.base_dataset import BaseDataset
from pyhealth.models import FedWeight
from pyhealth.models.fedweight import train_fedweight
from pyhealth.tasks import FedWeightMortalityEICU, FedWeightMortalityMIMIC3
from pyhealth.tasks.fedweight_eicu import DEFAULT_LABS
from pyhealth.tasks.fedweight_mimic3 import (
    MIMIC3_LAB_ITEMS,
    eicu_drug_codes,
    harmonize_drug_name,
    mimic3_drug_name,
    mimic3_ethnicity,
    normalize_drug_name,
)

DRUG_CODES = {"acetaminophen": "1866", "heparin": "9496", "sodium chloride": "8255"}
BUN, WBC, LACTATE = 0, 9, 11  # positions in MIMIC3_LAB_ITEMS


def _t(text):
    return datetime.fromisoformat(text)


def _patient(rows, patient_id="p1"):
    """Builds a patient from ``(event_type, timestamp, attributes)`` rows."""
    columns = sorted({f"{kind}/{key}" for kind, _, attrs in rows for key in attrs})
    data = {
        "event_type": [kind for kind, _, _ in rows],
        "timestamp": [None if when is None else _t(when) for _, when, _ in rows],
    }
    for column in columns:
        kind, key = column.split("/", 1)
        data[column] = [
            attrs.get(key) if row_kind == kind else None for row_kind, _, attrs in rows
        ]
    schema = {column: pl.String for column in columns}
    schema.update({"event_type": pl.String, "timestamp": pl.Datetime("ms")})
    return Patient(patient_id, pl.DataFrame(data, schema=schema))


def _person(dob="2049-06-01 00:00:00", gender="F"):
    return ("patients", None, {"dob": dob, "gender": gender})


def _admission(hadm_id="10", deathtime=None, ethnicity="BLACK/AFRICAN AMERICAN"):
    attrs = {"hadm_id": hadm_id, "ethnicity": ethnicity, "deathtime": deathtime}
    return ("admissions", "2100-01-01 08:00:00", attrs)


def _stay(stay_id="100", hadm_id="10", intime="2100-01-01 10:00:00",
          outtime="2100-01-05 14:00:00"):
    attrs = {"icustay_id": stay_id, "hadm_id": hadm_id, "outtime": outtime}
    return ("icustays", intime, attrs)


def _rx(drug, date, hadm_id="10"):
    return ("prescriptions", f"{date} 00:00:00", {"drug": drug, "hadm_id": hadm_id})


def _lab(item, value, when):
    return ("labevents", when, {"itemid": item, "valuenum": value})


def _chart(item, value, when="2100-01-01 11:00:00"):
    return ("chartevents", when, {"itemid": item, "valuenum": value})


def _samples(rows, **kwargs):
    kwargs.setdefault("drug_codes", DRUG_CODES)
    return FedWeightMortalityMIMIC3(**kwargs)(_patient(rows))


class TestFedWeightMortalityMIMIC3(unittest.TestCase):
    def test_builds_the_eicu_features_of_the_first_48_hours(self):
        rows = [
            _person(),
            _admission(deathtime="2100-01-05 12:00:00"),
            _stay(),
            _rx("Heparin Flush", "2100-01-01"),  # admission day, before intime
            _rx("Acetaminophen", "2100-01-02"),  # the day before the window ends
            _rx("NS", "2100-01-04"),  # after the window
            _rx("Olanzapine", "2100-01-02"),  # no eICU code
            _rx("Acetaminophen", "2099-12-31"),  # the day before
            _rx("NS", "2100-01-02", hadm_id="99"),  # another admission
            _lab("51006", "20", "2100-01-01 11:00:00"),
            _lab("51006", "30", "2100-01-02 10:00:00"),
            _lab("51006", "90", "2100-01-03 10:00:00"),  # the window's end
            _lab("51006", "90", "2100-01-01 09:00:00"),  # before intime
            _lab("51300", "8.0", "2100-01-01 12:00:00"),
            _chart("226730", "170"),
            _chart("226512", "70"),
            _chart("226531", "300", "2100-01-01 12:00:00"),  # a later weight
        ]
        (sample,) = _samples(rows)
        self.assertEqual(
            sample["codes"],
            [
                "age:3",
                "sex:Female",
                "bmi:1",
                "ethnicity:African American",
                "drug:1866",
                "drug:9496",
            ],
        )
        self.assertEqual(len(sample["labs"]), 12)
        self.assertEqual(sample["labs"][BUN], 25.0)
        self.assertEqual(sample["labs"][WBC], 8.0)
        self.assertTrue(math.isnan(sample["labs"][LACTATE]))
        self.assertEqual(
            (sample["patient_id"], sample["visit_id"], sample["hospital_id"]),
            ("p1", "100", "MIMIC-III"),
        )
        self.assertEqual(sample["mortality"], 1)

    def test_leaves_out_drugs_dated_on_the_day_the_window_ends(self):
        # A prescription has a date but no time, so one dated on the day the
        # 48 hours end may have started after them.
        cases = {
            "window ends at 10:00": ("2100-01-01 10:00:00", "2100-01-05 14:00:00"),
            "window ends at midnight": ("2100-01-01 00:00:00", "2100-01-05 00:00:00"),
        }
        for name, (intime, outtime) in cases.items():
            with self.subTest(name):
                rows = [
                    _person(),
                    _admission(),
                    _stay(intime=intime, outtime=outtime),
                    _rx("Acetaminophen", "2100-01-02"),  # the day before
                    _rx("Heparin", "2100-01-03"),  # the day the window ends
                ]
                (sample,) = _samples(rows)
                drugs = [code for code in sample["codes"] if code.startswith("drug:")]
                self.assertEqual(drugs, ["drug:1866"])

    def test_cutoff_change_invalidates_persisted_task_samples(self):
        class LegacyTask(FedWeightMortalityMIMIC3):
            def _drugs(self, patient, hadm_id, intime, end):
                # Simulate the former inclusion of prescriptions on this cutoff day.
                return super()._drugs(patient, hadm_id, intime, end + timedelta(days=1))

        alive = _patient([
            _person(), _admission(), _stay(), _rx("Heparin", "2100-01-03"),
        ])
        died = _patient([
            _person(), _admission(deathtime="2100-01-04 00:00:00"), _stay(),
        ], patient_id="p2")
        events = pl.concat(
            [
                patient.data_source.with_columns(
                    pl.lit(patient.patient_id).alias("patient_id")
                )
                for patient in (alive, died)
            ],
            how="diagonal_relaxed",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            event_file = root / "events.parquet"
            events.write_parquet(event_file)
            # Start at the event table to keep the real task-cache lifecycle in the test.
            dataset = BaseDataset(
                root=str(root), tables=[], cache_dir=root / "cache", num_workers=1
            )
            dataset._global_event_df = event_file

            legacy = LegacyTask(drug_codes=DRUG_CODES)
            vars(legacy).pop("cache_version", None)
            old_path = dataset._task_cache_dir(legacy)
            old = dataset.set_task(legacy)
            self.assertIn("drug:9496", old.input_processors["codes"].label_vocab)

            current = FedWeightMortalityMIMIC3(drug_codes=DRUG_CODES)
            upgraded = dataset.set_task(current)
            self.assertNotIn("drug:9496", upgraded.input_processors["codes"].label_vocab)
            self.assertNotEqual(old_path, dataset._task_cache_dir(current))
            self.assertTrue(old_path.is_dir())

    def test_label_and_eligibility(self):
        labels = {
            "alive": (None, 0),
            "died in the ICU": ("2100-01-04 00:00:00", 1),
            "died after the ICU": ("2100-01-06 00:00:00", 0),
        }
        for name, (deathtime, label) in labels.items():
            with self.subTest(name):
                rows = [_person(), _admission(deathtime=deathtime), _stay()]
                (sample,) = _samples(rows)
                self.assertEqual(sample["mortality"], label)
        dropped = {
            "short stay": [
                _person(),
                _admission(),
                _stay(outtime="2100-01-03 09:59:00"),
            ],
            "died in the window": [
                _person(),
                _admission(deathtime="2100-01-03 09:00:00"),
                _stay(),
            ],
            "child": [_person(dob="2090-01-01 00:00:00"), _admission(), _stay()],
            "unknown sex": [_person(gender=""), _admission(), _stay()],
            "no birth date": [_person(dob=None), _admission(), _stay()],
            "no admission": [_person(), _admission(hadm_id="11"), _stay()],
            "no stays": [_person(), _admission()],
        }
        for name, rows in dropped.items():
            with self.subTest(name):
                self.assertEqual(_samples(rows), [])

    def test_ages_over_89_and_unknown_groups(self):
        rows = [
            _person(dob="1800-01-01 00:00:00", gender="M"),  # shifted, age > 89
            _admission(ethnicity="UNKNOWN/NOT SPECIFIED"),
            _stay(),
        ]
        (sample,) = _samples(rows)
        self.assertEqual(sample["codes"], ["age:7", "sex:Male"])

    def test_one_sample_per_stay_with_its_own_events(self):
        rows = [
            _person(),
            _admission("10"),
            (
                "admissions",
                "2100-03-01 08:00:00",
                {"hadm_id": "20", "ethnicity": "ASIAN"},
            ),
            _stay("100", "10"),
            _stay("200", "20", "2100-03-01 10:00:00", "2100-03-04 10:00:00"),
            _rx("Heparin", "2100-01-02"),
            _rx("NS", "2100-03-02", hadm_id="20"),
            _lab("50813", "3.5", "2100-03-01 12:00:00"),
        ]
        first, second = _samples(rows)
        self.assertEqual(first["codes"][-1], "drug:9496")
        self.assertEqual(second["codes"][-2:], ["ethnicity:Asian", "drug:8255"])
        self.assertTrue(math.isnan(first["labs"][LACTATE]))
        self.assertEqual(second["labs"][LACTATE], 3.5)

    def test_drug_names_without_codes_and_kept_codes(self):
        rows = [_person(), _admission(), _stay(), _rx("Heparin Flush", "2100-01-02")]
        (named,) = _samples(rows, drug_codes=None)
        self.assertEqual(named["codes"][-1], "drug:heparin flush")
        (kept,) = _samples(rows, codes=["sex:Female", "drug:9496"])
        self.assertEqual(kept["codes"], ["sex:Female", "drug:9496"])

    def test_matches_the_eicu_task(self):
        self.assertEqual(tuple(MIMIC3_LAB_ITEMS), DEFAULT_LABS)
        task = FedWeightMortalityMIMIC3()
        self.assertEqual(task.input_schema, FedWeightMortalityEICU.input_schema)
        self.assertEqual(task.output_schema, FedWeightMortalityEICU.output_schema)
        # Copies, not the eICU task's own dicts.
        self.assertIsNot(task.input_schema, FedWeightMortalityEICU.input_schema)
        self.assertIsNot(task.output_schema, FedWeightMortalityEICU.output_schema)
        with self.assertRaisesRegex(ValueError, "at least one"):
            FedWeightMortalityMIMIC3(lab_items={})
        with self.assertRaisesRegex(ValueError, "without item"):
            FedWeightMortalityMIMIC3(lab_items={"BUN": ()})


class TestDrugNames(unittest.TestCase):
    def test_normalizes_names_like_eicu(self):
        self.assertEqual(
            normalize_drug_name("HEPARIN (PORCINE) 5,000 UNIT/ML INJ"), "heparin"
        )
        self.assertEqual(mimic3_drug_name("D5 1/2NS"), "dextrose")
        self.assertEqual(mimic3_drug_name("LR"), "lactated ringers")
        self.assertIsNone(mimic3_drug_name("  "))

    def test_harmonizes_to_the_longest_name(self):
        vocab = {"potassium", "potassium chloride", "kcl"}
        self.assertEqual(
            harmonize_drug_name("potassium chloride replacement", vocab),
            "potassium chloride",
        )
        self.assertIsNone(harmonize_drug_name("olanzapine", vocab))
        self.assertIsNone(harmonize_drug_name("ab kcl", {"ab"}))  # too short

    def test_ethnicity_groups(self):
        cases = {
            "WHITE - RUSSIAN": "Caucasian",
            "HISPANIC OR LATINO": "Hispanic",
            "AMERICAN INDIAN/ALASKA NATIVE": "Native American",
            "MULTI RACE ETHNICITY": None,
            None: None,
        }
        for text, group in cases.items():
            self.assertEqual(mimic3_ethnicity(text), group)


class TestEICUDrugCodes(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_maps_each_name_to_its_main_code(self):
        pl.DataFrame(
            {
                "drugname": [
                    "HEPARIN 5000 UNIT/ML INJ",
                    "Heparin 1000 units",
                    "HEPARIN (PORCINE) 100 UNITS",
                    "ACETAMINOPHEN 325 MG PO TABS",
                    "ACETAMINOPHEN 500 MG",
                    "MIXED 1",
                    "MIXED 2",
                    "MIXED 3",
                    "ZINC",
                    "IRON",
                ],
                "drughiclseqno": [
                    "9496.0", "9496", "1234", "1866", "9999", "1", "2", "3", "", "0",
                ],
                "drugordercancelled": [
                    "No", "No", "No", "No", "Yes", "No", "No", "No", "No", "No",
                ],
            }
        ).write_csv(self.root / "medication.csv")
        self.assertEqual(
            eicu_drug_codes(self.root), {"acetaminophen": "1866", "heparin": "9496"}
        )
        self.assertNotIn("heparin", eicu_drug_codes(self.root, min_share=0.7))

    def test_rejects_bad_input(self):
        with self.assertRaises(FileNotFoundError):
            eicu_drug_codes(self.root)
        with self.assertRaisesRegex(ValueError, "min_share"):
            eicu_drug_codes(self.root, min_share=0)


class TestMIMIC3AsFedWeightTarget(unittest.TestCase):
    def test_trains_on_eicu_sites_and_scores_mimic3(self):
        eicu = [
            {
                "patient_id": f"e{i}",
                "hospital_id": str(i % 2),
                "codes": ["age:3", f"sex:{'Male' if i % 3 else 'Female'}",
                          "drug:1866" if i % 2 else "drug:9496"],
                "labs": [float(i)] * 12,
                "mortality": int(i % 4 == 0),
            }
            for i in range(8)
        ]
        eicu_samples = create_sample_dataset(
            eicu,
            FedWeightMortalityEICU.input_schema,
            FedWeightMortalityEICU.output_schema,
        )
        vocab = eicu_samples.input_processors["codes"].label_vocab
        task = FedWeightMortalityMIMIC3(drug_codes=DRUG_CODES, codes=vocab)
        mimic = []
        for i, deathtime in enumerate([None, "2100-01-04 00:00:00"] * 2):
            rows = [_person(), _admission(deathtime=deathtime), _stay(),
                    _rx("Heparin", "2100-01-02"), _rx("Olanzapine", "2100-01-02")]
            mimic.extend(task(_patient(rows, patient_id=f"m{i}")))
        target = create_sample_dataset(
            mimic,
            task.input_schema,
            task.output_schema,
            input_processors=eicu_samples.input_processors,
            output_processors=eicu_samples.output_processors,
        )
        self.assertEqual(len(target), 4)

        torch.manual_seed(0)
        model = FedWeight(eicu_samples, hidden_dims=(4,))
        sources = {
            site: eicu_samples.subset([i for i in range(8) if i % 2 == site])
            for site in (0, 1)
        }
        result = train_fedweight(
            model, sources, target=target, val=target, rounds=1,
            vae_fit_kwargs={"epochs": 1},
        )
        self.assertEqual(sorted(result["weights"]), [0, 1])
        weights = result["weights"].values()
        self.assertTrue(all(torch.isfinite(w).all() for w in weights))


if __name__ == "__main__":
    unittest.main()
