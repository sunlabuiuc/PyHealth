"""Tests for MIMIC3ICUDataset and MIMIC3BenchmarkSplit.

All data here is synthetic: four made-up patients written to a temporary
folder as CSV files with the MIMIC-III v1.4 column names
(https://mimic.mit.edu/docs/iii/tables/). The dataset is loaded once for the
whole class.
"""

import tempfile
import unittest
from pathlib import Path

import narwhals as nw
import numpy as np
import pandas as pd
import torch

from pyhealth.datasets import MIMIC3BenchmarkSplit, MIMIC3ICUDataset, get_dataloader
from pyhealth.models import MixLSTM
from pyhealth.tasks import BENCHMARK_ITEMIDS, ICUOutcomePredictionMIMIC3

PATIENTS = """row_id,subject_id,gender,dob,dod,dod_hosp,dod_ssn,expire_flag
1,100,F,2090-01-01 00:00:00,2150-01-05 00:00:00,2150-01-05 00:00:00,,1
2,200,M,2080-06-01 00:00:00,,,,0
3,300,F,2100-03-03 00:00:00,,,,0
4,400,M,2085-02-02 00:00:00,2150-01-04 00:00:00,,,1
"""

ADMISSIONS = """row_id,subject_id,hadm_id,admittime,dischtime,deathtime,admission_type,\
admission_location,discharge_location,insurance,language,religion,marital_status,\
ethnicity,edregtime,edouttime,diagnosis,hospital_expire_flag,has_chartevents_data
1,100,1000,2150-01-01 06:00:00,2150-01-05 10:00:00,2150-01-05 10:00:00,EMERGENCY,\
EMERGENCY ROOM ADMIT,DEAD/EXPIRED,Medicare,ENGL,,,WHITE,,,SEPSIS,1,1
2,200,2000,2150-01-01 06:00:00,2150-01-08 12:00:00,,ELECTIVE,PHYS REFERRAL,HOME,\
Private,ENGL,,,WHITE,,,CABG,0,1
3,300,3000,2150-01-01 06:00:00,2150-01-06 12:00:00,,EMERGENCY,EMERGENCY ROOM ADMIT,\
HOME,Medicaid,ENGL,,,BLACK,,,PNEUMONIA,0,1
4,300,3001,2150-03-01 06:00:00,2150-03-03 12:00:00,,EMERGENCY,EMERGENCY ROOM ADMIT,\
HOME,Medicaid,ENGL,,,BLACK,,,FALL,0,1
5,400,4000,2150-01-01 06:00:00,2150-01-04 18:00:00,2150-01-04 18:00:00,EMERGENCY,\
EMERGENCY ROOM ADMIT,DEAD/EXPIRED,Medicare,ENGL,,,WHITE,,,SHOCK,1,1
"""

ICUSTAYS = """row_id,subject_id,hadm_id,icustay_id,dbsource,first_careunit,\
last_careunit,first_wardid,last_wardid,intime,outtime,los
1,100,1000,10,metavision,MICU,MICU,52,52,2150-01-01 08:00:00,2150-01-04 08:00:00,3.0
2,200,2000,20,carevue,CSRU,CSRU,14,14,2150-01-01 08:00:00,2150-01-04 08:00:00,3.0
3,300,3000,30,metavision,MICU,MICU,52,52,2150-01-01 08:00:00,2150-01-03 10:00:00,2.08
4,300,3001,31,metavision,SICU,SICU,33,33,2150-03-01 08:00:00,2150-03-02 04:00:00,0.83
5,400,4000,40,metavision,MICU,MICU,50,50,2150-01-01 08:00:00,2150-01-04 08:00:00,3.0
"""

CHARTEVENTS = """row_id,subject_id,hadm_id,icustay_id,itemid,charttime,storetime,\
cgid,value,valuenum,valueuom,warning,error,resultstatus,stopped
1,100,1000,10,220045,2150-01-01 08:30:00,,1,88,88,bpm,0,0,,
2,100,1000,10,220045,2150-01-01 12:10:00,,1,95,95,bpm,0,0,,
3,100,1000,10,999999,2150-01-01 09:00:00,,1,1,1,,0,0,,
4,100,1000,10,220045,2150-01-01 13:00:00,,1,300,300,bpm,0,1,,
5,100,1000,10,220339,2150-01-03 15:00:00,,1,5,5,cmH2O,0,0,,
6,200,2000,20,211,2150-01-01 09:00:00,,1,72,72,BPM,,,,
7,200,2000,20,678,2150-01-01 10:00:00,,1,99.5,99.5,Deg. F,,,,
8,300,3000,30,220045,2150-01-01 09:00:00,,1,110,110,bpm,0,0,,
9,300,3001,31,220045,2150-03-01 09:00:00,,1,60,60,bpm,0,0,,
10,400,4000,40,220045,2150-01-01 09:00:00,,1,120,120,bpm,0,0,,
"""

LABEVENTS = """row_id,subject_id,hadm_id,itemid,charttime,value,valuenum,valueuom,flag
1,100,1000,50931,2150-01-01 10:00:00,180,180,mg/dL,abnormal
2,100,1000,51006,2150-01-01 10:00:00,30,30,mg/dL,abnormal
3,200,2000,50820,2150-01-01 11:00:00,7.35,7.35,units,
"""

INPUTEVENTS_MV = """row_id,subject_id,hadm_id,icustay_id,starttime,endtime,itemid,\
amount,amountuom,rate,rateuom,storetime,cgid,orderid,linkorderid,ordercategoryname,\
secondaryordercategoryname,ordercomponenttypedescription,ordercategorydescription,\
patientweight,totalamount,totalamountuom,isopenbag,continueinnextdept,cancelreason,\
statusdescription,comments_editedby,comments_canceledby,comments_date,originalamount,\
originalrate
1,100,1000,10,2150-01-03 10:00:00,2150-01-03 12:00:00,221906,2.5,mg,0.1,mcg/kg/min,,\
1,1,1,01-Drips,,Main order parameter,Continuous Med,70,,,0,0,0,FinishedRunning,,,,\
2.5,0.1
2,100,1000,10,2150-01-01 09:00:00,2150-01-01 10:00:00,225158,100,ml,,,,1,2,2,\
02-Fluids,,Main order parameter,Continuous IV,70,,,0,0,0,FinishedRunning,,,,100,
"""

PROCEDUREEVENTS_MV = """row_id,subject_id,hadm_id,icustay_id,starttime,endtime,itemid,\
value,valueuom,location,locationcategory,storetime,cgid,orderid,linkorderid,\
ordercategoryname,secondaryordercategoryname,ordercategorydescription,isopenbag,\
continueinnextdept,cancelreason,statusdescription,comments_editedby,\
comments_canceledby,comments_date
1,400,4000,40,2150-01-01 12:00:00,2150-01-02 12:00:00,225792,1440,min,,,,1,1,1,\
Ventilation,,Task,0,0,0,FinishedRunning,,,
2,400,4000,40,2150-01-01 12:00:00,2150-01-01 12:30:00,224263,30,min,,,,1,2,2,\
Invasive Lines,,Task,0,0,0,FinishedRunning,,,
"""

FILES = {
    "PATIENTS.csv": PATIENTS,
    "ADMISSIONS.csv": ADMISSIONS,
    "ICUSTAYS.csv": ICUSTAYS,
    "CHARTEVENTS.csv": CHARTEVENTS,
    "LABEVENTS.csv": LABEVENTS,
    "INPUTEVENTS_MV.csv": INPUTEVENTS_MV,
    "PROCEDUREEVENTS_MV.csv": PROCEDUREEVENTS_MV,
}


def _write_tables(root: Path, skip: tuple = ()) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in FILES.items():
        if name not in skip:
            (root / name).write_text(text)


class TestMIMIC3ICUDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.root = cls.tmp / "mimic3"
        _write_tables(cls.root)
        cls.dataset = MIMIC3ICUDataset(root=str(cls.root), cache_dir=cls.tmp / "cache")
        # Building PyHealth's event table (dask workers) is the one slow step:
        # do it once here and reuse the patients in every test.
        cls.patients = {
            pid: cls.dataset.get_patient(pid) for pid in ("100", "200", "300", "400")
        }

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def events(self, patient_id, table):
        return self.patients[patient_id].get_events(event_type=table)

    def test_loads_every_patient_and_table(self):
        patients = sorted(self.dataset.unique_patient_ids)
        self.assertEqual(patients, ["100", "200", "300", "400"])
        self.assertEqual(self.dataset.dataset_name, "mimic3_icu")
        self.assertEqual(
            self.dataset.tables,
            ["patients", "admissions", "icustays", *MIMIC3ICUDataset.DEFAULT_TABLES],
        )
        types = set(
            self.dataset.global_event_df.select("event_type")
            .unique()
            .collect()["event_type"]
            .to_list()
        )
        self.assertEqual(types, set(self.dataset.tables))

    def test_patient_and_stay_fields(self):
        (patient,) = self.events("100", "patients")
        self.assertEqual(patient.gender, "F")
        self.assertEqual(patient.dob, "2090-01-01 00:00:00")
        stays = self.events("300", "icustays")
        self.assertEqual([s.icustay_id for s in stays], ["30", "31"])
        self.assertEqual(stays[0].first_wardid, "52")
        self.assertEqual(stays[0].last_wardid, "52")
        self.assertEqual(stays[0].los, "2.08")
        self.assertEqual(str(stays[0].timestamp), "2150-01-01 08:00:00")
        (admission,) = self.events("100", "admissions")
        self.assertEqual(admission.deathtime, "2150-01-05 10:00:00")

    def test_itemid_filter_applies_while_loading(self):
        chart = self.events("100", "chartevents")
        self.assertEqual(sorted({e.itemid for e in chart}), ["220045", "220339"])
        self.assertEqual(len(chart), 4)  # 999999 dropped; the error row is kept
        self.assertEqual([e.itemid for e in self.events("100", "labevents")], ["50931"])
        self.assertEqual(
            [e.itemid for e in self.events("100", "inputevents_mv")], ["221906"]
        )
        self.assertEqual(
            [e.itemid for e in self.events("400", "procedureevents_mv")], ["225792"]
        )

    def test_event_values_and_timestamps(self):
        (lab,) = self.events("100", "labevents")
        self.assertEqual(lab.value, "180")
        self.assertEqual(str(lab.timestamp), "2150-01-01 10:00:00")
        (pressor,) = self.events("100", "inputevents_mv")
        self.assertEqual(str(pressor.timestamp), "2150-01-03 10:00:00")  # starttime
        self.assertEqual(pressor.statusdescription, "FinishedRunning")
        chart = self.events("100", "chartevents")
        self.assertEqual(sorted(e.error for e in chart), ["0", "0", "0", "1"])

    def test_default_task_and_set_task(self):
        self.assertIsInstance(self.dataset.default_task, ICUOutcomePredictionMIMIC3)
        split = MIMIC3BenchmarkSplit(test_patients=["300"])
        train, val, test = self.dataset.set_task(
            ICUOutcomePredictionMIMIC3(outcome="mortality"), split=split
        )
        self.assertEqual((len(train), len(val), len(test)), (3, 0, 1))
        labels = {s["patient_id"]: int(s["label"]) for s in train}
        self.assertEqual(labels, {"100": 1, "200": 0, "400": 1})
        (sample,) = list(test)
        self.assertEqual(sample["icustay_id"], "30")  # the 20-hour stay is excluded
        self.assertEqual(tuple(sample["continuous"].shape), (48, 12))
        self.assertEqual(tuple(sample["categorical"].shape), (48, 47))
        # Standardized with the training patients' statistics.
        stacked = torch.cat([s["continuous"] for s in train])
        self.assertLess(stacked.mean(dim=0).abs().max().item(), 1e-4)

        model = MixLSTM(train, hidden_dim=4, num_cells=2)
        batch = next(iter(get_dataloader(train, batch_size=3)))
        output = model(**batch)
        output["loss"].backward()
        self.assertEqual(output["y_prob"].shape, (3, 1))

    def test_arf_and_shock_labels(self):
        arf = ICUOutcomePredictionMIMIC3(outcome="arf")
        shock = ICUOutcomePredictionMIMIC3(outcome="shock")
        patient = self.patients["100"]
        self.assertEqual([s["label"] for s in arf(patient)], [1])  # PEEP at 55 h
        self.assertEqual([s["label"] for s in shock(patient)], [1])  # at 50 h
        # Ventilation 4 h after admission: early onset, excluded.
        self.assertEqual(arf(self.patients["400"]), [])
        # CareVue stays have no MetaVision outcome items.
        self.assertEqual(shock(self.patients["200"]), [])

    def test_error_rows_and_filter_hooks(self):
        frame = pd.DataFrame(
            {
                "itemid": ["220045", "220045", "999999"],
                "error": ["0", "1", None],
            }
        )
        kept = self.dataset.preprocess_chartevents(nw.from_native(frame))
        self.assertEqual(kept.to_native()["itemid"].tolist(), ["220045", "220045"])
        no_errors = MIMIC3ICUDataset(
            root=str(self.root), drop_error_rows=True, cache_dir=self.tmp / "cache"
        )
        kept = no_errors.preprocess_chartevents(nw.from_native(frame))
        self.assertEqual(kept.to_native()["error"].tolist(), ["0"])
        self.assertEqual(no_errors.dataset_name, "mimic3_icu-no-errors")

    def test_filter_is_part_of_the_cache_key(self):
        everything = MIMIC3ICUDataset(
            root=str(self.root), itemids=None, cache_dir=self.tmp / "cache"
        )
        heart_rate = MIMIC3ICUDataset(
            root=str(self.root),
            itemids={"chartevents": [211, 220045]},
            cache_dir=self.tmp / "cache",
        )
        self.assertEqual(everything.dataset_name, "mimic3_icu-all-items")
        self.assertTrue(heart_rate.dataset_name.startswith("mimic3_icu-items-"))
        caches = {self.dataset.cache_dir, everything.cache_dir, heart_rate.cache_dir}
        self.assertEqual(len(caches), 3)
        frame = nw.from_native(pd.DataFrame({"itemid": ["211", "50931"]}))
        self.assertEqual(
            everything.preprocess_labevents(frame).to_native()["itemid"].tolist(),
            ["211", "50931"],
        )
        self.assertEqual(
            heart_rate.preprocess_chartevents(frame).to_native()["itemid"].tolist(),
            ["211"],
        )

    def test_default_filter(self):
        self.assertEqual(
            set(self.dataset.itemids), set(MIMIC3ICUDataset.FILTERABLE_TABLES)
        )
        self.assertEqual(
            len(self.dataset.itemids["chartevents"]),
            len(BENCHMARK_ITEMIDS["chartevents"]),
        )

    def test_validation(self):
        with self.assertRaises(FileNotFoundError):
            MIMIC3ICUDataset(root=str(self.tmp / "missing"))
        partial = self.tmp / "partial"
        _write_tables(partial, skip=("LABEVENTS.csv",))
        with self.assertRaisesRegex(FileNotFoundError, "labevents"):
            MIMIC3ICUDataset(root=str(partial))
        # Without labevents in `tables`, the missing file is fine.
        MIMIC3ICUDataset(
            root=str(partial), tables=["chartevents"], cache_dir=self.tmp / "cache"
        )
        bad_arguments = [
            {"tables": ["noteevents"]},
            {"itemids": {"diagnoses_icd": [1]}},
            {"itemids": {"chartevents": ["abc"]}},
            {"itemids": {"chartevents": []}},
        ]
        for kwargs in bad_arguments:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MIMIC3ICUDataset(root=str(self.root), **kwargs)
        with self.assertRaises(TypeError):
            MIMIC3ICUDataset(root=str(self.root), tables="chartevents")


class TestMIMIC3BenchmarkSplit(unittest.TestCase):
    def setUp(self):
        self.patients = {"1": [0, 1], "2": [2], "3": [3], "4": [4]}

    def test_parts(self):
        split = MIMIC3BenchmarkSplit(test_patients=[3], val_patients=["2"])
        train, val, test = split.split_indices(self.patients)
        self.assertEqual(train.tolist(), [0, 1, 4])
        self.assertEqual(val.tolist(), [2])
        self.assertEqual(test.tolist(), [3])
        self.assertEqual(train.dtype, np.int64)

    def test_unlisted_patients(self):
        drop = MIMIC3BenchmarkSplit(test_patients=["3"], val_patients=["2"],
                                    unlisted="drop")
        train, val, test = drop.split_indices({**self.patients, "9": [5]})
        self.assertEqual(train.tolist(), [])  # 1, 4 and 9 are in neither list
        self.assertEqual((val.tolist(), test.tolist()), ([2], [3]))
        keep = MIMIC3BenchmarkSplit(test_patients=["3"], val_patients=["2"])
        self.assertEqual(keep.split_indices({"9": [5]})[0].tolist(), [5])

    def test_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_csv = Path(tmp) / "testset.csv"
            val_csv = Path(tmp) / "valset.csv"
            test_csv.write_text("1,0\n2,0\n3,1\n4,0\n")
            val_csv.write_text("1,0\n2,1\n4,0\n")
            split = MIMIC3BenchmarkSplit.from_csv(test_csv, val_csv)
            self.assertEqual(split.test_patients, ("3",))
            self.assertEqual(split.val_patients, ("2",))
            self.assertEqual(
                split.to_dict(),
                {
                    "kind": "mimic3_benchmark",
                    "test_patients": ["3"],
                    "val_patients": ["2"],
                    "unlisted": "train",
                },
            )
            bad = Path(tmp) / "bad.csv"
            bad.write_text("1,0\nx,1\n")
            with self.assertRaises(ValueError):
                MIMIC3BenchmarkSplit.from_csv(bad)
            with self.assertRaises(FileNotFoundError):
                MIMIC3BenchmarkSplit.from_csv(Path(tmp) / "none.csv")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            MIMIC3BenchmarkSplit(test_patients=["1"], val_patients=["1"])
        with self.assertRaises(ValueError):
            MIMIC3BenchmarkSplit(test_patients=["1"], unlisted="test")


if __name__ == "__main__":
    unittest.main()
