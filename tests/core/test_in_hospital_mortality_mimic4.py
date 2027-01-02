"""Regression tests for InHospitalMortalityMIMIC4 under Polars 2.x."""

import gzip
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import MIMIC4EHRDataset
from pyhealth.tasks import InHospitalMortalityMIMIC4


def _make_patient(
    patient_id: str = "1001",
    anchor_age: str = "65",
    admittime: datetime = datetime(2150, 1, 1, 0, 0, 0),
    dischtime: str = "2150-01-05 00:00:00",
    expire_flag: str = "1",
    labs: list[tuple[datetime, str, str, str]] | None = None,
) -> Patient:
    """Builds a minimal Patient frame matching MIMIC4EHRDataset columns."""
    rows: list[dict] = [
        {
            "patient_id": patient_id,
            "event_type": "patients",
            "timestamp": None,
            "patients/anchor_age": anchor_age,
            "admissions/hadm_id": None,
            "admissions/dischtime": None,
            "admissions/hospital_expire_flag": None,
            "labevents/itemid": None,
            "labevents/valuenum": None,
            "labevents/storetime": None,
        },
        {
            "patient_id": patient_id,
            "event_type": "admissions",
            "timestamp": admittime,
            "patients/anchor_age": None,
            "admissions/hadm_id": "2001",
            "admissions/dischtime": dischtime,
            "admissions/hospital_expire_flag": expire_flag,
            "labevents/itemid": None,
            "labevents/valuenum": None,
            "labevents/storetime": None,
        },
    ]
    for ts, itemid, valuenum, storetime in labs or []:
        rows.append(
            {
                "patient_id": patient_id,
                "event_type": "labevents",
                "timestamp": ts,
                "patients/anchor_age": None,
                "admissions/hadm_id": None,
                "admissions/dischtime": None,
                "admissions/hospital_expire_flag": None,
                "labevents/itemid": itemid,
                "labevents/valuenum": valuenum,
                "labevents/storetime": storetime,
            }
        )
    return Patient(patient_id=patient_id, data_source=pl.DataFrame(rows))


def _write_gz_csv(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(header + "\n")
        for row in rows:
            handle.write(row + "\n")


class TestInHospitalMortalityMIMIC4(unittest.TestCase):
    """Tests for InHospitalMortalityMIMIC4 lab pivoting and filtering."""

    def test_pivots_labs_into_ordered_labitems_matrix(self):
        patient = _make_patient(
            labs=[
                # Within 48h window and stored before cutoff
                (datetime(2150, 1, 1, 6, 0, 0), "50983", "140.0", "2150-01-01 07:00:00"),
                (datetime(2150, 1, 1, 6, 0, 0), "50971", "4.2", "2150-01-01 07:00:00"),
                (datetime(2150, 1, 2, 0, 0, 0), "50931", "110.5", "2150-01-02 01:00:00"),
                # Stored after 48h cutoff (2150-01-03 00:00:00): must be excluded
                (datetime(2150, 1, 2, 23, 0, 0), "50960", "2.1", "2150-01-03 02:00:00"),
            ]
        )
        task = InHospitalMortalityMIMIC4()
        samples = task(patient)
        self.assertEqual(len(samples), 1)

        sample = samples[0]
        self.assertEqual(sample["patient_id"], "1001")
        self.assertEqual(sample["admission_id"], "2001")
        self.assertEqual(sample["mortality"], 1)

        timestamps, values = sample["labs"]
        self.assertEqual(
            timestamps,
            [datetime(2150, 1, 1, 6, 0, 0), datetime(2150, 1, 2, 0, 0, 0)],
        )
        self.assertEqual(values.shape, (2, len(task.LABITEMS)))

        idx_na = task.LABITEMS.index("50983")
        idx_k = task.LABITEMS.index("50971")
        idx_glu = task.LABITEMS.index("50931")
        idx_mg = task.LABITEMS.index("50960")
        self.assertAlmostEqual(values[0, idx_na], 140.0)
        self.assertAlmostEqual(values[0, idx_k], 4.2)
        self.assertTrue(np.isnan(values[0, idx_glu]))
        self.assertAlmostEqual(values[1, idx_glu], 110.5)
        self.assertTrue(np.isnan(values[1, idx_na]))
        self.assertTrue(np.isnan(values[:, idx_mg]).all())

    def test_serum_bicarbonate_gets_its_own_column(self):
        drawn = datetime(2150, 1, 1, 6, 0, 0)
        stored = "2150-01-01 07:00:00"
        patient = _make_patient(
            labs=[(drawn, "50882", "8.0", stored), (drawn, "50803", "10.0", stored)]
        )
        task = InHospitalMortalityMIMIC4()
        _, values = task(patient)[0]["labs"]
        self.assertEqual(values.shape, (1, len(task.LABITEMS)))
        self.assertAlmostEqual(values[0, task.LABITEMS.index("50882")], 8.0)
        self.assertAlmostEqual(values[0, task.LABITEMS.index("50803")], 10.0)

    def test_excludes_minors_and_short_stays(self):
        task = InHospitalMortalityMIMIC4()
        minor = _make_patient(
            patient_id="1002",
            anchor_age="15",
            labs=[(datetime(2150, 1, 1, 6, 0, 0), "50983", "138.0", "2150-01-01 07:00:00")],
        )
        short_stay = _make_patient(
            patient_id="1003",
            dischtime="2150-01-02 12:00:00",
            labs=[(datetime(2150, 1, 1, 6, 0, 0), "50983", "138.0", "2150-01-01 07:00:00")],
        )
        self.assertEqual(task(minor), [])
        self.assertEqual(task(short_stay), [])

    def test_end_to_end_with_mimic4_ehr_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mimic4"
            cache_dir = Path(tmp) / "cache"
            _write_gz_csv(
                root / "hosp" / "patients.csv.gz",
                "subject_id,gender,anchor_age,anchor_year,anchor_year_group,dod",
                [
                    "1001,F,65,2150,2014 - 2016,",
                    "1002,M,70,2150,2014 - 2016,2150-01-05",
                ],
            )
            _write_gz_csv(
                root / "hosp" / "admissions.csv.gz",
                "subject_id,hadm_id,admittime,dischtime,deathtime,admission_type,"
                "admission_location,discharge_location,insurance,language,"
                "marital_status,race,hospital_expire_flag",
                [
                    (
                        "1001,2001,2150-01-01 00:00:00,2150-01-05 00:00:00,,EW EMER.,"
                        "EMERGENCY ROOM,HOME,Medicare,ENGLISH,SINGLE,WHITE,0"
                    ),
                    (
                        "1002,2002,2150-01-01 00:00:00,2150-01-05 00:00:00,"
                        "2150-01-05 00:00:00,EW EMER.,EMERGENCY ROOM,DIED,Medicare,"
                        "ENGLISH,MARRIED,WHITE,1"
                    ),
                ],
            )
            _write_gz_csv(
                root / "icu" / "icustays.csv.gz",
                "subject_id,hadm_id,stay_id,first_careunit,last_careunit,intime,outtime",
                [
                    "1001,2001,3001,MICU,MICU,2150-01-01 01:00:00,2150-01-04 00:00:00",
                    "1002,2002,3002,MICU,MICU,2150-01-01 01:00:00,2150-01-04 00:00:00",
                ],
            )
            _write_gz_csv(
                root / "hosp" / "d_labitems.csv.gz",
                "itemid,label,fluid,category",
                [
                    "50983,Sodium,Blood,Chemistry",
                    "50971,Potassium,Blood,Chemistry",
                ],
            )
            _write_gz_csv(
                root / "hosp" / "labevents.csv.gz",
                "subject_id,hadm_id,itemid,charttime,storetime,value,valuenum,"
                "valueuom,ref_range_lower,ref_range_upper,flag",
                [
                    (
                        "1001,2001,50983,2150-01-01 06:00:00,2150-01-01 07:00:00,"
                        "140,140.0,mEq/L,133,145,"
                    ),
                    (
                        "1001,2001,50971,2150-01-01 12:00:00,2150-01-01 13:00:00,"
                        "4.1,4.1,mEq/L,3.3,5.1,"
                    ),
                    (
                        "1002,2002,50983,2150-01-01 08:00:00,2150-01-01 09:00:00,"
                        "135,135.0,mEq/L,133,145,"
                    ),
                ],
            )

            dataset = MIMIC4EHRDataset(
                root=str(root),
                tables=["labevents"],
                cache_dir=str(cache_dir),
                num_workers=1,
            )
            samples = dataset.set_task(InHospitalMortalityMIMIC4(), num_workers=1)
            try:
                self.assertEqual(len(samples), 2)
                by_patient = {samples[i]["patient_id"]: samples[i] for i in range(len(samples))}
                self.assertEqual(int(by_patient["1001"]["mortality"].item()), 0)
                self.assertEqual(int(by_patient["1002"]["mortality"].item()), 1)
                self.assertEqual(
                    by_patient["1001"]["labs"].shape[-1],
                    len(InHospitalMortalityMIMIC4.LABITEMS),
                )
            finally:
                samples.close()


if __name__ == "__main__":
    unittest.main()
