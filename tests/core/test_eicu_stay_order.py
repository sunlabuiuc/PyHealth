"""Regression tests for chronological stay ordering in eICU longitudinal tasks."""

import tempfile
import unittest
from pathlib import Path

import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import eICUDataset
from pyhealth.tasks import (
    DrugRecommendationEICU,
    MortalityPredictionEICU,
    MortalityPredictionEICU2,
)

EICU_DEMO = Path(__file__).parent.parent.parent / "test-resources" / "core" / "eicudemo"

_COLS = (
    "patient_id",
    "event_type",
    "timestamp",
    "patient/patientunitstayid",
    "patient/patienthealthsystemstayid",
    "patient/hospitaldischargeyear",
    "patient/unitvisitnumber",
    "patient/hospitaldischargestatus",
    "diagnosis/patientunitstayid",
    "diagnosis/icd9code",
    "diagnosis/diagnosisstring",
    "physicalexam/patientunitstayid",
    "physicalexam/physicalexampath",
    "medication/patientunitstayid",
    "medication/drugname",
    "admissiondx/patientunitstayid",
    "admissiondx/admitdxpath",
    "treatment/patientunitstayid",
    "treatment/treatmentstring",
)


def _row(**values) -> dict:
    row = dict.fromkeys(_COLS)
    row.update(values)
    return row


def _make_eicu_patient(
    patient_id: str,
    stays: list[dict],
) -> Patient:
    """Builds a synthetic eICU Patient with stays in the given raw order."""
    rows: list[dict] = []
    for s in stays:
        sid = s["stay_id"]
        rows.append(
            _row(
                patient_id=patient_id,
                event_type="patient",
                **{
                    "patient/patientunitstayid": sid,
                    "patient/patienthealthsystemstayid": s["hosp_id"],
                    "patient/hospitaldischargeyear": s["year"],
                    "patient/unitvisitnumber": s["visit_num"],
                    "patient/hospitaldischargestatus": s["status"],
                },
            )
        )
        rows.append(
            _row(
                patient_id=patient_id,
                event_type="diagnosis",
                **{
                    "diagnosis/patientunitstayid": sid,
                    "diagnosis/icd9code": s["icd9"],
                    "diagnosis/diagnosisstring": s["dx_str"],
                },
            )
        )
        rows.append(
            _row(
                patient_id=patient_id,
                event_type="physicalexam",
                **{
                    "physicalexam/patientunitstayid": sid,
                    "physicalexam/physicalexampath": s["exam"],
                },
            )
        )
        rows.append(
            _row(
                patient_id=patient_id,
                event_type="medication",
                **{
                    "medication/patientunitstayid": sid,
                    "medication/drugname": s["drug"],
                },
            )
        )
        rows.append(
            _row(
                patient_id=patient_id,
                event_type="admissiondx",
                **{
                    "admissiondx/patientunitstayid": sid,
                    "admissiondx/admitdxpath": s["admit_dx"],
                },
            )
        )
        rows.append(
            _row(
                patient_id=patient_id,
                event_type="treatment",
                **{
                    "treatment/patientunitstayid": sid,
                    "treatment/treatmentstring": s["tx"],
                },
            )
        )
    return Patient(patient_id=patient_id, data_source=pl.DataFrame(rows))


class TestEICUStayChronologicalOrder(unittest.TestCase):
    """eICU tasks must order stays chronologically despite null patient timestamps."""

    def _reversed_year_patient(self) -> Patient:
        # 2015 stay (Expired) appears before 2014 stay (Alive) in raw table order.
        return _make_eicu_patient(
            "p-year",
            [
                {
                    "stay_id": "100",
                    "hosp_id": "500",
                    "year": "2015",
                    "visit_num": "1",
                    "status": "Expired",
                    "icd9": "428.0",
                    "dx_str": "dx_2015",
                    "exam": "exam_2015",
                    "drug": "drug_2015",
                    "admit_dx": "admit_2015",
                    "tx": "tx_2015",
                },
                {
                    "stay_id": "200",
                    "hosp_id": "600",
                    "year": "2014",
                    "visit_num": "1",
                    "status": "Alive",
                    "icd9": "401.9",
                    "dx_str": "dx_2014",
                    "exam": "exam_2014",
                    "drug": "drug_2014",
                    "admit_dx": "admit_2014",
                    "tx": "tx_2014",
                },
            ],
        )

    def _reversed_unitvisit_patient(self) -> Patient:
        # Within the same hospitalization, ICU stay 2 precedes ICU stay 1 in raw order.
        return _make_eicu_patient(
            "p-unit",
            [
                {
                    "stay_id": "141764",
                    "hosp_id": "129391",
                    "year": "2015",
                    "visit_num": "2",
                    "status": "Alive",
                    "icd9": "D2",
                    "dx_str": "dx_2",
                    "exam": "exam_2",
                    "drug": "drug_2",
                    "admit_dx": "admit_2",
                    "tx": "tx_2",
                },
                {
                    "stay_id": "141765",
                    "hosp_id": "129391",
                    "year": "2015",
                    "visit_num": "1",
                    "status": "Alive",
                    "icd9": "D1",
                    "dx_str": "dx_1",
                    "exam": "exam_1",
                    "drug": "drug_1",
                    "admit_dx": "admit_1",
                    "tx": "tx_1",
                },
            ],
        )

    def test_mortality_eicu_uses_chronological_next_stay_label(self):
        samples = MortalityPredictionEICU()(self._reversed_year_patient())
        self.assertEqual(len(samples), 1)
        # Predict 2015 death (mortality=1) from the 2014 stay (stay_id="200").
        self.assertEqual(samples[0]["visit_id"], "200")
        self.assertEqual(samples[0]["mortality"], 1)

    def test_mortality_eicu2_uses_chronological_next_stay_label(self):
        samples = MortalityPredictionEICU2()(self._reversed_year_patient())
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["visit_id"], "200")
        self.assertEqual(samples[0]["mortality"], 1)

    def test_drug_recommendation_eicu_orders_within_hospital_stays(self):
        samples = DrugRecommendationEICU()(self._reversed_unitvisit_patient())
        self.assertEqual([s["visit_id"] for s in samples], ["141765", "141764"])
        self.assertEqual(samples[0]["conditions"], [["D1"]])
        self.assertEqual(samples[0]["drugs"], ["drug_1"])
        self.assertEqual(samples[0]["drugs_hist"], [[]])
        self.assertEqual(samples[1]["conditions"], [["D1"], ["D2"]])
        self.assertEqual(samples[1]["drugs"], ["drug_2"])
        self.assertEqual(samples[1]["drugs_hist"], [["drug_1"], []])

    def test_drug_recommendation_eicu_orders_across_years(self):
        samples = DrugRecommendationEICU()(self._reversed_year_patient())
        self.assertEqual([s["visit_id"] for s in samples], ["200", "100"])
        self.assertEqual(samples[1]["drugs_hist"], [["drug_2014"], []])
        self.assertEqual(samples[1]["drugs"], ["drug_2015"])

    def test_eicu_demo_samples_follow_chronological_stay_order(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            dataset = eICUDataset(
                root=str(EICU_DEMO),
                tables=[
                    "diagnosis",
                    "medication",
                    "physicalexam",
                    "admissiondx",
                    "treatment",
                ],
                cache_dir=cache_dir,
            )
            tasks = (
                MortalityPredictionEICU(),
                MortalityPredictionEICU2(),
                DrugRecommendationEICU(),
            )
            for task in tasks:
                with self.subTest(task=task.task_name):
                    for pid in dataset.unique_patient_ids:
                        if pid is None:
                            continue
                        patient = dataset.get_patient(pid)
                        stays = patient.get_events(event_type="patient")
                        if len(stays) < 2:
                            continue
                        samples = task(patient)
                        if not samples:
                            continue
                        order_of = {
                            str(s.patientunitstayid): (
                                int(s.hospitaldischargeyear or 0),
                                int(s.patienthealthsystemstayid or 0),
                                int(s.unitvisitnumber or 0),
                            )
                            for s in stays
                        }
                        emitted = [order_of[s["visit_id"]] for s in samples]
                        self.assertEqual(emitted, sorted(emitted))
                        if task.task_name != "DrugRecommendationEICU":
                            last_key = max(order_of.values())
                            self.assertNotIn(last_key, emitted)


if __name__ == "__main__":
    unittest.main()
