"""Synthetic MIMIC-III histories for the supervised BiteNet tasks."""

from datetime import datetime, timedelta
import unittest

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import BiteNet
from pyhealth.tasks import BiteNetOriginalReadmissionMIMIC3, BiteNetPaperReadmissionMIMIC3


def patient(days, stay=1, kind="EMERGENCY", procedures=0, missing_dx=()):
    """Build real PyHealth events, including a distinct code for each visit."""
    rows = []
    for i, day in enumerate(days):
        start = datetime(2100, 1, 1) + timedelta(days=day)
        end = start + timedelta(days=stay) if stay is not None else None
        rows.append({
            "event_type": "admissions", "timestamp": start,
            "admissions/hadm_id": str(i),
            "admissions/admission_type": kind if i == len(days) - 1 else "EMERGENCY",
            "admissions/dischtime": str(end) if end else None,
        })
        if i not in missing_dx:
            rows.append({
                "event_type": "diagnoses_icd", "timestamp": end,
                "diagnoses_icd/hadm_id": str(i), "diagnoses_icd/icd9_code": f"{i:04}",
            })
        if i == 1:
            for j in range(procedures):
                rows.append({
                    "event_type": "procedures_icd", "timestamp": end,
                    "procedures_icd/hadm_id": str(i), "procedures_icd/icd9_code": f"{j:04}",
                })
    return Patient("p", pl.from_dicts(rows).with_columns(patient_id=pl.lit("p")))


class TestBiteNetReadmission(unittest.TestCase):
    def test_clocks(self):
        admission = BiteNetOriginalReadmissionMIMIC3()
        discharge = BiteNetPaperReadmissionMIMIC3()
        for day, expected in [(30, (1, 1)), (31, (0, 1)), (35, (0, 1)),
                              (40, (0, 1)), (41, (0, 0))]:
            with self.subTest(day=day):
                p = patient([0, day], stay=10)
                a, b = admission(p)[0], discharge(p)[0]
                self.assertEqual((a.pop("readmission"), b.pop("readmission")), expected)
                self.assertEqual(a, b)

    def test_return_types(self):
        original = BiteNetOriginalReadmissionMIMIC3()
        paper = BiteNetPaperReadmissionMIMIC3()
        self.assertNotEqual(original.task_name, paper.task_name)
        for kind, label in [("ELECTIVE", 0), ("URGENT", 1), ("EMERGENCY", 1)]:
            with self.subTest(kind=kind):
                p = patient([0, 7], kind=kind)
                self.assertEqual(original(p)[0]["readmission"], 1)
                self.assertEqual(paper(p)[0]["readmission"], label)
        unknown = patient([0, 7], kind=None)
        self.assertEqual(original(unknown)[0]["readmission"], 1)
        self.assertEqual(paper(unknown), [])
        self.assertEqual(paper(patient([0, 40], kind=None))[0]["readmission"], 0)

    def test_missing_followup_or_discharge(self):
        original = BiteNetOriginalReadmissionMIMIC3()
        paper = BiteNetPaperReadmissionMIMIC3()
        for task in (original, paper):
            self.assertEqual(task(patient([0])), [])
            self.assertEqual(task(patient([0, 7], missing_dx=(1,))), [])
        for stay in (None, 8):
            p = patient([0, 7], stay=stay)
            self.assertEqual(paper(p), [])
            self.assertEqual(original(p)[0]["readmission"], 1)

    def test_model_batch(self):
        for task_type in (BiteNetOriginalReadmissionMIMIC3, BiteNetPaperReadmissionMIMIC3):
            with self.subTest(task=task_type.task_name):
                self._check_batch(task_type(include_procedures=True))

    def _check_batch(self, task):
        samples = task(patient([0, 7, 40, 45], procedures=2)) + task(patient([0, 50]))
        samples[1]["patient_id"] = "p2"
        dataset = create_sample_dataset(
            samples=samples, input_schema=task.input_schema,
            output_schema=task.output_schema, dataset_name="test_bitenet_readmission",
        )
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        self.assertEqual(batch["interval"].tolist(), [[1, 8, 41], [1, 0, 0]])
        self.assertEqual(batch["codes"].shape, (2, 3, 3))
        model = BiteNet(dataset, embedding_dim=8, code_attention=True).eval()
        self.assertTrue(torch.isfinite(model(**batch)["loss"]))

    def test_history(self):
        p = patient([0, 5, 12, 45, 46, 47, 48, 49, 50, 51, 52, 90, 100],
                    procedures=12, missing_dx=(12,))
        dx, = BiteNetOriginalReadmissionMIMIC3()(p)
        both, = BiteNetOriginalReadmissionMIMIC3(include_procedures=True)(p)
        self.assertEqual(BiteNetPaperReadmissionMIMIC3(include_procedures=True)(p), [both])
        self.assertEqual(dx["visit_id"], "10")
        self.assertEqual(dx["interval"], [1, 8, 41, 42, 43, 44, 45, 46, 47, 48])
        self.assertEqual(dx["codes"], [[f"DX:{i:04}"] for i in range(1, 11)])
        self.assertEqual(both["codes"][0], ["DX:0001"] + [f"TX:{i:04}" for i in range(10)])
        self.assertEqual(both["codes"][1:], dx["codes"][1:])
        self.assertEqual(both["readmission"], 0)
