"""Synthetic MIMIC-III histories for the supervised BiteNet tasks."""

import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import PatientSplit, create_sample_dataset, get_dataloader
from pyhealth.datasets.sample_dataset import SampleBuilder
from pyhealth.models import BiteNet
from pyhealth.tasks import (
    BiteNetConfig,
    BiteNetProcessor,
    BiteNetDiagnosisMIMIC3,
    BiteNetOriginalReadmissionMIMIC3,
    BiteNetPaperReadmissionMIMIC3,
)


def patient(
    days, stay=1, kind="EMERGENCY", procedures=0, missing_dx=(), diagnoses=None
):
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
        if i in missing_dx:
            continue
        for code in (diagnoses[i] if diagnoses is not None else [f"{i:04}"]):
            rows.append({
                "event_type": "diagnoses_icd", "timestamp": end,
                "diagnoses_icd/hadm_id": str(i), "diagnoses_icd/icd9_code": code,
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


class TestBiteNetDiagnosis(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "codes_2L.json"
        categories = ["001-009", "042", "249-259", "V01-V09", "E810-E819"]
        paths = [[{"depth": 1}, {"depth": 2, "code": c}] for c in categories]
        self.path.write_text(json.dumps(paths), encoding="utf-8")
        self.task = BiteNetDiagnosisMIMIC3(self.path, include_procedures=True)

    def test_prepared_schema_reuse(self):
        p = patient([0, 7, 40], procedures=1, diagnoses=[["042"], ["25000"], ["042"]])
        events = p.data_source.lazy()
        schema = BiteNetProcessor.process(
            events, config=BiteNetConfig(min_frequency=1), include_procedures=True, hierarchy_path=self.path
        )
        # A second preparation must leave the first schema usable without file I/O.
        other = BiteNetProcessor.process(events, config=BiteNetConfig(min_frequency=2))
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "hierarchy"):
            BiteNetDiagnosisMIMIC3(schema=other)
        for task_type in (
            BiteNetDiagnosisMIMIC3, BiteNetOriginalReadmissionMIMIC3,
            BiteNetPaperReadmissionMIMIC3,
        ):
            sample, = task_type(schema=schema, include_procedures=True)(p)
            self.assertEqual(sample["codes"], [["DX:042"], ["DX:25000", "TX:0000"]])
        filtered, = BiteNetOriginalReadmissionMIMIC3(schema=other)(p)
        self.assertEqual(filtered["codes"], [["DX:042"]])

    def test_configured_holdout(self):
        p = patient([0, 7, 15, 20], procedures=3, diagnoses=[
            ["042"], ["042"], ["25000", "25000"], ["0010"],
        ])
        events = p.data_source.lazy()
        config = BiteNetConfig(min_frequency=2, max_history=1, max_procedures=1)
        task = BiteNetDiagnosisMIMIC3(self.path, events=events, config=config)
        sample, = task(p)
        self.assertEqual(sample["visit_id"], "1")
        self.assertEqual(sample["interval"], [1])
        self.assertEqual(sample["codes"], [["DX:042"]])
        self.assertEqual(sample["diagnoses"], ["249-259"])
        strict = BiteNetConfig(min_frequency=2, min_valid_visits=4)
        self.assertEqual(BiteNetOriginalReadmissionMIMIC3(events=events, config=strict)(p), [])
        combined = BiteNetPaperReadmissionMIMIC3(
            events=events, config=BiteNetConfig(min_frequency=1, max_procedures=1),
            include_procedures=True,
        )
        self.assertEqual(combined(p)[0]["codes"][1], ["DX:042", "TX:0000"])
        with self.assertRaisesRegex(ValueError, "events"):
            BiteNetOriginalReadmissionMIMIC3(config=config)

    def test_patient_split_preserves_reference_vocabulary(self):
        split = PatientSplit(ratios=(0.8, 0.1, 0.1), seed=42)
        ids = [str(i) for i in range(10)]
        parts = split.split_indices({pid: [i] for i, pid in enumerate(ids)})
        held = parts[2][0]
        patients = []
        for i, pid in enumerate(ids):
            codes = ["042", "25000"] if i == held else ["042"]
            p = patient([0, 7], diagnoses=[codes, ["0010"]])
            frame = p.data_source.with_columns(patient_id=pl.lit(pid))
            patients.append(Patient(pid, frame))
        events = pl.concat([p.data_source for p in patients]).lazy()
        task = BiteNetDiagnosisMIMIC3(
            self.path, events=events, config=BiteNetConfig(min_frequency=1),
        )
        samples = [task(p)[0] for p in patients]
        builder = SampleBuilder(task.input_schema, task.output_schema)
        builder.fit(samples, split=split)
        self.assertEqual([len(part) for part in builder.split_indices], [8, 1, 1])
        self.assertEqual(sorted(i for part in builder.split_indices for i in part), list(range(10)))
        processor = builder.input_processors["codes"]
        tokens = processor.process(samples[held]["codes"])
        self.assertEqual(tokens.shape, (1, 2))
        self.assertGreater(tokens[0, 1].item(), 1)
        self.assertEqual(tokens[0, 1].item(), processor.code_vocab["DX:25000"])

    def test_schema_filter_order(self):
        # 042 occurs most often, but two distinct retained codes map to 249-259.
        p = patient([0, 3, 10, 45, 50], diagnoses=[
            ["0010"], ["042", "042", "25000"], ["042", "25001"],
            ["25000", "25001"], ["V010"],
        ])
        # One-visit patients cannot push either rare code over the cutoff.
        other = patient([0], diagnoses=[["0010", "V010"]])
        events = pl.concat([
            p.data_source, other.data_source.with_columns(patient_id=pl.lit("other"))
        ]).lazy()
        schema = BiteNetProcessor.process(
            events, config=BiteNetConfig(visit_threshold=4, min_frequency=2), hierarchy_path=self.path
        )
        self.assertEqual(schema.diagnoses, {"042": 3, "25000": 2, "25001": 2})
        task = BiteNetDiagnosisMIMIC3(schema=schema)
        self.assertEqual(task.output_schema["diagnoses"][1]["labels"], ["249-259", "042"])
        sample, = task(p)
        self.assertEqual(sample["interval"], [1, 8])
        self.assertEqual(sample["visit_id"], "2")
        self.assertEqual(sample["diagnoses"], ["249-259"])
        dataset = create_sample_dataset(
            samples=[sample], input_schema=task.input_schema,
            output_schema=task.output_schema, dataset_name="test_bitenet_filtered",
        )
        batch = next(iter(get_dataloader(dataset, batch_size=1, shuffle=False)))
        self.assertEqual(batch["diagnoses"].tolist(), [[1, 0]])
        self.assertEqual(BiteNetOriginalReadmissionMIMIC3(schema=schema)(p)[0]["readmission"], 0)
        self.assertEqual(task(patient([0, 1], diagnoses=[["042"], ["042"]])), [])

    def test_schema_ties_follow_source_order(self):
        p = patient([0, 1], diagnoses=[["042"] * 5, ["25000"] * 5])
        events = p.data_source.with_row_index("_source_row").reverse().lazy()
        schema = BiteNetProcessor.process(events, hierarchy_path=self.path)
        task = BiteNetDiagnosisMIMIC3(schema=schema)
        self.assertEqual(task.output_schema["diagnoses"][1]["labels"], ["042", "249-259"])
        self.assertEqual(task(p)[0]["diagnoses"], ["249-259"])
        with self.assertRaisesRegex(ValueError, "include_procedures"):
            BiteNetPaperReadmissionMIMIC3(include_procedures=True, schema=schema)

    def test_procedure_ties_follow_diagnosis_visits_then_source_rows(self):
        p = patient([0, 5], procedures=3, diagnoses=[["042", "042"], ["042"]])
        # The last procedure row belongs to the first diagnosis visit.
        events = p.data_source.with_row_index("_source_row").with_columns(
            pl.when(pl.col("procedures_icd/icd9_code") == "0002")
            .then(pl.lit("0"))
            .otherwise(pl.col("procedures_icd/hadm_id"))
            .alias("procedures_icd/hadm_id")
        )
        for frame in (events, events.reverse()):
            schema = BiteNetProcessor.process(
                frame.lazy(), include_procedures=True, config=BiteNetConfig(min_frequency=1)
            )
            self.assertEqual(list(schema.procedures.items()), [("0002", 1), ("0000", 1), ("0001", 1)])

    def test_procedures_filtered_before_cap(self):
        p = patient([0, 5, 9], procedures=11, diagnoses=[["042"]] * 3)
        other = p.data_source.filter(
            (pl.col("event_type") != "procedures_icd")
            | (pl.col("procedures_icd/icd9_code") == "0010")
        ).with_columns(patient_id=pl.lit("other"))
        events = pl.concat([p.data_source, other]).lazy()
        schema = BiteNetProcessor.process(events, include_procedures=True)
        self.assertEqual(schema.diagnoses, {"042": 6})
        self.assertEqual(schema.procedures, {})
        schema = BiteNetProcessor.process(events, include_procedures=True, config=BiteNetConfig(min_frequency=2))
        self.assertEqual(schema.procedures, {"0010": 2})
        sample, = BiteNetPaperReadmissionMIMIC3(True, schema=schema)(p)
        self.assertEqual(sample["codes"], [["DX:042"], ["DX:042", "TX:0010"]])

    def test_held_out_categories(self):
        p = patient([0, 7, 40], procedures=2, diagnoses=[
            ["25000"], ["V010"], ["0010", "0099", "042", "042", "V090", "E8190"],
        ])
        sample, = self.task(p)
        self.assertEqual(sample["diagnoses"], ["001-009", "042", "E810-E819", "V01-V09"])
        self.assertEqual(sample["codes"], [["DX:25000"], ["DX:V010", "TX:0000", "TX:0001"]])
        self.assertEqual(sample["interval"], [1, 8])
        self.assertEqual(sample["visit_id"], "1")
        dx, = BiteNetDiagnosisMIMIC3(self.path)(p)
        self.assertEqual(dx["diagnoses"], sample["diagnoses"])
        self.assertEqual(dx["codes"], [["DX:25000"], ["DX:V010"]])

    def test_prefix_boundaries_and_history_isolation(self):
        history = ["001.0", "250.01", "V01.0", "E810.1"]
        first, = self.task(patient([0, 7], procedures=2, diagnoses=[
            history, ["001", "009.9", "042", "042", "E810", "E819.0", "V09.0"],
        ]))
        second, = self.task(patient([0, 90], diagnoses=[history, ["25000", "250.01"]]))
        self.assertEqual(first.pop("diagnoses"), ["001-009", "042", "E810-E819", "V01-V09"])
        self.assertEqual(second.pop("diagnoses"), ["249-259"])
        self.assertEqual(first, second)
        self.assertEqual(first["codes"], [["DX:" + code for code in history]])

    def test_invalid_hierarchy(self):
        for codes in (["009-001"], ["001-V09"], ["01-09"], ["042-"], ["001-009", "009"]):
            paths = [[{"depth": 1}, {"depth": 2, "code": code}] for code in codes]
            self.path.write_text(json.dumps(paths), encoding="utf-8")
            with self.subTest(codes=codes), self.assertRaises(ValueError):
                BiteNetDiagnosisMIMIC3(self.path)

    def test_missing_and_unmapped_targets(self):
        for code in ("42", "042.", "250.x", "E81.01", "V01000"):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "Malformed"):
                self.task(patient([0, 7], diagnoses=[["042"], [code]]))
        self.assertEqual(self.task(patient([0, 7], diagnoses=[["042"], [" "]])), [])
        self.assertEqual(self.task(patient([0, 7], diagnoses=[["042"], []])), [])
        with self.assertRaisesRegex(ValueError, "Unmapped"):
            self.task(patient([0, 7], diagnoses=[["042"], ["042", "9999"]]))

    def test_multilabel_batch(self):
        # The fixed category order includes classes absent from this batch.
        samples = self.task(patient([0, 7], procedures=1, diagnoses=[["042"], ["25000", "E8101"]]))
        dataset = create_sample_dataset(
            samples=samples, input_schema=self.task.input_schema,
            output_schema=self.task.output_schema, dataset_name="test_bitenet_diagnosis",
        )
        batch = next(iter(get_dataloader(dataset, batch_size=1, shuffle=False)))
        self.assertEqual(batch["diagnoses"].tolist(), [[0, 0, 1, 0, 1]])
        model = BiteNet(dataset, embedding_dim=8, code_attention=True).eval()
        result = model(**batch)
        self.assertEqual(result["logit"].shape, (1, 5))
        self.assertTrue(torch.isfinite(result["loss"]))
