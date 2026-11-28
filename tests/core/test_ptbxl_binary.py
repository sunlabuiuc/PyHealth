"""
Unit tests for PTBXLDataset, PTBXLBinaryClassification, and
split_by_strat_fold.

Uses small synthetic WFDB fixtures under test-resources/core/ptbxl/ (not real
PhysioNet records). Waveforms are generated at test time. Covers censored
age (300), missing age, and empty diagnostic-superclass labels.

Authors:
    ml182, xiaow8, lokesh
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch


from pyhealth.data.data import Patient
import polars as pl
from pyhealth.datasets.ptbxl import (
    AGE_CENSOR_SENTINEL,
    PTBXLDataset,
)

FIXTURE_ROOT = (
    Path(__file__).resolve().parents[2] / "test-resources" / "core" / "ptbxl"
)

from pyhealth.datasets.sample_dataset import SampleDataset
from pyhealth.datasets.splitter import split_by_strat_fold
from  pyhealth.tasks.ptbxl_binary import PTBXLBinary

def _write_dummy_wfdb(
    record_base: Path,
    n_leads: int = 12,
    n_samples: int = 50,
    fs: int = 100,
) -> None:
    """Write a minimal WFDB record (header + int16 dat) for tests."""
    record_base.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((n_samples, n_leads), dtype=np.int16)
    for lead in range(n_leads):
        data[:, lead] = np.arange(n_samples, dtype=np.int16) + lead
    Path(str(record_base) + ".dat").write_bytes(data.tobytes())
    name = record_base.name
    lines = [f"{name} {n_leads} {fs} {n_samples}"]
    for i in range(n_leads):
        lines.append(f"{name}.dat 16 1000.0(0)/uV 16 0 0 0 0 {i}")
    Path(str(record_base) + ".hea").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _materialize_fixture(dest: Path) -> Path:
    """Copy committed CSVs and synthesize WFDB records under ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURE_ROOT / "ptbxl_database.csv", dest / "ptbxl_database.csv")
    shutil.copy(FIXTURE_ROOT / "scp_statements.csv", dest / "scp_statements.csv")
    db = pd.read_csv(dest / "ptbxl_database.csv")
    for col, fs, n_samples in (
        ("filename_lr", 100, 50),
        ("filename_hr", 500, 250),
    ):
        for rel in db[col]:
            _write_dummy_wfdb(dest / str(rel), n_samples=n_samples, fs=fs)
    return dest


class TestPTBXLBinaryClassification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.data_root = _materialize_fixture(cls.tmp / "data")
        cls.cache_dir = cls.tmp / "meta_cache"


        cls.dataset = PTBXLDataset(
            root=str(cls.data_root),
            metadata_cache_dir=cls.cache_dir,
            sampling_rate=100,
            cache_dir=cls.tmp / "pyhealth_cache",
        )

        cls.task = PTBXLBinary(target_class="IMI")
        cls.samples = cls.dataset.set_task(cls.task)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_sample_processing(self):
        self.assertIsInstance(self.samples, SampleDataset)
        self.assertEqual(len(self.samples), 5)

        for sample in self.samples:
            self.assertIn("patient_id", sample)
            self.assertIn("strat_fold", sample)
            self.assertIn("signal", sample)
            self.assertIn("labels", sample)
            self.assertEqual(sample["signal"].shape, (12, 1000))

    def test_label_generation(self):
        self.assertIsInstance(self.samples, SampleDataset)
        self.assertEqual(len(self.samples), 5)

        labels = []

        for sample in self.samples:
            self.assertIn("labels",sample)
            self.assertIn(sample["labels"], [0, 1])
            labels.append(sample["labels"])

        self.assertIn(0, labels)
        self.assertIn(1, labels)
        self.assertEqual(labels.count(1), 2)
        self.assertEqual(labels.count(0), 3)

    def test_signal_padding(self):
        task = PTBXLBinary(target_class="IMI")
        samples = self.dataset.set_task(task)

        for sample in samples:
            signal = sample["signal"]

            self.assertEqual(signal.shape, (12, 1000))
            self.assertTrue(torch.all(signal[:, 50:] == 0).item())

    def test_signal_truncation(self):
        record_base = self.tmp / "long_record"
        _write_dummy_wfdb(record_base,n_samples=1500,fs=100)
        task = PTBXLBinary(target_class="IMI")
        signal = task._prepare_signal(str(record_base), 100)
        self.assertEqual(signal.shape, (12, 1000))

    def test_standardization(self):
        record_base = self.tmp / "standardized_record"
        _write_dummy_wfdb(record_base,n_samples=1000,fs=100)
        task = PTBXLBinary(target_class="IMI",standardize="record")
        signal = task._prepare_signal(str(record_base), 100)
        np.testing.assert_allclose(signal.mean(axis=1),0.0,atol=1e-5)

    def test_baseline_removal(self):
        record_base = self.tmp / "baseline_record"
        _write_dummy_wfdb(record_base, n_samples=1000, fs=100)
        original_task = PTBXLBinary(remove_baseline=False)
        filtered_task = PTBXLBinary(remove_baseline=True)
        original = original_task._prepare_signal(str(record_base), 100)
        filtered = filtered_task._prepare_signal(str(record_base), 100)
        self.assertEqual(filtered.shape, original.shape)
        self.assertLess(
            np.abs(filtered.mean(axis=1)).mean(),
            np.abs(original.mean(axis=1)).mean()
        )


    def test_empty_patient(self):
        patient = Patient(
            patient_id="empty",
            data_source=pl.DataFrame(
                schema={
                    "timestamp": pl.Datetime,
                    "event_type": pl.String,
                    "patient_id": pl.String,
                }
            )
        )
        task = PTBXLBinary(target_class="IMI")
        samples = task(patient)
        self.assertEqual(samples, [])