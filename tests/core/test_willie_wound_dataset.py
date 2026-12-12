"""Tests for WillieWoundDataset on a synthetic image tree."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pyhealth.datasets import WillieWoundDataset
from tests.core.willie_wound_test_utils import build_willie_wound_root


class TestWillieWoundDataset(unittest.TestCase):
    """Dataset loading, Medetec filtering, and default task wiring."""

    def setUp(self) -> None:
        """Build the synthetic WILLIE tree in a temporary directory."""
        self.tmp = Path(tempfile.mkdtemp())
        self.root = build_willie_wound_root(self.tmp / "willie")
        self.cache = self.tmp / "cache"

    def tearDown(self) -> None:
        """Remove the temporary directory."""
        shutil.rmtree(self.tmp)

    def test_loads_classification_and_segmentation_rows(self) -> None:
        """Rows carry labels, splits, sources and FUSeg masks."""
        dataset = WillieWoundDataset(root=str(self.root), cache_dir=str(self.cache))
        meta = pd.read_csv(dataset.metadata_path)
        labels = meta["label"].fillna("").astype(str)
        masks = meta["mask_path"].fillna("").astype(str)
        self.assertEqual(len(meta), 5)
        self.assertEqual(int((labels != "").sum()), 4)
        self.assertEqual(int((masks != "").sum()), 1)
        self.assertEqual(len(dataset.unique_patient_ids), 5)
        self.assertFalse(any(self.root.rglob("*pyhealth*")))

    def test_exclude_medetec(self) -> None:
        """Dropping Medetec leaves no Medetec rows."""
        dataset = WillieWoundDataset(
            root=str(self.root),
            cache_dir=str(self.cache),
            include_medetec=False,
        )
        meta = pd.read_csv(dataset.metadata_path)
        labels = meta["label"].fillna("").astype(str)
        sources = meta.loc[labels != "", "source"].astype(str)
        self.assertEqual(int(sources.str.contains("Medetec").sum()), 0)
        self.assertEqual(int((labels != "").sum()), 3)

    def test_variants_share_cache_without_clobbering(self) -> None:
        """Two dataset variants keep separate metadata files."""
        full = WillieWoundDataset(root=str(self.root), cache_dir=str(self.cache))
        azh_only = WillieWoundDataset(
            root=str(self.root),
            cache_dir=str(self.cache),
            include_medetec=False,
        )
        self.assertNotEqual(full.metadata_path, azh_only.metadata_path)
        full_meta = pd.read_csv(full.metadata_path)
        azh_meta = pd.read_csv(azh_only.metadata_path)
        self.assertEqual(int((full_meta["label"].fillna("") != "").sum()), 4)
        self.assertEqual(int((azh_meta["label"].fillna("") != "").sum()), 3)

    def test_missing_manifest_raises(self) -> None:
        """A missing classification manifest raises ``FileNotFoundError``."""
        (self.root / "manifests" / "cls_train.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            WillieWoundDataset(root=str(self.root), cache_dir=str(self.cache))

    def test_default_task(self) -> None:
        """The default task is the classification task."""
        dataset = WillieWoundDataset(root=str(self.root), cache_dir=str(self.cache))
        self.assertEqual(dataset.default_task.task_name, "WillieWoundClassification")


if __name__ == "__main__":
    unittest.main()
