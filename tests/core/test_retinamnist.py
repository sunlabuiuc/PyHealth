"""RetinaMNIST loader and grading task on a tiny synthetic archive."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pyhealth.datasets import RetinaMNISTDataset
from pyhealth.tasks import RetinaMNISTGrading


def _archive(path: Path):
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in (("train", 6), ("val", 2), ("test", 3)):
        arrays[f"{split}_images"] = rng.integers(0, 255, size=(n, 8, 8, 3), dtype=np.uint8)
        arrays[f"{split}_labels"] = (np.arange(n) % 5).reshape(-1, 1)
    np.savez(path, **arrays)


class TestRetinaMNIST(unittest.TestCase):
    def test_dataset_unpacks_pngs_and_keeps_the_official_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); _archive(root / "retinamnist_224.npz")
            dataset = RetinaMNISTDataset(root=str(root), cache_dir=str(root / "cache"), metadata_dir=str(root / "meta"))
            table = pd.read_csv(root / "meta" / "retinamnist-metadata-pyhealth.csv")
            self.assertEqual(len(table), 11)
            self.assertEqual(sorted(set(table["split"])), ["test", "train", "val"])
            self.assertTrue(all(Path(p).exists() for p in table["path"]))
            self.assertEqual(sorted(set(table["grade"].astype(str))), ["0", "1", "2", "3", "4"])
            self.assertEqual(len(dataset.unique_patient_ids), 11)

    def test_missing_archive_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                RetinaMNISTDataset(root=directory, cache_dir=directory)

    def test_task_schema_orders_the_classes_by_severity(self):
        task = RetinaMNISTGrading()
        self.assertEqual(task.output_schema["grade"][1]["labels"], ["0", "1", "2", "3", "4"])
        self.assertEqual(RetinaMNISTGrading(image_size=64).input_schema["image"][1]["image_size"], 64)


if __name__ == "__main__":
    unittest.main()
