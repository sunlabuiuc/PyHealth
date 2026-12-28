"""RetinaMNIST loader and grading task on a tiny synthetic archive."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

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

    def test_another_archive_in_the_same_directory_replaces_the_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _archive(root / "retinamnist_224.npz")
            small = {k: v[:, :4, :4] if k.endswith("images") else v for k, v in np.load(root / "retinamnist_224.npz").items()}
            np.savez(root / "retinamnist.npz", **small)
            kwargs = {"root": str(root), "cache_dir": str(root / "cache"), "metadata_dir": str(root / "meta")}
            first = root / "meta" / "images" / "train_0000.png"
            RetinaMNISTDataset(**kwargs)
            self.assertEqual(Image.open(first).size, (8, 8))
            RetinaMNISTDataset(archive="retinamnist.npz", **kwargs)
            self.assertEqual(Image.open(first).size, (4, 4))

    def test_without_a_metadata_dir_nothing_is_written_to_the_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _archive(root / "retinamnist_224.npz")
            fallback = root / "default"
            with mock.patch("pyhealth.datasets.retinamnist._default_cache_dir", lambda name: fallback / name):
                dataset = RetinaMNISTDataset(root=str(root))
            self.assertEqual(dataset.metadata_dir, fallback / "retinamnist")
            self.assertTrue(dataset.metadata_path.is_file())

    def test_the_task_makes_one_graded_sample_per_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _archive(root / "retinamnist_224.npz")
            dataset = RetinaMNISTDataset(root=str(root), cache_dir=str(root / "cache"), metadata_dir=str(root / "meta"))
            task = RetinaMNISTGrading(image_size=8)
            samples = [sample for patient in dataset.iter_patients() for sample in task(patient)]
            self.assertEqual(len(samples), 11)
            self.assertEqual(set(samples[0]), {"patient_id", "image_id", "split", "image", "grade"})
            self.assertTrue(all(isinstance(s["grade"], str) and s["grade"] in task.output_schema["grade"][1]["labels"] for s in samples))
            built = dataset.set_task(task)
            self.assertEqual(tuple(built[0]["image"].shape), (3, 8, 8))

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
