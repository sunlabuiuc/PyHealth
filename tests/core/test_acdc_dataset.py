"""ACDC loader: one case per labelled phase, patients keep their two phases together."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pyhealth.datasets import ACDCDataset
from pyhealth.tasks import MSDSegmentationTask


def _make_acdc(root: Path):
    for split, names in (("training", ("patient001", "patient002")), ("testing", ("patient101",))):
        for name in names:
            folder = root / split / name
            folder.mkdir(parents=True)
            (folder / "Info.cfg").write_text("ED: 1\nES: 12\nGroup: DCM\nHeight: 184.0\n")
            for frame in ("01", "12"):
                (folder / f"{name}_frame{frame}.nii.gz").write_bytes(b"x")
                (folder / f"{name}_frame{frame}_gt.nii.gz").write_bytes(b"x")
            (folder / f"{name}_4d.nii.gz").write_bytes(b"x")


class TestACDCDataset(unittest.TestCase):
    def test_metadata_has_one_row_per_labelled_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ACDC"; _make_acdc(root)
            dataset = ACDCDataset(root=str(root), cache_dir=str(Path(directory) / "cache"), metadata_dir=str(Path(directory) / "meta"))
            table = pd.read_csv(Path(directory) / "meta" / "msd-metadata-pyhealth.csv")
            self.assertEqual(len(table), 6)
            self.assertEqual(sorted(table["record_id"])[:2], ["patient001_ED", "patient001_ES"])
            self.assertEqual(set(table["split"]), {"train"})
            self.assertEqual(set(table["official_split"]), {"training", "testing"})
            self.assertTrue(table["image_path"].str.contains("frame").all())
            self.assertEqual(set(table["group"]), {"DCM"})
            self.assertEqual(dataset.num_classes, 4)
            self.assertEqual(dataset.default_normalization, "mri")

    def test_the_task_gets_one_sample_per_labelled_frame_from_both_folders(self):
        # regression: the loader wrote split="training", the task reads "train", and the dataset had zero samples
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ACDC"; _make_acdc(root)
            dataset = ACDCDataset(root=str(root), cache_dir=str(Path(directory) / "cache"), metadata_dir=str(Path(directory) / "meta"))
            task = MSDSegmentationTask(num_classes=4)
            samples = [s for patient in dataset.unique_patient_ids for s in task(dataset.get_patient(patient))]
        self.assertEqual(sorted(s["record_id"] for s in samples),
                         sorted(f"{p}_{phase}" for p in ("patient001", "patient002", "patient101") for phase in ("ED", "ES")))

    def test_missing_training_folder_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                ACDCDataset(root=directory, cache_dir=str(Path(directory) / "cache"), metadata_dir=str(Path(directory) / "meta"))


if __name__ == "__main__":
    unittest.main()
