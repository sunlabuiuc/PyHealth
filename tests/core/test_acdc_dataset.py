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


class TestACDCIncompleteFolders(unittest.TestCase):
    def _load(self, directory, **kwargs):
        dataset = ACDCDataset(root=str(Path(directory) / "ACDC"), cache_dir=str(Path(directory) / "cache"),
                              metadata_dir=str(Path(directory) / "meta"), **kwargs)
        return dataset, pd.read_csv(Path(directory) / "meta" / "msd-metadata-pyhealth.csv")

    def test_a_patient_without_info_is_skipped_with_a_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            _make_acdc(Path(directory) / "ACDC")
            (Path(directory) / "ACDC" / "training" / "patient002" / "Info.cfg").unlink()
            with self.assertLogs("pyhealth.datasets.acdc", level="WARNING") as logs:
                _, table = self._load(directory)
        self.assertEqual(sorted(set(table["patient_id"])), ["patient001", "patient101"])
        self.assertTrue(any("patient002" in line for line in logs.output))

    def test_a_frame_without_a_mask_is_listed_but_gives_no_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            _make_acdc(Path(directory) / "ACDC")
            (Path(directory) / "ACDC" / "training" / "patient001" / "patient001_frame12_gt.nii.gz").unlink()
            dataset, table = self._load(directory)
            task = MSDSegmentationTask(num_classes=4)
            samples = [s for patient in dataset.unique_patient_ids for s in task(dataset.get_patient(patient))]
        self.assertEqual(len(table), 6)
        self.assertNotIn("patient001_ES", [s["record_id"] for s in samples])
        self.assertEqual(len(samples), 5)

    def test_refresh_metadata_rebuilds_the_table(self):
        with tempfile.TemporaryDirectory() as directory:
            _make_acdc(Path(directory) / "ACDC")
            self._load(directory)
            (Path(directory) / "ACDC" / "testing" / "patient101" / "patient101_frame01.nii.gz").unlink()
            self.assertEqual(len(self._load(directory)[1]), 6)  # the saved table is reused
            self.assertEqual(len(self._load(directory, refresh_metadata=True)[1]), 5)

    def test_folders_without_any_frame_raise_and_save_no_table(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "ACDC" / "training" / "patient001").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "no ED or ES frames"):
                self._load(directory)
            self.assertFalse((Path(directory) / "meta" / "msd-metadata-pyhealth.csv").exists())


if __name__ == "__main__":
    unittest.main()
