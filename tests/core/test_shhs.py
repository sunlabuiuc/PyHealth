"""Tests for SHHSDataset (PyHealth 2.0 migration)."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pyhealth.datasets.shhs import SHHSDataset, _parse_patient_id


class TestParsePatientId(unittest.TestCase):
    def test_shhs1_filename(self):
        self.assertEqual(_parse_patient_id("shhs1-200001.edf"), "200001")

    def test_shhs2_filename(self):
        self.assertEqual(_parse_patient_id("shhs2-300002.edf"), "300002")

    def test_various_ids(self):
        self.assertEqual(_parse_patient_id("shhs1-123456.edf"), "123456")
        self.assertEqual(_parse_patient_id("shhs2-999999.edf"), "999999")


class TestSHHSDataset(unittest.TestCase):
    def _touch(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")

    def test_prepare_metadata_creates_expected_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            shhs1_dir = root / "edfs" / "shhs1"
            shhs2_dir = root / "edfs" / "shhs2"
            self._touch(shhs1_dir / "shhs1-200001.edf")
            self._touch(shhs1_dir / "shhs1-200002.edf")
            self._touch(shhs2_dir / "shhs2-200001.edf")

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = False
            ds.prepare_metadata()

            shhs1_csv = root / "shhs-shhs1-pyhealth.csv"
            shhs2_csv = root / "shhs-shhs2-pyhealth.csv"

            self.assertTrue(shhs1_csv.exists())
            self.assertTrue(shhs2_csv.exists())

            shhs1_df = pd.read_csv(shhs1_csv)
            shhs2_df = pd.read_csv(shhs2_csv)

            self.assertEqual(len(shhs1_df), 2)
            self.assertEqual(len(shhs2_df), 1)

            self.assertIn("patient_id", shhs1_df.columns)
            self.assertIn("signal_file", shhs1_df.columns)
            self.assertIn("label_file", shhs1_df.columns)

            self.assertEqual(str(shhs1_df.loc[0, "patient_id"]), "200001")
            self.assertTrue(str(shhs1_df.loc[0, "signal_file"]).endswith("shhs1-200001.edf"))
            self.assertIn("shhs1-200001-profusion.xml", str(shhs1_df.loc[0, "label_file"]))

            self.assertEqual(str(shhs2_df.loc[0, "patient_id"]), "200001")
            self.assertTrue(str(shhs2_df.loc[0, "signal_file"]).endswith("shhs2-200001.edf"))
            self.assertIn("shhs2-200001-profusion.xml", str(shhs2_df.loc[0, "label_file"]))

            ds.prepare_metadata()

    def test_dev_mode_limits_patients(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            shhs1_dir = root / "edfs" / "shhs1"
            for i in range(10):
                self._touch(shhs1_dir / f"shhs1-{100000 + i}.edf")

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = True
            ds.prepare_metadata()

            shhs1_csv = root / "shhs-shhs1-pyhealth.csv"
            self.assertTrue(shhs1_csv.exists())
            shhs1_df = pd.read_csv(shhs1_csv)
            self.assertEqual(len(shhs1_df), 5)

    def test_missing_edf_dir_is_handled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = False
            ds.prepare_metadata()

    def test_config_yaml_exists(self):
        config_path = Path(__file__).parent.parent.parent / "pyhealth" / "datasets" / "configs" / "shhs.yaml"
        self.assertTrue(config_path.exists(), f"Config not found at {config_path}")
        content = config_path.read_text()
        self.assertIn("shhs1", content)
        self.assertIn("shhs2", content)
        self.assertIn("patient_id", content)
        self.assertIn("signal_file", content)
        self.assertIn("label_file", content)


if __name__ == "__main__":
    unittest.main()


class TestSHHSDatasetAdditional(unittest.TestCase):
    """Additional tests to improve coverage."""

    def _touch(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")

    def test_prepare_metadata_skips_existing_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shhs1_dir = root / "edfs" / "shhs1"
            self._touch(shhs1_dir / "shhs1-200001.edf")

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = False
            ds.prepare_metadata()

            csv_path = root / "shhs-shhs1-pyhealth.csv"
            self.assertTrue(csv_path.exists())

            original_content = csv_path.read_text()
            csv_path.write_text("modified\n")

            ds.prepare_metadata()
            content = csv_path.read_text()
            self.assertEqual(content, "modified\n")

    def test_prepare_metadata_shhs2_label_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shhs2_dir = root / "edfs" / "shhs2"
            self._touch(shhs2_dir / "shhs2-300001.edf")

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = False
            ds.prepare_metadata()

            csv_path = root / "shhs-shhs2-pyhealth.csv"
            self.assertTrue(csv_path.exists())
            df = pd.read_csv(csv_path)
            label_file = str(df.loc[0, "label_file"])
            self.assertIn("annotations-events-profusion/label", label_file)
            self.assertIn("shhs2-300001-profusion.xml", label_file)

    def test_prepare_metadata_shhs1_label_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shhs1_dir = root / "edfs" / "shhs1"
            self._touch(shhs1_dir / "shhs1-200001.edf")

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = False
            ds.prepare_metadata()

            csv_path = root / "shhs-shhs1-pyhealth.csv"
            self.assertTrue(csv_path.exists())
            df = pd.read_csv(csv_path)
            label_file = str(df.loc[0, "label_file"])
            self.assertIn("annotations-events-profusion/shhs1", label_file)
            self.assertIn("shhs1-200001-profusion.xml", label_file)

    def test_multiple_patients_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shhs1_dir = root / "edfs" / "shhs1"
            self._touch(shhs1_dir / "shhs1-300003.edf")
            self._touch(shhs1_dir / "shhs1-100001.edf")
            self._touch(shhs1_dir / "shhs1-200002.edf")

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = False
            ds.prepare_metadata()

            csv_path = root / "shhs-shhs1-pyhealth.csv"
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), 3)
            pids = [str(x) for x in df["patient_id"].tolist()]
            self.assertEqual(pids, sorted(pids))

    def test_dev_mode_with_fewer_than_5(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shhs1_dir = root / "edfs" / "shhs1"
            self._touch(shhs1_dir / "shhs1-100001.edf")
            self._touch(shhs1_dir / "shhs1-100002.edf")

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = True
            ds.prepare_metadata()

            csv_path = root / "shhs-shhs1-pyhealth.csv"
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), 2)

    def test_empty_edf_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shhs1_dir = root / "edfs" / "shhs1"
            shhs1_dir.mkdir(parents=True)

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.dev = False
            ds.prepare_metadata()

            csv_path = root / "shhs-shhs1-pyhealth.csv"
            self.assertFalse(csv_path.exists())
