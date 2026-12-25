"""MIMICCXRReportDataset, using a fabricated MIMIC-CXR folder (no real data)."""

import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image

from pyhealth.datasets import MIMICCXRReportDataset
from pyhealth.datasets.mimic_cxr_report import (
    METADATA_CSV,
    REPORTS_CSV,
    parse_findings,
    prepare_mimic_cxr_report,
)

COLUMNS = (
    "dicom_id",
    "subject_id",
    "study_id",
    "ViewPosition",
    "StudyDate",
    "StudyTime",
)

FINDINGS_REPORT = (
    "                                 FINAL REPORT\n"
    " EXAMINATION:  CHEST (PORTABLE AP)\n\n"
    " INDICATION:  ___ with cough.\n\n"
    " FINDINGS:\n\n"
    " {findings}\n\n"
    " IMPRESSION:\n\n"
    " No acute process.\n"
)
IMPRESSION_ONLY = " FINAL REPORT\n IMPRESSION:  Stable appearance.\n"

# (dicom_id, subject_id, study_id, view, date, time, report text or None, image?)
ROWS = [
    # Patient 1: two AP studies with findings and one PA image.
    (
        "d1a",
        "10000001",
        "50000001",
        "AP",
        "21500101",
        "93012.5",
        "Lungs are clear.",
        True,
    ),
    (
        "d1b",
        "10000001",
        "50000002",
        "AP",
        "21500301",
        "101500",
        "Small effusion.",
        True,
    ),
    (
        "d1c",
        "10000001",
        "50000003",
        "PA",
        "21500401",
        "101500",
        "Heart is large.",
        True,
    ),
    # Patient 2: an impression-only study and one with findings.
    ("d2a", "10000002", "50000004", "AP", "21510101", "080000", None, True),
    (
        "d2b",
        "10000002",
        "50000005",
        "AP",
        "21510201",
        "080000",
        "No pneumothorax.",
        True,
    ),
    # Patient 3: the image was not downloaded.
    (
        "d3a",
        "10000003",
        "50000006",
        "AP",
        "21520101",
        "080000",
        "Tube in place.",
        False,
    ),
    # Patient 4: two AP images of one study (a duplicate); only one is kept.
    ("d4a", "11000004", "50000007", "AP", "21530101", "080000", "Mild edema.", True),
    ("d4b", "11000004", "50000007", "AP", "21530101", "080000", "Mild edema.", True),
]


def write_fixture(root: Path, report_root: Path | None = None) -> None:
    """Writes metadata, reports and 8x8 JPGs in the MIMIC-CXR layout."""
    report_root = report_root or root
    lines = [",".join(COLUMNS)]
    for dicom, subject, study, view, date, time, text, has_image in ROWS:
        lines.append(f"{dicom},{subject},{study},{view},{date},{time}")
        folder = f"files/p{subject[:2]}/p{subject}"
        report = report_root / folder / f"s{study}.txt"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            IMPRESSION_ONLY if text is None else FINDINGS_REPORT.format(findings=text)
        )
        if has_image:
            image = root / folder / f"s{study}" / f"{dicom}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (8, 8), color=128).save(image)
    with gzip.open(root / METADATA_CSV, "wt") as f:
        f.write("\n".join(lines) + "\n")


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


class TestParseFindings(unittest.TestCase):
    def test_findings_end_at_the_next_section(self):
        text = FINDINGS_REPORT.format(findings="Lungs are\n clear.")
        self.assertEqual(parse_findings(text), "Lungs are clear.")

    def test_findings_run_to_the_end_without_a_later_section(self):
        self.assertEqual(parse_findings(" FINDINGS: No effusion.\n"), "No effusion.")

    def test_header_is_case_insensitive(self):
        self.assertEqual(parse_findings("Findings: Normal heart."), "Normal heart.")

    def test_report_without_findings_gives_empty_string(self):
        self.assertEqual(parse_findings(IMPRESSION_ONLY), "")

    def test_empty_findings_section_gives_empty_string(self):
        self.assertEqual(parse_findings(" FINDINGS:\n\n IMPRESSION: x"), "")


class TestPrepareMIMICCXRReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_fixture(self.root)

    def test_cohort_is_ap_with_images_and_findings(self):
        table = read_table(prepare_mimic_cxr_report(self.root))
        self.assertEqual(
            sorted(table["study_id"]), ["50000001", "50000002", "50000005", "50000007"]
        )
        self.assertEqual(set(table["viewposition"]), {"AP"})

    def test_one_image_per_study(self):
        table = read_table(prepare_mimic_cxr_report(self.root))
        self.assertEqual(table["study_id"].tolist().count("50000007"), 1)
        self.assertEqual(
            table.loc[table.study_id == "50000007", "dicom_id"].item(), "d4a"
        )

    def test_columns_paths_and_times(self):
        table = read_table(prepare_mimic_cxr_report(self.root))
        row = table[table.study_id == "50000001"].iloc[0]
        self.assertEqual(row["findings"], "Lungs are clear.")
        self.assertEqual(row["studytime"], "093012")
        self.assertTrue(Path(row["image_path"]).exists())
        self.assertTrue(row["image_path"].endswith("p10/p10000001/s50000001/d1a.jpg"))

    def test_missing_images_are_kept_when_not_required(self):
        table = read_table(prepare_mimic_cxr_report(self.root, require_images=False))
        self.assertIn("50000006", set(table["study_id"]))

    def test_views_none_keeps_pa(self):
        table = read_table(prepare_mimic_cxr_report(self.root, views=None))
        self.assertIn("PA", set(table["viewposition"]))

    def test_reports_can_live_in_another_directory(self):
        with (
            tempfile.TemporaryDirectory() as images,
            tempfile.TemporaryDirectory() as txt,
        ):
            write_fixture(Path(images), report_root=Path(txt))
            table = read_table(prepare_mimic_cxr_report(images, report_root=txt))
        self.assertEqual(len(table), 4)

    def test_missing_report_file_is_skipped(self):
        (self.root / "files/p10/p10000001/s50000001.txt").unlink()
        table = read_table(prepare_mimic_cxr_report(self.root))
        self.assertNotIn("50000001", set(table["study_id"]))

    def test_missing_metadata_raises(self):
        (self.root / METADATA_CSV).unlink()
        with self.assertRaises(FileNotFoundError):
            prepare_mimic_cxr_report(self.root)

    def test_missing_reports_directory_raises(self):
        with (
            tempfile.TemporaryDirectory() as empty,
            self.assertRaises(FileNotFoundError),
        ):
            prepare_mimic_cxr_report(self.root, report_root=empty)

    def test_missing_metadata_column_raises(self):
        with gzip.open(self.root / METADATA_CSV, "wt") as f:
            f.write("dicom_id,subject_id,study_id\nd1a,10000001,50000001\n")
        with self.assertRaises(ValueError):
            prepare_mimic_cxr_report(self.root)

    @unittest.skipIf(os.geteuid() == 0, "root can write to read-only directories")
    def test_read_only_root_writes_to_the_home_cache(self):
        with (
            tempfile.TemporaryDirectory() as cache,
            patch(
                "pyhealth.datasets.metadata_csv.metadata_cache_dir",
                return_value=Path(cache),
            ),
        ):
            self.root.chmod(0o500)
            try:
                path = prepare_mimic_cxr_report(self.root)
            finally:
                self.root.chmod(0o700)
            self.assertEqual(path, Path(cache) / REPORTS_CSV)


class TestMIMICCXRReportDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "data"
        cls.root.mkdir()
        write_fixture(cls.root)
        cls.cache = Path(tmp.name) / "cache"
        cls.dataset = MIMICCXRReportDataset(root=str(cls.root), cache_dir=cls.cache)
        cls.dataset.get_patient("10000001")  # build the event table once

    def test_patients_are_parsed(self):
        self.assertEqual(
            sorted(self.dataset.unique_patient_ids),
            ["10000001", "10000002", "11000004"],
        )

    def test_events_hold_findings_and_image_paths(self):
        events = self.dataset.get_patient("10000001").get_events("reports")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["findings"], "Lungs are clear.")
        self.assertTrue(events[0]["image_path"].endswith("d1a.jpg"))
        self.assertEqual(events[0]["viewposition"], "AP")

    def test_events_are_timestamped_by_study_date_and_time(self):
        events = self.dataset.get_patient("10000001").get_events("reports")
        self.assertEqual(str(events[0].timestamp), "2150-01-01 09:30:12")
        self.assertLess(events[0].timestamp, events[1].timestamp)

    def test_build_settings_are_saved(self):
        settings = json.loads(
            (self.root / "mimic-cxr-report-pyhealth.json").read_text()
        )
        self.assertEqual(settings["views"], ["AP"])
        self.assertTrue(settings["require_images"])


class TestMIMICCXRReportRebuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write_fixture(self.root)
        prepare_mimic_cxr_report(self.root)

    def _stale(self, **kwargs) -> bool:
        with (
            patch(
                "pyhealth.datasets.mimic_cxr_report.prepare_mimic_cxr_report",
                side_effect=RuntimeError("rebuilt"),
            ),
            patch("pyhealth.datasets.mimic_cxr_report.BaseDataset.__init__"),
        ):
            try:
                MIMICCXRReportDataset(root=str(self.root), **kwargs)
            except RuntimeError:
                return True
        return False

    def test_table_without_saved_settings_is_rebuilt(self):
        self.assertTrue(self._stale())

    def test_changed_views_rebuild_and_same_settings_reuse(self):
        settings = {
            "report_root": str(self.root.resolve()),
            "views": ["AP"],
            "require_images": True,
        }
        (self.root / "mimic-cxr-report-pyhealth.json").write_text(json.dumps(settings))
        self.assertFalse(self._stale())
        self.assertTrue(self._stale(views=("AP", "PA")))
        self.assertTrue(self._stale(refresh=True))


if __name__ == "__main__":
    unittest.main()
