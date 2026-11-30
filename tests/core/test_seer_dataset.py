"""Tests for SEERDataset and prepare_seer.

All data are synthetic (see ``seer_test_utils``).
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pyhealth.datasets import SEERDataset, SubjectSplit
from pyhealth.datasets.seer import (
    SEER_REQUIRED_COLUMNS,
    normalize_seer_column,
    prepare_seer,
)
from tests.core.seer_test_utils import HEADER, ROWS, write_export


class TestNormalizeSeerColumn(unittest.TestCase):
    def test_names(self):
        for name, expected in (
            ("Patient ID", "patient_id"),
            ("Race recode (W, B, AI, API)", "race_recode_w_b_ai_api"),
            (
                "Age recode with single ages and 85+",
                "age_recode_with_single_ages_and_85",
            ),
            ("Site recode ICD-O-3/WHO 2008", "site_recode_icd_o_3_who_2008"),
            ("  Survival months ", "survival_months"),
        ):
            self.assertEqual(normalize_seer_column(name), expected)

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            normalize_seer_column(" (+) ")


class TestPrepareSeer(unittest.TestCase):
    """``prepare_seer`` validates an export and writes the table and config."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_table_and_config(self):
        write_export(self.root)
        out = prepare_seer(str(self.root))
        table = pd.read_csv(out, dtype=str, keep_default_na=False)
        self.assertEqual(out.name, "seer_cases.csv")
        self.assertEqual(len(table), len(ROWS))
        self.assertEqual(
            list(table.columns), [normalize_seer_column(name) for name in HEADER]
        )
        for name in SEER_REQUIRED_COLUMNS:
            self.assertIn(name, table.columns)
        # Codes stay text; leading zeros kept.
        self.assertEqual(table["survival_months"][0], "0012")
        self.assertEqual(table["cs_tumor_size_2004_2015"][1], "999")
        self.assertEqual(table["summary_stage_2000_1998_2017"][5], "Blank(s)")
        config = (self.root / "seer_cases.yaml").read_text()
        self.assertIn("cs_tumor_size_2004_2015", config)
        self.assertNotIn("er_status_recode_breast_cancer_1990", config)

    def test_tab_delimited_txt(self):
        write_export(self.root, name="listing.txt", sep="\t")
        table = pd.read_csv(prepare_seer(str(self.root)), dtype=str)
        self.assertEqual(len(table), len(ROWS))
        self.assertEqual(table["sex"][2], "Male")

    def test_whitespace_stripped_and_repeated_rows_dropped(self):
        rows = [list(ROWS[0]), list(ROWS[0]), list(ROWS[2])]
        rows[2][3] = "  Male "
        write_export(self.root, rows=rows)
        table = pd.read_csv(prepare_seer(str(self.root)), dtype=str)
        self.assertEqual(len(table), 2)
        self.assertEqual(table["sex"][1], "Male")

    def test_missing_required_column(self):
        keep = [i for i, name in enumerate(HEADER) if name != "Survival months"]
        write_export(
            self.root,
            header=[HEADER[i] for i in keep],
            rows=[[row[i] for i in keep] for row in ROWS],
        )
        with self.assertRaisesRegex(ValueError, "survival_months"):
            prepare_seer(str(self.root))
        self.assertFalse((self.root / "seer_cases.csv").exists())

    def test_columns_with_same_normalized_name(self):
        header = [*HEADER, "Survival Months!"]
        write_export(self.root, header=header, rows=[[*row, "1"] for row in ROWS])
        with self.assertRaisesRegex(ValueError, "normalized name"):
            prepare_seer(str(self.root))

    def test_invalid_year_and_patient_id(self):
        rows = [list(row) for row in ROWS]
        rows[0][1] = "Unknown"
        write_export(self.root, rows=rows)
        with self.assertRaisesRegex(ValueError, "four-digit year"):
            prepare_seer(str(self.root))
        rows = [list(row) for row in ROWS]
        rows[3][0] = " "
        write_export(self.root, rows=rows)
        with self.assertRaisesRegex(ValueError, "patient ID"):
            prepare_seer(str(self.root))

    def test_no_export_or_several(self):
        with self.assertRaises(FileNotFoundError):
            prepare_seer(str(self.root))
        with self.assertRaises(FileNotFoundError):
            prepare_seer(str(self.root), export_file="absent.csv")
        write_export(self.root, name="a.csv")
        write_export(self.root, name="b.txt")
        with self.assertRaisesRegex(ValueError, "export_file"):
            prepare_seer(str(self.root))
        prepare_seer(str(self.root), export_file="b.txt")


class TestSEERDataset(unittest.TestCase):
    """Loading, patients, code book and the temporal split."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        write_export(cls.root)
        cls.cache = Path(tempfile.mkdtemp())
        cls.dataset = SEERDataset(root=str(cls.root), cache_dir=str(cls.cache))
        # Load events once; keeps tests fast.
        cls.dataset.get_patient("1001")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.cache)

    def test_loads(self):
        self.assertEqual(self.dataset.dataset_name, "seer")
        self.assertEqual(
            sorted(self.dataset.unique_patient_ids),
            ["1001", "1002", "1003", "1004", "1005"],
        )
        self.assertEqual(
            self.dataset.columns, [normalize_seer_column(name) for name in HEADER[1:]]
        )

    def test_one_event_per_tumor_record(self):
        events = self.dataset.get_patient("1001").get_events(event_type="seer")
        self.assertEqual(len(events), 2)
        # Ordered by diagnosis year (the timestamp).
        self.assertEqual([event.timestamp.year for event in events], [2004, 2008])
        self.assertEqual(
            [event["site_recode_icd_o_3_who_2008"] for event in events],
            ["Lung and Bronchus", "Breast"],
        )
        self.assertEqual(events[0]["survival_months"], "0012")
        self.assertEqual(events[0]["year_of_diagnosis"], "2004")
        self.assertEqual(events[1]["cs_tumor_size_2004_2015"], "999")

    def test_missing_export_raises(self):
        empty = Path(tempfile.mkdtemp())
        try:
            with self.assertRaises(FileNotFoundError):
                SEERDataset(root=str(empty))
        finally:
            shutil.rmtree(empty)

    def test_prepared_table_reused_or_rebuilt(self):
        root, cache = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        try:
            export = write_export(root)
            SEERDataset(root=str(root), cache_dir=str(cache))
            prepared = root / "seer_cases.csv"
            built = prepared.stat().st_mtime_ns
            # Unchanged export: table kept.
            SEERDataset(root=str(root), cache_dir=str(cache))
            self.assertEqual(prepared.stat().st_mtime_ns, built)
            # Newer export: prepared again.
            write_export(root, rows=ROWS[:3])
            newer = prepared.stat().st_mtime + 10
            os.utime(export, (newer, newer))
            SEERDataset(root=str(root), cache_dir=str(cache))
            self.assertEqual(len(pd.read_csv(prepared)), 3)
            # Prepared table alone is enough.
            export.unlink()
            dataset = SEERDataset(root=str(root), cache_dir=str(cache))
            self.assertEqual(len(dataset.columns), len(HEADER) - 1)
        finally:
            shutil.rmtree(root)
            shutil.rmtree(cache)

    def test_category_codes(self):
        codes = self.dataset.category_codes()
        self.assertEqual(codes["sex"], {"Female": 0, "Male": 1})
        self.assertEqual(
            codes["summary_stage_2000_1998_2017"],
            {"Blank(s)": 0, "Distant": 1, "Localized": 2, "Regional": 3},
        )
        # Text values are coded above the numbers.
        self.assertEqual(codes["survival_months"], {"Unknown": 31})
        # Number-only columns need no codes.
        self.assertNotIn("cs_tumor_size_2004_2015", codes)
        self.assertNotIn("year_of_diagnosis", codes)
        self.assertEqual(list(self.dataset.category_codes(["sex"])), ["sex"])

    def test_temporal_split(self):
        split = self.dataset.temporal_split(
            train_years=(2004, 2007), test_years=(2008, 2009), val_ratio=0.5, seed=0
        )
        self.assertIsInstance(split, SubjectSplit)
        train, valid, test = split.subjects
        # 1001 spans both periods; left out.
        self.assertEqual(sorted([*train, *valid]), ["1002", "1003"])
        self.assertEqual((len(train), len(valid)), (1, 1))
        self.assertEqual(sorted(test), ["1004", "1005"])
        again = self.dataset.temporal_split(val_ratio=0.5, seed=0)
        self.assertEqual(split.to_dict(), again.to_dict())

    def test_temporal_split_validation(self):
        for kwargs in (
            {"train_years": (2007, 2004)},
            {"train_years": (2004, 2008), "test_years": (2008, 2009)},
            {"val_ratio": 0.0},
            {"val_ratio": 1.0},
            # Nobody is diagnosed in 2010-2011.
            {"test_years": (2010, 2011)},
        ):
            with self.assertRaises(ValueError):
                self.dataset.temporal_split(**kwargs)


if __name__ == "__main__":
    unittest.main()
