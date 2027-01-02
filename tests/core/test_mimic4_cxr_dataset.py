"""MIMIC4CXRDataset derives ``studytime`` and ``image_path`` while loading.

They used to go through a CSV written into the data folder, which therefore had to
be writable. The folder is now only read. All data here is invented.
"""

import gc
import gzip
import os
import shutil
import tempfile
import unittest
import warnings
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import polars as pl
import yaml
from litdata.streaming.shuffle import NoShuffle, Shuffle
from PIL import Image

from pyhealth.datasets import BaseDataset, MIMIC4CXRDataset, MIMIC4Dataset
from pyhealth.tasks import MIMICCXRStudyClassification

METADATA = "mimic-cxr-2.0.0-metadata.csv.gz"
DERIVED = "mimic-cxr-2.0.0-metadata-pyhealth.csv"
CONFIG = (
    Path(__file__).parents[2] / "pyhealth" / "datasets" / "configs" / "mimic4_cxr.yaml"
)
FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax",
    "Support Devices",
]
# dicom_id, subject_id, study_id, StudyTime
IMAGES = [
    ("a1", "10000001", "50000001", "123.002"),
    ("a2", "10000001", "50000001", "235959.9"),
    ("b1", "10000002", "50000002", "90000"),
]


def write_metadata(root, images=IMAGES, **columns):
    """Writes the original metadata file; ``columns`` override whole columns."""
    dicom_id, subject_id, study_id, study_time = zip(*images)
    pd.DataFrame(
        {
            "dicom_id": dicom_id,
            "subject_id": subject_id,
            "study_id": study_id,
            "PerformedProcedureStepDescription": "CHEST (PA AND LAT)",
            "ViewPosition": "PA",
            "Rows": "8",
            "Columns": "8",
            "StudyDate": "21500101",
            "StudyTime": study_time,
            "ProcedureCodeSequence_CodeMeaning": "CHEST (PA AND LAT)",
            "ViewCodeSequence_CodeMeaning": "postero-anterior",
            "PatientOrientationCodeSequence_CodeMeaning": "Erect",
            **columns,
        }
    ).to_csv(root / METADATA, index=False)


def write_root(root):
    """Writes a tiny MIMIC-CXR-JPG folder with every table the config knows."""
    root.mkdir()
    write_metadata(root)
    images = pd.DataFrame(
        [image[:3] for image in IMAGES], columns=["dicom_id", "subject_id", "study_id"]
    )
    for image in images.itertuples():
        folder = root / "files" / "p10" / f"p{image.subject_id}" / f"s{image.study_id}"
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("L", (8, 8)).save(folder / f"{image.dicom_id}.jpg")
    labels = images[["subject_id", "study_id"]].drop_duplicates()
    labels = labels.assign(**dict.fromkeys(FINDINGS, "1.0"))
    labels.to_csv(root / "mimic-cxr-2.0.0-chexpert.csv.gz", index=False)
    labels.to_csv(root / "mimic-cxr-2.0.0-negbio.csv.gz", index=False)
    labels.drop(columns="subject_id").rename(
        columns={"Lung Opacity": "Airspace Opacity"}
    ).to_csv(root / "mimic-cxr-2.1.0-test-set-labeled.csv", index=False)
    images.assign(split="train").to_csv(
        root / "mimic-cxr-2.0.0-split.csv.gz", index=False
    )


def snapshot(root):
    """Name, size and modification time of every file under ``root``."""
    return {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


class TestMIMIC4CXRDataset(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "cxr"
        self.cache = self.tmp / "cache"
        write_root(self.root)

    def _dataset(
        self, tables=("metadata", "chexpert"), root=None, cache_dir=None, **kwargs
    ):
        return MIMIC4CXRDataset(
            root=str(root or self.root),
            tables=list(tables),
            cache_dir=str(cache_dir or self.cache),
            **kwargs,
        )

    def _events(self, dataset, table="metadata"):
        return (
            dataset.global_event_df.filter(pl.col("event_type") == table)
            .sort("_source_row", f"{table}/dicom_id")
            .collect()
        )

    def _custom_config(self, metadata_file):
        """The shipped config with ``metadata_file`` in all five places."""
        config = yaml.safe_load(CONFIG.read_text())
        config["tables"]["metadata"]["file_path"] = metadata_file
        for name in ("chexpert", "negbio", "test_set_labeled", "split"):
            config["tables"][name]["join"][0]["file_path"] = metadata_file
        path = self.tmp / "custom.yaml"
        path.write_text(yaml.safe_dump(config))
        return str(path)

    # ---- cache

    def test_event_table_and_samples_are_reused(self):
        # LitData's shuffle caches keep the task files open, and Windows cannot
        # delete an open file. Cleanups run in reverse order, before the folder's.
        self.addCleanup(gc.collect)
        self.addCleanup(Shuffle.get_len.cache_clear)
        self.addCleanup(NoShuffle.get_chunks_and_intervals_per_workers.cache_clear)

        task = MIMICCXRStudyClassification(image_size=8)
        first = self._dataset()
        with first.set_task(task) as samples:
            self.assertEqual(len(samples), 2)

        second = self._dataset()
        self.assertEqual(second.cache_dir, first.cache_dir)
        with (
            patch.object(MIMIC4CXRDataset, "load_data", side_effect=AssertionError),
            patch.object(MIMIC4CXRDataset, "_task_transform", side_effect=AssertionError),
            patch.object(MIMIC4CXRDataset, "_proc_transform", side_effect=AssertionError),
            second.set_task(task) as samples,
        ):
            self.assertEqual(second.global_event_df.collect().height, 6)
            self.assertEqual(len(samples), 2)

    def test_changed_metadata_gives_a_new_cache(self):
        # Every table joins the metadata file, so its key must follow it.
        for table in ("metadata", "chexpert", "negbio", "test_set_labeled", "split"):
            with self.subTest(table):
                write_metadata(self.root)
                first = self._dataset([table])
                write_metadata(self.root, [(*IMAGES[0][:3], "1"), *IMAGES[1:]])
                os.utime(self.root / METADATA, (1, 1))
                second = self._dataset([table])
                self.assertNotEqual(second.cache_dir, first.cache_dir)
                self.assertEqual(
                    self._events(second, table)["timestamp"].min(),
                    datetime(2150, 1, 1, 0, 0, 1),
                )

    # ---- the data folder is only read

    def test_nothing_is_written_to_the_root(self):
        before = snapshot(self.root)
        self._dataset().global_event_df.collect()
        MIMIC4Dataset(
            cxr_root=str(self.root),
            cxr_tables=["metadata"],
            cache_dir=str(self.cache),
        ).global_event_df.collect()
        self.assertEqual(snapshot(self.root), before)

    @unittest.skipIf(
        os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
        "folder permissions do not apply",
    )
    def test_read_only_root(self):
        self.root.chmod(0o555)
        self.addCleanup(self.root.chmod, 0o755)
        self.assertEqual(self._events(self._dataset()).height, 3)

    def test_generated_csv_of_earlier_versions_is_ignored(self):
        expected = self._events(self._dataset())
        # What an earlier version left for another root, whole and cut short.
        columns = pd.read_csv(self.root / METADATA, nrows=0).columns
        old = ",".join([*columns, "image_path"]) + "\nold,1,2,,PA,8,8,21500101,000001"
        for name, content in {
            "outdated": old + ",,,,/old/root/old.jpg\n",
            "truncated": old,
            "empty": "",
        }.items():
            (self.root / DERIVED).write_text(content)
            for config in (None, self._custom_config(f"./{DERIVED}")):
                for cache in (self.cache, self.tmp / f"{name}_{config is None}"):
                    with self.subTest(name, config=config, cache=cache.name):
                        dataset = self._dataset(config_path=config, cache_dir=cache)
                        self.assertTrue(self._events(dataset).equals(expected))

    # ---- values

    def test_every_table_gets_the_padded_time(self):
        times = [
            datetime(2150, 1, 1, 0, 1, 23),
            datetime(2150, 1, 1, 23, 59, 59),
            datetime(2150, 1, 1, 9, 0, 0),
        ]
        for table in ("metadata", "chexpert", "negbio", "test_set_labeled", "split"):
            with self.subTest(table):
                events = self._events(self._dataset([table]), table)
                self.assertEqual(events["timestamp"].to_list(), times)
                self.assertEqual(
                    events["patient_id"].to_list(), [image[1] for image in IMAGES]
                )

    def test_image_path_follows_the_root_as_given(self):
        copy = self.tmp / "copy"
        shutil.copytree(self.root, copy)
        dotted = os.path.join(self.root, os.pardir, "copy")
        for root in (str(self.root), str(copy), f"{copy}{os.sep}", dotted):
            with self.subTest(root):
                paths = self._events(self._dataset(root=root))["metadata/image_path"]
                expected = [
                    os.path.join(root, "files", "p10", f"p{s}", f"s{t}", f"{d}.jpg")
                    for d, s, t, _ in IMAGES
                ]
                self.assertEqual(paths.to_list(), expected)
                self.assertTrue(all(os.path.isfile(path) for path in expected))

    def test_metadata_values_are_read_as_before(self):
        # Expected values are what the pandas-written CSV used to give.
        cases = [
            # StudyTime, ViewPosition -> studytime, viewposition
            ("5.9", "PA", "000005", "PA"),
            (" 7 ", "a, quoted \"comma\"", "000007", "a, quoted \"comma\""),
            ("1e3", "übersicht 胸部", "001000", "übersicht 胸部"),
            ("-5", "007", "-00005", "007"),
            ("abc", "none", "abc", "none"),
            ("", "", None, None),
            ("NA", "NA", None, None),
            ("nan", "N/A", None, None),
            ("None", "None", None, None),
            ("null", "null", None, None),
        ]
        times, views, expected_times, expected_views = zip(*cases)
        images = [(f"d{i}", "00000042", "007", t) for i, t in enumerate(times)]
        write_metadata(self.root, images, ViewPosition=views)
        config = yaml.safe_load(CONFIG.read_text())
        table = config["tables"]["metadata"]
        table["timestamp"] = None  # "abc" is not a time
        table["attributes"].append("studytime")
        path = self.tmp / "no_time.yaml"
        path.write_text(yaml.safe_dump(config))

        events = self._events(self._dataset(["metadata"], config_path=str(path)))
        self.assertEqual(events["metadata/studytime"].to_list(), list(expected_times))
        self.assertEqual(events["metadata/viewposition"].to_list(), list(expected_views))
        self.assertEqual(events["patient_id"].unique().to_list(), ["00000042"])
        self.assertEqual(events["metadata/study_id"].unique().to_list(), ["007"])

    def test_blank_lines_give_no_events(self):
        with gzip.open(self.root / METADATA, "rt") as file:
            header, *rows = file.read().splitlines()
        partial = "c1,10000003,50000003,,,,,21500101,1,,,"  # optional fields missing
        for i, blank in enumerate(("", "  ", "\t", "," * 11)):
            with self.subTest(blank):
                with gzip.open(self.root / METADATA, "wt") as file:
                    file.write("\n".join([header, rows[0], blank, partial, *rows[1:]]))
                    file.write(f"\n{blank}\n")
                dataset = self._dataset(["metadata"], cache_dir=self.tmp / f"new_{i}")
                events = self._events(dataset)
                self.assertEqual(
                    events["metadata/dicom_id"].to_list(), ["a1", "c1", "a2", "b1"]
                )
                self.assertEqual(events["patient_id"].null_count(), 0)

    def test_row_without_patient_or_study_is_refused(self):
        for column, position, table in (
            ("subject_id", 1, "metadata"),
            ("study_id", 2, "metadata"),
            ("study_id", 2, "chexpert"),  # joined on study_id
        ):
            for missing in ("", "NA"):
                with self.subTest(column, table=table, missing=missing):
                    image = list(IMAGES[0])
                    image[position] = missing
                    write_metadata(self.root, [image, *IMAGES[1:]])
                    message = f"{METADATA} has a row without {column}"
                    with self.assertRaisesRegex(ValueError, message):
                        _ = self._dataset([table]).global_event_df

    # ---- configs

    def test_custom_config_may_spell_the_derived_name_differently(self):
        tables = ["metadata", "chexpert", "split"]
        expected = self._events(self._dataset(tables))
        names = (DERIVED, f"./{DERIVED}", f"files/../{DERIVED}", f"{DERIVED}.gz")
        # Written by an earlier version, never read.
        (self.root / DERIVED).write_text("dicom_id,subject_id\nold,1\n")
        for time, name in enumerate(names, start=1):
            with self.subTest(name):
                config = self._custom_config(name)
                custom = self._dataset(tables, config_path=config)
                self.assertTrue(self._events(custom).equals(expected))
                self.assertEqual(self._events(custom, "split").height, 3)
                os.utime(self.root / METADATA, (time, time))
                changed = self._dataset(tables, config_path=config)
                self.assertNotEqual(changed.cache_dir, custom.cache_dir)

    def test_compressed_file_of_the_derived_name_is_the_users_own(self):
        # Earlier versions wrote only the .csv, so they read such a file as it is.
        own = pd.read_csv(self.root / METADATA, dtype=str).head(1)
        own = own.assign(dicom_id="own", StudyTime="000001", image_path="own.jpg")
        own.to_csv(self.root / f"{DERIVED}.gz", index=False)
        tables = ["metadata", "chexpert"]
        config = self._custom_config(f"{DERIVED}.gz")
        dataset = self._dataset(tables, config_path=config)
        for table in tables:
            events = self._events(dataset, table)
            self.assertEqual(events[f"{table}/dicom_id"].to_list(), ["own"])
        self.assertEqual(self._events(dataset)["metadata/image_path"][0], "own.jpg")
        # The cache follows that file, and other configs do not read it.
        os.utime(self.root / f"{DERIVED}.gz", (1, 1))
        changed = self._dataset(tables, config_path=config)
        self.assertNotEqual(changed.cache_dir, dataset.cache_dir)
        self.assertEqual(self._events(self._dataset(tables)).height, 3)

    def test_config_naming_the_original_file_stays_raw(self):
        # Such a config never went through the derived file, so its values and its
        # cache are those of the plain loader, before and after this class changed.
        path = self.tmp / "raw.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "version": "1",
                    "tables": {
                        "metadata": {
                            "file_path": METADATA,
                            "patient_id": "subject_id",
                            "attributes": ["dicom_id", "studytime"],
                        },
                        "split": {
                            "file_path": "mimic-cxr-2.0.0-split.csv.gz",
                            "patient_id": "subject_id",
                            "attributes": ["dicom_id", "studytime"],
                            "join": [
                                {
                                    "file_path": METADATA,
                                    "on": "dicom_id",
                                    "how": "inner",
                                    "columns": ["studytime"],
                                }
                            ],
                        },
                    },
                }
            )
        )
        tables = ["metadata", "split"]
        earlier = BaseDataset(
            root=str(self.root),
            tables=tables,
            dataset_name="mimic4_cxr",
            config_path=str(path),
            cache_dir=str(self.cache),
        )
        _ = earlier.global_event_df
        upgraded = self._dataset(tables, config_path=str(path))
        fresh = self._dataset(tables, config_path=str(path), cache_dir=self.tmp / "new")
        self.assertEqual(upgraded.cache_dir, earlier.cache_dir)
        self.assertEqual(fresh.cache_dir.name, earlier.cache_dir.name)
        for dataset in (upgraded, fresh):
            for table in tables:
                times = self._events(dataset, table)[f"{table}/studytime"]
                self.assertEqual(times.to_list(), [image[3] for image in IMAGES])

    def test_missing_metadata_file_is_named(self):
        (self.root / METADATA).unlink()
        for table in ("metadata", "chexpert"):
            with self.subTest(table), self.assertRaisesRegex(FileNotFoundError, METADATA):
                _ = self._dataset([table]).global_event_df

    def test_prepare_metadata_override_warns(self):
        class Old(MIMIC4CXRDataset):
            def prepare_metadata(self, root):
                raise AssertionError

        class New(MIMIC4CXRDataset):
            def preprocess_metadata(self, df):
                return df

        options = {"root": str(self.root), "tables": ["metadata"]}
        with self.assertWarnsRegex(UserWarning, "Old.prepare_metadata has no effect"):
            Old(cache_dir=str(self.cache), **options)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            New(cache_dir=str(self.cache), **options)

    # ---- combined dataset

    def test_combined_with_ehr(self):
        ehr = self.tmp / "ehr"
        (ehr / "hosp").mkdir(parents=True)
        (ehr / "icu").mkdir()
        header = {
            "hosp/patients": "subject_id,gender,anchor_age,anchor_year,"
            "anchor_year_group,dod\n10000001,F,60,2150,2011 - 2013,\n",
            "hosp/admissions": "subject_id,hadm_id,admittime,dischtime,deathtime,"
            "admission_type,admission_location,discharge_location,insurance,language,"
            "marital_status,race,hospital_expire_flag\n10000001,1,2150-01-01 00:00:00,"
            "2150-01-02 00:00:00,,URGENT,ER,HOME,Other,EN,,X,0\n",
            "icu/icustays": "subject_id,hadm_id,stay_id,first_careunit,last_careunit,"
            "intime,outtime\n10000001,1,2,MICU,MICU,2150-01-01 01:00:00,"
            "2150-01-01 02:00:00\n",
        }
        for name, text in header.items():
            with gzip.open(ehr / f"{name}.csv.gz", "wt") as file:
                file.write(text)
        for dev in (False, True):
            with self.subTest(dev=dev):
                dataset = MIMIC4Dataset(
                    ehr_root=str(ehr),
                    cxr_root=str(self.root),
                    cxr_tables=["metadata", "chexpert"],
                    cache_dir=str(self.cache),
                    dev=dev,
                )
                counts = dataset.global_event_df.group_by("event_type").len().collect()
                self.assertEqual(
                    dict(counts.iter_rows()),
                    {
                        "patients": 1,
                        "admissions": 1,
                        "icustays": 1,
                        "metadata": 3,
                        "chexpert": 3,
                    },
                )

    def test_combined_cache_keeps_its_own_image_paths(self):
        def job(root):
            return MIMIC4Dataset(
                cxr_root=root, cxr_tables=["metadata"], cache_dir=str(self.cache)
            )

        def assert_own_paths(dataset, root):
            paths = dataset.global_event_df.collect()["metadata/image_path"]
            prefix = os.path.join(root, "files", "")
            self.assertEqual(len(paths), len(IMAGES))
            for path in paths:
                self.assertTrue(path.startswith(prefix), f"{path} is not in {prefix}")

        # Two spellings of one folder, as two jobs may use.
        root = str(self.root)
        other = os.path.join(root, os.pardir, self.root.name)
        first = job(root)  # has not built its table yet
        job(other)
        assert_own_paths(first, root)
        assert_own_paths(job(root), root)  # reuses the first job's cache


if __name__ == "__main__":
    unittest.main()
