"""Fast tests for MIMICCXRStudyClassification.

``TestMIMICCXRStudyClassification`` checks the task logic on a hand-made fake
patient. ``TestWithMIMIC4CXRDataset`` runs the task through the real
:class:`~pyhealth.datasets.MIMIC4CXRDataset` loader on a tiny synthetic
MIMIC-CXR-JPG folder (two patients, invented IDs and labels, 8x8 images).
"""

import csv
import gzip
import os
import shutil
import tempfile
import unittest
from datetime import datetime

import polars as pl
from PIL import Image

from pyhealth.data import Patient
from pyhealth.datasets import MIMIC4CXRDataset
from pyhealth.tasks.mimic_cxr_study_classification import (
    CHEXPERT_LABELS,
    MIMICCXRStudyClassification,
)

# Column names as in the MIMIC-CXR-JPG v2.1.0 files.
METADATA_COLUMNS = [
    "dicom_id",
    "subject_id",
    "study_id",
    "PerformedProcedureStepDescription",
    "ViewPosition",
    "Rows",
    "Columns",
    "StudyDate",
    "StudyTime",
    "ProcedureCodeSequence_CodeMeaning",
    "ViewCodeSequence_CodeMeaning",
    "PatientOrientationCodeSequence_CodeMeaning",
]
CHEXPERT_COLUMNS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]

# (subject_id, study_id, split, [(dicom_id, view)], {finding: value})
SYNTHETIC_STUDIES = [
    (
        "10000001",
        "50000001",
        "train",
        [("a1", "LATERAL"), ("a2", "PA")],
        {"Edema": "1.0", "Pneumonia": "-1.0"},
    ),
    ("10000001", "50000002", "train", [("a3", "AP")], {"Cardiomegaly": "1.0"}),
    (
        "10000002",
        "50000003",
        "test",
        [("b1", "LL"), ("b2", "AP AXIAL"), ("b3", "PA")],
        {"No Finding": "1.0", "Edema": "0.0"},
    ),
]


def _write_gz_csv(path, header, rows):
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make_synthetic_root(root):
    """Writes a tiny fake MIMIC-CXR-JPG folder (2 patients, 3 studies).

    Args:
        root: An empty directory to write into.
    """
    meta_rows, label_rows, split_rows = [], [], []
    for subject_id, study_id, split, images, labels in SYNTHETIC_STUDIES:
        folder = os.path.join(root, "files", "p10", "p" + subject_id, "s" + study_id)
        os.makedirs(folder)
        for dicom_id, view in images:
            Image.new("L", (8, 8)).save(os.path.join(folder, dicom_id + ".jpg"))
            meta_rows.append(
                [dicom_id, subject_id, study_id, "CHEST", view, 8, 8]
                + ["21500101", "120000.000", "", "", ""]
            )
            split_rows.append([dicom_id, study_id, subject_id, split])
        label_rows.append(
            [subject_id, study_id] + [labels.get(c, "") for c in CHEXPERT_COLUMNS]
        )
    _write_gz_csv(
        os.path.join(root, "mimic-cxr-2.0.0-metadata.csv.gz"),
        METADATA_COLUMNS,
        meta_rows,
    )
    _write_gz_csv(
        os.path.join(root, "mimic-cxr-2.0.0-chexpert.csv.gz"),
        ["subject_id", "study_id"] + CHEXPERT_COLUMNS,
        label_rows,
    )
    _write_gz_csv(
        os.path.join(root, "mimic-cxr-2.0.0-split.csv.gz"),
        ["dicom_id", "study_id", "subject_id", "split"],
        split_rows,
    )


def make_patient(include_split=True):
    """One patient, four studies (three with labels).

    Args:
        include_split: Add the ``split`` table's events and columns.

    s1: LATERAL then PA (out of order), edema 1.0, pneumonia -1.0
    s2: AP, LL, LATERAL, PA, PA (5 images, one too many), cardiomegaly 1.0
    s3: LATERAL only, no finding 1.0
    s4: PA but no chexpert row (must be skipped)
    """
    t = datetime(2150, 1, 1)
    images = [
        ("s1", "d1", "LATERAL"),
        ("s1", "d2", "PA"),
        ("s2", "d3", "AP"),
        ("s2", "d4", "LL"),
        ("s2", "d5", "LATERAL"),
        ("s2", "d6", "PA"),
        ("s2", "d7", "PA"),
        ("s3", "d8", "LATERAL"),
        ("s3", "d9", "SWIMMERS"),
        ("s4", "d10", "PA"),
    ]
    rows = []
    for k in range(len(images)):
        study_id, dicom_id, view = images[k]
        row = {
            "event_type": "metadata",
            "metadata/study_id": study_id,
            "metadata/dicom_id": dicom_id,
            "metadata/viewposition": view,
            "metadata/image_path": "/x/" + dicom_id + ".jpg",
        }
        rows.append(row)
        if include_split:
            rows.append(
                {
                    "event_type": "split",
                    "split/dicom_id": dicom_id,
                    "split/split": "train",
                }
            )
    label_values = {
        "s1": {"edema": "1.0", "pneumonia": "-1.0"},
        "s2": {"cardiomegaly": "1.0", "edema": "0.0"},
        "s3": {"no finding": "1.0"},
    }
    for study_id, values in label_values.items():
        row = {"event_type": "chexpert", "chexpert/study_id": study_id}
        for name in CHEXPERT_LABELS:
            row["chexpert/" + name] = values.get(name, "")
        rows.append(row)
    columns = [
        "metadata/study_id",
        "metadata/dicom_id",
        "metadata/viewposition",
        "metadata/image_path",
        "chexpert/study_id",
    ]
    if include_split:
        columns.append("split/dicom_id")
        columns.append("split/split")
    for name in CHEXPERT_LABELS:
        columns.append("chexpert/" + name)
    table = {"patient_id": [], "event_type": [], "timestamp": [], "_source_row": []}
    for column in columns:
        table[column] = []
    for k in range(len(rows)):
        table["patient_id"].append("p1")
        table["event_type"].append(rows[k]["event_type"])
        table["timestamp"].append(t)
        table["_source_row"].append(k)
        for column in columns:
            table[column].append(rows[k].get(column))
    return Patient(patient_id="p1", data_source=pl.DataFrame(table))


class TestMIMICCXRStudyClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patient = make_patient()
        task = MIMICCXRStudyClassification()
        cls.samples = task(cls.patient)
        cls.by_study = {}
        for sample in cls.samples:
            cls.by_study[sample["study_id"]] = sample

    def test_one_sample_per_labeled_study(self):
        self.assertEqual(sorted(self.by_study), ["s1", "s2", "s3"])

    def test_frontal_first_then_lateral(self):
        sample = self.by_study["s1"]
        self.assertEqual(sample["images"][0], ["/x/d2.jpg", "/x/d1.jpg"])
        self.assertEqual(sample["views"], [1, 2])

    def test_times_all_zero(self):
        self.assertEqual(self.by_study["s1"]["images"][1], [0.0, 0.0])

    def test_max_images_cap(self):
        sample = self.by_study["s2"]
        self.assertEqual(len(sample["images"][0]), 4)
        self.assertEqual(sample["views"], [1, 1, 1, 2])

    def test_unknown_view_dropped(self):
        self.assertEqual(self.by_study["s3"]["views"], [2])

    def test_uncertain_as_negative_by_default(self):
        self.assertEqual(self.by_study["s1"]["labels"], ["edema"])

    def test_uncertain_as_positive(self):
        task = MIMICCXRStudyClassification(uncertain_as_positive=True)
        samples = task(self.patient)
        self.assertEqual(samples[0]["labels"], ["edema", "pneumonia"])

    def test_frontal_only(self):
        task = MIMICCXRStudyClassification(frontal_only=True)
        studies = []
        for sample in task(self.patient):
            studies.append(sample["study_id"])
            for view in sample["views"]:
                self.assertEqual(view, 1)
        self.assertEqual(studies, ["s1", "s2"])

    def test_split_and_schema(self):
        self.assertEqual(self.by_study["s1"]["split"], "train")
        task = MIMICCXRStudyClassification(image_size=64)
        self.assertEqual(task.input_schema["images"][1]["image_size"], 64)
        self.assertEqual(task.output_schema["labels"][1]["labels"], CHEXPERT_LABELS)

    def test_works_without_split_table(self):
        task = MIMICCXRStudyClassification()
        samples = task(make_patient(include_split=False))
        self.assertEqual(len(samples), 3)
        for sample in samples:
            self.assertEqual(sample["split"], "unknown")

    def test_bad_max_images(self):
        with self.assertRaises(ValueError):
            MIMICCXRStudyClassification(max_images=0)


class TestWithMIMIC4CXRDataset(unittest.TestCase):
    """Runs the task on what MIMIC4CXRDataset actually loads from disk."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.root = os.path.join(cls.tmp, "mimic-cxr-jpg")
        os.makedirs(cls.root)
        make_synthetic_root(cls.root)
        cls.dataset = MIMIC4CXRDataset(
            root=cls.root,
            tables=["metadata", "chexpert", "split"],
            cache_dir=os.path.join(cls.tmp, "cache"),
        )
        task = MIMICCXRStudyClassification()
        cls.samples = []
        for patient in cls.dataset.iter_patients():
            cls.samples.extend(task(patient))
        cls.by_study = {s["study_id"]: s for s in cls.samples}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_loads_both_patients(self):
        self.assertEqual(
            sorted(self.dataset.unique_patient_ids), ["10000001", "10000002"]
        )

    def test_one_sample_per_study(self):
        # The YAML joins chexpert to metadata on study_id, so each image of a
        # study repeats its label row; the task must still emit one sample.
        self.assertEqual(len(self.samples), 3)
        self.assertEqual(
            sorted(self.by_study), ["50000001", "50000002", "50000003"]
        )

    def test_image_paths_views_and_order(self):
        sample = self.by_study["50000003"]
        names = [os.path.basename(p) for p in sample["images"][0]]
        self.assertEqual(names, ["b3.jpg", "b1.jpg"])  # PA first, AP AXIAL dropped
        self.assertEqual(sample["views"], [1, 2])
        for path in sample["images"][0]:
            self.assertTrue(os.path.isfile(path))

    def test_labels_and_split_from_files(self):
        first = self.by_study["50000001"]
        self.assertEqual(first["patient_id"], "10000001")
        self.assertEqual(first["labels"], ["edema"])
        self.assertEqual(first["split"], "train")
        third = self.by_study["50000003"]
        self.assertEqual(third["labels"], ["no finding"])
        self.assertEqual(third["split"], "test")

    def test_set_task_builds_model_inputs(self):
        task = MIMICCXRStudyClassification(image_size=8)
        with self.dataset.set_task(task) as samples:
            self.assertEqual(len(samples), 3)
            for i in range(len(samples)):
                sample = samples[i]
                images = sample["images"][0]
                self.assertEqual(tuple(images.shape[1:]), (1, 8, 8))
                self.assertEqual(len(sample["views"]), images.shape[0])
                self.assertEqual(tuple(sample["labels"].shape), (14,))


if __name__ == "__main__":
    unittest.main()
