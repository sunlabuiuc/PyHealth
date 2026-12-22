"""Tests for the ROP fundus datasets and tasks (synthetic images only)."""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image

from pyhealth.datasets import FARFUMROPDataset, TimkovicROPDataset
from pyhealth.datasets.rop import SHARED_COLUMNS, parse_timkovic_name
from pyhealth.tasks import ROPPlusDiseaseClassification, ROPPlusOnsetPrediction
from pyhealth.tasks.rop_classification import plus_label

HEADER = [
    "",
    "",
    "A",
    "",
    "",
    "B",
    "",
    "",
    "C",
    "",
    "",
    "D",
    "",
    "",
    "E",
    "",
    "",
    "Label",
]
SUBHEADER = (
    ["", "Image name"]
    + [
        f"Retinopathy {k}_{e}" if k != "decision" else f"Diagnostic_{e}"
        for e in "ABCDE"
        for k in ("grade", "stage", "decision")
    ]
    + [""]
)


def _image(path: Path, color=(120, 40, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 30), color).save(path)


def _farfum_row(patient, image, label, grade_a="0", decision_a=""):
    experts = [grade_a, "2", decision_a] + ["0", "", ""] * 4
    return [patient, image, *experts, label]


def build_farfum(root: Path) -> None:
    rows = [
        _farfum_row("patient01", "uuid-a.1", "1", "1", "revisit"),
        _farfum_row("patient01", "uuid-a.2", "2", "2", "revisit"),
        _farfum_row("patient02", "uuid-b.1", "3", "3", "teatment"),
        _farfum_row("patient02", "uuid-b.2", "3"),
        _farfum_row("patient02", "uuid-missing.1", "1"),
    ]
    pd.DataFrame([SUBHEADER, *rows], columns=HEADER).to_csv(
        root / "Dataset_Labels.csv", index=False
    )
    pd.DataFrame(
        [["patient01", "1350", "29", "boy"], ["patient02", "1000", "28", "girl"]],
        columns=[
            "Patient.id",
            "Patient.BirthWeight",
            "Patient.Gestation Age",
            "Patient.Gender",
        ],
    ).to_csv(root / "Dataset_Details.csv", index=False)
    for name in ("uuid-a.1", "uuid-a.2"):
        _image(root / "patient01" / "patient01" / f"{name}.jpg")
    for name in ("uuid-b.1", "uuid-b.2"):
        _image(root / "patient02" / f"{name}.jpg", (200, 30, 30))


# Infant 7: plus appears at 35 weeks. Infant 8: never plus. Infant 9: plus at
# the first exam (excluded as an index).
TIMKOVIC_EXAMS = [
    ("007", "F", 26, 800, 31, 2, 0, 1, 1),
    ("007", "F", 26, 800, 33, 3, 0, 1, 2),
    ("007", "F", 26, 800, 35, 4, 2, 1, 3),
    ("007", "F", 26, 800, 40, 9, 0, 1, 4),
    ("008", "M", 30, 1400, 34, 0, 0, 2, 1),
    ("008", "M", 30, 1400, 36, 0, 0, 2, 2),
    ("009", "M", 24, 600, 32, 8, 2, 3, 1),
    ("009", "M", 24, 600, 34, 8, 2, 3, 2),
]


def timkovic_name(patient, sex, ga, bw, pa, dg, pf, device, series, number):
    return (
        f"{patient}_{sex}_GA{ga}_BW{bw}_PA{pa}_DG{dg}_PF{pf}_D{device}"
        f"_S{series:02d}_{number}"
    )


def build_timkovic(root: Path) -> None:
    for exam in TIMKOVIC_EXAMS:
        for number in (1, 2):
            name = timkovic_name(*exam, number)
            _image(root / "images" / exam[0] / f"S{exam[-1]:02d}" / f"{name}.jpg")
    (root / "images" / "notes.jpg").write_bytes(b"")


class _TempRoot(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "data"
        self.root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestFARFUM(_TempRoot):
    def setUp(self):
        super().setUp()
        build_farfum(self.root)
        with self.assertLogs("pyhealth.datasets.rop", level="WARNING"):
            self.dataset = FARFUMROPDataset(
                str(self.root), cache_dir=str(self.tmp / "cache")
            )
        self.meta = pd.read_csv(self.dataset.metadata_path)

    def test_metadata(self):
        self.assertEqual(
            list(self.meta.columns[: len(SHARED_COLUMNS)]), list(SHARED_COLUMNS)
        )
        # The image missing on disk is dropped; the subheader row is ignored.
        self.assertEqual(len(self.meta), 4)
        row = self.meta.set_index("image_id").loc["uuid-b.1"]
        self.assertEqual(row.plus_status, "plus")
        self.assertEqual(row.grade_a, "plus")
        self.assertEqual(row.decision_a, "treatment")
        self.assertEqual(row.sex, "F")
        self.assertEqual(row.birth_weight, 1000)
        self.assertEqual(row.n_graders, 1)
        self.assertTrue(pd.isna(row.postmenstrual_age))
        self.assertEqual(set(self.meta.source), {"farfum"})
        self.assertEqual(
            sorted(self.dataset.unique_patient_ids), ["patient01", "patient02"]
        )

    def test_plus_task(self):
        samples = self.dataset.set_task(
            ROPPlusDiseaseClassification(image_size=16), num_workers=1
        )
        labels = {s["image_id"]: int(s["plus"]) for s in samples}
        self.assertEqual(
            labels, {"uuid-a.1": 0, "uuid-a.2": 0, "uuid-b.1": 1, "uuid-b.2": 1}
        )
        self.assertEqual(tuple(samples[0]["image"].shape), (3, 16, 16))

    def test_three_class_task(self):
        samples = self.dataset.set_task(
            ROPPlusDiseaseClassification("three_class", image_size=16),
            num_workers=1,
        )
        vocab = samples.output_processors["plus"].label_vocab
        self.assertEqual(sorted(vocab, key=vocab.get), ["normal", "pre_plus", "plus"])

    def test_no_images(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        shutil.copy(self.root / "Dataset_Labels.csv", empty)
        with self.assertRaises(FileNotFoundError):
            FARFUMROPDataset(str(empty), cache_dir=str(self.tmp / "c2"))


class TestTimkovic(_TempRoot):
    def setUp(self):
        super().setUp()
        build_timkovic(self.root)
        with self.assertLogs("pyhealth.datasets.rop", level="WARNING"):
            self.dataset = TimkovicROPDataset(
                str(self.root), cache_dir=str(self.tmp / "cache")
            )
        self.meta = pd.read_csv(self.dataset.metadata_path)

    def test_metadata(self):
        self.assertEqual(len(self.meta), 2 * len(TIMKOVIC_EXAMS))
        self.assertEqual(self.meta.patient_id.nunique(), 3)
        exam = self.meta[self.meta.exam_id == "7_S03"].iloc[0]
        self.assertEqual(
            (exam.postmenstrual_age, exam.rop_stage, exam.plus_status), (35, 3, "plus")
        )
        self.assertEqual(exam.device, "Clarity RetCam 3")
        ap_rop = self.meta[self.meta.patient_id == 9].iloc[0]
        self.assertEqual(ap_rop.diagnosis, "AP-ROP")
        self.assertTrue(pd.isna(ap_rop.rop_stage))

    def test_onset_task_windows(self):
        task = ROPPlusOnsetPrediction(window_weeks=2)
        samples = self.dataset.set_task(
            ROPPlusOnsetPrediction(window_weeks=2, image_size=16), num_workers=1
        )
        by_exam = {s["exam_id"]: int(s["plus_within_window"]) for s in samples}
        # 7_S01 (31 wk): next exam at 33 has no plus -> 0. 7_S02 (33 wk): plus at
        # 35 -> 1. 7_S03 is plus itself and 7_S04 comes after plus: excluded.
        # 8_S01 -> 0; 8_S02 has no later exam: censored. Infant 9: plus from start.
        self.assertEqual(by_exam, {"7_S01": 0, "7_S02": 1, "8_S01": 0})
        self.assertEqual(len(samples), 6)
        self.assertEqual(task.output_schema, {"plus_within_window": "binary"})

    def test_onset_inputs_only_from_index_exam(self):
        samples = self.dataset.set_task(
            ROPPlusOnsetPrediction(window_weeks=10, image_size=16), num_workers=1
        )
        for sample in samples:
            self.assertIn(f"S{sample['exam_id'][-2:]}", sample["image_id"])
        # A longer window reaches the plus exam from 31 weeks too.
        by_exam = {s["exam_id"]: int(s["plus_within_window"]) for s in samples}
        self.assertEqual(by_exam["7_S01"], 1)

    def test_transfer_same_schema(self):
        farfum_root = self.tmp / "farfum"
        farfum_root.mkdir()
        build_farfum(farfum_root)
        with self.assertLogs("pyhealth.datasets.rop", level="WARNING"):
            farfum = FARFUMROPDataset(str(farfum_root), cache_dir=str(self.tmp / "f"))
        task = ROPPlusDiseaseClassification(image_size=16)
        train = farfum.set_task(task, num_workers=1)
        test = self.dataset.set_task(task, num_workers=1)
        self.assertEqual(train.output_schema, test.output_schema)
        self.assertEqual(sum(int(s["plus"]) for s in test), 6)


class TestHelpers(unittest.TestCase):
    def test_parse_name(self):
        info = parse_timkovic_name("138_M_GA25_BW700_PA35_DG4_PF2_D1_S03_12")
        self.assertEqual(info["patient_id"], "138")
        self.assertEqual(info["exam_id"], "138_S03")
        self.assertEqual(info["rop_stage"], 3)
        self.assertIsNone(parse_timkovic_name("138_M_GA25"))

    def test_plus_label(self):
        self.assertIsNone(plus_label(None))
        self.assertEqual(plus_label("plus", "three_class"), "plus")

    def test_task_validation(self):
        with self.assertRaises(ValueError):
            ROPPlusDiseaseClassification("four_class")
        with self.assertRaises(ValueError):
            ROPPlusOnsetPrediction(window_weeks=0)

    def test_onset_skips_undated(self):
        event = SimpleNamespace(
            postmenstrual_age=None,
            exam_id=None,
            plus_status="plus",
            image_id="x",
            path="x.jpg",
        )
        patient = SimpleNamespace(patient_id="p", get_events=lambda **_: [event])
        self.assertEqual(ROPPlusOnsetPrediction()(patient), [])


if __name__ == "__main__":
    unittest.main()
