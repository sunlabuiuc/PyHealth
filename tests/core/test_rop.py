"""Tests for the ROP fundus datasets and tasks (synthetic images only)."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image

from pyhealth.datasets import FARFUMROPDataset, TimkovicROPDataset
from pyhealth.datasets.rop import SHARED_COLUMNS, majority_stage, parse_timkovic_name
from pyhealth.tasks import (
    ROPOnsetPrediction,
    ROPPlusDiseaseClassification,
    ROPStageClassification,
)
from pyhealth.tasks.rop_classification import plus_label, stage_class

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


def _farfum_row(patient, image, label, grade_a="0", decision_a="", stages=("",)):
    stages = list(stages) + [""] * (5 - len(stages))
    experts = [grade_a, stages[0], decision_a]
    for stage in stages[1:]:
        experts += ["0", stage, ""]
    return [patient, image, *experts, label]


def build_farfum(root: Path) -> None:
    rows = [
        _farfum_row("patient01", "uuid-a.1", "1", "1", "revisit", ("1", "1", "2")),
        _farfum_row("patient01", "uuid-a.2", "2", "2", "revisit", ("2", "?")),
        _farfum_row("patient02", "uuid-b.1", "3", "3", "teatment", ("3", "3")),
        _farfum_row("patient02", "uuid-b.2", "3", stages=("2", "3")),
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


# (patient, sex, GA, BW, PA, DG, PF, device, series). Infant 7: ROP-free at 31
# and 33 weeks (ROP 0 is not ROP), stage 2 at 35, treated at 40. Infant 8: a
# hemorrhage (non-ROP finding) at 36. Infant 9: AP-ROP with plus from the start.
TIMKOVIC_EXAMS = [
    ("007", "F", 26, 800, "31", 0, 0, 1, 1),
    ("007", "F", 26, 800, "33.42857143", 1, 0, 1, 2),
    ("007", "F", 26, 800, "35", 3, 0, 1, 3),
    ("007", "F", 26, 800, "40", 9, 0, 1, 4),
    ("008", "M", 30, 1400, "34", 0, 0, 2, 1),
    ("008", "M", 30, 1400, "36", 11, 0, 2, 2),
    ("009", "M", 24, 600, "32", 8, 2, 3, 1),
    ("009", "M", 24, 600, "34", 8, 2, 3, 2),
]


def timkovic_name(patient, sex, ga, bw, pa, dg, pf, device, series, number):
    return (
        f"{patient}_{sex}_GA{ga}_BW{bw}_PA{pa}_DG{dg}_PF{pf}_D{device}"
        f"_S{series:02d}_{number}"
    )


def build_timkovic(root: Path) -> None:
    # The Kaggle copy holds every image again under images_stack/.
    for exam in TIMKOVIC_EXAMS:
        for number in (1, 2):
            name = timkovic_name(*exam, number)
            for folder in ("images", "images_stack"):
                _image(root / folder / exam[0] / f"S{exam[-1]:02d}" / f"{name}.jpg")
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
        self.assertEqual(
            (row.rop_stage, row.stage_votes, row.rop_status), (3, 2, "active")
        )
        self.assertTrue(pd.isna(row.postmenstrual_age))
        stages = self.meta.set_index("image_id").rop_stage
        # Majority 1 of (1, 1, 2); one numeric vote; a 2-3 tie.
        self.assertEqual(stages["uuid-a.1"], 1)
        self.assertTrue(pd.isna(stages["uuid-a.2"]))
        self.assertTrue(pd.isna(stages["uuid-b.2"]))
        # Without a majority stage the status is unknown, not active.
        status = self.meta.set_index("image_id").rop_status
        self.assertEqual(status["uuid-a.1"], "active")
        self.assertTrue(pd.isna(status["uuid-a.2"]))
        self.assertTrue(pd.isna(status["uuid-b.2"]))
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

    def test_stage_task_and_no_onset(self):
        samples = self.dataset.set_task(
            ROPStageClassification(image_size=16), num_workers=1
        )
        self.assertEqual(
            sorted(s["image_id"] for s in samples), ["uuid-a.1", "uuid-b.1"]
        )
        # No exam dates: the onset task has nothing to predict.
        patient = self.dataset.get_patient("patient01")
        self.assertEqual(ROPOnsetPrediction()(patient), [])

    def test_details_columns_by_name(self):
        path = self.root / "Dataset_Details.csv"
        details = pd.read_csv(path)
        details[details.columns[::-1]].to_csv(path, index=False)
        frame = self.dataset._read_details().set_index("patient_id")
        self.assertEqual(frame.loc["patient01", "birth_weight"], 1350)
        self.assertEqual(frame.loc["patient01", "sex"], "M")
        details.rename(columns={"Patient.Gender": "Sex"}).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Patient.Gender"):
            self.dataset._read_details()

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
        with self.assertLogs("pyhealth.datasets.rop", level="WARNING") as logs:
            self.dataset = TimkovicROPDataset(
                str(self.root), cache_dir=str(self.tmp / "cache")
            )
        self.logs = "\n".join(logs.output)
        self.meta = pd.read_csv(self.dataset.metadata_path)

    def test_metadata(self):
        self.assertEqual(len(self.meta), 2 * len(TIMKOVIC_EXAMS))
        self.assertIn(f"Left out {2 * len(TIMKOVIC_EXAMS)} images", self.logs)
        self.assertFalse(self.meta.path.str.contains("images_stack").any())
        self.assertEqual(self.meta.patient_id.nunique(), 3)
        exams = self.meta.drop_duplicates("exam_id").set_index("exam_id")
        self.assertEqual(exams.loc["7_S02", "postmenstrual_age"], 33.43)
        self.assertEqual(
            exams.loc["7_S02", ["rop_status", "diagnosis"]].tolist(), ["none", "ROP 0"]
        )
        self.assertEqual(exams.loc["7_S03", "rop_stage"], 2)
        self.assertEqual(exams.loc["7_S04", "rop_status"], "treated")
        self.assertEqual(exams.loc["8_S02", "rop_status"], "other")
        self.assertEqual(exams.loc["9_S01", "rop_status"], "active")
        self.assertTrue(pd.isna(exams.loc["9_S01", "rop_stage"]))
        self.assertEqual(exams.loc["7_S01", "device"], "Clarity RetCam 3")

    def test_exact_ages_from_info_file(self):
        self.assertIn("infant_retinal_database_info.csv not found", self.logs)
        pd.DataFrame(
            {
                "ID": [7, 7],
                "SEX": ["F", "F"],
                "POSTCONCEPTUAL AGE (PA)": [31.57142857, 33.0],
                "SERIE NUMBER (S)": [1, 2],
            }
        ).to_csv(
            self.root / "infant_retinal_database_info.csv",
            index=False,
            encoding="utf-8-sig",
        )
        dataset = TimkovicROPDataset(
            str(self.root), cache_dir=str(self.tmp / "cache_info")
        )
        ages = (
            pd.read_csv(dataset.metadata_path)
            .drop_duplicates("exam_id")
            .set_index("exam_id")
            .postmenstrual_age
        )
        self.assertEqual(ages["7_S01"], 31.57)
        self.assertEqual(ages["7_S02"], 33.0)
        self.assertEqual(ages["7_S03"], 35.0)  # not listed: file name

    def test_onset_task_windows(self):
        samples = self.dataset.set_task(
            ROPOnsetPrediction(window_weeks=2, image_size=16), num_workers=1
        )
        by_exam = {s["exam_id"]: int(s["rop_within_window"]) for s in samples}
        # 2-week windows. 7_S01 (31 wk): no exam until 33.4, dropped. 7_S02:
        # stage 2 at 35 -> 1. 7_S03 has ROP and 7_S04 comes after it: excluded.
        # 8_S01: a hemorrhage at 36, the end of the window, is not ROP -> 0.
        # 8_S02: no later exam, dropped. Infant 9: ROP from the first exam.
        self.assertEqual(by_exam, {"7_S02": 1, "8_S01": 0})
        self.assertEqual(len(samples), 4)

    def test_onset_needs_follow_up_to_window_end(self):
        def labels(*exams):
            events = [
                SimpleNamespace(
                    postmenstrual_age=age,
                    exam_id=f"p_{age}",
                    rop_status=status,
                    image_id=str(age),
                    path="x.jpg",
                )
                for age, status in exams
            ]
            patient = SimpleNamespace(patient_id="p", get_events=lambda **_: events)
            samples = ROPOnsetPrediction(window_weeks=4)(patient)
            return {s["index_age"]: s["rop_within_window"] for s in samples}

        # Follow-up stops at 33, before the window ends at 35: unknown.
        self.assertEqual(labels((31, "none"), (33, "none")), {})
        # It reaches the end, exactly or with a later exam.
        self.assertEqual(labels((31, "none"), (35, "none")), {31: 0})
        self.assertEqual(
            labels((31.43, "none"), (33, "none"), (35.42, "none")), {31.43: 0}
        )
        self.assertEqual(labels((31, "none"), (33, "none"), (36, "none")), {31: 0})
        # ROP first seen after the window: onset before or after 35 is unknown.
        # From 33 it is within the window.
        self.assertEqual(labels((31, "none"), (33, "none"), (36, "active")), {33: 1})
        # ROP inside the window needs no further follow-up.
        self.assertEqual(labels((31, "none"), (33, "active")), {31: 1})

    def test_metadata_follows_nested_files(self):
        exam = TIMKOVIC_EXAMS[0]
        name = timkovic_name(*exam, 3)
        _image(self.root / "images" / exam[0] / "S01" / f"{name}.jpg")
        dataset = TimkovicROPDataset(str(self.root), cache_dir=str(self.tmp / "cache"))
        self.assertEqual(len(pd.read_csv(dataset.metadata_path)), len(self.meta) + 1)

    def test_onset_inputs_only_from_index_exam(self):
        task = ROPOnsetPrediction(window_weeks=10)
        samples = [s for p in self.dataset.iter_patients() for s in task(p)]
        for sample in samples:
            self.assertIn(f"_S{sample['exam_id'][-2:]}_", sample["image_id"])
        by_exam = {s["exam_id"]: int(s["rop_within_window"]) for s in samples}
        self.assertEqual(by_exam["7_S01"], 1)

    def test_stage_task(self):
        samples = self.dataset.set_task(
            ROPStageClassification(image_size=16), num_workers=1
        )
        self.assertEqual({s["exam_id"] for s in samples}, {"7_S03"})
        vocab = samples.output_processors["stage"].label_vocab
        self.assertEqual(sorted(vocab, key=vocab.get), ["1", "2", "3+"])

    def test_transfer_same_schema(self):
        farfum_root = self.tmp / "farfum"
        farfum_root.mkdir()
        build_farfum(farfum_root)
        with self.assertLogs("pyhealth.datasets.rop", level="WARNING"):
            farfum = FARFUMROPDataset(str(farfum_root), cache_dir=str(self.tmp / "f"))
        for task in (
            ROPPlusDiseaseClassification(image_size=16),
            ROPStageClassification(image_size=16),
        ):
            train = farfum.set_task(task, num_workers=1)
            test = self.dataset.set_task(task, num_workers=1)
            self.assertEqual(train.output_schema, test.output_schema)
        plus = self.dataset.set_task(
            ROPPlusDiseaseClassification(image_size=16), num_workers=1
        )
        self.assertEqual(sum(int(s["plus"]) for s in plus), 4)


class TestHelpers(unittest.TestCase):
    def test_parse_name(self):
        info = parse_timkovic_name("138_M_GA25_BW700_PA35_DG4_PF2_D1_S03_12")
        self.assertEqual(info["patient_id"], "138")
        self.assertEqual(info["exam_id"], "138_S03")
        self.assertEqual((info["rop_stage"], info["rop_status"]), (3, "active"))
        self.assertIsNone(parse_timkovic_name("138_M_GA25"))

    def test_labels(self):
        self.assertIsNone(plus_label(None))
        self.assertEqual(plus_label("plus", "three_class"), "plus")
        self.assertEqual(stage_class("4"), "3+")
        self.assertEqual(majority_stage(["1", "1", "?"]), 1)

    def test_task_validation(self):
        with self.assertRaises(ValueError):
            ROPPlusDiseaseClassification("four_class")
        with self.assertRaises(ValueError):
            ROPOnsetPrediction(window_weeks=0)

    def test_onset_skips_undated(self):
        event = SimpleNamespace(
            postmenstrual_age=None,
            exam_id=None,
            rop_status="active",
            image_id="x",
            path="x.jpg",
        )
        patient = SimpleNamespace(patient_id="p", get_events=lambda **_: [event])
        self.assertEqual(ROPOnsetPrediction()(patient), [])

    def test_onset_first_seen_as_treated(self):
        events = [
            SimpleNamespace(
                postmenstrual_age=age,
                exam_id=f"p_{age}",
                rop_status=status,
                image_id=str(age),
                path="x.jpg",
            )
            for age, status in ((34, "none"), (36, "treated"))
        ]
        patient = SimpleNamespace(patient_id="p", get_events=lambda **_: events)
        samples = ROPOnsetPrediction()(patient)
        self.assertEqual([s["rop_within_window"] for s in samples], [1])


class TestBenchmarkScript(_TempRoot):
    def test_aggregate_results_only(self):
        # Twelve infants with two exams; every third one develops stage 2.
        for i in range(1, 13):
            for series, pa in ((1, 32), (2, 36)):
                dg = 3 if series == 2 and i % 3 == 0 else 0
                name = timkovic_name(
                    f"{i:03d}", "F", 24 + i % 5, 700 + 50 * i, pa, dg, 0, 1, series, 1
                )
                _image(self.root / f"{name}.jpg")
        path = Path(__file__).parents[2] / "examples/rop_onset_timkovic_benchmark.py"
        spec = importlib.util.spec_from_file_location("rop_benchmark", path)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        script.main(
            f"--root {self.root} --output-dir {self.tmp / 'out'} "
            f"--work-dir {self.tmp / 'work'} --cache-dir {self.tmp / 'cache'} "
            "--image-size 32 --folds 2 --seeds 0 --epochs 1 --batch-size 4 "
            "--bootstrap 20".split()
        )
        folder = self.tmp / "out" / "timkovic_rop" / "ROPOnsetPrediction_4w"
        for model in ("clinical_logreg", "resnet18_scratch"):
            text = (folder / model / "result.json").read_text()
            result = json.loads(text)
            self.assertEqual(result["n_exams"], 12)
            self.assertEqual(result["n_infants_positive"], 4)
            self.assertIn("roc_auc", result["metrics_mean"])
            self.assertNotIn("_S01", text)  # no exam or infant identifiers


if __name__ == "__main__":
    unittest.main()
