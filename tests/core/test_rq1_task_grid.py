# Author: Derek Jiu
# Description: Tests for the model leaderboard's task files and the RQ1 grid.
"""Checks the model leaderboard's task files, including the RQ1 grid."""

import csv
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from pydoc import locate

import yaml

from pyhealth.benchmarks import ModelBenchmark

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "leaderboard" / "model"
GRID_DIR = MODEL_DIR / "rq1"
CONFIG_DIR = ROOT / "pyhealth" / "datasets" / "configs"
CONFIGS = {
    "pyhealth.datasets.MIMIC3Dataset": "mimic3.yaml",
    "pyhealth.datasets.MIMIC4EHRDataset": "mimic4_ehr.yaml",
    "pyhealth.datasets.eICUDataset": "eicu.yaml",
    "pyhealth.datasets.OMOPDataset": "omop.yaml",
    "pyhealth.datasets.EHRShotDataset": "ehrshot.yaml",
}


def _load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _task_files():
    paths = [*sorted(MODEL_DIR.glob("*.yaml")), *sorted(GRID_DIR.glob("*.yaml"))]
    return {path: config for path in paths if "task" in (config := _load(path))}


class TestTaskFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = _task_files()

    def test_ids_are_unique_and_match_the_file_name(self):
        ids = [config["task"]["id"] for config in self.files.values()]
        self.assertEqual(ids, [path.stem for path in self.files])
        self.assertEqual(len(ids), len(set(ids)))

    def test_grid_covers_the_rq1_tasks(self):
        names = {path.stem for path in GRID_DIR.glob("*.yaml")}
        yaib = ("mortality", "kidney_function", "length_of_stay", "aki", "sepsis")
        expected = {f"yaib_{d}_{t}" for d in ("mimic3", "eicu") for t in yaib}
        general = ("mortality", "readmission", "length_of_stay")
        expected |= {f"{d}_{t}" for d in ("mimic4", "eicu", "omop") for t in general}
        groups = locate("pyhealth.tasks.BenchmarkEHRShot").tasks.values()
        expected |= {f"ehrshot_{name}" for group in groups for name in group}
        self.assertEqual(names, expected)

    def test_classes_and_tables_exist(self):
        for path, config in self.files.items():
            with self.subTest(path.name):
                dataset = config["task"]["dataset"]
                targets = [config["task"]["target"], dataset["target"]]
                targets += [config["split"]["target"]]
                targets += [model["target"] for model in config["models"]]
                for target in targets:
                    self.assertIsNotNone(locate(target), target)
                known = _load(CONFIG_DIR / CONFIGS[dataset["target"]])["tables"]
                self.assertLessEqual(
                    set(dataset["tables"]), {name.lower() for name in known}
                )

    def test_rnn_has_a_size_for_every_input(self):
        """RNN_V2 stops at an input without an embedding size."""
        for path, config in self.files.items():
            task = locate(config["task"]["target"])(**config["task"]["params"])
            for model in config["models"]:
                if model["target"] == "pyhealth.models.RNN_V2":
                    with self.subTest(path.name, model=model["id"]):
                        self.assertEqual(
                            set(model["params"]["embedding_dim"]),
                            set(task.input_schema),
                        )


class TestGridRuns(unittest.TestCase):
    def test_specialized_models_run_on_invented_ehrshot_patients(self):
        config = _load(GRID_DIR / "ehrshot_guo_icu.yaml")
        config["models"] = [m for m in config["models"] if m["id"] != "autoimprove"]
        config["split"]["params"].update(ratios=[0.6, 0.2, 0.2], seeds=[42])
        config["training"].update(epochs=1)
        config["task"]["dataset"].update(num_workers=1)
        start = datetime(2020, 1, 1)
        patients = range(10)
        events = [
            [p, start + timedelta(days=d), f"SNOMED/{(p + d) % 4}", "", "", d, "x"]
            for p in patients
            for d in range(3)
        ]
        labels = [
            [p, start + timedelta(days=2), p % 2 == 0, "boolean"] for p in patients
        ]
        tables = {
            "data/ehrshot.csv": (
                "patient_id start code value unit visit_id omop_table",
                events,
            ),
            "splits/person_id_map.csv": (
                "omop_person_id split",
                [[p, "train"] for p in patients],
            ),
            "benchmark/guo_icu/labeled_patients.csv": (
                "patient_id prediction_time value label_type",
                labels,
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, (header, rows) in tables.items():
                path = Path(tmp, config["task"]["dataset"]["root"], name)
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows([header.split(), *rows])
            env = {
                "compute": {"device": "cpu"},
                "paths": {"input_dir": tmp, "cache_dir": f"{tmp}/cache"},
                "dev": True,
            }
            results = ModelBenchmark(env, [config]).run()
        self.assertEqual(len(results), 4)
        for evaluation, result in results.items():
            with self.subTest(evaluation.params["model_id"]):
                self.assertEqual(result.status, "success", result.metadata)


if __name__ == "__main__":
    unittest.main()
