"""Runs the RQ5 sleep runner on tiny synthetic nights."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score

from pyhealth.datasets import create_sample_dataset

SIGNAL = Path(__file__).parents[2] / "leaderboard" / "research" / "rq5" / "signal"

with mock.patch.object(sys, "path", [str(SIGNAL), *sys.path]):
    _spec = importlib.util.spec_from_file_location(
        "rq5_run_sleep", SIGNAL / "run_sleep.py"
    )
    runner = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(runner)


def nights(subjects: int, channels: int, windows: int = 6):
    """Windows of 4 epochs of 30 s at 100 Hz. Each stage is a sine of its own."""
    rng = np.random.default_rng(0)
    time = np.arange(3000) / 100
    samples = []
    for i in range(subjects * windows):
        stages = rng.permutation(5)[:4]
        waves = np.stack([np.sin(2 * np.pi * (2 + 4 * s) * time) for s in stages])
        noise = rng.normal(0, 0.3, (4, channels, 3000))
        samples.append({
            "patient_id": str(i // windows),
            "signal": (20 * (waves[:, None] + noise)).astype("float32"),
            "label": stages.astype("int64"),
        })
    return create_sample_dataset(
        samples, {"signal": "tensor"}, {"label": ("tensor", {"dtype": torch.long})}
    )


def small_spec(name: str) -> dict:
    """A published spec cut to 4 folds, 2 epochs and small models."""
    spec = yaml.safe_load((SIGNAL / f"{name}.yaml").read_text(encoding="utf-8"))
    spec["controls"]["split"].update(subjects=5, folds=4)
    spec["baseline"]["training"].update(learning_rates=[0.003], max_epochs=2)
    recipe, params = spec["training"], spec["reproduction"]["params"]
    recipe["max_epochs" if "max_epochs" in recipe else "epochs"] = 2
    if "deepsleepnet" in name:
        for size, hidden in (("teacher", 16), ("assistant", 8), ("student", 4)):
            params["sizes"][size]["hidden_dim"] = hidden
    else:
        small = {"filters": [4, 4, 4, 4, 4], "pool_sizes": [4, 4, 4, 2]}
        params.get("shared", params).update(small)
    return spec


class TestParts(unittest.TestCase):
    def test_every_subject_is_tested_once_and_parts_are_disjoint(self):
        subjects = np.repeat([str(i) for i in range(12)], 3)
        split = {"subjects": 10, "folds": 5}
        tested = []
        for fold in range(5):
            rows = runner.subject_folds(subjects, split, fold)
            parts = [set(subjects[p]) for p in rows]
            self.assertEqual([len(p) for p in parts], [6, 2, 2])
            self.assertEqual(len(set.union(*parts)), 10)
            tested += sorted(parts[2], key=int)
        self.assertEqual(tested, [str(i) for i in range(10)])

    def test_missing_subjects_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "the spec needs 20"):
            split = {"subjects": 20, "folds": 20}
            runner.subject_folds(np.array(["0", "1"]), split, 0)

    def test_metrics_match_sklearn(self):
        rng = np.random.default_rng(1)
        y, p = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
        counts = runner.confusion(y, p, 5)
        self.assertAlmostEqual(runner.METRICS["accuracy"](counts), accuracy_score(y, p))
        self.assertAlmostEqual(
            runner.METRICS["f1_macro"](counts), f1_score(y, p, average="macro")
        )

    def test_gru_inputs_are_scaled_on_the_training_part(self):
        x = torch.randn(6, 4, 2, 3000) * 5 + 2
        x[4:] += 100
        for kind, shape in (("raw", (6, 240, 100)), ("spectrum", (6, 60, 120))):
            steps = runner.gru_inputs(x, kind, 100, np.arange(4))
            self.assertEqual(steps.shape, shape)
            self.assertAlmostEqual(steps[:4].mean().item(), 0, places=3)
            self.assertAlmostEqual(steps[:4].std().item(), 1, places=1)

    def test_gru_steps_keep_time_order_and_channels_together(self):
        x = torch.arange(2 * 3000).reshape(1, 1, 2, 3000).float()
        steps = runner.gru_inputs(x, "raw", 100, [0])[0]
        self.assertTrue((steps[1:, 0] > steps[:-1, 0]).all())
        self.assertTrue(torch.allclose(steps[:, :50], steps[:, 50:], atol=1e-4))


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"

    def check(self, name: str, channels: int, references: set) -> dict:
        spec = small_spec(name)

        def run(**kwargs):
            return runner.run(
                spec, Path("data"), self.out, draws=50, commit="test", **kwargs
            )

        with mock.patch("pyhealth.datasets.SleepEDFDataset") as dataset:
            dataset.return_value.set_task.return_value = nights(6, channels)
            self.assertIsNone(run(folds=[]))
            self.assertIsNone(run(folds=[0, 2]))
            done = {p: p.stat().st_mtime_ns for p in self.out.glob("*.npz")}
            self.assertEqual(len(done), 2)
            result = run()
            self.assertEqual(done, {p: p.stat().st_mtime_ns for p in done})
            spec["training"]["learning_rate"] = 1.0
            with self.assertRaisesRegex(ValueError, "another spec"):
                run()

        self.assertEqual(result["subjects"], 5)
        self.assertEqual(result["test_epochs"], 5 * 6 * 4)
        self.assertEqual(sum(result["stage_epochs"]), 5 * 6 * 4)
        self.assertEqual(sum(result["gru_settings"].values()), 4)
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(set(saved["stage_f1"]), {"port", "gru"} | references)

        # The saved predictions give the reported scores again.
        files = []
        for path in sorted(self.out.glob("*.npz")):
            with np.load(path) as data:
                files.append({key: data[key] for key in data.files})
        y = np.concatenate([f["y_true"].ravel() for f in files])
        for role in saved["stage_f1"]:
            p = np.concatenate([f[role].ravel() for f in files])
            scores = {
                "accuracy": accuracy_score(y, p),
                "f1_macro": f1_score(y, p, average="macro"),
            }
            for metric, value in scores.items():
                entry = saved["metrics"][metric][role]
                self.assertAlmostEqual(entry["mean"], value, places=5)
                self.assertLessEqual(*entry["ci_95"])
        return saved

    def test_salientsleepnet(self):
        saved = self.check("salientsleepnet_sleepedf39", 2, set())
        scores = saved["metrics"]["accuracy"]
        self.assertAlmostEqual(
            scores["gap_to_reported"]["value"], scores["port"]["mean"] - 0.875, places=5
        )

    def test_sleepkd_salientsleepnet(self):
        self.check(
            "sleepkd_salientsleepnet_sleepedf20", 1,
            {"teacher", "assistant", "student_alone"},
        )

    def test_sleepkd_deepsleepnet(self):
        self.check(
            "sleepkd_deepsleepnet_sleepedf20", 1,
            {"teacher", "assistant", "student_alone"},
        )

    def test_other_splits_are_refused(self):
        spec = small_spec("salientsleepnet_sleepedf39")
        spec["controls"]["split"]["strategy"] = "official_folds"
        with self.assertRaisesRegex(ValueError, "subject_folds"):
            runner.run(spec, Path("data"), self.out)


if __name__ == "__main__":
    unittest.main()
