"""Checks the RQ5 signal-port specs without data, downloads or training."""

import importlib
import unittest
from pathlib import Path

import yaml

import pyhealth.datasets
import pyhealth.tasks

SPEC_DIR = Path(__file__).parents[2] / "leaderboard" / "research" / "rq5" / "signal"
SPLITS = {"official_folds", "official_test_fold", "subject_folds", "patient_holdout"}


def _load() -> dict[str, dict]:
    return {
        path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted(SPEC_DIR.glob("*.yaml"))
    }


class TestRQ5SignalSpecs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = _load()

    def test_specs_exist(self):
        self.assertGreater(len(self.specs), 0)

    def test_claims_are_cited_fractions(self):
        for name, spec in self.specs.items():
            with self.subTest(name):
                paper = spec["paper"]
                self.assertIn("https://", paper["citation"])
                self.assertRegex(paper["locator"], r"^Table \d+")
                names = [m["name"] for m in paper["metrics"]]
                self.assertEqual(len(names), len(set(names)))
                for metric in paper["metrics"]:
                    self.assertTrue(0 < metric["reported_value"] < 1)

    def test_targets_are_public_classes(self):
        for name, spec in self.specs.items():
            with self.subTest(name):
                controls = spec["controls"]
                self.assertTrue(
                    hasattr(pyhealth.datasets, controls["dataset"]["name"])
                )
                self.assertTrue(hasattr(pyhealth.tasks, controls["task"]["name"]))
                module, cls = spec["reproduction"]["model"].rsplit(".", 1)
                self.assertTrue(hasattr(importlib.import_module(module), cls))
                self.assertIn(
                    spec["baseline"]["model"], {"gru", "logistic_regression"}
                )

    def test_splits_and_deviations_are_recorded(self):
        for name, spec in self.specs.items():
            with self.subTest(name):
                controls = spec["controls"]
                self.assertIn(controls["split"]["strategy"], SPLITS)
                self.assertEqual(
                    len(controls["seeds"]), len(set(controls["seeds"]))
                )
                self.assertTrue(controls["deviations"])
                self.assertTrue(spec["training"]["source"])

    def test_patient_holdout(self):
        for name, spec in self.specs.items():
            split = spec["controls"]["split"]
            if split["strategy"] != "patient_holdout":
                continue
            with self.subTest(name):
                self.assertEqual(split["splitter"], "PatientSplit")
                self.assertEqual(split["pool"], "official_train")
                self.assertEqual(split["test"], "official_eval")
                self.assertGreater(split["train"], 0)
                self.assertGreater(split["validation"], 0)
                self.assertAlmostEqual(split["train"] + split["validation"], 1)

    def test_official_folds_are_disjoint(self):
        for name, spec in self.specs.items():
            split = spec["controls"]["split"]
            if split["strategy"] != "official_folds":
                continue
            with self.subTest(name):
                folds = split["train"] + split["validation"] + split["test"]
                self.assertEqual(sorted(folds), list(range(1, 11)))


if __name__ == "__main__":
    unittest.main()
