"""Fast contract tests for the Framingham Neural Fine-Gray example script.

Contributor: Yang Chen (yangc9).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html

Only the pure helpers are exercised: fabricated-data generation, horizon
selection, arm definitions, metric rows and argument validation. No model is
trained here.
"""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np

from pyhealth.tasks.competing_risks_framingham import FRAMINGHAM_FEATURES


def load_example() -> ModuleType:
    """Import the example without running its command-line entry point."""
    path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "framingham_competing_risks_neural_fine_gray.py"
    )
    specification = importlib.util.spec_from_file_location("framingham_example", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class TestFraminghamExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.example = load_example()

    def test_synthetic_csv_has_source_schema_and_consistent_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "framingham.csv"
            self.example.synthetic_csv(path, seed=1, size=12)
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        self.assertTrue({"RANDID", "TIME", *FRAMINGHAM_FEATURES}.issubset(rows[0]))
        self.assertEqual(len({row["RANDID"] for row in rows}), 12)
        for row in rows:
            self.assertIn(row["CVD"], {"0", "1"})
            self.assertIn(row["DEATH"], {"0", "1"})
            self.assertLessEqual(float(row["TIMECVD"]), float(row["TIMEDTH"]))

    def test_horizons_and_arms(self) -> None:
        samples = [{"time": t, "event": e} for t, e in ((1, 1), (2, 0), (3, 2), (5, 1))]
        self.assertEqual(self.example.horizons_from(samples), [2.0, 3.0, 4.0])
        arms = self.example.arm_configurations(0.5, 0.1)
        self.assertIn(self.example.BASE_ARM, arms)
        self.assertEqual(arms["competing"], {"task": {}, "model": {}})
        self.assertEqual(arms["death_censored"]["task"], {"competing": False})
        self.assertEqual(arms["ranking"]["model"]["ranking_weight"], 0.5)
        self.assertEqual(len(arms), 8)

    def test_evaluate_predictions_rows_and_validation(self) -> None:
        train = [
            {"time": t, "event": e}
            for t, e in ((1.0, 1), (2.0, 2), (3.0, 0), (4.0, 1), (5.0, 0))
        ]
        test = train[:4]
        risks = np.array([[0.9, 0.1], [0.2, 0.7], [0.1, 0.1], [0.6, 0.2]])
        predictions = np.tile(risks, (2, 1, 1)).transpose(1, 0, 2)
        rows = self.example.evaluate_predictions(predictions, train, test, [1.5, 2.5])
        self.assertEqual(len(rows), 2 * 2 * 2)
        self.assertEqual({row["lane"] for row in rows}, {"pyhealth"})
        for row in rows:
            self.assertIn(row["status"], {"ok", "unsupported"})
            if row["status"] == "ok":
                self.assertTrue(np.isfinite(row["value"]))
        with self.assertRaises(ValueError):
            self.example.evaluate_predictions(
                predictions[:, :1], train, test, [1.5, 2.5]
            )
        decreasing = predictions.copy()
        decreasing[:, 1] = 0.0
        with self.assertRaises(FloatingPointError):
            self.example.evaluate_predictions(decreasing, train, test, [1.5, 2.5])

    def test_parse_args_validation(self) -> None:
        args = self.example.parse_args(["--synthetic", "--output-dir", "unused"])
        self.assertEqual((args.folds, args.trials, args.fold), (5, 20, None))
        for options in (
            ["--folds", "1"],
            ["--trials", "0"],
            ["--fold", "5"],
            ["--epochs", "0"],
        ):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.example.parse_args(["--synthetic", "--output-dir", "u", *options])
        with self.assertRaises(SystemExit):
            self.example.parse_args(["--output-dir", "unused"])


if __name__ == "__main__":
    unittest.main()
