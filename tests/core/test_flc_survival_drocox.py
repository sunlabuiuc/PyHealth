"""Synthetic tests for the DRO survival tuning example."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.flc_survival_drocox import (
    main,
    read_rows,
    released_split_ids,
    select,
)
from pyhealth.tasks import apply_survival_preprocessing


def result(method, alpha, val_c, val_ci, repeat=0):
    return {
        "repeat": repeat,
        "method": method,
        "alpha": alpha,
        "lr": 0.01,
        "val_c_index": val_c,
        "val_ci_age": val_ci,
        # Test scores must not influence the choice.
        "test_c_index": 1 - val_c,
        "test_ci_age": 1 - val_ci,
    }


class TestSelection(unittest.TestCase):
    def test_lowest_ci_within_tolerance(self):
        rows = [
            result("cox", np.nan, 0.80, 0.10),
            result("cox", np.nan, 0.70, 0.00),
            result("dro_cox", 0.1, 0.75, 0.00),  # below 0.95 * 0.80
            result("dro_cox", 0.2, 0.77, 0.03),
            result("dro_cox", 0.3, 0.79, 0.05),
        ]
        chosen = {r["method"]: r for r in select(rows, "age")}
        self.assertEqual(chosen["cox"]["val_c_index"], 0.80)
        self.assertEqual(chosen["dro_cox"]["alpha"], 0.2)
        self.assertFalse(chosen["dro_cox"]["fallback"])

    def test_fallback_and_per_architecture_baseline(self):
        rows = [
            result("cox", np.nan, 0.80, 0.1),
            result("deepsurv", np.nan, 0.60, 0.1),
            result("dro_cox", 0.1, 0.60, 0.0),
            result("dro_cox", 0.2, 0.65, 0.2),
            result("deep_dro_cox", 0.1, 0.59, 0.0),
        ]
        chosen = {r["method"]: r for r in select(rows, "age")}
        self.assertTrue(chosen["dro_cox"]["fallback"])
        self.assertEqual(chosen["dro_cox"]["alpha"], 0.2)
        self.assertFalse(chosen["deep_dro_cox"]["fallback"])

    def test_weibull_uses_its_own_baseline(self):
        rows = [
            result("cox", np.nan, 0.80, 0.1),
            result("weibull", np.nan, 0.60, 0.1),
            result("dro_weibull", 0.1, 0.58, 0.01),
            result("dro_weibull", 0.2, 0.59, 0.02),
        ]
        chosen = {r["method"]: r for r in select(rows, "age")}
        self.assertEqual(chosen["dro_weibull"]["alpha"], 0.1)
        self.assertFalse(chosen["dro_weibull"]["fallback"])
        with self.assertRaisesRegex(ValueError, "baseline"):
            select([rows[0], result("dro_weibull_aft", 0.1, 0.7, 0.1)], "age")

    def test_missing_baseline_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            select([result("dro_cox", 0.1, 0.7, 0.1)], "age")


class TestPreprocessingHelpers(unittest.TestCase):
    def test_released_split_orders_by_group_then_row(self):
        rng = np.random.default_rng(0)
        samples = {
            f"flc_{i}": {
                "event": [float(i % 2)],
                "age_group": int(rng.integers(2)),
                "gender_group": int(rng.integers(2)),
            }
            for i in range(100)
        }
        first = released_split_ids(samples, 0)
        shuffled = dict(reversed(list(samples.items())))
        self.assertEqual(first, released_split_ids(shuffled, 0))
        self.assertEqual(first["test"], released_split_ids(samples, 1)["test"])
        self.assertEqual(
            [len(first[k]) for k in ("train", "val", "test")], [64, 16, 20]
        )

    def test_apply_matches_group_rows(self):
        stats = {
            "impute_values": [[1.0], [5.0]],
            "feature_mean": [1.0],
            "feature_scale": [2.0],
        }
        samples = [
            {"features": [np.nan], "age_group": 0, "patient_id": "a"},
            {"features": [np.nan], "age_group": 1, "patient_id": "b"},
        ]
        out = apply_survival_preprocessing(samples, stats)
        self.assertEqual([s["features"][0] for s in out], [0.0, 2.0])
        self.assertEqual(out[1]["patient_id"], "b")
        self.assertTrue(np.isnan(samples[0]["features"][0]))


class TestExample(unittest.TestCase):
    def test_demo_run_resume_and_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            out = str(Path(folder) / "demo.csv")
            args = ["run", "--demo", "--out", out, "--repeats", "0"]
            args += ["--iterations", "3", "--lrs", "0.01", "--alphas", "0.5"]
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                main(args)
                main(args)
                main(["summarize", out])
            self.assertEqual(len(read_rows([out])), 10)
            self.assertIn("deep_dro_weibull", log.getvalue())
            self.assertIn("Sensitive attribute: age", log.getvalue())


class TestEvaluationCommands(unittest.TestCase):
    def test_report_and_alpha_on_demo_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results, metrics = str(root / "grid.csv"), str(root / "metrics.csv")
            sweep, figure = str(root / "alpha.csv"), root / "alpha.png"
            small = ["--iterations", "3"]
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                main(
                    ["run", "--demo", "--out", results, "--repeats", "0", *small]
                    + ["--lrs", "0.01", "--alphas", "0.5", "--methods"]
                    + ["cox", "dro_cox", "weibull", "dro_weibull"]
                )
                report = ["report", results, "--out", metrics, *small]
                main(report)
                main(report)
                alpha = ["alpha", "--demo", "--out", sweep, "--repeats", "0", "1"]
                alpha += ["--alphas", "0.3", "0.5", *small]
                if importlib.util.find_spec("matplotlib"):
                    alpha += ["--figure", str(figure)]
                main(alpha)
                if "--figure" in alpha:
                    self.assertGreater(figure.stat().st_size, 0)
            rows = {r["method"]: r for r in read_rows([metrics])}
            self.assertEqual(len(read_rows([metrics])), 4)
            self.assertTrue(np.isfinite(rows["cox"]["f_average_age"]))
            self.assertTrue(np.isfinite(rows["dro_weibull"]["ibs"]))
            self.assertTrue(np.isnan(rows["dro_weibull"]["lpl"]))
            self.assertEqual(len(read_rows([sweep])), 4)
            self.assertIn("F_cap", log.getvalue())
            self.assertIn("dro_cox alpha=0.3", log.getvalue())

    def test_report_rejects_a_different_setup(self):
        with tempfile.TemporaryDirectory() as folder:
            results = str(Path(folder) / "grid.csv")
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    ["run", "--demo", "--out", results, "--repeats", "0"]
                    + ["--iterations", "40", "--lrs", "0.01", "--methods", "cox"]
                )
                with self.assertRaisesRegex(SystemExit, "same"):
                    main(
                        ["report", results, "--iterations", "1", "--out"]
                        + [str(Path(folder) / "metrics.csv")]
                    )


if __name__ == "__main__":
    unittest.main()
