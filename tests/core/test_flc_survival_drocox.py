# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""Synthetic tests for the DRO survival tuning example."""

import argparse
import contextlib
import functools
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import examples.flc_survival_drocox as example
from examples.flc_survival_drocox import (
    main,
    matched_pairs,
    read_rows,
    released_split_ids,
    select,
)
from pyhealth.datasets import create_sample_dataset
from pyhealth.tasks import apply_survival_preprocessing
from tests.core.survival_test_utils import threaded_csv_loading


@functools.cache
def memory_cohort() -> tuple:
    """Five hand-written patients, built once, so command tests stay fast."""
    # (duration, event, age group, features)
    patients = [
        (1.0, 1.0, 0, [1.2, -0.3, 0.5, 0.1]),
        (2.0, 1.0, 1, [0.7, 0.8, -0.2, -0.4]),
        (3.0, 0.0, 0, [-0.1, -0.9, 0.3, 0.6]),
        (4.0, 0.0, 1, [-0.6, 0.4, -0.7, 0.2]),
        (5.0, 1.0, 0, [-1.1, 0.1, 0.4, -0.5]),
    ]
    rows = [
        {
            "patient_id": f"p{i}",
            "features": features,
            "duration": [duration],
            "event": [event],
            "age_group": group,
        }
        for i, (duration, event, group, features) in enumerate(patients)
    ]
    dataset = create_sample_dataset(
        rows,
        {"features": "tensor"},
        {"duration": "tensor", "event": "tensor"},
    )
    return dataset, {str(s["patient_id"]): s for s in dataset}


def whole_cohort(ids, *args, **kwargs) -> dict:
    """Use every patient in every part; real splits are tested separately."""
    return {part: sorted(ids) for part in ("train", "val", "test")}


class CommandTestCase(unittest.TestCase):
    """Run the commands on five patients; loading is tested separately."""

    def setUp(self):
        for name, replacement in (
            ("load_cohort", lambda args: memory_cohort()),
            ("make_split", lambda args, samples, repeat: whole_cohort(samples)),
            ("survival_split_ids", whole_cohort),
        ):
            patcher = patch.object(example, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)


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


class TestResultFiles(unittest.TestCase):
    def test_append_row_places_values_by_column_name(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "rows.csv"
        example.append_row(path, {"repeat": 0, "c_index": 0.7, "ibs": 0.1})
        example.append_row(path, {"repeat": 1, "ibs": 0.2, "c_index": 0.6})
        rows = read_rows([path])
        self.assertEqual([r["c_index"] for r in rows], [0.7, 0.6])
        self.assertEqual([r["ibs"] for r in rows], [0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "different columns"):
            example.append_row(path, {"repeat": 2, "c_index": 0.5})


class TestPreprocessingHelpers(unittest.TestCase):
    def test_released_split_orders_by_group_then_row(self):
        rng = np.random.default_rng(0)
        samples = {
            f"flc_{i}": {
                "event": [float(i % 2)],
                "age_group": int(rng.integers(2)),
                "gender_group": int(rng.integers(2)),
            }
            for i in range(10)
        }
        first = released_split_ids(samples, 0)
        shuffled = dict(reversed(list(samples.items())))
        self.assertEqual(first, released_split_ids(shuffled, 0))
        self.assertEqual(first["test"], released_split_ids(samples, 1)["test"])
        self.assertEqual([len(first[k]) for k in ("train", "val", "test")], [6, 2, 2])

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


class TestExample(CommandTestCase):
    def test_demo_run_resume_and_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            out = str(Path(folder) / "demo.csv")
            args = ["run", "--demo", "--out", out, "--repeats", "0"]
            args += ["--iterations", "1", "--lrs", "0.01", "--alphas", "0.5"]
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                main(args)
                main(args)
                main(["summarize", out])
            self.assertEqual(len(read_rows([out])), 10)
            self.assertIn("deep_dro_weibull", log.getvalue())
            self.assertIn("Sensitive attribute: age", log.getvalue())


class TestEvaluationCommands(CommandTestCase):
    def test_report_on_demo_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results, metrics = str(root / "grid.csv"), str(root / "metrics.csv")
            small = ["--iterations", "1"]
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
            rows = {r["method"]: r for r in read_rows([metrics])}
            self.assertEqual(len(read_rows([metrics])), 4)
            self.assertTrue(np.isfinite(rows["cox"]["f_average_age"]))
            self.assertTrue(np.isfinite(rows["dro_weibull"]["ibs"]))
            self.assertTrue(np.isnan(rows["dro_weibull"]["lpl"]))
            self.assertIn("F_cap", log.getvalue())

    def test_alpha_sweep_on_demo_data(self):
        with tempfile.TemporaryDirectory() as folder:
            sweep = str(Path(folder) / "alpha.csv")
            alpha = ["alpha", "--demo", "--out", sweep, "--repeats", "0", "1"]
            alpha += ["--alphas", "0.3", "0.5", "--iterations", "1"]
            alpha += ["--figure", "alpha.png"]
            log = io.StringIO()
            # Drawing is slow, so only the request for the figure is checked.
            plot = patch.object(example, "plot_alpha")
            with plot as drawn, contextlib.redirect_stdout(log):
                main(alpha)
            self.assertEqual(drawn.call_args.args[1:], ("age", "alpha.png"))
            self.assertEqual(len(read_rows([sweep])), 4)
            self.assertIn("dro_cox alpha=0.3", log.getvalue())

    def test_report_rejects_a_different_setup(self):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder) / "grid.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    ["run", "--demo", "--out", str(results), "--repeats", "0"]
                    + ["--iterations", "1", "--lrs", "0.01", "--methods", "cox"]
                )
                # A stored score that retraining cannot reproduce.
                row = read_rows([results])[0]
                row["test_c_index"] += 0.5
                results.unlink()
                example.append_row(results, row)
                with self.assertRaisesRegex(SystemExit, "same"):
                    main(
                        ["report", str(results), "--iterations", "1", "--out"]
                        + [str(Path(folder) / "metrics.csv")]
                    )


class TestShrinkageAblation(CommandTestCase):
    def test_ablation_on_demo_data(self):
        with tempfile.TemporaryDirectory() as folder:
            out = str(Path(folder) / "shrink.csv")
            command = ["ablation", "--demo", "--out", out, "--repeats", "0", "1"]
            command += ["--alphas", "0.3", "--l2s", "0.1", "10", "--iterations", "1"]
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                main(command)
                main(command)
                main(["ablation-summary", out])
                with self.assertRaisesRegex(SystemExit, "new --out"):
                    main([*command, "--l2s", "1"])
            rows = read_rows([out])
            self.assertEqual(len(rows), 10)
            self.assertEqual(log.getvalue().count("finished repeat"), 2)
            self.assertIn("same spread a=0.3", log.getvalue())
            by = {r["method"]: r for r in rows if r["repeat"] == 0}
            cox, dro, scaled = by["cox"], by["dro_cox"], by["cox_scaled"]
            # Scaling keeps the ranking and gives the requested spread.
            self.assertAlmostEqual(scaled["c_index"], cox["c_index"])
            self.assertAlmostEqual(scaled["ci_age"], cox["ci_age"])
            self.assertAlmostEqual(scaled["risk_sd"], dro["risk_sd"], places=5)
            # Standardizing removes the effect of scaling.
            self.assertAlmostEqual(
                scaled["std_f_individual"], cox["std_f_individual"], places=5
            )

    def test_pairs_use_validation_scores(self):
        def row(method, sd, c, ci, alpha=float("nan")):
            return {
                "repeat": 0,
                "method": method,
                "alpha": alpha,
                "risk_sd": sd,
                "val_c_index": c,
                "val_ci_age": ci,
            }

        rows = [
            row("cox", 1.0, 0.80, 0.05),
            row("dro_cox", 0.1, 0.78, 0.01, alpha=0.3),
            row("cox_scaled", 0.1, 0.80, 0.05, alpha=0.3),
            row("cox_l2", 0.12, 0.70, 0.001),
            row("cox_l2", 0.5, 0.779, 0.02),
        ]
        pairs = matched_pairs(rows, "age")
        self.assertEqual(pairs[("same spread", 0.3)][0][1]["risk_sd"], 0.12)
        self.assertEqual(pairs[("same c-index", 0.3)][0][1]["risk_sd"], 0.5)
        # The lowest imparity is excluded because its c-index is too low.
        self.assertEqual(pairs[("selected", None)][0][1]["risk_sd"], 0.5)


class TestFeatureComparison(CommandTestCase):
    def test_command_and_summary(self):
        dataset, samples = memory_cohort()
        configs = {name: (dataset, samples) for name in ("paper", "no_demographics")}
        loader = patch.object(example, "load_variants", lambda args, v: configs)
        with tempfile.TemporaryDirectory() as folder, loader:
            out = str(Path(folder) / "features.csv")
            command = ["features", "--demo", "--out", out, "--repeats", "0", "1"]
            command += ["--alphas", "0.5", "--iterations", "1"]
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                main(command)
                main(command)
                main(["features-summary", out])
                with self.assertRaisesRegex(SystemExit, "new --out"):
                    main([*command, "--alphas", "0.3", "0.5"])
            rows = read_rows([out])
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["config"] for r in rows}, set(configs))
        self.assertEqual(log.getvalue().count("finished repeat"), 2)
        self.assertIn("no_demographics", log.getvalue())
        with self.assertRaisesRegex(SystemExit, "paper"):
            example.features_report([r for r in rows if r["config"] != "paper"])

    def test_holm(self):
        adjusted = example.holm([0.04, float("nan"), 0.01, 0.03])
        np.testing.assert_allclose(adjusted, [0.06, np.nan, 0.03, 0.06])


class TestDemoPipeline(unittest.TestCase):
    """``--demo`` goes from synthetic files through the dataset and task."""

    def load(self, name):
        args = argparse.Namespace(
            demo=True, dataset=name, root=None, test_split="random"
        )
        small = functools.partial(example.write_demo_cohort, n=5)
        quick = patch.object(example, "write_demo_cohort", small)
        with quick, threaded_csv_loading():
            dataset, samples = example.load_cohort(args)
        self.addCleanup(args.demo_folder.cleanup)
        self.addCleanup(dataset.close)
        return samples

    def check(self, name, width):
        samples = self.load(name)
        self.assertEqual(len(samples), 5)
        first = next(iter(samples.values()))
        self.assertEqual(len(first["features"]), width)
        self.assertIn("gender_group", first)

    def test_flc(self):
        self.check("flc", 6)

    def test_support2(self):
        self.check("support2", 14)

    def test_feature_configurations(self):
        args = argparse.Namespace(
            demo=True, dataset="flc", root=None, test_split="random"
        )
        small = functools.partial(example.write_demo_cohort, n=5)
        quick = patch.object(example, "write_demo_cohort", small)
        # One configuration keeps this fast; the paper's six features are
        # covered by the demo pipeline tests.
        name = "no_demographics"
        chosen = {name: example.FEATURE_CONFIGS["flc"][name]}
        with quick, threaded_csv_loading():
            variants = example.load_variants(args, chosen)
        self.addCleanup(args.demo_folder.cleanup)
        widths = {}
        for name, (dataset, samples) in variants.items():
            self.addCleanup(dataset.close)
            widths[name] = len(next(iter(samples.values()))["features"])
        self.assertEqual(widths, {name: 4})

    def test_demo_has_no_released_split(self):
        args = argparse.Namespace(
            demo=True, dataset="flc", root=None, test_split="released"
        )
        with self.assertRaisesRegex(SystemExit, "released"):
            example.load_cohort(args)


if __name__ == "__main__":
    unittest.main()
