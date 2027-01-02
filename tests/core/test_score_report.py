# Author: Aditya Kumar
# Description: Tests of the RQ6 comparison of scores and learned models (BTY-111).

import json
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import yaml

from pyhealth.benchmarks import build_score_report, score_comparison_details

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.1, 0.2, 0.3)


def cohort(seed, n=400):
    """Labels, a score total out of 10, and the risk of a better model."""
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    total = np.clip(np.round(rng.normal(4 + 2 * y, 2)), 0, 10)
    risk = 1 / (1 + np.exp(-rng.normal(3 * y - 1.5, 1)))
    return y, total / 10, risk


class ReportCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = {
            "name": "Diagnosis",
            "dir": "diagnosis",
            "scores": [
                {
                    "id": "alvarado",
                    "name": "Alvarado",
                    "cutoff": 0.65,
                    "cutoff_label": ">= 7",
                    "calibrated": "alvarado_platt",
                }
            ],
        }

    def save(self, model, seeds):
        path = self.root / "diagnosis" / model / "result.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": "1", "metadata": {"seeds": seeds}}))

    def save_all(self, seeds=(42, 1337)):
        results = {name: {} for name in ("alvarado", "alvarado_platt", "good", "weak")}
        for seed in seeds:
            y, score, risk = cohort(seed)
            sex = ["F", "F", "M", "M"] * (len(y) // 4)
            shared = {
                "thresholds": THRESHOLDS,
                "subgroups": {"sex": sex},
                "n_boot": 20,
                "min_count": 0,
            }
            against = {"alvarado": (score, [0.65])}
            weak = np.where(np.arange(len(y)) % 5 == 0, 0.5, score)
            for name, details in {
                "alvarado": score_comparison_details(
                    y, score, cutoffs=[0.65], **shared
                ),
                "alvarado_platt": score_comparison_details(y, score**2, **shared),
                "good": score_comparison_details(y, risk, against, **shared),
                "weak": score_comparison_details(y, weak, against, **shared),
            }.items():
                metrics = {
                    m: details["bootstrap_ci"][m]["estimate"]
                    for m in ("roc_auc", "pr_auc")
                }
                results[name][str(seed)] = {"metrics": metrics, "details": details}
        for name, saved in results.items():
            self.save(name, saved)
        return results

    def build(self, **changes):
        return build_score_report(self.root, [{**self.task, **changes}])


class TestDetails(unittest.TestCase):
    def test_matched_point_flags_as_many_patients_as_the_score(self):
        y, score, risk = cohort(0)
        details = score_comparison_details(
            y, risk, {"alvarado": (score, [0.65])}, n_boot=10, min_count=0
        )
        point = details["matched_to_scores"]["alvarado"]["0.65"]
        own = score_comparison_details(
            y, score, cutoffs=[0.65], n_boot=10, min_count=0
        )["cutoffs"]
        self.assertEqual(point["flag_rate"], own["0.65"]["flag_rate"])
        k = int((score >= 0.65).sum())
        top = np.sort(risk)[-k]
        self.assertAlmostEqual(point["sensitivity"], (risk[y == 1] >= top).mean())
        self.assertAlmostEqual(point["specificity"], (risk[y == 0] < top).mean())

    def test_small_cells_are_withheld(self):
        y = [0] * 30 + [1] * 30
        score = [0.2] * 25 + [0.8] * 5 + [0.8] * 30
        shown = score_comparison_details(
            y, score, cutoffs=[0.7], n_boot=10, min_count=0
        )
        self.assertAlmostEqual(shown["cutoffs"]["0.7"]["specificity"], 25 / 30)
        hidden = score_comparison_details(y, score, cutoffs=[0.7], n_boot=10)
        self.assertEqual(hidden["cutoffs"]["0.7"], {"cutoff": 0.7, "suppressed": True})

    def test_a_small_cell_is_withheld_though_both_classes_are_large(self):
        """A cutoff is judged on its own four cells, not on the class totals."""
        # 100 sick and 100 well, so both totals clear min_count by a distance.
        # At 0.95 only two patients are flagged: reporting there would publish
        # a positive predictive value worked out from two people.
        y = [1] * 100 + [0] * 100
        score = [0.99] * 2 + [0.60] * 48 + [0.30] * 50 + [0.60] * 48 + [0.20] * 52
        top = score_comparison_details(
            y, score, cutoffs=[0.95], n_boot=10, min_count=11
        )["cutoffs"]["0.95"]
        self.assertEqual(top, {"cutoff": 0.95, "suppressed": True})
        # Where every cell is large the same call reports, and reports the
        # predictive values the shared helper adds.
        wide = score_comparison_details(
            y, score, cutoffs=[0.5], n_boot=10, min_count=11
        )["cutoffs"]["0.5"]
        self.assertNotIn("suppressed", wide)
        self.assertAlmostEqual(wide["sensitivity"], 0.5)
        self.assertIn("ppv", wide)

    def test_rejects_inputs_that_would_compare_different_patients(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            score_comparison_details([0, 1], [0.1, 0.2], {"s": ([0.1, np.nan], [])})
        with self.assertRaisesRegex(ValueError, "1 values for 2"):
            score_comparison_details([0, 1], [0.1, 0.2], {"s": ([0.1], [])})
        with self.assertRaisesRegex(ValueError, "both classes"):
            score_comparison_details([1, 1], [0.1, 0.2])


class TestReport(ReportCase):
    def test_row_holds_the_means_over_seeds(self):
        results = self.save_all()
        row = self.build().main[0]
        self.assertEqual(
            (row["learned"], row["selection"]), ("good", "best of 2 on test")
        )

        def mean(model, *keys):
            values = []
            for value in results[model].values():
                for key in keys:
                    value = value[key]
                values.append(value)
            return sum(values) / len(values)

        paired = ("details", "paired_vs_scores", "alvarado", "roc_auc")
        for key, expected in {
            "score_roc_auc": mean("alvarado", "metrics", "roc_auc"),
            "learned_pr_auc_upper": mean(
                "good", "details", "bootstrap_ci", "pr_auc", "upper"
            ),
            "gain_roc_auc": mean("good", *paired, "estimate"),
            "gain_roc_auc_lower": mean("good", *paired, "lower"),
            "score_sensitivity": mean(
                "alvarado", "details", "cutoffs", "0.65", "sensitivity"
            ),
            "learned_specificity": mean(
                "good",
                "details",
                "matched_to_scores",
                "alvarado",
                "0.65",
                "specificity",
            ),
            "score_net_benefit": mean(
                "alvarado_platt", "details", "net_benefit", 1, "model"
            ),
        }.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(row[key], expected)

    def test_choosing_the_learned_model_on_test_warns(self):
        self.save_all()
        with self.assertWarnsRegex(UserWarning, "best of 2 on test"):
            self.build()

    def test_learned_model_fixed_in_advance_does_not_warn(self):
        self.save_all()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(
                self.build(learned="weak").main[0]["selection"], "fixed in advance"
            )

    def test_learned_model_can_be_fixed_in_advance(self):
        self.save_all()
        row = self.build(learned="weak").main[0]
        self.assertEqual(
            (row["learned"], row["selection"]), ("weak", "fixed in advance")
        )
        self.assertEqual(self.build(ignore=["good"]).main[0]["learned"], "weak")

    def test_raw_score_gets_no_net_benefit(self):
        self.save_all()
        scores = [{**self.task["scores"][0], "calibrated": None}]
        report = self.build(scores=scores, ignore=["alvarado_platt"])
        self.assertIsNone(report.main[0]["score_net_benefit"])
        strategies = {row["strategy"] for row in report.curves}
        self.assertEqual(strategies, {"good", "treat all", "treat none"})

    def test_value_missing_in_one_seed_is_not_averaged(self):
        results = self.save_all()
        results["alvarado"]["42"]["details"]["cutoffs"]["0.65"] = {"suppressed": True}
        self.save("alvarado", results["alvarado"])
        row = self.build().main[0]
        self.assertIsNone(row["score_sensitivity"])
        self.assertIsNotNone(row["score_roc_auc"])

    def test_reads_plain_model_benchmark_results(self):
        # ModelBenchmark stores metrics only; intervals may sit beside them.
        interval = {"roc_auc": {"lower": 0.7, "upper": 0.9}}
        self.save("alvarado", {"1": {"metrics": {"roc_auc": 0.7, "pr_auc": None}}})
        self.save("lr", {"1": {"metrics": {"roc_auc": 0.8}, "bootstrap_ci": interval}})
        scores = [{**self.task["scores"][0], "calibrated": None}]
        # Without net benefit details the outcome rates cannot be compared.
        with self.assertWarnsRegex(UserWarning, r"alvarado and lr .* seeds \['1'\]"):
            report = self.build(scores=scores)
        self.assertAlmostEqual(report.main[0]["gain_roc_auc"], 0.1)
        self.assertEqual(report.main[0]["learned_roc_auc_lower"], 0.7)
        self.assertIsNone(report.main[0]["gain_pr_auc"])
        self.assertIn("0.800 [0.700, 0.900]", report.to_markdown())
        self.assertIn("n/a", report.to_markdown())

    def test_subgroups_cover_the_score_and_the_learned_model(self):
        results = self.save_all()
        rows = {(r["model"], r["group"]): r for r in self.build().subgroups}
        self.assertEqual(
            set(rows), {(m, g) for m in ("good", "Alvarado") for g in ("F", "M")}
        )
        expected = np.mean(
            [
                s["details"]["subgroups"]["sex"]["groups"]["F"]["roc_auc"]
                for s in results["good"].values()
            ]
        )
        self.assertAlmostEqual(rows["good", "F"]["roc_auc"], expected)

    def test_rejects_results_that_cannot_be_compared(self):
        results = self.save_all()
        self.save("good", {"42": results["good"]["42"]})
        with self.assertRaisesRegex(ValueError, "seeds"):
            self.build(learned="good")
        y, score, _ = cohort(42)
        other = score_comparison_details(
            y[1:], score[1:], thresholds=THRESHOLDS, n_boot=10
        )
        moved = {"metrics": {"roc_auc": 0.99}, "details": other}
        self.save("good", {**results["good"], "42": moved})
        with self.assertRaisesRegex(ValueError, "different outcome rates in seed 42"):
            self.build()
        with self.assertRaises(FileNotFoundError):
            self.build(learned="absent")
        with self.assertRaisesRegex(ValueError, "no learned model"):
            self.build(ignore=["good", "weak"])


class TestCommand(ReportCase):
    def test_one_command_writes_the_table_and_the_curves(self):
        self.save_all()
        config = self.root / "tasks.yaml"
        task = {**self.task, "note": "synthetic data."}
        config.write_text(yaml.safe_dump({"tasks": [task]}))
        out = self.root / "out"
        script = REPO / "examples/clinical_scores/rq6_report.py"
        subprocess.run(
            [sys.executable, str(script), "--results", str(self.root)]
            + ["--config", str(config), "--output", str(out)],
            check=True,
            capture_output=True,
            cwd=REPO,
        )
        table = (out / "main_table.md").read_text()
        self.assertIn("Alvarado (>= 7)", table)
        self.assertIn("- Diagnosis: synthetic data.", table)
        for name in ("main_table", "subgroups", "decision_curves"):
            self.assertTrue((out / f"{name}.csv").stat().st_size)


if __name__ == "__main__":
    unittest.main()
