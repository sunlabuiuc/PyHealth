"""Synthetic checks for the RQ3 aggregate-only analysis command."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

# Import the standalone CLI without loading the Google Sheets leaderboard.
SCRIPT = Path(__file__).resolve().parents[2] / "leaderboard/research/rq3/main_table.py"
spec = importlib.util.spec_from_file_location("rq3_main_table", SCRIPT)
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)


class TestMainTable(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "pairs.json"
        self.pair = dict(dataset="demo", task="binary", shift="A-B", family="linear",
                         model="logistic", id="a.json", shifted="b.json")
        self.manifest.write_text(json.dumps([self.pair]))
        self.save("a.json", {"1": .7, "2": .9, "3": .8})
        self.save("b.json", {"3": .7, "2": .8, "1": .6})

    def save(self, name, values):
        seeds = {
            k: {"metrics": {"roc_auc": v, "pr_auc": .45, "ece": .12}}
            for k, v in values.items()
        }
        result = {"version": "demo", "metadata": {"seeds": seeds}}
        (self.root / name).write_text(json.dumps(result))

    def test_cli_and_paired_intervals(self):
        path = self.root / "table.csv"
        subprocess.run([sys.executable, table.__file__, str(self.manifest), str(path)],
                       check=True)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["metric"] for r in rows], ["AUROC", "AUPRC", "ECE"])
        self.assertEqual(float(rows[0]["id_mean"]), .8)
        self.assertEqual(float(rows[0]["shifted_mean"]), .7)
        for field in ("mean", "low95", "high95"):
            self.assertEqual(float(rows[0]["shifted_minus_id_" + field]), -.1)
        self.assertEqual(float(rows[1]["id_mean"]), .45)
        self.assertEqual(float(rows[2]["shifted_mean"]), .12)

    def test_multiple_models_and_reproducibility(self):
        pairs = [self.pair, dict(self.pair, model="second")]
        self.manifest.write_text(json.dumps(pairs))
        rows = table.build_table(self.manifest, draws=200, seed=42)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows, table.build_table(self.manifest, draws=200, seed=42))

    def test_bad_values(self):
        for bad in (None, True, -1, 1.1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.save("b.json", {"1": bad, "2": .7, "3": .8})
                table.build_table(self.manifest)

    def test_unpaired_or_single_seed(self):
        for scores in ({"1": .7}, {"1": .7, "4": .9, "3": .8}):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                self.save("b.json", scores)
                table.build_table(self.manifest)

    def test_duplicate_or_self_comparison(self):
        for pairs in ([self.pair, self.pair], [dict(self.pair, shifted="a.json")]):
            with self.assertRaises(ValueError):
                self.manifest.write_text(json.dumps(pairs))
                table.build_table(self.manifest)

    def test_demo_across_families(self):
        rows = table.build_table(SCRIPT.parent / "demo" / "pairs.json")
        expected = {"AUROC": -0.04, "AUPRC": -0.06, "ECE": 0.03}
        families = {"specialized", "foundation", "feature-engineered"}
        self.assertEqual(len(rows), 9)
        self.assertEqual(
            {(r["family"], r["metric"]) for r in rows},
            {(f, m) for f in families for m in expected},
        )
        for row in rows:
            self.assertEqual(row["n_seeds"], 5)
            delta = expected[row["metric"]]
            self.assertAlmostEqual(float(row["shifted_minus_id_mean"]), delta)
            self.assertLessEqual(float(row["shifted_minus_id_low95"]), delta)
            self.assertGreaterEqual(float(row["shifted_minus_id_high95"]), delta)

    def test_cli_custom_metric_keys(self):
        for name in ("a.json", "b.json"):
            path = self.root / name
            result = json.loads(path.read_text())
            for seed in result["metadata"]["seeds"].values():
                metrics = seed["metrics"]
                seed["metrics"] = {
                    "calibration": metrics["ece"],
                    "roc": metrics["roc_auc"],
                    "precision_recall": metrics["pr_auc"],
                }
            path.write_text(json.dumps(result))

        out = self.root / "custom.csv"
        subprocess.run(
            [sys.executable, str(SCRIPT), str(self.manifest), str(out),
             "--keys", "roc", "precision_recall", "calibration"],
            check=True,
        )
        with out.open() as stream:
            rows = csv.DictReader(stream)
            means = [(r["metric"], float(r["id_mean"]), float(r["shifted_mean"]))
                     for r in rows]
        self.assertEqual(
            means, [("AUROC", .8, .7), ("AUPRC", .45, .45), ("ECE", .12, .12)]
        )

    def test_excess_metric_keys(self):
        keys = table.DEFAULT_KEYS + ("ece",)
        with self.assertRaises(ValueError):
            table.build_table(self.manifest, keys=keys)

    def test_cli_preserves_existing_output(self):
        out = self.root / "existing.csv"
        out.write_text("preserve me")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.manifest), str(out)],
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(out.read_text(), "preserve me")
