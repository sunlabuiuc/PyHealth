# Author: Valmik Nahata
# Description: Tests of the RQ5 table and figure (BTY-105).

import contextlib
import copy
import importlib.util
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyhealth.benchmarks import (
    format_port_report,
    load_port_results,
    plot_port_report,
)

REPO = Path(__file__).resolve().parents[2]
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

# The layout pyhealth.reproductions writes: a summary per metric, no intervals.
PAIRED = {
    "paper": {"citation": "Example A. 2025."},
    "deviations": ["Smaller cohort."],
    "scores": {
        "reproduction": {"42": {"roc_auc": 0.8, "mae": 2.0}, "7": {}},
        "baseline": {"42": {"roc_auc": 0.7, "mae": 1.5}, "7": {}},
    },
    "summary": {
        "roc_auc": {
            "reported": 0.84, "reproduction": 0.8, "baseline": 0.7,
            "port_minus_paper": -0.04, "port_minus_baseline": 0.1,
            "direction": "higher", "winner": "reproduction",
        },
        "mae": {
            "reported": 1.8, "reproduction": 2.0, "baseline": 1.5,
            "port_minus_paper": None, "port_minus_baseline": 0.5,
            "direction": "lower", "winner": "baseline",
        },
    },
}  # fmt: skip

# The layout of the signal ports: one metric with bootstrap intervals.
SINGLE = {
    "paper": {"citation": "Example B. 2024."},
    "controls": {"deviations": []},
    "metric": "roc_auc_macro",
    "reported": 0.875,
    "reproduction": {"mean": 0.89, "per_seed": [0.889, 0.891]},
    "baseline": {"mean": 0.9, "per_seed": [0.9, 0.9]},
    "gap_to_reported": 0.015,
    "gap_to_baseline": -0.01,
    "bootstrap_95": {
        "reproduction_minus_reported": [-0.002, 0.03],
        "reproduction_minus_baseline": [-0.016, -0.004],
    },
}


class TestPortReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "rq5"

    def save(self, folder, report):
        path = self.root / folder / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report), encoding="utf-8")

    def save_both(self):
        self.save("MIMIC3Dataset/Readmission/pyhealth.models.rnn.RNN", PAIRED)
        self.save("ptbxl/form/heartlang", SINGLE)

    def test_reads_both_layouts(self):
        self.save_both()
        rows = load_port_results(self.root)
        self.assertEqual([r["port"] for r in rows], ["RNN", "RNN", "heartlang"])
        auc, mae, signal = rows
        self.assertEqual((auc["reported"], auc["reproduced"]), (0.84, 0.8))
        self.assertEqual((auc["gap_to_paper"], auc["seeds"]), (-0.04, 2))
        self.assertEqual(mae["direction"], "lower")
        self.assertEqual(signal["gap_to_paper_ci"], [-0.002, 0.03])
        self.assertEqual((signal["baseline"], signal["seeds"]), (0.9, 2))

    def test_verdict_needs_an_interval_and_follows_the_direction(self):
        self.save_both()
        rows = load_port_results(self.root)
        self.assertEqual([r["vs_paper"] for r in rows], [None, None, "unclear"])
        self.assertEqual(rows[2]["vs_baseline"], "worse")
        for metric, expected in (("f1_macro", "better"), ("mean_rank", None)):
            report = copy.deepcopy(SINGLE)
            report["metric"] = metric
            report["bootstrap_95"]["reproduction_minus_baseline"] = [0.01, 0.02]
            self.save(f"ptbxl/{metric}/port", report)
            rows = load_port_results(self.root)
            row = next(r for r in rows if r["metric"] == metric)
            self.assertEqual(row["vs_baseline"], expected)

    def test_withheld_gap_stays_withheld(self):
        self.save_both()
        rows = load_port_results(self.root)
        self.assertIsNone(rows[1]["gap_to_paper"])
        line = next(x for x in format_port_report(rows).splitlines() if "mae" in x)
        self.assertIn("withheld", line)
        self.assertIn("+0.5000", line)

    def test_groups_by_the_longest_domain_prefix(self):
        self.save_both()
        self.save("MIMIC3Dataset/DrugRecommendation/safedrug", SINGLE)
        domains = {
            "Signals": ["ptbxl"],
            "EHR codes": ["MIMIC3Dataset"],
            "Drugs": ["MIMIC3Dataset/DrugRecommendation"],
        }
        rows = load_port_results(self.root, domains)
        self.assertEqual(
            [r["domain"] for r in rows], ["Signals", "EHR codes", "EHR codes", "Drugs"]
        )
        rows = load_port_results(self.root, {"Signals": ["ptb"]})
        self.assertEqual({r["domain"] for r in rows}, {"Other"})

    def test_rejects_unknown_layouts_and_invalid_values(self):
        for name, change, message in (
            ("layout", {"metric": "roc_auc"}, "not an RQ5 result"),
            ("value", {**SINGLE, "reported": float("nan")}, "reported is not finite"),
            (
                "interval",
                {**SINGLE, "bootstrap_95": {"reproduction_minus_reported": [1, 0]}},
                "invalid interval",
            ),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as root:
                self.root = Path(root)
                self.save("ptbxl/form/port", change)
                with self.assertRaisesRegex(ValueError, message):
                    load_port_results(root)

    def test_table_counts_verdicts_and_lists_deviations(self):
        self.save_both()
        table = format_port_report(load_port_results(self.root))
        self.assertIn(
            "Against the reported value: 0 better, 0 worse, 1 unclear, "
            "2 without a verdict.",
            table,
        )
        self.assertIn("Against the baseline: 0 better, 1 worse, 0 unclear", table)
        self.assertEqual(table.count("Smaller cohort."), 1)

    @unittest.skipUnless(HAS_MATPLOTLIB, "needs matplotlib")
    def test_figure_leaves_out_withheld_gaps_and_other_scales(self):
        self.save_both()
        image = self.root / "figure.png"
        self.assertEqual(plot_port_report(load_port_results(self.root), image), 2)
        self.assertGreater(image.stat().st_size, 0)

    def test_script_writes_the_report(self):
        self.save_both()
        out = self.root.parent / "out"
        argv = ["rq5_report.py", "--results", str(self.root), "--output", str(out)]
        script = REPO / "examples" / "rq5_report.py"
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(len(json.loads((out / "rq5_report.json").read_text())), 3)
        self.assertIn("## Signals", (out / "rq5_report.md").read_text())


if __name__ == "__main__":
    unittest.main()
