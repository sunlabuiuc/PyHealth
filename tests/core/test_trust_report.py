# Author: SpiliosDimakopoulos
# Description: Unit tests for the RQ4 main analysis (BTY-98), on made-up results.

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks.trust_report import (
    format_trust_report,
    load_gaps,
    load_results,
    paired_gaps,
    plot_trust_report,
    task_trust_report,
    trust_report,
)
from pyhealth.metrics import binary_metrics_fn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from rq4_physionet2019 import _unhide, compare


def result(seeds=("42", "1337"), **metrics):
    """A result.json; a tuple value gives one score per seed."""
    entries = {}
    for i, seed in enumerate(seeds):
        entries[seed] = {
            "metrics": {
                k: v[i] if isinstance(v, tuple) else v for k, v in metrics.items()
            }
        }
    return {"version": "v", "metrics": {}, "metadata": {"seeds": entries}}


class TestTrustReport(unittest.TestCase):
    def setUp(self):
        self.results = {
            "rnn": result(roc_auc=(0.88, 0.92), ECE=0.30),
            "mlp": result(roc_auc=0.80, ECE=0.20),
            "retain": result(roc_auc=0.70, ECE=0.10),
            "length": result(roc_auc=0.60, ECE=0.90),
            "count": result(roc_auc=0.55, ECE=0.90),
        }
        self.baselines = ["length", "count"]

    def report(self, **kwargs):
        kwargs = {"criteria": ["ECE"], **kwargs}
        return task_trust_report(self.results, self.baselines, **kwargs)

    def test_error_metric_ranks_lowest_first_without_baselines(self):
        report = self.report()
        self.assertEqual(report["ranks"]["roc_auc"], {"rnn": 1, "mlp": 2, "retain": 3})
        self.assertEqual(report["ranks"]["ECE"], {"rnn": 3, "mlp": 2, "retain": 1})
        self.assertEqual(report["kendall_tau_b"], {"ECE": {"tau": -1.0, "n_models": 3}})

    def test_best_model_against_best_baseline(self):
        row = self.report()["baseline"]
        self.assertEqual((row["best_model"], row["best_baseline"]), ("rnn", "length"))
        self.assertAlmostEqual(row["gain"], 0.30)
        self.assertAlmostEqual(row["headroom_share"], 0.25)

    def test_lower_is_better_primary_metric(self):
        row = self.report(metric="ECE", criteria=[])["baseline"]
        self.assertEqual(row["best_model"], "retain")
        self.assertAlmostEqual(row["gain"], 0.80)
        self.assertIsNone(row["headroom_share"])

    def test_score_missing_in_one_seed_is_not_averaged(self):
        self.results["rnn"] = result(roc_auc=(0.99, None), ECE=0.30)
        report = self.report()
        self.assertIsNone(report["scores"]["roc_auc"]["rnn"])
        self.assertIsNone(report["ranks"]["roc_auc"]["rnn"])
        self.assertEqual(report["kendall_tau_b"]["ECE"]["n_models"], 2)
        self.assertEqual(report["baseline"]["best_model"], "mlp")

    def test_different_seeds_are_refused(self):
        self.results["mlp"] = result(seeds=("42",), roc_auc=0.8, ECE=0.2)
        with self.assertRaisesRegex(ValueError, "different seeds"):
            self.report()

    def test_gap_must_hold_in_every_seed(self):
        def gap(a, b, estimate, lower, upper):
            return {
                "models": [a, b],
                "estimate": estimate,
                "lower": lower,
                "upper": upper,
            }

        first = [
            gap("mlp", "retain", 0.10, 0.05, 0.15),
            gap("mlp", "rnn", -0.08, -0.12, -0.04),
            gap("retain", "rnn", -0.18, None, None),
        ]
        second = [
            gap("mlp", "retain", 0.10, -0.01, 0.21),
            gap("mlp", "rnn", -0.12, -0.16, -0.08),
            gap("retain", "rnn", -0.22, -0.30, -0.14),
        ]
        gaps = {"metric": "roc_auc", "seeds": {"42": first, "1337": second}}
        self.assertEqual(
            self.report(gaps=gaps)["significant_gaps"],
            {"significant": 1, "counted": 2, "undefined": 1, "share": 0.5},
        )
        # AUROC gaps say nothing about another primary metric.
        self.assertIsNone(self.report(metric="ECE", gaps=gaps)["significant_gaps"])
        self.results["mlp"] = result(roc_auc=0.75, ECE=0.20)
        with self.assertRaisesRegex(ValueError, "compute the gaps again"):
            self.report(gaps=gaps)

    def test_gaps_from_predictions(self):
        rng = np.random.default_rng(0)
        y_true = np.tile([0, 1], 100)
        noise = rng.normal(size=200)
        y_prob = {
            "good": 1 / (1 + np.exp(-(4 * y_true + noise))),
            "bad": 1 / (1 + np.exp(-noise)),
            "same": 1 / (1 + np.exp(-noise)),
        }
        gaps = paired_gaps(y_true, y_prob, np.arange(200) // 2, n_boot=100)
        results = {
            m: result(
                seeds=("42",),
                roc_auc=binary_metrics_fn(y_true, p, metrics=["roc_auc"])["roc_auc"],
            )
            for m, p in y_prob.items()
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "physionet2019" / "sepsis"
            folder.mkdir(parents=True)
            (folder / "paired_gaps.json").write_text(
                json.dumps({"metric": "roc_auc", "seeds": {"42": gaps}})
            )
            loaded = load_gaps(Path(tmp))
        task = "physionet2019/sepsis"
        report = trust_report({task: results}, gaps=loaded)
        row = report[task]["significant_gaps"]
        self.assertEqual((row["significant"], row["counted"]), (2, 3))
        self.assertIn(f"| {task} | 2 | 3 | 0 | 0.667 |", format_trust_report(report))

    def test_reads_the_leaderboard_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model, data in self.results.items():
                folder = Path(tmp) / "physionet2019" / "sepsis" / model
                folder.mkdir(parents=True)
                (folder / "result.json").write_text(json.dumps(data))
            report = trust_report(load_results(Path(tmp)), self.baselines)
        self.assertEqual(list(report), ["physionet2019/sepsis"])
        # Criteria that no result holds are shown as missing, not guessed.
        self.assertIn(
            "| physionet2019/sepsis | brier | n/a | 0 |", format_trust_report(report)
        )
        with self.assertRaisesRegex(ValueError, "lenght"):
            trust_report({"t": self.results}, ["lenght"])

    def test_figure_with_and_without_missing_scores(self):
        tasks = {"physionet2019/sepsis": self.results, "mimic4/los": self.results}
        report = trust_report(tasks, self.baselines)
        bare = trust_report({"t": {"rnn": result(roc_auc=None)}})
        with tempfile.TemporaryDirectory() as tmp:
            for i, tables in enumerate((report, bare)):
                path = Path(tmp) / f"{i}.png"
                plot_trust_report(tables, path)
                self.assertGreater(path.stat().st_size, 0)

    def test_hidden_hours_become_missing(self):
        # Hour 1 is hidden; the single 0 in hour 0 is a real value.
        x = torch.tensor([[[80.0, 0.0], [0.0, 0.0], [75.0, 36.5]]])
        missing = torch.isnan(_unhide(x))
        self.assertEqual(missing.any(-1).tolist(), [[False, True, False]])
        self.assertTrue(missing[0, 1].all())

    def test_models_must_share_their_test_rows(self):
        y_true = np.array([0, 1] * 5)
        rows = {"y_true": y_true, "y_prob": y_true * 0.5, "patient_ids": np.arange(10)}
        with tempfile.TemporaryDirectory() as tmp:
            for model in ("mlp", "rnn"):
                (Path(tmp) / model).mkdir()
                np.savez(Path(tmp) / model / "seed42.npz", **rows)
            gaps = compare(Path(tmp), ["mlp", "rnn"], [42], n_boot=20)
            self.assertEqual(gaps["seeds"]["42"][0]["estimate"], 0.0)
            for key in ("y_true", "patient_ids"):
                other = {**rows, key: rows[key][::-1]}
                np.savez(Path(tmp) / "rnn" / "seed42.npz", **other)
                with self.assertRaisesRegex(ValueError, f"rnn has a different {key}"):
                    compare(Path(tmp), ["mlp", "rnn"], [42], n_boot=20)


if __name__ == "__main__":
    unittest.main()
