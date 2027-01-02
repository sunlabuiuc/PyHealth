"""Tests the RQ4 criteria of the model leaderboards on synthetic result.json files."""

import contextlib
import copy
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from pyhealth.benchmarks import ModelBenchmark
from pyhealth.benchmarks.leaderboard_criteria import add_criteria, check_criteria
from pyhealth.benchmarks.robustness import _build_missing_history_report
from pyhealth.metrics.bootstrap import bootstrap_ci

REPO = Path(__file__).resolve().parents[2]


def _stat(mean, std=0.01):
    return {"mean": mean, "std": std}


def _criterion(name, kind, path, higher=True, source="model", **extra):
    return {
        "id": name,
        "label": name,
        "kind": kind,
        "source": source,
        "path": path,
        "higher_is_better": higher,
        **extra,
    }


# These paths mirror open PRs: "ci" and "calibration" BTY-96 (#1883), "fairness"
# BTY-99 (#1924).
CRITERIA = [
    _criterion("ci", "ci", ["metadata", "seeds", "*", "bootstrap_ci", "roc_auc"]),
    _criterion("ece", "calibration", ["metrics", "ECE"], higher=False),
    _criterion("worst_sex", "fairness", ["metrics", "worst_auc__sex"]),
    _criterion(
        "half", "robustness", ["metrics", "roc_auc__mask_50pct"], source="missing"
    ),
    _criterion("gain", "baseline", ["metrics", "roc_auc"], baselines=["len", "demo"]),
]


class TestLeaderboardCriteria(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.config = {
            "sources": {"model": ".", "missing": "missing_history"},
            "criteria": copy.deepcopy(CRITERIA),
            "leaderboards": [{"id": "b", "criteria": [c["id"] for c in CRITERIA]}],
        }
        self.built = [
            {
                "id": "b",
                "columns": [{"task": "t", "label": "T", "metrics": ["roc_auc"]}],
                "models": [
                    {
                        "id": m,
                        "name": m,
                        "results": {"t": {"version": "v1", "metrics": {}}},
                    }
                    for m in ("rnn", "len", "demo")
                ],
            }
        ]

    def write(self, model, metrics, seeds=None, folder=".", version="v1"):
        path = self.out / folder / "t" / model / "result.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": version,
            "metrics": metrics,
            "metadata": {"seeds": seeds or {}, "error": "patient 123"},
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    def values(self, model="rnn"):
        board = add_criteria(self.built, self.config, self.out)[0]
        rows = {m["id"]: m["results"]["t"]["criteria"] for m in board["models"]}
        return rows[model]

    def test_reads_every_kind(self):
        interval = {"lower": 0.7, "upper": 0.9, "alpha": 0.05}
        full = {"bootstrap_ci": {"roc_auc": {**interval, "resampling_unit": "patient"}}}
        self.write(
            "rnn",
            {"roc_auc": _stat(0.8), "ECE": _stat(0.05), "worst_auc__sex": _stat(0.6)},
            {"42": full, "1337": {"bootstrap_ci": {}}, "patient 123": full},
        )
        self.write("rnn", {"roc_auc__mask_50pct": _stat(0.6)}, folder="missing_history")
        self.write("len", {"roc_auc": _stat(0.7)})
        self.write("demo", {"roc_auc": _stat(0.55)})
        self.assertEqual(
            self.values(),
            {
                "ci": {"seeds": {"42": interval, "1337": None}},
                "ece": _stat(0.05),
                "worst_sex": _stat(0.6),
                "half": _stat(0.6),
                "gain": {"gain": 0.1, "baseline": "len", "compared": ["len", "demo"]},
            },
        )
        self.assertEqual(self.values("len")["gain"], {"gain": 0.0, "baseline": "len", "compared": ["len", "demo"]})

    def test_interval_as_bootstrap_ci_returns_it(self):
        y_true, y_prob = np.tile([0, 1], 20), np.linspace(0, 1, 40)
        saved = bootstrap_ci(y_true, y_prob, metric="roc_auc", n_boot=20)
        self.write("rnn", {}, {"42": {"bootstrap_ci": {"roc_auc": saved}}})
        interval = {"lower": saved["lower"], "upper": saved["upper"]}
        self.assertEqual(self.values()["ci"], {"seeds": {"42": interval}})

    def test_gain_is_positive_when_better_for_errors_too(self):
        self.config["criteria"][-1].update(path=["metrics", "mae"])
        self.config["criteria"][-1]["higher_is_better"] = False
        self.write("rnn", {"mae": _stat(3.0)})
        self.write("len", {"mae": _stat(4.0)})
        self.write("demo", {"mae": _stat(5.0)})
        self.assertEqual(self.values()["gain"], {"gain": 1.0, "baseline": "len", "compared": ["len", "demo"]})
        # So the published column is "higher is better", unlike the metric.
        column = add_criteria(self.built, self.config, self.out)[0]["criteria"][-1]
        self.assertTrue(column["higher_is_better"])

    def test_baseline_without_a_result_is_logged(self):
        self.config["criteria"][-1]["baselines"] = ["len", "lenn"]
        self.write("rnn", {"roc_auc": _stat(0.8)})
        self.write("len", {"roc_auc": _stat(0.7)})
        with self.assertLogs(
            "pyhealth.benchmarks.leaderboard_criteria", "WARNING"
        ) as logs:
            gain = self.values()["gain"]
        self.assertEqual(gain, {"gain": 0.1, "baseline": "len", "compared": ["len"]})
        self.assertEqual(len(logs.output), 1)
        self.assertIn("['lenn']", logs.output[0])

    def test_declared_regression_criteria_read_the_saved_values(self):
        config = yaml.safe_load(
            (REPO / "leaderboard/model/leaderboard.yaml").read_text("utf-8")
        )
        board = self.built[0]
        board["id"] = "yaib_length_of_stay"
        board["models"][1]["id"] = "sequence_length"
        interval = {"lower": 2.0, "upper": 4.0, "alpha": 0.05}
        seeds = {"42": {"bootstrap_ci": {"mae": interval}}}
        self.write("rnn", {"mae": _stat(3.0)}, seeds)
        self.write("sequence_length", {"mae": _stat(5.0)})
        robust = {"mae__mask_50pct": _stat(3.5), "mae__mean_drop": _stat(0.2)}
        self.write("rnn", robust, folder="missing_history")
        board = add_criteria(self.built, config, self.out)[0]
        self.assertEqual(
            board["models"][0]["results"]["t"]["criteria"],
            {
                "mae_ci": {"seeds": {"42": interval}},
                "mae_half_history": _stat(3.5),
                "mae_history_drop": _stat(0.2),
                "mae_over_baseline": {
                    "gain": 2.0,
                    "baseline": "sequence_length",
                    "compared": ["sequence_length"],
                },
            },
        )
        self.assertEqual(
            {c["id"]: c["higher_is_better"] for c in board["criteria"]},
            {
                "mae_ci": False,
                "mae_half_history": False,
                "mae_history_drop": False,
                "mae_over_baseline": True,
            },
        )

    def test_robustness_paths_are_keys_of_the_missing_history_benchmark(self):
        config = yaml.safe_load(
            (REPO / "leaderboard/model/leaderboard.yaml").read_text("utf-8")
        )
        scores = {"roc_auc": 0.8, "mae": 3.0}
        report = _build_missing_history_report(scores, {0.5: scores}, (0.5,), ("x",))
        paths = [c["path"] for c in config["criteria"] if c["kind"] == "robustness"]
        self.assertEqual(len(paths), 4)
        for path in paths:
            self.assertIn(path, [["metrics", key] for key in report.flat_metrics()])

    def test_unreadable_result_is_null_and_logged(self):
        self.write("rnn", {"ECE": _stat(0.1)})
        path = self.out / "missing_history/t/rnn/result.json"
        path.parent.mkdir(parents=True)
        for text in ('{"version": "v1", "metr', "[]"):
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertLogs(
                "pyhealth.benchmarks.leaderboard_criteria", "WARNING"
            ):
                values = self.values()
                self.assertIsNone(values["half"])
                self.assertEqual(values["ece"], _stat(0.1))

    def test_absent_stale_or_non_finite_is_null(self):
        nothing = dict.fromkeys(c["id"] for c in CRITERIA)
        self.assertEqual(self.values(), nothing)
        self.write("len", {"roc_auc": _stat(0.7)}, version="v0")
        self.write("rnn", {"roc_auc": _stat(0.8), "ECE": _stat(float("nan"))})
        self.assertEqual(self.values(), nothing)
        board = add_criteria(self.built, self.config, None)[0]
        self.assertEqual(board["models"][0]["results"]["t"]["criteria"], nothing)

    def test_never_copies_text_or_subtrees(self):
        self.write("rnn", {"ECE": _stat(0.1)}, {"42": {"metrics": {}}})
        for path in (["metadata", "error"], ["metadata", "seeds"], ["metadata"]):
            self.config["criteria"][1]["path"] = path
            self.assertIsNone(self.values()["ece"])

    def test_missing_model_stays_null_and_input_is_untouched(self):
        self.built[0]["models"][0]["results"]["t"] = None
        before = copy.deepcopy(self.built)
        board = add_criteria(self.built, self.config, self.out)[0]
        self.assertIsNone(board["models"][0]["results"]["t"])
        self.assertEqual(self.built, before)

    def test_committed_leaderboard_matches_its_config(self):
        folder = REPO / "leaderboard/model"
        text = (folder / "leaderboard.json").read_text("utf-8")
        config = yaml.safe_load((folder / "leaderboard.yaml").read_text("utf-8"))
        check_criteria(config)
        committed = json.loads(text)
        self.assertEqual(json.dumps(committed, indent=2) + "\n", text)
        plain = copy.deepcopy(committed)
        for board in plain:
            board.pop("criteria", None)
            for model in board["models"]:
                for cell in model["results"].values():
                    (cell or {}).pop("criteria", None)
        bare = {"leaderboards": [{"id": b["id"]} for b in plain]}
        self.assertEqual(add_criteria(plain, bare, self.out), plain)
        # The same columns as declared, whatever values a real run has filled in.
        expected = add_criteria(plain, config, None)
        for board, want in zip(committed, expected, strict=True):
            self.assertEqual(board.get("criteria"), want.get("criteria"))
            for model, row in zip(board["models"], want["models"], strict=True):
                for task, cell in row["results"].items():
                    if cell is not None:
                        got = model["results"][task]["criteria"]
                        self.assertEqual(list(got), list(cell["criteria"]))

    def test_run_writes_the_criteria_columns(self):
        spec = importlib.util.spec_from_file_location(
            "_leaderboard_run", REPO / "leaderboard/model/run.py"
        )
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        task = {"id": "yaib_mimic4_mortality"}
        version = yaml.safe_load(
            (REPO / "leaderboard/model/yaib_mimic4_mortality.yaml").read_text("utf-8")
        )["models"][0]["version"]
        for folder, metrics in (
            (".", {"roc_auc": _stat(0.8), "ECE": _stat(0.05)}),
            ("missing_history", {"roc_auc__mask_50pct": _stat(0.6)}),
        ):
            path = self.out / folder / task["id"] / "rnn_gru" / "result.json"
            path.parent.mkdir(parents=True)
            data = {"version": version, "metrics": metrics, "metadata": {}}
            path.write_text(json.dumps(data), encoding="utf-8")
        env = self.out / "env.yaml"
        paths = {"output_dir": str(self.out)}
        env.write_text(yaml.safe_dump({"paths": paths}), encoding="utf-8")
        run.LEADERBOARD_JSON = self.out / "leaderboard.json"
        with (
            mock.patch.object(ModelBenchmark, "run", return_value={}),
            mock.patch.object(sys, "argv", ["run.py", "--env", str(env)]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(run.main(), 0)
        boards = json.loads(run.LEADERBOARD_JSON.read_text("utf-8"))
        board = next(b for b in boards if b["id"] == "yaib_mortality")
        rows = {m["id"]: m["results"][task["id"]] for m in board["models"]}
        values = rows["rnn_gru"]["criteria"]
        filled = {name: value for name, value in values.items() if value is not None}
        self.assertEqual(
            filled, {"ece": _stat(0.05), "roc_auc_half_history": _stat(0.6)}
        )
        self.assertIsNone(rows["rnn_lstm"])

    def test_invalid_criteria_are_rejected(self):
        for index, change in (
            (0, {"path": ["metrics", "roc_auc"]}),
            (1, {"path": ["metrics", "*"]}),
            (1, {"path": "metrics"}),
            (1, {"kind": "other"}),
            (1, {"source": "nowhere"}),
            (1, {"id": "ci"}),
            (1, {"baselines": ["len"]}),
            (4, {"baselines": []}),
            (4, {"baselines": [None]}),
        ):
            config = copy.deepcopy(self.config)
            config["criteria"][index].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_criteria(config)
        config = copy.deepcopy(self.config)
        config["sources"]["missing"] = None
        with self.assertRaises(ValueError):
            check_criteria(config)
        config = copy.deepcopy(self.config)
        config["criteria"][1]["higher_is_better"] = "no"
        with self.assertRaises(TypeError):
            check_criteria(config)
        del self.config["criteria"][1]["label"]
        with self.assertRaises(ValueError):
            check_criteria(self.config)


if __name__ == "__main__":
    unittest.main()
