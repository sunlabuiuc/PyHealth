"""Tests the RQ4 criteria of the model leaderboards on synthetic result.json files."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from pyhealth.benchmarks.leaderboard_criteria import add_criteria, check_criteria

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


# The "ci" and "calibration" paths mirror the open PR for BTY-96 (#1883); the
# "fairness" one is a stand-in until the BTY-99 results have a format.
CRITERIA = [
    _criterion("ci", "ci", ["metadata", "seeds", "*", "bootstrap_ci", "roc_auc"]),
    _criterion("ece", "calibration", ["metrics", "ECE"], higher=False),
    _criterion("sex_gap", "fairness", ["metrics", "sex_gap"], higher=False),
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
            {"roc_auc": _stat(0.8), "ECE": _stat(0.05), "sex_gap": _stat(0.1)},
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
                "sex_gap": _stat(0.1),
                "half": _stat(0.6),
                "gain": {"gain": 0.1, "baseline": "len"},
            },
        )
        self.assertEqual(self.values("len")["gain"], {"gain": 0.0, "baseline": "len"})

    def test_gain_is_positive_when_better_for_errors_too(self):
        self.config["criteria"][-1].update(path=["metrics", "mae"])
        self.config["criteria"][-1]["higher_is_better"] = False
        self.write("rnn", {"mae": _stat(3.0)})
        self.write("len", {"mae": _stat(4.0)})
        self.write("demo", {"mae": _stat(5.0)})
        self.assertEqual(self.values()["gain"], {"gain": 1.0, "baseline": "len"})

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

    def test_committed_leaderboard_is_byte_identical_without_criteria(self):
        text = (REPO / "leaderboard/model/leaderboard.json").read_text("utf-8")
        built = json.loads(text)
        config = {"leaderboards": [{"id": b["id"]} for b in built]}
        after = json.dumps(add_criteria(built, config, self.out), indent=2) + "\n"
        self.assertEqual(after, text)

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
        ):
            config = copy.deepcopy(self.config)
            config["criteria"][index].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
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
