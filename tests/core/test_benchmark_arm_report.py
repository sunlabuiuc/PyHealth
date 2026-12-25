# Author: Derek Jiu
# Description: Unit tests for the RQ1 table, figure and saved predictions (BTY-79).

import contextlib
import csv
import io
import itertools
import json
import re
import runpy
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib.figure import Figure
from matplotlib.text import Text

from pyhealth.autoimprove import ModelSpec, Param, SearchSpace
from pyhealth.benchmarks import (
    LabelEfficiencyBenchmark,
    ModelBenchmark,
    autoimprove_model_entry,
    build_arm_report,
    load_arms,
)
from pyhealth.benchmarks.arm_report import _with_interval
from pyhealth.benchmarks.model import summarize
from pyhealth.datasets import BaseDataset, PatientSplit
from pyhealth.tasks import BaseTask

FOUNDATION, SPECIALIZED, FEATURES = "foundation", "specialized", "feature_engineered"
ARMS = {
    "fm": FOUNDATION,
    "fm_b": FOUNDATION,
    "fm_c": FOUNDATION,
    "sp": SPECIALIZED,
    "sp_b": SPECIALIZED,
    "fe": FEATURES,
    "fe_b": FEATURES,
}
SEEDS = (42, 1337, 2024)
METRICS = ("roc_auc", "pr_auc")

# Most gaps below are either very large or zero, so the fewest allowed are enough.
N_BOOT = 40

MAIN_COLUMNS = [
    *("dataset", "task", "arm", "model", "chosen_by", "n_seeds"),
    *("roc_auc", "roc_auc_lower", "roc_auc_upper", "roc_auc_winner"),
    *("pr_auc", "pr_auc_lower", "pr_auc_upper", "pr_auc_winner"),
    "ece",
]
COMPARISON_COLUMNS = [
    *("dataset", "task", "training_fraction", "training_samples", "metric"),
    *("arm_a", "model_a", "chosen_by_a", "arm_b", "model_b", "chosen_by_b"),
    *("seed", "difference", "lower", "upper", "result"),
]

NO_PREDICTIONS = "not tested: fm: no saved predictions"
MISMATCH = "not tested: fm: saved predictions don't match result.json"
OTHER_SEEDS = "not tested: different seeds"
FEW_SEEDS = "not tested: fewer than 3 seeds"
OTHER_PATIENTS = "not tested: different test samples"
FEW_PATIENTS = (
    "not tested: a test part has fewer than 20 patients with or without the outcome"
)
DAMAGED = "not tested: fm: damaged predictions"
ONLY_POOLED = (
    "not marked: the interval excludes 0, but not every seed's does on the same side"
)
NO_DIFFERENCE = "no clear difference"
FOUNDATION_WINS = "foundation wins in every seed"

# A ranking lists (patients with, patients without the outcome), from the highest score
# to the lowest. Patients in the same group share one score. A pair of arms is only
# tested if every test part has 20 patients with and 20 without the outcome.
Ranking = list[tuple[int, int]]
PERFECT: Ranking = [(20, 0), (0, 20)]  # AUROC 1
CHANCE: Ranking = [(0, 10), (20, 0), (0, 10)]  # AUROC 0.5
REVERSED: Ranking = [(0, 20), (20, 0)]  # AUROC 0


@dataclass(frozen=True)
class Part:
    """One seed's test or validation part, one entry per sample."""

    patients: list[str]
    y_true: np.ndarray
    y_prob: np.ndarray


Parts = dict[int, Part]


def auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Share of (with, without) pairs in the right order; a tie counts as half."""
    pos, neg = y_prob[y_true == 1], y_prob[y_true == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(np.mean((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)))


def average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Precision at each distinct score, weighted by the recall gained there."""
    pos = y_prob[y_true == 1]
    if not len(pos):
        return 0.0  # as in PyHealth's metrics
    return float(
        sum(
            np.mean(pos == score) * np.mean(y_true[y_prob >= score])
            for score in np.unique(y_prob)
        )
    )


METRIC_FNS = {"roc_auc": auroc, "pr_auc": average_precision}


def ranked(ranking: Ranking, prefix: str = "PT") -> Part:
    """A part with one sample per patient: first those with the outcome."""
    scores = 1 - np.arange(1, len(ranking) + 1) / (len(ranking) + 1)
    with_outcome = np.repeat(scores, [n for n, _ in ranking])
    without = np.repeat(scores, [n for _, n in ranking])
    y_true = np.repeat([1, 0], [len(with_outcome), len(without)])
    patients = [f"{prefix}-{i:03d}" for i in range(len(y_true))]
    return Part(patients, y_true, np.concatenate([with_outcome, without]))


def parts(*rankings: Ranking, seeds: Sequence[int] = SEEDS) -> Parts:
    """One part per seed, from one ranking per seed or one for all seeds."""
    if len(rankings) == 1:
        rankings *= len(seeds)
    return {
        seed: ranked(ranking, f"PT{seed}")
        for seed, ranking in zip(seeds, rankings, strict=True)
    }


def write_run(
    folder: Path,
    test: Parts,
    val: Parts | None = None,
    saved: bool = True,
    version: str = "v1",
    ece: float = 0.05,
    fraction: float | None = None,
    n_train_samples: dict[int, int] | None = None,
) -> None:
    """Writes one model's folder as the benchmarks do, with ``saved`` predictions.

    ``ece`` is the mean of three seeds, which differ by 0.01.
    """
    runs, seeds = [], {}
    for i, (seed, part) in enumerate(test.items()):
        metrics = {m: fn(part.y_true, part.y_prob) for m, fn in METRIC_FNS.items()}
        runs.append(metrics | {"ECE": ece + (i - 1) / 100})
        entry: dict[str, Any] = {
            "metrics": {k: v if np.isfinite(v) else None for k, v in runs[-1].items()}
        }
        if n_train_samples is not None:
            entry["n_train_samples"] = n_train_samples[seed]
        seeds[str(seed)] = entry
        if saved:
            arrays = {}
            for name, source in (("test", test), ("val", val)):
                if source is not None and seed in source:
                    arrays[f"{name}_patient_ids"] = np.array(source[seed].patients)
                    arrays[f"{name}_y_true"] = source[seed].y_true
                    arrays[f"{name}_y_prob"] = source[seed].y_prob
            (folder / f"seed{seed}").mkdir(parents=True)
            np.savez(folder / f"seed{seed}" / "predictions.npz", **arrays)
    metadata: dict[str, Any] = {"seeds": seeds}
    if fraction is not None:
        metadata["fraction"] = fraction
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(
        json.dumps(
            {"version": version, "metrics": summarize(runs), "metadata": metadata}
        ),
        encoding="utf-8",
    )


@contextlib.contextmanager
def edit_json(path: Path) -> Iterator[dict[str, Any]]:
    """Gives a JSON file's content and writes back what the block changed."""
    data = json.loads(path.read_text(encoding="utf-8"))
    yield data
    path.write_text(json.dumps(data), encoding="utf-8")


def set_value(path: Path, *keys: str | int, value: Any) -> None:
    """Changes one value inside a JSON file."""
    with edit_json(path) as data:
        for key in keys[:-1]:
            data = data[key]
        data[keys[-1]] = value


def strict_json(path: Path) -> dict[str, Any]:
    """Reads JSON and rejects NaN and Infinity."""

    def reject(constant: str) -> None:
        raise ValueError(f"{path} contains {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


class Workspace:
    """A results folder, and a reader for the report built from it."""

    def __init__(self, root: Path) -> None:
        self.results, self.output = root / "dev", root / "output"
        self.task = self.results / "demo" / "mortality"

    def add(self, model: str, test: Parts, folder: str = "", **options: Any) -> None:
        """Writes one model's results to the task, or to a folder inside it."""
        write_run(self.task / folder / model, test, **options)

    def add_fraction(
        self, model: str, test: Parts, fraction: float, n: int, saved: bool = True
    ) -> None:
        """Writes label-efficiency results; n is the mean number of samples."""
        samples = dict(zip(SEEDS, (n - 2, n - 1, n + 3), strict=True))
        tag = f"fraction_{fraction * 100:g}pct"
        options = {"fraction": fraction, "n_train_samples": samples}
        self.add(model, test, tag, saved=saved, **options)

    def build(self, n_boot: int = N_BOOT) -> dict[str, Path]:
        return build_arm_report(str(self.results), self.output, ARMS, n_boot)

    @property
    def markdown(self) -> str:
        return (self.output / "main_table.md").read_text(encoding="utf-8")

    def rows(self, name: str) -> list[dict[str, str]]:
        with open(self.output / name, newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def row(self, arm: str) -> dict[str, str]:
        """An arm's row of the main table."""
        [row] = [row for row in self.rows("main_table.csv") if row["arm"] == arm]
        return row

    def winners(self, metric: str) -> list[str]:
        """The arms marked as the winner in the main table."""
        rows = self.rows("main_table.csv")
        return [row["arm"] for row in rows if row[f"{metric}_winner"] == "yes"]

    def comparison(
        self, arm_a: str, arm_b: str, metric: str = "roc_auc", seed: str = "all"
    ) -> dict[str, str]:
        """A pair's row of comparisons.csv."""
        wanted = (arm_a, arm_b, metric, seed)
        [row] = [
            row
            for row in self.rows("comparisons.csv")
            if (row["arm_a"], row["arm_b"], row["metric"], row["seed"]) == wanted
        ]
        return row

    def comparisons(self) -> dict[str, Any]:
        return strict_json(self.task / "comparisons.json")

    def pair(self, arm_a: str, arm_b: str, metric: str = "roc_auc") -> dict[str, Any]:
        """A pair's entry in comparisons.json."""
        [pair] = [
            pair
            for pair in self.comparisons()["pairs"]
            if pair["arms"] == [arm_a, arm_b] and pair["metric"] == metric
        ]
        return pair


def new_workspace(add_cleanup: Callable[..., Any]) -> Workspace:
    folder = tempfile.TemporaryDirectory()
    add_cleanup(folder.cleanup)
    return Workspace(Path(folder.name))


class ReportCase(unittest.TestCase):
    """Gives every test its own workspace, and checks shared by the tests below."""

    space: Workspace

    def setUp(self) -> None:
        # Classes that build one report for all their tests already have one.
        if not hasattr(type(self), "space"):
            self.start()

    def start(self, saved: bool = True, **models: Ranking | Parts) -> None:
        """A new workspace with results of these models.

        A single ranking is used for every seed.
        """
        self.space = new_workspace(self.addCleanup)
        for model, test in models.items():
            test = test if isinstance(test, dict) else parts(test)
            self.space.add(model, test, saved=saved)

    def build(self, **models: Ranking | Parts) -> None:
        """Builds the report from the saved predictions of these models."""
        self.start(**models)
        self.space.build()

    def assert_result(
        self,
        result: str,
        arm_a: str = FOUNDATION,
        arm_b: str = SPECIALIZED,
        metrics: Sequence[str] = METRICS,
    ) -> None:
        """The pair has this result in comparisons.json and in comparisons.csv."""
        winner = result.split()[0] if "wins" in result else None
        for metric in metrics:
            pair = self.space.pair(arm_a, arm_b, metric)
            found = (pair["result"], pair["winner"])
            self.assertEqual(found, (result, winner), (arm_a, arm_b, metric))
            row = self.space.comparison(arm_a, arm_b, metric)
            self.assertEqual(row["result"], result)

    def assert_no_winner(self) -> None:
        for metric in METRICS:
            self.assertEqual(self.space.winners(metric), [])
        self.assertNotIn("**", self.space.markdown)

    def assert_listed(self, *patterns: str) -> None:
        """One line under "Not used or missing" matches every pattern."""
        _, heading, listed = self.space.markdown.rpartition("Not used or missing")
        self.assertTrue(heading, "main_table.md has no list of gaps")
        found = any(
            all(re.search(pattern, line, re.IGNORECASE) for pattern in patterns)
            for line in listed.splitlines()
        )
        self.assertTrue(found, f"no line with {patterns} in:\n{listed}")


class TestLoadArms(unittest.TestCase):
    def load(self, text: str) -> dict[str, str]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "arms.yaml"
            path.write_text(text, encoding="utf-8", errors="surrogateescape")
            return load_arms(path)

    def test_bad_files_are_errors(self) -> None:
        bad_files = {
            "unknown arm": "foundation: [clmbr]\nclassical: [rnn]\n",
            "text instead of a list": "foundation: clmbr\n",
            "number in a list": "foundation: [clmbr, 7]\n",
            "model twice in one arm": "foundation: [clmbr, clmbr]\n",
            "model in two arms": "foundation: [rnn]\nspecialized: [rnn]\n",
            "two folders instead of one": "foundation: [org/clmbr]\n",
            "no arms at the top level": "[clmbr, rnn]\n",
            "empty file": "",
            "no models": "foundation: []\n",
            "not YAML": "foundation: [clmbr\n",
            "not UTF-8": "foundation: [\udcff]\n",
        }
        for name, text in bad_files.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "arms.yaml"):
                self.load(text)


class TestHandWorkedExample(ReportCase):
    """Three arms with one model each, every number worked out by hand.

    Every test part has 20 patients with and 20 without the outcome, so 400 pairs.
    AUROC = correctly ordered pairs / 400, a tie counts as half.
    Average precision = sum over the score groups of (recall gained x precision).

    foundation, a different ranking in each seed:
      42:   20 with | 20 without
            AUROC 1, AP 1
      1337: 15 with | 5 without | 5 with | 15 without
            AUROC (15 x 20 + 5 x 15) / 400 = 0.9375
            AP    15/20 x 1 + 5/20 x 20/25 = 0.95
      2024: 10 with | 5 without | 10 with | 15 without
            AUROC (10 x 20 + 10 x 15) / 400 = 0.875
            AP    10/20 x 1 + 10/20 x 20/25 = 0.9
      Mean: AUROC 0.9375, AP 0.95

    specialized, the same in every seed:
      10 without | 20 with | 10 without
            AUROC (20 x 10) / 400 = 0.5
            AP    1 x 20/30 = 2/3

    feature_engineered, the same in every seed:
      5 with and 10 without | 15 with and 10 without
            AUROC (5 x (10/2 + 10) + 15 x 10/2) / 400 = 0.375
            AP    5/20 x 5/15 + 15/20 x 20/40 = 11/24
    """

    MEANS: ClassVar = {
        FOUNDATION: {"roc_auc": 0.9375, "pr_auc": 0.95},
        SPECIALIZED: {"roc_auc": 0.5, "pr_auc": 2 / 3},
        FEATURES: {"roc_auc": 0.375, "pr_auc": 11 / 24},
    }
    # The three seeds' differences, then the pooled one.
    DIFFERENCES: ClassVar = {
        (FOUNDATION, SPECIALIZED, "roc_auc"): (0.5, 0.4375, 0.375, 0.4375),
        (FOUNDATION, SPECIALIZED, "pr_auc"): (1 / 3, 17 / 60, 7 / 30, 17 / 60),
        (FOUNDATION, FEATURES, "roc_auc"): (0.625, 0.5625, 0.5, 0.5625),
        (FOUNDATION, FEATURES, "pr_auc"): (13 / 24, 59 / 120, 53 / 120, 59 / 120),
        (SPECIALIZED, FEATURES, "roc_auc"): (0.125, 0.125, 0.125, 0.125),
        (SPECIALIZED, FEATURES, "pr_auc"): (5 / 24, 5 / 24, 5 / 24, 5 / 24),
    }
    # The AUROC difference of 0.125 is clear in the stacked parts only.
    RESULTS: ClassVar = {
        (FOUNDATION, SPECIALIZED, "roc_auc"): FOUNDATION_WINS,
        (FOUNDATION, SPECIALIZED, "pr_auc"): FOUNDATION_WINS,
        (FOUNDATION, FEATURES, "roc_auc"): FOUNDATION_WINS,
        (FOUNDATION, FEATURES, "pr_auc"): FOUNDATION_WINS,
        (SPECIALIZED, FEATURES, "roc_auc"): ONLY_POOLED,
        (SPECIALIZED, FEATURES, "pr_auc"): "specialized wins in every seed",
    }
    MODELS: ClassVar = {FOUNDATION: "fm", SPECIALIZED: "sp", FEATURES: "fe"}
    ECE: ClassVar = {FOUNDATION: 0.2, SPECIALIZED: 0.1, FEATURES: 0.05}

    @classmethod
    def setUpClass(cls) -> None:
        cls.space = new_workspace(cls.addClassCleanup)
        foundation = parts(
            PERFECT,
            [(15, 0), (0, 5), (5, 0), (0, 15)],
            [(10, 0), (0, 5), (10, 0), (0, 15)],
        )
        cls.space.add("fm", foundation, ece=cls.ECE[FOUNDATION])
        cls.space.add("sp", parts(CHANCE), ece=cls.ECE[SPECIALIZED])
        cls.space.add("fe", parts([(5, 10), (15, 10)]), ece=cls.ECE[FEATURES])
        cls.paths = cls.space.build(n_boot=50)

    def test_main_table_csv(self) -> None:
        names = ("main_table.csv", "main_table.md", "comparisons.csv")
        self.assertEqual(self.paths, {name: self.space.output / name for name in names})
        best = self.space.comparisons()["best"]
        expected = []
        for arm, model in self.MODELS.items():
            row = ["demo", "mortality", arm, model, "only usable model", "3"]
            for metric in METRICS:
                interval, mean = best[arm][metric], self.MEANS[arm][metric]
                self.assertAlmostEqual(interval["estimate"], mean, 9)
                self.assertLessEqual(interval["lower"], mean)
                self.assertGreaterEqual(interval["upper"], mean)
                row += map(
                    "{:.6f}".format, (mean, interval["lower"], interval["upper"])
                )
                # Only the arm that beats both others is marked.
                row.append("yes" if arm == FOUNDATION else "")
            expected.append([*row, f"{self.ECE[arm]:.6f}"])
        rows = self.space.rows("main_table.csv")
        self.assertEqual(list(rows[0]), MAIN_COLUMNS)
        self.assertEqual([list(row.values()) for row in rows], expected)

    def test_markdown_tables(self) -> None:
        def shown(interval: dict[str, float]) -> str:
            return "{estimate:.3f} ({lower:.3f} to {upper:.3f})".format(**interval)

        data = self.space.comparisons()
        header = "| Dataset | Task | Arm | Best model | Chosen by "
        expected = [header + "| AUROC (95% CI) | AUPRC (95% CI) | ECE |"]
        for arm, name in (
            (FOUNDATION, "Foundation"),
            (SPECIALIZED, "Specialized"),
            (FEATURES, "Feature-engineered"),
        ):
            auroc, auprc = (shown(data["best"][arm][metric]) for metric in METRICS)
            if arm == FOUNDATION:
                auroc, auprc = f"**{auroc}** (winner)", f"**{auprc}** (winner)"
            expected.append(
                f"| demo | mortality | {name} | {self.MODELS[arm]} | only usable model "
                f"| {auroc} | {auprc} | {self.ECE[arm]:.3f} |"
            )
        expected.append(
            "| Dataset | Task | Metric | Models | Difference (95% CI) | Result |"
        )
        for metric, name in (("roc_auc", "AUROC"), ("pr_auc", "AUPRC")):
            for a, b in itertools.combinations(self.MODELS, 2):
                difference = shown(self.space.pair(a, b, metric)["difference"])
                expected.append(
                    f"| demo | mortality | {name} | {self.MODELS[a]} minus "
                    f"{self.MODELS[b]} | {difference} | {self.RESULTS[a, b, metric]} |"
                )
        lines = self.space.markdown.splitlines()
        found = [line for line in lines if line.startswith("| D") or "demo |" in line]
        self.assertEqual(found, expected)

    def test_differences_and_results_of_the_pairs(self) -> None:
        rows = self.space.rows("comparisons.csv")
        self.assertEqual(list(rows[0]), COMPARISON_COLUMNS)
        # 3 pairs x 2 metrics x (3 seeds + the pooled row)
        self.assertEqual(len(rows), 24)
        seeds = [*map(str, SEEDS), "all"]
        for (a, b, metric), differences in self.DIFFERENCES.items():
            result = self.RESULTS[a, b, metric]
            self.assert_result(result, a, b, [metric])
            pair = self.space.pair(a, b, metric)
            intervals = {**pair["seeds"], "all": pair["difference"]}
            self.assertEqual(list(intervals), seeds)
            models = [
                a,
                self.MODELS[a],
                "only usable model",
                b,
                self.MODELS[b],
                "only usable model",
            ]
            for seed, value in zip(seeds, differences, strict=True):
                interval = intervals[seed]
                self.assertAlmostEqual(interval["estimate"], value, 9)
                numbers = (value, interval["lower"], interval["upper"])
                expected = ["demo", "mortality", "", "", metric, *models, seed]
                expected += map("{:.6f}".format, numbers)
                expected.append(result if seed == "all" else "")
                row = self.space.comparison(a, b, metric, seed)
                self.assertEqual(list(row.values()), expected)

    def test_comparisons_json_fields(self) -> None:
        data = self.space.comparisons()
        fields = {"n_boot", "best", "test_parts", "pairs", "digest"}
        self.assertEqual(set(data), {*fields, "predictions", "unusable"})
        self.assertEqual(data["n_boot"], 50)
        # One field more could reveal a small group that the counts below hide.
        self.assertEqual(json.dumps(data).count('":'), 175)
        counts = {"patients": 40, "with_outcome": 20}
        self.assertEqual(data["test_parts"], {str(seed): counts for seed in SEEDS})

    def test_no_output_names_a_patient(self) -> None:
        texts = [path.read_text(encoding="utf-8") for path in self.paths.values()]
        texts.append((self.space.task / "comparisons.json").read_text("utf-8"))
        patients = [p for part in parts(PERFECT).values() for p in part.patients]
        for text, patient in itertools.product(texts, patients):
            self.assertNotIn(patient, text)

    def test_published_folder_gives_the_same_tables(self) -> None:
        published = new_workspace(self.addCleanup)
        shutil.copytree(
            self.space.results,
            published.results,
            ignore=shutil.ignore_patterns("seed*"),
        )
        published.build(n_boot=60)
        for name, path in self.paths.items():
            self.assertEqual((published.output / name).read_bytes(), path.read_bytes())

    def test_notes(self) -> None:
        # 3 pairs x 2 metrics
        self.assertRegex(self.space.markdown, r"\b6 paired comparisons")
        self.assertIn("50 resamples", self.space.markdown)
        self.assertIn("not corrected for multiple testing", self.space.markdown)
        self.assertIn("ECE: lower is better", self.space.markdown)
        # Every arm has one model, so none was chosen on test results.
        self.assertNotIn("optimistic", self.space.markdown)
        self.assertNotIn("not the same samples for every arm", self.space.markdown)
        for seed in SEEDS:
            line = f"- demo/mortality, seed {seed}: 40, with the outcome: 20"
            self.assertIn(line, self.space.markdown.splitlines())


class TestWinner(ReportCase):
    def test_an_interval_that_touches_zero_is_no_win(self) -> None:
        # One swapped pair of patients: many resamples show no difference.
        self.build(fm=PERFECT, sp=[(19, 0), (0, 1), (1, 0), (0, 19)])
        pair = self.space.pair(FOUNDATION, SPECIALIZED)
        self.assertEqual({entry["lower"] for entry in pair["seeds"].values()}, {0})
        self.assert_result(NO_DIFFERENCE)

    def test_seeds_that_are_clear_on_different_sides_give_no_winner(self) -> None:
        self.build(
            fm=parts(PERFECT, PERFECT, CHANCE), sp=parts(CHANCE, CHANCE, PERFECT)
        )
        pair = self.space.pair(FOUNDATION, SPECIALIZED)
        self.assertIsNone(pair["winner"])
        self.assertGreater(pair["seeds"]["42"]["lower"], 0)
        self.assertLess(pair["seeds"]["2024"]["upper"], 0)

    def test_a_win_in_two_of_three_seeds_is_not_enough(self) -> None:
        for tied in range(3):
            with self.subTest(tied=SEEDS[tied]):
                rankings = [PERFECT] * 3
                rankings[tied] = CHANCE
                self.build(fm=parts(*rankings), sp=CHANCE)
                self.assert_result(ONLY_POOLED)
                pair = self.space.pair(FOUNDATION, SPECIALIZED)
                self.assertGreater(pair["difference"]["lower"], 0)
        self.build(fm=CHANCE, sp=parts(PERFECT, PERFECT, CHANCE))
        self.assert_result(ONLY_POOLED)
        self.assertIn("| AUROC | fm minus sp | -0.333 (-", self.space.markdown)

    def test_each_metric_has_its_own_winner(self) -> None:
        self.start(fm=PERFECT, sp=CHANCE, fe=CHANCE)
        with edit_json(self.space.task / "sp" / "result.json") as result:
            del result["metadata"]["seeds"]["42"]["metrics"]["pr_auc"]
        self.space.build()
        self.assertEqual(self.space.winners("roc_auc"), [FOUNDATION])
        self.assertEqual(self.space.winners("pr_auc"), [])
        self.assertEqual(self.space.markdown.count("(winner)"), 1)
        self.assertEqual(self.space.row(SPECIALIZED)["pr_auc_lower"], "")
        for arms in ((FOUNDATION, SPECIALIZED), (SPECIALIZED, FEATURES)):
            result = "not tested: result.json has no pr_auc"
            self.assert_result(result, *arms, metrics=["pr_auc"])

    def test_a_perfect_score_with_a_rounding_error_can_win(self) -> None:
        self.start(fm=PERFECT, sp=CHANCE, fe=CHANCE)
        with edit_json(self.space.task / "fm" / "result.json") as result:
            for entry in result["metadata"]["seeds"].values():
                entry["metrics"]["pr_auc"] = (
                    1.0000000000000002  # scikit-learn does this
                )
        self.space.build()
        self.assertEqual(self.space.winners("pr_auc"), [FOUNDATION])

    def test_a_missing_arm_leaves_the_others_unmarked(self) -> None:
        self.build(fm=PERFECT, sp=CHANCE)
        self.assert_no_winner()
        self.assert_result(FOUNDATION_WINS)
        arms = {tuple(pair["arms"]) for pair in self.space.comparisons()["pairs"]}
        self.assertEqual(arms, {(FOUNDATION, SPECIALIZED)})

    def test_a_model_chosen_on_test_results_cannot_win(self) -> None:
        # No validation predictions, so the choice between fm and fm_b used the test.
        self.build(fm=PERFECT, fm_b=CHANCE, sp=CHANCE, sp_b=CHANCE, fe=CHANCE)
        self.assert_no_winner()
        self.assert_result(
            "not marked: the foundation model was chosen on test results"
        )
        self.assertEqual(self.space.row(FOUNDATION)["chosen_by"], "test")
        self.assertIn("optimistic", self.space.markdown)
        # The candidate that wasn't chosen is named too.
        self.assertIn("| test, from fm, fm_b |", self.space.markdown)
        self.assertIn("6 paired comparisons were tested", self.space.markdown)
        # The second arm of a pair can't win either.
        self.build(sp=CHANCE, fe=PERFECT, fe_b=CHANCE)
        result = "not marked: the feature_engineered model was chosen on test results"
        self.assert_result(result, SPECIALIZED, FEATURES)

    def test_a_model_chosen_on_test_results_can_lose(self) -> None:
        self.build(sp=PERFECT, fe=CHANCE, fe_b=REVERSED)
        self.assert_result("specialized wins in every seed", SPECIALIZED, FEATURES)
        self.assertIn("optimistic", self.space.markdown)
        text = " ".join(self.space.markdown.split())
        self.assertIn("no usable validation predictions for the same seeds", text)
        self.build(fm=CHANCE, fm_b=CHANCE, sp=CHANCE)
        self.assert_result(NO_DIFFERENCE)


class TestNotTested(ReportCase):
    """Reasons not to test a pair, each time with a large gap."""

    def test_no_predictions_at_all(self) -> None:
        first = parts(PERFECT, PERFECT, CHANCE)
        self.start(saved=False, fm=first, fm_b=CHANCE, sp=REVERSED, fe=REVERSED)
        keys = ("metadata", "seeds", "42", "metrics", "roc_auc")
        set_value(self.space.task / "fe" / "result.json", *keys, value=0.0003)
        self.space.build()
        self.assert_no_winner()
        self.assertFalse((self.space.task / "comparisons.json").exists())
        for metric, difference in (("roc_auc", "0.833333"), ("pr_auc", "0.388889")):
            row = self.space.comparison(FOUNDATION, SPECIALIZED, metric)
            self.assertEqual(row["result"], NO_PREDICTIONS)
            self.assertEqual((row["difference"], row["lower"]), (difference, ""))
        self.assertNotRegex(self.space.markdown, r"-0\.000\b")
        self.assertIn("(no interval) | not tested", self.space.markdown)
        self.assertEqual(self.space.row(FOUNDATION)["roc_auc_lower"], "")
        self.assertEqual(self.space.row(FOUNDATION)["chosen_by"], "test")
        self.assertIn("optimistic", self.space.markdown)
        text = " ".join(self.space.markdown.split())
        self.assertIn("no intervals over all seeds and no tests: they need", text)
        for note in ("bootstrap", "not the same samples", "tend to be too narrow"):
            self.assertNotIn(note, text)

    def test_a_bound_near_0_is_not_shown_as_0(self) -> None:
        text = _with_interval(-0.0003, -0.08, -0.000021)
        self.assertEqual(text, "-0.0003 (-0.080 to -2e-05)")

    def test_no_mean_difference_if_the_seeds_differ(self) -> None:
        # The main table's means are over different seeds.
        others = parts(CHANCE, seeds=(42, 1337, 7))
        self.build(fm=parts(PERFECT, CHANCE, CHANCE), sp=others)
        for seed, expected in (("42", "0.500000"), ("1337", "0.000000"), ("all", "")):
            row = self.space.comparison(FOUNDATION, SPECIALIZED, seed=seed)
            self.assertEqual(row["difference"], expected)

    def test_one_arm_without_predictions(self) -> None:
        self.start(sp=PERFECT, fe=CHANCE)
        self.space.add("fm", parts(PERFECT), saved=False)
        self.space.build()
        self.assert_no_winner()
        for other in (SPECIALIZED, FEATURES):
            self.assert_result(NO_PREDICTIONS, FOUNDATION, other)
        self.assert_result("specialized wins in every seed", SPECIALIZED, FEATURES)
        self.assertIsNone(self.space.pair(FOUNDATION, SPECIALIZED)["difference"])
        # Only the last pair, for two metrics.
        self.assertRegex(self.space.markdown, r"\b2 paired comparisons")
        self.assertNotIn("not the same samples for every arm", self.space.markdown)

    def test_predictions_of_another_run(self) -> None:
        models = (("fm", FOUNDATION, "42"), ("sp", SPECIALIZED, "2024"))
        for (model, arm, seed), metric in itertools.product(models, METRICS):
            # A rounding difference is still a match.
            for change, result in (
                (0.0002, MISMATCH),
                (None, MISMATCH),  # saved as undefined
                (0.00005, FOUNDATION_WINS),
            ):
                with self.subTest(model=model, metric=metric, change=change):
                    self.start(fm=PERFECT, sp=CHANCE)
                    with edit_json(self.space.task / model / "result.json") as saved:
                        scores = saved["metadata"]["seeds"][seed]["metrics"]
                        sign = -1 if model == "fm" else 1  # fm's score is 1 already
                        scores[metric] = change and scores[metric] + sign * change
                    self.space.build()
                    self.assert_result(result.replace("fm", model))
                    lower = self.space.row(arm)[f"{metric}_lower"]
                    self.assertEqual(lower == "", result == MISMATCH)
                    if result == MISMATCH:
                        self.assert_listed("mortality", rf"\b{model}\b", "don't match")

    def test_seeds(self) -> None:
        two = (42, 1337)
        for name, seeds_a, seeds_b, reason in (
            ("another seed", SEEDS, (42, 1337, 7), OTHER_SEEDS),
            ("one seed fewer", SEEDS, two, OTHER_SEEDS),
            ("one seed more", SEEDS, (*SEEDS, 7), OTHER_SEEDS),
            ("only two seeds", two, two, FEW_SEEDS),
        ):
            with self.subTest(name):
                self.build(
                    fm=parts(PERFECT, seeds=seeds_a), sp=parts(REVERSED, seeds=seeds_b)
                )
                self.assert_result(reason)
                counted = self.space.comparisons()["test_parts"]
                self.assertEqual(counted == {}, reason == OTHER_SEEDS)
        # Two seeds are enough for an interval, but not for a winner.
        pair = self.space.pair(FOUNDATION, SPECIALIZED)
        self.assertEqual(pair["difference"]["estimate"], 1)
        self.assertEqual(set(pair["seeds"]), {"42", "1337"})
        self.assertIn("- 0 paired comparisons were tested", self.space.markdown)
        self.assertEqual(self.space.row(FOUNDATION)["roc_auc_lower"], "1.000000")

    def test_different_test_patients(self) -> None:
        same = parts(REVERSED)
        part = same[1337]
        flipped = part.y_true.copy()
        flipped[0] = 0

        def only(index: slice) -> Part:
            return Part(part.patients[index], part.y_true[index], part.y_prob[index])

        for name, other in {
            "another patient": replace(part, patients=["PT-new", *part.patients[1:]]),
            "another order": only(slice(None, None, -1)),
            "another label": replace(part, y_true=flipped),
            "one patient fewer": only(slice(1, None)),
        }.items():
            with self.subTest(name):
                self.build(fm=PERFECT, sp={**same, 1337: other})
                self.assert_result(OTHER_PATIENTS)
                self.assertEqual(self.space.comparisons()["test_parts"], {})
                self.assertIn("not the same samples for every arm", self.space.markdown)
                self.assertNotIn("PT", self.space.markdown)

    def test_models_of_one_arm_with_different_test_patients(self) -> None:
        # Which of them is the best isn't clear, so beating one says little.
        others = {seed: ranked(CHANCE, "PT-new") for seed in SEEDS}
        self.build(sp=PERFECT, fe=CHANCE, fe_b=others)
        result = "not tested: the feature_engineered models have different test samples"
        self.assert_result(result, SPECIALIZED, FEATURES)
        row = self.space.comparison(SPECIALIZED, FEATURES)
        self.assertGreater(row["lower"], "0")
        # Also if the validation part decides.
        self.start(fe=CHANCE, fe_b=others)
        self.space.add("fm", parts(PERFECT), val=parts(PERFECT))
        self.space.add("fm_b", parts(CHANCE), val=parts(CHANCE))
        self.space.add("fm_c", others, val=parts(CHANCE))
        self.space.build()
        self.assertEqual(self.space.row(FOUNDATION)["chosen_by"], "validation")
        result = "not tested: the foundation models have different test samples"
        self.assert_result(result, FOUNDATION, FEATURES)
        # Another seed more is no other patient.
        more = parts(CHANCE, seeds=(*SEEDS, 7))
        self.build(sp=PERFECT, fe=CHANCE, fe_b=more)
        self.assert_result("specialized wins in every seed", SPECIALIZED, FEATURES)

    def test_an_arm_with_a_model_without_a_usable_result(self) -> None:
        # That model may be the arm's best, so beating another one says little.
        result = "not tested: fe_b has no usable result.json"
        for name, make in {
            "failed run": lambda path: (path / "seed42").mkdir(parents=True),
            "no AUROC": lambda path: (
                path.mkdir(),
                (path / "result.json").write_text(
                    '{"version": 1, "metadata": {"seeds": {"1": {"metrics": {}}}}}'
                ),
            ),
            "file instead of a folder": lambda path: path.write_text("../fe_b"),
        }.items():
            with self.subTest(name):
                self.build(fm=PERFECT, sp=CHANCE, fe=CHANCE)
                make(self.space.task / "fe_b")
                self.space.build()
                self.assert_result(result, FOUNDATION, FEATURES)
                self.assert_result(FOUNDATION_WINS)
                self.assert_no_winner()
                self.assertNotEqual(self.space.row(FEATURES)["roc_auc_lower"], "")
                self.assert_listed("mortality/fe_b")
        with self.subTest("published without the failed model"):
            shutil.copytree(
                self.space.task,
                self.space.results / "demo" / "published",
                ignore=shutil.ignore_patterns("seed*", "fe_b"),
            )
            shutil.rmtree(self.space.task)
            self.space.build()
            text = self.space.output.joinpath("comparisons.csv").read_text()
            self.assertIn(result, text)
            self.assertNotIn("(winner)", self.space.markdown)
            self.assert_listed("published", "was kept; .* fe_b, fm/test")

    def test_too_few_patients_in_one_seed(self) -> None:
        for name, few in {
            "with the outcome": ([(19, 0), (0, 21)], [(0, 21), (19, 0)]),
            "without the outcome": ([(21, 0), (0, 19)], [(0, 19), (21, 0)]),
        }.items():
            with self.subTest(name):
                self.build(
                    fm=parts([(40, 0), (0, 40)], few[0], PERFECT),
                    sp=parts([(0, 40), (40, 0)], few[1], REVERSED),
                )
                self.assert_result(FEW_PATIENTS)
                pair = self.space.pair(FOUNDATION, SPECIALIZED)
                self.assertGreater(pair["difference"]["lower"], 0)
                self.assertGreater(pair["seeds"]["1337"]["lower"], 0)

    def test_patients_are_counted_and_not_samples(self) -> None:
        # 20 samples with the outcome, but from 10 patients.
        def two_visits(ranking: Ranking) -> Parts:
            return {
                seed: replace(
                    part,
                    patients=[part.patients[i // 2] for i in range(20)]
                    + part.patients[20:],
                )
                for seed, part in parts(ranking).items()
            }

        few: Ranking = [(20, 0), (0, 40)]
        self.build(fm=two_visits(few), sp=two_visits(few[::-1]))
        self.assert_result(FEW_PATIENTS)
        found = self.space.comparisons()["test_parts"]["42"]
        self.assertEqual(found, {"patients": 50, "with_outcome": None})

    def test_a_test_part_with_one_class(self) -> None:
        nobody: Ranking = [(0, 20)]
        self.build(
            fm=parts(PERFECT, PERFECT, nobody), sp=parts(REVERSED, REVERSED, nobody)
        )
        self.assert_result(FEW_PATIENTS)
        # Reading the file also checks that no NaN was written.
        seeds = self.space.pair(FOUNDATION, SPECIALIZED)["seeds"]
        self.assertEqual(seeds["42"]["lower"], 1)
        self.assertIsNone(seeds["2024"]["lower"])
        # PyHealth saves an AUPRC of 0 there, which isn't a score.
        row = self.space.row(FOUNDATION)
        self.assertEqual((row["roc_auc"], row["pr_auc"]), ("", ""))
        for metric in METRICS:
            self.assert_listed(f"mortality: fm has undefined {metric} in seed 2024")
        self.assertNotIn("has no roc_auc", self.space.markdown)
        # The table has no interval, so there is nothing to explain.
        self.assertIn("- There are no intervals over all seeds", self.space.markdown)

    def test_a_candidate_with_damaged_predictions(self) -> None:
        self.start(sp=PERFECT, fm=CHANCE, fm_b=REVERSED)
        (self.space.task / "fm_b" / "seed42" / "predictions.npz").write_bytes(b"")
        self.space.build()
        self.assert_result("not tested: fm_b: damaged predictions")

    def test_an_arm_with_an_unfinished_model(self) -> None:
        for seeds, problem in (
            ((42, 1337), "fm_b has fewer than 3 seeds"),
            ((42, 1337, 7), "the foundation models share fewer than 3 seeds"),
        ):
            self.start(fm=PERFECT, sp=CHANCE)
            self.space.add("fm_b", parts(REVERSED, seeds=seeds), saved=len(seeds) > 2)
            self.space.build()
            self.assert_result(f"not tested: {problem}")

    def test_a_failed_run_counts_where_it_failed(self) -> None:
        self.start(sp=PERFECT)
        self.space.add_fraction("sp", parts(PERFECT), 0.1, n=30)
        for model in ("fm", "fm_b"):  # validation chooses
            self.space.add(model, parts(CHANCE), val=parts(CHANCE))
            self.space.add_fraction(model, parts(CHANCE), 0.1, n=30)
        self.space.add_fraction("fm_c", parts(CHANCE), 0.1, n=30)
        for failed, results in (
            ("fraction_10pct/sp_b", ["specialized wins in every seed", "sp_b"]),
            ("fm_c", ["fm_c", "sp_b"]),
        ):
            (self.space.task / failed).mkdir()
            for _ in range(2):
                self.space.build()
                rows = self.space.rows("comparisons.csv")
                found = [row["result"] for row in rows if row["seed"] == "all"][::2]
                for result, expected in zip(found, results, strict=True):
                    self.assertIn(expected, result)
                (self.space.task / failed / "result.json").write_text("{}")

    def test_damaged_predictions(self) -> None:
        part = parts(PERFECT)[1337]
        arrays = {
            "test_patient_ids": np.array(part.patients),
            "test_y_true": part.y_true,
            "test_y_prob": part.y_prob,
        }
        changes = {
            "undefined": {"test_y_prob": np.where(part.y_true, np.nan, part.y_prob)},
            "infinite": {"test_y_prob": np.where(part.y_true, np.inf, part.y_prob)},
            "one probability fewer": {"test_y_prob": part.y_prob[1:]},
            "one patient id fewer": {"test_patient_ids": np.array(part.patients[1:])},
            "labels 1 and 2": {"test_y_true": part.y_true + 1},
            "objects": {"test_patient_ids": np.array(part.patients, dtype=object)},
            "no samples": {name: array[:0] for name, array in arrays.items()},
            "no test part": {"test_y_prob": None},
        }

        damages: dict[str, Callable[[Path], Any]] = {
            "empty file": lambda path: path.write_bytes(b""),
            "cut off": lambda path: path.write_bytes(path.read_bytes()[:500]),
        }
        for name, change in changes.items():
            kept = {k: v for k, v in (arrays | change).items() if v is not None}
            damages[name] = lambda path, kept=kept: np.savez(path, **kept)
        for name, damage in damages.items():
            with self.subTest(name):
                self.start(fm=PERFECT, sp=CHANCE)
                damage(self.space.task / "fm" / "seed1337" / "predictions.npz")
                for missing in ("seed42", "seed2024"):
                    shutil.rmtree(self.space.task / "fm" / missing)
                self.space.build()
                self.assert_result(DAMAGED)
                self.assert_listed("mortality", r"\bfm\b", "damaged predictions")


class TestGaps(ReportCase):
    """Everything that is missing or left out is named under the table."""

    def setUp(self) -> None:
        self.start(saved=False, fm=CHANCE, sp=CHANCE, fe=CHANCE)

    def test_complete_results_have_no_gaps(self) -> None:
        self.start(fm=CHANCE, sp=CHANCE, fe=CHANCE)
        for model in ("fm", "sp"):
            self.space.add_fraction(model, parts(CHANCE), 0.025, n=30)
            self.space.add_fraction(model, parts(CHANCE), 1.0, n=300)
        self.space.build()
        self.assertTrue(self.space.markdown.endswith("missing\n\nNothing.\n"))
        self.assertIn("10 paired comparisons were tested", self.space.markdown)
        self.assertIn("| fm minus sp | 0.000 (0.000 to 0.000) |", self.space.markdown)
        self.assertIn("| Dataset | Task | Training samples |", self.space.markdown)
        self.assertIn("| demo | mortality | 30 (2.5%) |", self.space.markdown)
        self.assertIn("| 300 (100%) | AUROC |", self.space.markdown)
        self.assertEqual(self.space.markdown.count("| mortality | Foundation |"), 1)
        self.assertEqual(len(self.space.rows("main_table.csv")), 3)

    def test_missing_arm(self) -> None:
        shutil.rmtree(self.space.task / "fe")
        self.space.build()
        self.assert_listed("mortality", "feature.engineered")
        row = self.space.row(FEATURES)
        filled = {name: value for name, value in row.items() if value}
        self.assertEqual(
            filled, {"dataset": "demo", "task": "mortality", "arm": FEATURES}
        )

    def test_task_without_main_results(self) -> None:
        main_task, self.space.task = self.space.task, self.space.task.with_name("aki")
        for model, n in (("fm", 1234567), ("sp", 1234568)):
            self.space.add_fraction(model, parts(CHANCE), 0.1, n=n)
        self.space.build()
        self.assert_listed("aki", "main")
        self.assert_listed("fm: 1234567, sp: 1234568 training samples")
        self.assertIn("40 resamples", self.space.markdown)
        tasks = {row["task"] for row in self.space.rows("main_table.csv")}
        self.assertEqual(tasks, {main_task.name})

    def test_missing_metrics(self) -> None:
        with edit_json(self.space.task / "sp" / "result.json") as result:
            for seed in ("1337", "2024"):
                metrics = result["metadata"]["seeds"][seed]["metrics"]
                del metrics["ECE"], metrics["pr_auc"]
        self.space.build()
        row = self.space.row(SPECIALIZED)
        found = (row["ece"], row["pr_auc"], row["roc_auc"])
        self.assertEqual(found, ("", "", "0.500000"))
        for metric in ("ECE", "pr_auc"):
            self.assert_listed(f"mortality: sp has no {metric} in seed 1337, 2024")

    def test_unusable_files_are_named_with_the_reason(self) -> None:
        usable = (self.space.task / "fm" / "result.json").read_bytes()
        accuracy = {"metadata": {"seeds": {"42": {"metrics": {"accuracy": 0.9}}}}}
        no_auroc = json.dumps({"version": "v1", "metrics": {}} | accuracy).encode()
        one_without = usable.replace(b'"roc_auc": 0.5', b'"auroc": 0.5', 1)
        no_samples = usable.replace(b'"metadata": {', b'"metadata": {"fraction": 0.1, ')
        percent = usable.replace(b'"roc_auc": 0.5', b'"roc_auc": 50')
        negative = usable.replace(b'"ECE": 0.', b'"ECE": -0.')
        too_large = usable.replace(b'"roc_auc": 0.5', b'"roc_auc": 1' + b"0" * 400)
        unusable = {
            "demo/mortality/cut_off": (b'{"version": ', "unreadable"),
            "demo/mortality/no_seeds": (b'{"version": "v1"}', "not a benchmark result"),
            "demo/mortality/no_auroc": (no_auroc, "no AUROC"),
            "demo/mortality/one_seed_without": (one_without, "no AUROC"),
            "demo/mortality/percent": (percent, "a score isn't between 0 and 1"),
            "demo/mortality/negative": (negative, "a score isn't between 0 and 1"),
            "demo/mortality/too_large": (too_large, "not a benchmark result"),
            "demo": (usable, "unexpected path"),
            "demo/dev/mortality/fm": (usable, "unexpected path"),
            "demo/mortality/fraction_10pct/fm": (usable, "no training fraction"),
            "demo/mortality/fraction_10pct/sp": (no_samples, "of training samples"),
            # The dataset folder was forgotten, so 10pct would be read as a task.
            "mortality/fraction_10pct/fm": (usable, "unexpected path"),
        }
        for folder, (content, _) in unusable.items():
            (self.space.results / folder).mkdir(parents=True, exist_ok=True)
            (self.space.results / folder / "result.json").write_bytes(content)
        self.space.build()
        for folder, (_, reason) in unusable.items():
            with self.subTest(folder):
                self.assert_listed(rf"{folder}/result\.json", reason)
        self.assertNotIn("demo/dev/mortality:", self.space.markdown)

    def test_fraction_that_is_not_the_one_of_its_folder(self) -> None:
        samples = dict.fromkeys(SEEDS, 30)
        for fraction, reason in ((0.05, "isn't the folder's"), (5, "not a benchmark")):
            options = {"fraction": fraction, "n_train_samples": samples}
            for model, folder in (("sp", "fraction_25pct"), ("fm", "")):
                with self.subTest(fraction=fraction, folder=folder):
                    self.space.add(model, parts(CHANCE), folder, saved=False, **options)
                    self.space.build()
                    self.assert_listed(rf"{folder}/{model}/result\.json", reason)

    def test_main_results_may_name_the_whole_training_part(self) -> None:
        for model in ("fm", "sp", "fe"):
            self.space.add(model, parts(CHANCE), saved=False, fraction=1.0)
        self.space.build()
        self.assertEqual(self.space.row(FEATURES)["model"], "fe")

    def test_failed_runs_are_listed(self) -> None:
        # A failed run leaves its folder without a result.
        for folder in ("fe_b", "fraction_10pct/fe_b"):
            (self.space.task / folder / "seed42").mkdir(parents=True)
        (self.space.task / "link").symlink_to(self.space.task / "fe_b")
        (self.space.task / "broken_link").symlink_to(self.space.task / "nothing")
        self.space.build()
        failed = re.findall(r"mortality/(\S+): no readable", self.space.markdown)
        self.assertEqual(failed, ["broken_link", "fe_b", "fraction_10pct/fe_b", "link"])

    def test_folders_that_cannot_be_read_are_listed(self) -> None:
        for folder in ("other", "demo/other", "demo/mortality/fraction_5pct"):
            (self.space.results / folder).symlink_to(self.space.task / "nothing")
        self.space.build()
        for folder in ("other", "demo/other", "demo/mortality/fraction_5pct"):
            self.assert_listed(f"- {folder}: can't be read")

    def test_linked_folders_are_read_too(self) -> None:
        elsewhere = self.space.results.parent / "elsewhere"
        (self.space.task / "sp").rename(elsewhere)
        (self.space.task / "sp").symlink_to(elsewhere)
        self.space.build()
        self.assertEqual(self.space.row(SPECIALIZED)["model"], "sp")

    def test_unknown_arm(self) -> None:
        arms = {**ARMS, "fm": "Foundation"}
        with self.assertRaisesRegex(ValueError, "Foundation"):
            build_arm_report(self.space.results, self.space.output, arms)

    def test_unlisted_model_is_an_error_that_names_model_and_file(self) -> None:
        self.space.add("mystery_net", parts(CHANCE))
        error = r"mortality/mystery_net/result\.json: model 'mystery_net' has no arm"
        with self.assertRaisesRegex(ValueError, error):
            self.space.build()

    def test_too_few_resamples_for_a_95_percent_interval(self) -> None:
        # 2.5% of 39 is less than one resample.
        with self.assertRaisesRegex(ValueError, "n_boot"):
            self.space.build(n_boot=39)

    def test_missing_or_empty_results_folder(self) -> None:
        (self.space.results / "empty_folder").mkdir()
        errors = (ValueError, FileNotFoundError)
        for name in ("missing_folder", "empty_folder"):
            with self.subTest(name), self.assertRaisesRegex(errors, name):
                build_arm_report(self.space.results / name, self.space.output, ARMS)


class TestPrivacy(ReportCase):
    """comparisons.json can be published, so it must not describe single patients."""

    def test_counts_that_reveal_a_small_group_are_hidden(self) -> None:
        for name, (ranking, counts) in {
            "1 with the outcome": ([(1, 199)], (200, None)),
            "10 without the outcome": ([(30, 10)], (40, None)),
            "11 with the outcome": ([(11, 29)], (40, 11)),
            "10 patients": ([(10, 0)], (None, None)),
            "nobody without the outcome": ([(12, 0)], (12, 12)),
        }.items():
            with self.subTest(name):
                self.build(fm=ranking, sp=ranking)
                # Nothing else: with the number without the outcome, one could work
                # out how many patients have samples of both kinds.
                expected = dict(zip(("patients", "with_outcome"), counts, strict=True))
                found = self.space.comparisons()["test_parts"]
                self.assertEqual(found, {str(seed): expected for seed in SEEDS})
                hidden = "a number below 11" in self.space.markdown
                self.assertEqual(hidden, None in counts)
        # 35 of 40 patients have the outcome, and 15 of those also a sample without it.
        patients = [f"PT-{i}" for i in (*range(35), *range(20, 40))]
        y_true = np.repeat([1, 0], [35, 20])
        both_kinds = dict.fromkeys(SEEDS, Part(patients, y_true, y_true * 0.5))
        self.build(fm=both_kinds, sp=both_kinds)
        found = self.space.comparisons()["test_parts"]["42"]
        self.assertEqual(found, {"patients": 40, "with_outcome": None})


class TestBestModel(ReportCase):
    """Two foundation models compete to stand for their arm."""

    GOOD: ClassVar[Ranking] = [(5, 0), (0, 5)]  # AUROC 1
    FAIR: ClassVar[Ranking] = [(0, 1), (5, 0), (0, 4)]  # AUROC 0.8
    BAD: ClassVar[Ranking] = [(0, 5), (5, 0)]  # AUROC 0

    def assert_best(self, model: str, chosen_by: str) -> None:
        self.space.build()
        best = self.space.comparisons()["best"][FOUNDATION]
        self.assertEqual((best["model"], best["chosen_by"]), (model, chosen_by))
        row = self.space.row(FOUNDATION)
        self.assertEqual((row["model"], row["chosen_by"]), (model, chosen_by))

    def test_validation_decides_even_if_the_test_disagrees(self) -> None:
        self.space.add("fm", parts(CHANCE), val=parts(self.GOOD))
        self.space.add("fm_b", parts(PERFECT), val=parts(self.BAD))
        self.assert_best("fm", "validation")
        self.assertAlmostEqual(float(self.space.row(FOUNDATION)["roc_auc"]), 0.5)
        self.assertIn("| validation, from fm, fm_b |", self.space.markdown)
        self.assertNotIn("optimistic", self.space.markdown)

    def test_only_shared_seeds_count(self) -> None:
        # Over all its seeds fm has 0.75 and fm_b 0.8; over the shared ones fm has 1.
        four = parts(self.GOOD, self.GOOD, self.GOOD, self.BAD, seeds=(*SEEDS, 7))
        fair = parts(self.FAIR)
        for chosen_by, val in (("validation", (four, fair)), ("test", (None, None))):
            with self.subTest(chosen_by):
                self.start()
                self.space.add("fm", four, val=val[0])
                self.space.add("fm_b", fair, val=val[1])
                self.assert_best("fm", chosen_by)

    def test_without_shared_seeds_the_test_decides(self) -> None:
        other = (1, 2, 3)
        self.space.add("fm", parts(CHANCE), val=parts(self.GOOD))
        self.space.add(
            "fm_b", parts(PERFECT, seeds=other), val=parts(CHANCE, seeds=other)
        )
        self.space.add("sp", parts(REVERSED, seeds=other))
        self.assert_best("fm_b", "test")
        self.assert_result("not tested: the foundation models share fewer than 3 seeds")

    def test_seeds_without_an_auroc_do_not_count(self) -> None:
        nobody: Ranking = [(0, 20)]
        self.space.add("fm", parts(CHANCE, CHANCE, nobody))
        self.space.add("fm_b", parts(PERFECT, PERFECT, nobody))
        self.assert_best("fm_b", "test")

    def test_a_run_with_too_few_seeds_is_not_chosen(self) -> None:
        self.space.add("fm", parts(CHANCE))
        self.space.add("fm_b", parts(PERFECT, seeds=(42, 1337)))
        self.assert_best("fm", "only usable model")
        self.assert_listed("mortality: fm_b has fewer than 3 seeds")
        self.space.add("fm_c", parts(CHANCE))
        self.assert_best("fm", "test")
        self.assertIn("| test, from fm, fm_c |", self.space.markdown)

    def test_the_mean_over_the_seeds_decides(self) -> None:
        one_pair_better = [(0, 9), (1, 0), (0, 1), (19, 0), (0, 10)]
        for name, first, second in (
            ("a tiny lead", parts(CHANCE), parts(one_pair_better, CHANCE, CHANCE)),
            ("best seed", parts(self.GOOD, self.BAD, self.BAD), parts(self.FAIR)),
            ("worst seed", parts(CHANCE), parts(self.GOOD, self.GOOD, self.BAD)),
        ):
            with self.subTest(name):
                self.start(fm=first, fm_b=second)
                self.assert_best("fm_b", "test")

    def test_validation_with_one_class_is_not_used(self) -> None:
        one_class = parts(self.GOOD, [(0, 5)], self.GOOD)
        self.space.add("fm", parts(CHANCE), val=one_class)
        self.space.add("fm_b", parts(PERFECT), val=one_class)
        self.assert_best("fm_b", "test")

    def test_validation_on_other_patients_does_not_count(self) -> None:
        others = parts(self.GOOD) | {2024: ranked(self.GOOD, "PT-new")}
        self.space.add("fm", parts(PERFECT), val=parts(self.FAIR))
        self.space.add("fm_b", parts(CHANCE), val=others)
        self.assert_best("fm", "test")

    def test_unusable_validation_predictions_are_listed(self) -> None:
        damaged, incomplete = parts(self.GOOD), parts(self.GOOD)
        damaged[42].y_prob[0] = np.nan
        del incomplete[42]
        self.space.add("fm", parts(CHANCE), val=damaged)
        self.space.add("fm_b", parts(PERFECT), val=parts(self.GOOD))
        self.space.add("fm_c", parts(CHANCE), val=incomplete)
        self.assert_best("fm_b", "test")
        self.space.build()  # also if comparisons.json is reused
        self.assert_listed("mortality: fm: damaged predictions for validation")
        self.assert_listed("fm_c: predictions missing in some seeds for validation")

    def test_predictions_of_another_run_do_not_choose(self) -> None:
        # The new result.json of fm_b arrives before its predictions.
        self.space.add("sp", parts(CHANCE))
        self.space.add("fm", parts(CHANCE), val=parts(self.FAIR))
        self.space.add("fm_b", parts(CHANCE), val=parts(self.BAD))
        self.space.add("new", parts(PERFECT), version="v2", val=parts(self.GOOD))
        old, new = self.space.task / "fm_b", self.space.task / "new"
        (new / "result.json").replace(old / "result.json")
        new.rename(self.space.results.parent / "new")
        self.assert_best("fm_b", "test")
        for seed in SEEDS:
            source = self.space.results.parent / "new" / f"seed{seed}"
            (source / "predictions.npz").replace(old / f"seed{seed}/predictions.npz")
        self.assert_best("fm_b", "validation")

    def test_ties_go_to_the_first_name(self) -> None:
        # AUROC 2/3, 2/3 and 1, against 1/3, 1 and 1. Both means are 7/9, but the
        # second one is larger in floating point.
        a, b, c = ([(0, 3 - n), (5, 0), (0, n)] for n in (1, 2, 3))
        first, second = parts(b, b, c), parts(a, c, c)
        for chosen_by, val in (("validation", (first, second)), ("test", (None,) * 2)):
            with self.subTest(chosen_by):
                self.start()
                self.space.add("fm", first, val=val[0])
                self.space.add("fm_b", second, val=val[1])
                self.assert_best("fm", chosen_by)


class TestComparisonsFile(ReportCase):
    def drop_predictions(self) -> None:
        """Leaves only what may be published: no seed folders."""
        for folder in list(self.space.results.rglob("seed*")):
            shutil.rmtree(folder)

    def test_new_predictions_do_not_cost_the_shared_intervals(self) -> None:
        self.start(fm=PERFECT, sp=CHANCE)
        self.space.add("fe", parts(CHANCE), saved=False)
        self.space.build()
        self.drop_predictions()
        self.space.add("fe", parts(CHANCE))
        # The file can't be used, but its owner may still have what it was made from.
        path = self.space.task / "comparisons.json"
        text = path.read_text()
        for name, damaged in {
            "edited": text.replace('"n_boot": 40', '"n_boot": 50'),
            "without the predictions": text.replace('"predictions"', '"other"'),
            "with a conflict": f"<<<<<<< ours\n{text}",
        }.items():
            with self.subTest(name):
                self.assertNotEqual(damaged, text)
                path.write_text(damaged)
                self.space.build()
                self.assertEqual(path.read_text(), damaged)
                self.assert_out_of_date()

    def test_a_file_with_other_intervals_is_kept(self) -> None:
        self.start(fm=PERFECT, sp=CHANCE)
        for model in ("fe", "fe_b"):
            self.space.add(model, parts(CHANCE), saved=False)
        self.space.build()
        before = self.space.comparisons()
        shutil.rmtree(self.space.task / "fm" / "seed42")
        for model in ("fe", "fe_b"):
            shutil.rmtree(self.space.task / model)
            self.space.add(model, parts(CHANCE))
        self.space.build()
        self.assertEqual(self.space.comparisons(), before)
        self.assert_listed("- demo/mortality: comp.* was kept", "needs .* fm/test$")

    def test_outdated_file_is_replaced_if_its_predictions_are_here(self) -> None:
        self.start(sp=CHANCE, fe=CHANCE)
        (self.space.task / "fm_b").mkdir()
        for model, ranking in (("fm", CHANCE), ("fm_b", PERFECT)):
            self.space.add(model, parts(ranking), val=parts(ranking))
            self.space.build()
        shutil.rmtree(self.space.task / "sp")
        self.space.add("sp", parts(REVERSED), version="v2")
        self.space.build()
        before = self.space.comparisons()
        self.assert_result(FOUNDATION_WINS)
        self.assertNotIn("comparisons.json", self.space.markdown)
        # A model that is missing now can come back, with predictions elsewhere.
        shutil.rmtree(self.space.task / "fm_b")
        self.space.build()
        self.assertEqual(self.space.comparisons(), before)
        self.assert_listed("out of date", r"needs .* fm_b/test, fm_b/val \(or")
        row = self.space.comparison(FOUNDATION, SPECIALIZED)
        self.assertEqual((row["model_a"], row["difference"]), ("fm", "0.500000"))

    def test_comparison_is_reused_until_more_is_possible(self) -> None:
        for name, other in {
            "all arms": {},
            "an arm without predictions": {"saved": False},
            "an arm with other seeds": {"test": parts(CHANCE, seeds=(42, 1337, 7))},
        }.items():
            with self.subTest(name):
                self.start(fm=PERFECT, fm_b=CHANCE, sp=CHANCE)
                self.space.add("fe", **{"test": parts(CHANCE), **other})
                self.space.build()
                with mock.patch(
                    "pyhealth.benchmarks.arm_report._write_json",
                    side_effect=AssertionError("compared again"),
                ):
                    self.space.build()
                # A quick try with fewer resamples doesn't replace a better result.
                for n_boot in (50, 40):
                    self.space.build(n_boot=n_boot)
                    self.assertEqual(self.space.comparisons()["n_boot"], 50)

    def test_comparison_is_made_again_if_a_candidate_changes_the_answer(self) -> None:
        self.start(fm=PERFECT, fe=CHANCE)
        others = {seed: ranked(CHANCE, "PT-new") for seed in SEEDS}
        self.space.add("fe_b", others, saved=False)
        failed = self.space.task / "fm_b"
        failed.mkdir()
        self.space.build()
        result = "not tested: fm_b has no usable result.json"
        self.assert_result(result, FOUNDATION, FEATURES)
        failed.rmdir()  # a copy of the results may lack it too
        self.space.build()
        self.assert_result(result, FOUNDATION, FEATURES)
        self.assert_listed("was kept; a new one needs .*: fm_b$")
        self.space.add("sp", others)
        self.space.build()
        self.assert_result(result, FOUNDATION, FEATURES)
        (self.space.task / "comparisons.json").unlink()
        self.space.build()
        result = "not tested: fe_b: no saved predictions"
        self.assert_result(result, FOUNDATION, FEATURES)

    def test_a_failed_model_that_moves_to_another_arm(self) -> None:
        self.start(fm=PERFECT, sp=CHANCE)
        for model in ("fe_b", "fe"):
            (self.space.task / model).mkdir()
        self.space.build()
        self.assert_result(FOUNDATION_WINS)
        self.assertEqual(list(self.space.comparisons()["unusable"]), ["fe", "fe_b"])
        arms = {**ARMS, "fe_b": SPECIALIZED}
        del arms["fe"]
        build_arm_report(self.space.results, self.space.output, arms, N_BOOT)
        self.assert_result("not tested: fe_b has no usable result.json")
        self.drop_predictions()
        self.space.build()
        self.assert_listed("out of date", "sp/test$")

    def test_results_that_cannot_be_written_to(self) -> None:
        self.start(fm=PERFECT, sp=CHANCE)
        with mock.patch(
            "pyhealth.benchmarks.arm_report._write_json",
            side_effect=PermissionError(13, "Permission denied"),
        ):
            self.space.build()
        row = self.space.comparison(FOUNDATION, SPECIALIZED)
        self.assertEqual(row["result"], FOUNDATION_WINS)
        self.assert_listed(
            r"mortality: comparisons\.json couldn't be saved: Permission"
        )

    def test_outdated_file_is_ignored_and_reported(self) -> None:
        self.build(fm=PERFECT, sp=CHANCE)
        self.drop_predictions()
        result = self.space.task / "fm" / "result.json"
        content = result.read_bytes()
        score = ("metadata", "seeds", "42", "metrics", "roc_auc")
        for *keys, value in (("version", "v2"), (*score, 0.99)):
            with self.subTest(keys):
                set_value(result, *keys, value=value)
                self.space.build()
                self.assert_out_of_date()
                result.write_bytes(content)
        with (
            self.subTest("another rule"),
            mock.patch("pyhealth.benchmarks.arm_report.RULE", 0),
        ):
            self.space.build()
            self.assert_out_of_date()
        with self.subTest("a failed candidate"):
            (self.space.task / "fm_b").mkdir()
            self.space.build()
            self.assert_out_of_date()
            (self.space.task / "fm_b").rmdir()
        with self.subTest("another candidate"):
            self.space.add("fm_b", parts(CHANCE), saved=False)
            self.space.build()
            self.assert_out_of_date()
            self.assertEqual(self.space.row(FOUNDATION)["chosen_by"], "test")

        with self.subTest("model moved to another arm"):
            shutil.rmtree(self.space.task / "fm_b")
            arms = {**ARMS, "sp": FEATURES}
            build_arm_report(self.space.results, self.space.output, arms)
            row = self.space.comparison(FOUNDATION, FEATURES)
            self.assertEqual(row["result"], NO_PREDICTIONS)

    def test_damaged_file_is_ignored_and_reported(self) -> None:
        self.build(fm=PERFECT, sp=CHANCE)
        self.drop_predictions()
        path = self.space.task / "comparisons.json"
        content = path.read_bytes()

        for *keys, value in (
            ("unusable", None),
            ("n_boot", 50),
            # Valid on its own, for example after Git merged two versions of the file.
            ("best", FOUNDATION, "chosen_by", "validation"),
            ("pairs", 0, "seeds", "42", "estimate", 0.25),
            ("digest", None),
        ):
            with self.subTest(keys=keys, value=value):
                set_value(path, *keys, value=value)
                self.space.build()
                self.assert_out_of_date()
                path.write_bytes(content)

    def assert_out_of_date(self) -> None:
        for metric in METRICS:
            row = self.space.comparison(FOUNDATION, SPECIALIZED, metric)
            self.assertEqual(row["result"], NO_PREDICTIONS)
            self.assertEqual((row["lower"], row["upper"]), ("", ""))
        self.assertEqual(self.space.row(FOUNDATION)["roc_auc_lower"], "")
        self.assert_no_winner()
        self.assert_listed("mortality", r"comparisons\.json", "out of date or damaged")


def overlapping_parts(rng: np.random.Generator) -> tuple[Parts, Parts]:
    """Two models' test parts; many patients are in several seeds, some twice in one.

    The last seed has 3 patients with the outcome, so some draws have none of them.
    """
    model_a, model_b = {}, {}
    for seed, n_with in zip(SEEDS, (20, 20, 3), strict=True):
        with_outcome = rng.choice(30, size=n_with, replace=False)
        without = 30 + rng.choice(30, size=20, replace=False)
        numbers = np.concatenate([with_outcome, without, without[:5]])
        patients = [f"PT-{number:02d}" for number in numbers]
        y_true = (numbers < 30).astype(int)
        # Rounded, so that some scores are tied.
        noise = rng.normal(size=(2, len(numbers)))
        a, b = (1 / (1 + np.exp(-noise - [[1.5], [0.5]] * y_true))).round(2)
        model_a[seed] = Part(patients, y_true, a)
        model_b[seed] = Part(patients, y_true, b)
    return model_a, model_b


def pooled_loop(
    metric: Callable[[np.ndarray, np.ndarray], float],
    model_a: Parts,
    model_b: Parts | None,
    n_boot: int,
) -> tuple[float, float, int]:
    """The pooled 95% interval and the number of skipped draws, in plain numpy.

    Each draw picks patients from all seeds together. The statistic is the mean over
    the seeds of the model's metric, or of the difference between two models.
    """
    patients = sorted({p for part in model_a.values() for p in part.patients})
    rng = np.random.default_rng(0)
    statistics = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(patients), size=len(patients))
        times = Counter(patients[i] for i in picked)
        by_seed = []
        for seed, part in model_a.items():
            repeats = [times[patient] for patient in part.patients]
            y_true = np.repeat(part.y_true, repeats)
            if len(np.unique(y_true)) < 2:
                break
            value = metric(y_true, np.repeat(part.y_prob, repeats))
            if model_b is not None:
                value -= metric(y_true, np.repeat(model_b[seed].y_prob, repeats))
            by_seed.append(value)
        else:
            statistics.append(np.mean(by_seed))
    lower, upper = np.quantile(statistics, [0.025, 0.975])
    return float(lower), float(upper), n_boot - len(statistics)


class TestIntervals(ReportCase):
    DRAWS = 60

    @classmethod
    def setUpClass(cls) -> None:
        cls.space = new_workspace(cls.addClassCleanup)
        cls.model_a, cls.model_b = overlapping_parts(np.random.default_rng(1))
        cls.space.add("fm", cls.model_a)
        cls.space.add("sp", cls.model_b)
        cls.space.build(n_boot=cls.DRAWS)

    def test_intervals_equal_a_plain_loop(self) -> None:
        best = self.space.comparisons()["best"][FOUNDATION]
        a, b = self.model_a, self.model_b
        for name, metric in METRIC_FNS.items():
            pair = self.space.pair(FOUNDATION, SPECIALIZED, name)
            cases = [(best[name], a, None), (pair["difference"], a, b)]
            cases += [(pair["seeds"][str(s)], {s: a[s]}, {s: b[s]}) for s in SEEDS]
            for i, (found, *models) in enumerate(cases):
                with self.subTest(metric=name, case=i):
                    *bounds, skipped = pooled_loop(metric, *models, self.DRAWS)
                    # Seed 2024 (case 4) is small: some draws have one class only.
                    self.assertEqual(skipped > 0, i in (0, 1, 4))
                    found = (found["lower"], found["upper"])
                    np.testing.assert_allclose(found, bounds, atol=1e-9)
        # Rounded, so that noise in a tie can't look like a difference.
        text = (self.space.task / "comparisons.json").read_text()
        self.assertNotRegex(text, r"\.\d{11}")


class TestFigure(ReportCase):
    def build_and_keep_figure(self) -> Figure:
        """Builds the report and returns the figure that was saved."""
        figures = []
        savefig = Figure.savefig

        def keep(figure: Figure, *args: Any, **kwargs: Any) -> Any:
            figures.append(figure)
            return savefig(figure, *args, **kwargs)

        with mock.patch.object(Figure, "savefig", keep):
            self.space.build()
        [figure] = figures
        return figure

    @staticmethod
    def text_of(figure: Figure) -> str:
        texts = " ".join(text.get_text() for text in figure.findobj(Text))
        return " ".join(texts.split()).lower()

    def test_shows_the_gap_against_the_number_of_training_samples(self) -> None:
        # By hand, at 10%: AUROC gaps 0.5, 0.5 and 0 (mean 1/3), average precision gaps
        # 1/3, 1/3 and 0 (mean 2/9). At 100%: no gap.
        self.space.add_fraction("fm", parts(PERFECT, PERFECT, CHANCE), 0.1, n=30)
        self.space.add_fraction("sp", parts(CHANCE), 0.1, n=50)
        self.space.add_fraction("fm", parts(CHANCE), 1.0, n=300)
        self.space.add_fraction("sp", parts(CHANCE), 1.0, n=300)
        figure = self.build_and_keep_figure()

        png = (self.space.output / "main_figure.png").read_bytes()
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(len(figure.axes), 2)
        for ax, metric, name, gap in zip(
            figure.axes, METRICS, ("AUROC", "AUPRC"), (1 / 2, 1 / 3), strict=True
        ):
            self.assertEqual(ax.get_xscale(), "log")
            self.assertEqual(ax.get_xlabel(), "Number of labeled training samples")
            ticks = [
                (x, text.get_text())
                for x, text in zip(ax.get_xticks(), ax.get_xticklabels(), strict=True)
            ]
            self.assertEqual(ticks, [(40, "40"), (300, "300")])
            # The line for "no difference".
            self.assertIn([0, 0], [list(line.get_ydata()) for line in ax.lines])
            self.assertIn(name, ax.get_ylabel())
            [dots] = [line for line in ax.lines if line.get_marker() == "o"]
            expected = [(40, gap * 2 / 3), (300, 0)]
            np.testing.assert_allclose(dots.get_xydata(), expected, atol=1e-9)
            bars, circles = sorted(ax.collections, key=lambda c: len(c.get_offsets()))
            expected = [(40, gap), (40, gap), (40, 0), *[(300, 0)] * 3]
            offsets = np.ma.filled(circles.get_offsets(), np.nan)
            np.testing.assert_allclose(offsets, expected, atol=1e-9)
            # From few labels to many, and not in the order of the folder names.
            expected = [
                [
                    (float(row["training_samples"]), float(row[end]))
                    for end in ("lower", "upper")
                ]
                for row in self.space.rows("comparisons.csv")
                if (row["metric"], row["seed"]) == (metric, "all")
            ]
            np.testing.assert_allclose(bars.get_segments(), expected, atol=1e-6)
        self.assertIn("above 0: foundation is better", self.text_of(figure))
        self.assertNotIn("chosen on test", self.text_of(figure))
        self.assertIn("| 40 (10%) | AUROC | fm minus sp | 0.333", self.space.markdown)
        self.assert_listed("mortality with 10%", "fm: 30, sp: 50 training samples")
        self.assertTrue((self.space.task / "fraction_10pct/comparisons.json").exists())

    def test_every_task_has_its_own_panels(self) -> None:
        tasks = ("demo/aki", "demo/sepsis", "other/aki")
        for task in reversed(tasks):
            self.space.task = self.space.results / task
            for model in ("fm", "sp", "fe"):  # fe isn't drawn
                self.space.add_fraction(model, parts(CHANCE), 0.1, n=30)
        axes = [ax for ax in self.build_and_keep_figure().axes if ax.get_visible()]
        titles = [ax.get_title("left").replace("\n", "/") for ax in axes]
        self.assertEqual(titles, [task for task in tasks for _ in METRICS])
        self.assertEqual([len(ax.get_xticks()) for ax in axes], [1] * 6)

    def test_models_chosen_on_test_results_are_pointed_out(self) -> None:
        # Only at the smaller training size; the main results have one model per arm.
        only = "only usable model"
        for extra, chosen in (("fm_b", ("test", only)), ("sp_b", (only, "test"))):
            with self.subTest(extra):
                self.start(fm=CHANCE, sp=CHANCE)
                for model in ("fm", "sp", extra):
                    self.space.add_fraction(model, parts(CHANCE), 0.1, n=30)
                figure = self.build_and_keep_figure()
                self.assertIn("chosen on test", self.text_of(figure))
                self.assertIn("optimistic", self.space.markdown)
                found = {
                    (row["training_fraction"], row["chosen_by_a"], row["chosen_by_b"])
                    for row in self.space.rows("comparisons.csv")
                }
                expected = {("", only, only), ("0.100000", *chosen)}
                self.assertEqual(found, expected)
                named = [m + " (chosen on test)" * (m in extra) for m in ("fm", "sp")]
                self.assertIn(f"| {' minus '.join(named)} |", self.space.markdown)

    def test_dots_without_an_interval_are_explained(self) -> None:
        for saved in (True, False):
            with self.subTest(saved=saved):
                self.start(fm=CHANCE, sp=CHANCE)
                for model in ("fm", "sp"):
                    self.space.add_fraction(model, parts(CHANCE), 0.1, 30, saved)
                text = self.text_of(self.build_and_keep_figure())
                self.assertIn("main_table.md says which arm won", text)
                self.assertEqual("without a line have no interval" in text, not saved)

    def test_no_figure_without_both_arms(self) -> None:
        for model in ("fm", "sp", "fe"):
            self.space.add_fraction(model, parts(CHANCE), 0.025, n=30)
        self.assertIn("main_figure.png", self.space.build())
        (self.space.output / "my.png").touch()
        shutil.rmtree(self.space.task / "fraction_2.5pct" / "sp")
        self.assertNotIn("main_figure.png", self.space.build())
        # The one from before is gone too, but nothing else.
        found = [path.name for path in self.space.output.glob("*.png")]
        self.assertEqual(found, ["my.png"])
        self.assert_listed("mortality with 2.5%", "no specialized model")
        self.assert_listed("no figure", "at the same size")
        self.assert_listed("2.5pct: comparisons")


DATASET_CONFIG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "codes"
      - "label"
"""


class VisitTask(BaseTask):
    """Two visits per patient, one with and one without the outcome."""

    task_name: str = "arm_report_visits"
    input_schema: ClassVar[dict[str, str]] = {"codes": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": f"{patient.patient_id}-{i}",
                "codes": event.codes.split("|"),
                "label": int(event.label),
            }
            for i, event in enumerate(patient.get_events("events"))
        ]


class ClassTask(VisitTask):
    """The same visits, with a label that isn't binary."""

    task_name: str = "arm_report_classes"
    output_schema: ClassVar[dict[str, str]] = {"label": "multiclass"}


class HourTask(BaseTask):
    """A label per hour: 2 for each patient with an even number, 3 for the others."""

    task_name: str = "arm_report_hours"
    input_schema: ClassVar[dict[str, Any]] = {
        "vitals": ("jagged", {"levels": [{"ordering": "series", "values": [1]}]})
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "label": ("timeseries_binary", {"timeline": ["vitals"]})
    }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        number = int(patient.patient_id[2:])
        hours = [float(hour) for hour in range(2 + number % 2)]
        values = [[float((number + hour) % 5)] for hour in hours]
        labels = [float(hour == 1) for hour in hours]
        return [
            {
                "patient_id": patient.patient_id,
                "vitals": {"time": hours, "values": values},
                "label": {"time": hours, "values": labels},
            }
        ]


def tiny_search_space() -> SearchSpace:
    """One tiny model, so that a search takes about a second."""
    eight = Param("int", 8, 8, default=8)
    return SearchSpace(
        models={
            "LogisticRegression": ModelSpec(
                "pyhealth.models.LogisticRegression", {"embedding_dim": eight}, rung=1
            )
        },
        train_params={
            "epochs": Param("int", 1, 1, default=1),
            "lr": Param("float", 1e-3, 1e-2, log=True, default=1e-2),
            "batch_size": Param("choice", choices=(16,), default=16),
        },
    )


class TestRealRuns(ReportCase):
    """Real, tiny benchmark runs on 88 invented patients (22 in each test part)."""

    RATIOS = (0.5, 0.25, 0.25)
    FRACTION = 0.25
    MODELS: ClassVar[list[dict[str, Any]]] = [
        {
            "id": "fm",
            "version": "v1",
            "target": "pyhealth.models.MLP",
            "params": {"embedding_dim": 8, "hidden_dim": 8, "n_layers": 1},
        },
        {
            "id": "sp",
            "version": "v1",
            "target": "pyhealth.models.LogisticRegression",
            "params": {"embedding_dim": 8},
        },
    ]

    @classmethod
    def setUpClass(cls) -> None:
        cls.space = new_workspace(cls.addClassCleanup)
        cls.root = cls.space.results.parent
        cls.write_events()
        improver = autoimprove_model_entry(
            model_id="fe",
            version="v1",
            config={
                "budget": {"rounds": 0},
                "baseline": {"model": "LogisticRegression"},
                "evaluation": {"check": False},
            },
            space=tiny_search_space(),
            n_boot=10,
        )
        cls.main_task = cls.task_config([*cls.MODELS, improver])
        saving = cls.env(cls.space.results / "demo", save_predictions=True)
        ModelBenchmark(saving, [cls.main_task]).run()
        LabelEfficiencyBenchmark(
            saving, [cls.task_config(cls.MODELS)], fractions=[cls.FRACTION]
        ).run()

    @classmethod
    def write_events(cls) -> None:
        rows = ["patient_id,timestamp,codes,label"]
        for i, label in itertools.product(range(88), (0, 1)):
            codes = f"C{i % 5}|{'HIGH' if label else 'LOW'}"
            day = f"2025-01-0{label + 1} 09:00:00"
            rows.append(f"PT{i:03d},{day},{codes},{label}")
        data = cls.root / "data"
        data.mkdir()
        (data / "events.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (data / "config.yaml").write_text(DATASET_CONFIG, encoding="utf-8")
        cls.dataset = {
            "root": str(data),
            "tables": ["events"],
            "dataset_name": "ArmReportVisits",
            "config_path": str(data / "config.yaml"),
            "num_workers": 1,
        }

    @classmethod
    def env(cls, output_dir: Path | None, **options: Any) -> dict[str, Any]:
        paths = {"cache_dir": str(cls.root / "cache")}
        if output_dir is not None:
            paths["output_dir"] = str(output_dir)
        return {"compute": {"device": "cpu"}, "paths": paths, **options}

    @classmethod
    def task_config(
        cls, models: list[dict[str, Any]], seeds: Sequence[int] = SEEDS
    ) -> dict[str, Any]:
        return {
            "task": {
                "id": "mortality",
                "target": f"{__name__}.VisitTask",
                "dataset": {"target": "pyhealth.datasets.BaseDataset", **cls.dataset},
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": list(cls.RATIOS), "seeds": list(seeds)},
            },
            "training": {
                "batch_size": 16,
                "epochs": 1,
                "metrics": ["roc_auc", "pr_auc", "ECE"],
                "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.01}},
            },
            "models": models,
        }

    def load(self, run: str, seed: int) -> dict[str, np.ndarray]:
        path = self.space.task / run / f"seed{seed}" / "predictions.npz"
        with np.load(path, allow_pickle=False) as arrays:
            return dict(arrays)

    def test_saved_arrays_are_in_the_order_of_the_dataset(self) -> None:
        dataset = BaseDataset(**self.dataset, cache_dir=str(self.root / "cache"))
        for seed in SEEDS:
            split = PatientSplit(ratios=self.RATIOS, seed=seed)
            _, val, test = dataset.set_task(VisitTask(), split=split)
            arrays = self.load("fm", seed)
            self.assertEqual(len(arrays), 6)
            for name, part in (("val", val), ("test", test)):
                patients, labels = (
                    arrays[f"{name}_patient_ids"],
                    arrays[f"{name}_y_true"],
                )
                samples = [(s["patient_id"], int(s["label"])) for s in part]
                self.assertEqual(list(zip(patients, labels, strict=True)), samples)

    def test_without_the_setting_nothing_is_saved_and_the_result_is_the_same(
        self,
    ) -> None:
        plain = self.root / "plain"
        fm, _, improver = self.main_task["models"]
        task = {**self.main_task, "models": [fm, improver]}
        ModelBenchmark(self.env(plain), [task]).run()
        self.assertEqual(list(plain.rglob("predictions.npz")), [])
        for model in ("fm", "fe"):
            saved = list((self.space.task / model).rglob("predictions.npz"))
            self.assertEqual(len(saved), len(SEEDS))
            self.assertEqual(
                (plain / "mortality" / model / "result.json").read_bytes(),
                (self.space.task / model / "result.json").read_bytes(),
            )

    def run_task(self, task: type, model: dict[str, Any], metrics: list[str]) -> Path:
        """One seed of another task on the same data; returns the model's folder."""
        config = self.task_config([model], seeds=(42,))
        config["task"].update(id=task.__name__, target=f"{__name__}.{task.__name__}")
        config["training"]["metrics"] = metrics
        env = self.env(self.root / "other", save_predictions=True)
        [result] = ModelBenchmark(env, [config]).run().values()
        self.assertEqual(result.status, "success", result.metadata)
        return self.root / "other" / task.__name__ / model["id"]

    def test_a_label_per_hour(self) -> None:
        params = {"embedding_dim": {"vitals": [{"values": 4}]}, "hidden_dim": 4}
        rnn = {"id": "rnn", "version": "1", "target": "pyhealth.models.RNN_V2"}
        folder = self.run_task(HourTask, {**rnn, "params": params}, list(METRICS))
        with np.load(folder / "seed42" / "predictions.npz") as arrays:
            rows = Counter(arrays["test_patient_ids"].tolist())
            y_true, y_prob = arrays["test_y_true"], arrays["test_y_prob"]
        self.assertEqual(rows, {p: 2 + int(p[2:]) % 2 for p in rows})
        self.assertEqual((len(rows), y_true.sum()), (22, 22))
        result = json.loads((folder / "result.json").read_text())
        for name, metric in METRIC_FNS.items():
            expected = result["metadata"]["seeds"]["42"]["metrics"][name]
            self.assertAlmostEqual(metric(y_true, y_prob), expected, 6)

    def test_only_binary_labels_are_saved(self) -> None:
        for model in self.main_task["models"][1:]:
            with (
                self.subTest(model["id"]),
                self.assertLogs("pyhealth.benchmarks", "WARNING") as logs,
            ):
                folder = self.run_task(ClassTask, model, ["accuracy"])
                self.assertEqual(list(folder.rglob("predictions.npz")), [])
                self.assertIn("multiclass", "".join(logs.output))

    def test_a_run_that_fails_early_leaves_an_empty_folder(self) -> None:
        # Without it, the report couldn't know that a model is missing.
        def no_data(task: dict[str, Any]) -> None:
            task["dataset"]["config_path"] = "missing.yaml"

        def no_task(task: dict[str, Any]) -> None:
            task["target"] = "pyhealth.tasks.missing"

        for spoil in (no_data, no_task):
            main = self.root / spoil.__name__ / "mortality"
            folders = (main, main / "fraction_25pct")
            folders[1].mkdir(parents=True)
            for folder in folders:  # sp's results are on another disk
                (folder / "sp").symlink_to(self.root / "data")
                (folder / "old").mkdir()
                (folder / "old" / "checkpoint").touch()
            models = [*self.MODELS, {**self.MODELS[0], "id": "old"}]
            config = self.task_config(models, seeds=(42,))
            spoil(config["task"])
            env = self.env(main.parent)
            results = ModelBenchmark(env, [config]).run()
            results |= LabelEfficiencyBenchmark(env, [config], fractions=[0.25]).run()
            for run, result in results.items():
                self.assertIn("missing", result.metadata["error"], run)
            for folder in folders:
                self.assertEqual(list((folder / "fm").iterdir()), [])
                # Data that can't be described don't cost an earlier run.
                kept = (folder / "old" / "checkpoint").exists()
                self.assertEqual(kept, spoil is no_data)

    def test_the_setting_is_harmless_without_an_output_folder(self) -> None:
        task = self.task_config(self.MODELS[:1], seeds=(42,))
        env = self.env(None, save_predictions=True)
        [result] = ModelBenchmark(env, [task]).run().values()
        self.assertEqual(result.status, "success", result.metadata)

    def test_report_from_real_runs(self) -> None:
        self.assertIn("main_figure.png", self.space.build())
        for arm, model in ((FOUNDATION, "fm"), (SPECIALIZED, "sp"), (FEATURES, "fe")):
            result = json.loads((self.space.task / model / "result.json").read_text())
            for metric in ("roc_auc", "pr_auc", "ECE"):
                shown = float(self.space.row(arm)[metric.lower()])
                self.assertAlmostEqual(shown, result["metrics"][metric]["mean"], 4)
        # Each of the 22 patients of a test part has a visit with and one without.
        counts = {"patients": 22, "with_outcome": 22}
        found = self.space.comparisons()["test_parts"]
        self.assertEqual(found, {str(seed): counts for seed in SEEDS})
        # An AutoImprover arm has no validation part.
        found = self.space.comparisons()["predictions"]
        self.assertEqual(found, ["fe/test", "fm/test", "fm/val", "sp/test", "sp/val"])
        # 3 pairs in the main results and 1 at the fraction, for 2 metrics
        self.assertIn("8 paired comparisons were tested", self.space.markdown)


class TestExample(ReportCase):
    EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

    def run_command(self, *options: str) -> None:
        folders = ["--results", str(self.space.results)]
        folders += ["--output", str(self.space.output)]
        with (
            mock.patch.object(sys, "argv", ["rq1_report.py", *folders, *options]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            runpy.run_path(str(self.EXAMPLES / "rq1_report.py"), run_name="__main__")

    def test_with_the_shipped_arms_file(self) -> None:
        for model in load_arms(self.EXAMPLES / "rq1_arms.yaml"):
            self.space.add(model, parts(CHANCE), saved=False)
        self.run_command()
        self.assertTrue(all(row["model"] for row in self.space.rows("main_table.csv")))

    def test_the_demo_runs_every_arm_and_saves_predictions(self) -> None:
        found, arms = [], load_arms(self.EXAMPLES / "rq1_arms.yaml")
        folder = str(Path("out", "eicu-crd-demo-2.0.1"))

        def benchmark(env: dict, tasks: list, **_: Any) -> mock.Mock:
            self.assertTrue(env["save_predictions"])
            self.assertEqual(env["paths"]["output_dir"], folder)
            found.extend(arms[model["id"]] for model in tasks[0]["models"])
            return mock.Mock()

        command = ["rq1_eicu_demo.py", "--root", "data", "--output", "out"]
        with (
            mock.patch("pyhealth.benchmarks.ModelBenchmark", benchmark),
            mock.patch("pyhealth.benchmarks.LabelEfficiencyBenchmark", benchmark),
            mock.patch.object(sys, "argv", command),
        ):
            runpy.run_path(str(self.EXAMPLES / command[0]), run_name="__main__")
        codes = [SPECIALIZED, SPECIALIZED, FEATURES, SPECIALIZED]
        self.assertEqual(found, [*codes, FOUNDATION, FOUNDATION])

    def test_options(self) -> None:
        self.start(my_model=CHANCE)
        arms = self.space.results.parent / "my_arms.yaml"
        arms.write_text("foundation: [my_model]\n", encoding="utf-8")
        self.run_command("--arms", str(arms), "--n-boot", "40")
        self.assertEqual(self.space.row(FOUNDATION)["model"], "my_model")
        self.assertIn("40 resamples", self.space.markdown)


if __name__ == "__main__":
    unittest.main()
