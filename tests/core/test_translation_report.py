"""Tests of the RQ7 translation details and report, on synthetic data."""

import functools
import itertools
import json
import math
import random
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import numpy as np
import yaml
from matplotlib.figure import Figure
from matplotlib.text import Text

from pyhealth.autoimprove import ModelSpec, Param, SearchSpace
from pyhealth.benchmarks import (
    ModelBenchmark,
    TranslationBenchmark,
    autoimprove_model_entry,
    build_translation_report,
    load_report_config,
    load_results,
    plot_translation_report,
    translation_details,
)
from pyhealth.benchmarks.translation import _pooled
from pyhealth.benchmarks.translation_report import SavedResult, ranking_tau
from pyhealth.datasets import create_sample_dataset
from pyhealth.metrics.bootstrap import bootstrap_ci
from pyhealth.metrics.clinical import alert_rate_metrics
from pyhealth.models import MLP
from pyhealth.tasks import BaseTask

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "clinical_tasks"

CONFIG = {
    "tasks": {
        "existing": {"m4/mortality": "Mortality", "m4/readmission": "Readmission"},
        "new": {"m4/dka": "DKA"},
    },
    "families": {"Linear": ["lr"], "RNN": ["gru", "lstm"], "Transformer": ["tf"]},
    "rank_metrics": ["roc_auc"],
}


def predictions(seed=0, n=200, skill=1.0):
    """Two samples per patient; the labels depend on ``seed`` only."""
    y_true = (np.random.default_rng(seed).random(n) < 0.4).astype(int)
    noise = np.random.default_rng([seed, int(skill * 100)]).normal(size=n)
    y_prob = 1 / (1 + np.exp(-(skill * (y_true - 0.5) + noise)))
    return y_true, y_prob, np.arange(n) // 2


def saved(task, model, *values, version="v1"):
    """A result without details, with one AUROC per seed."""
    seeds = {str(i): {"metrics": {"roc_auc": v}} for i, v in enumerate(values)}
    return SavedResult("m4", task, model, version, {}, seeds)


@functools.lru_cache
def detailed(task, model, skill, *, data_seed=0, n=200, n_boot=30):
    y_true, y_prob, patients = predictions(data_seed, n, skill)
    details = translation_details(y_true, y_prob, patients, n_boot=n_boot)
    seeds = {"42": {"metrics": {"roc_auc": 0.5}, "translation": details}}
    return SavedResult("m4", task, model, "v1", {}, seeds)


class TestTranslationDetails(unittest.TestCase):
    def test_matches_the_library_metrics_and_bootstrap(self):
        y_true, y_prob, patients = predictions()
        out = translation_details(y_true, y_prob, patients, seed=3, n_boot=40)
        for name in ("roc_auc", "pr_auc", "calibration_slope"):
            expected = bootstrap_ci(
                y_true, y_prob, name, patients.astype(str), n_boot=40, seed=3
            )
            for key in ("estimate", "lower", "upper"):
                self.assertAlmostEqual(out["metrics"][name][key], expected[key], 4)
        alerts = alert_rate_metrics(y_true, y_prob, groups=patients)
        self.assertAlmostEqual(
            out["alerts"]["top 20%"]["estimate"], alerts["top 20%"]["sensitivity"], 4
        )
        self.assertEqual(len(out["replicates"]["roc_auc"].split()), 40)
        json.dumps(out, allow_nan=False)

    def test_models_share_draws_whatever_the_sample_order(self):
        y_true, y_prob, patients = predictions()
        order = np.random.default_rng(1).permutation(len(y_true))
        a = translation_details(y_true, y_prob, patients, n_boot=10)
        b = translation_details(y_true[order], y_prob[order], patients[order], n_boot=10)
        self.assertEqual(a, b)

    def test_digest_changes_with_patients_and_labels(self):
        y_true, y_prob, patients = predictions()
        flipped = y_true.copy()
        flipped[0] = 1 - flipped[0]
        digests = {
            translation_details(y, y_prob, p, n_boot=1)["cohort"]
            for y, p in ((y_true, patients), (flipped, patients), (y_true, patients + 1))
        }
        self.assertEqual(len(digests), 3)

    def test_nothing_is_saved_about_a_small_group(self):
        # 40 positive samples, but of 10 patients only
        y_true = np.array([1] * 40 + [0] * 60)
        patients = np.concatenate([np.arange(40) // 4, np.arange(100, 160)])
        y_prob = np.linspace(0, 1, 100)
        out = translation_details(y_true, y_prob, patients, n_boot=5)
        self.assertEqual(out, {"suppressed": True})

    def test_withheld_alert_rate_has_no_numbers(self):
        y_true, y_prob, patients = predictions()
        out = translation_details(y_true, y_prob, patients, n_boot=5)
        self.assertEqual(out["alerts"]["top 5%"], {"rate": 0.05, "suppressed": True})
        self.assertEqual(set(out["replicates"]), {"roc_auc", "pr_auc"})

    def test_rejects_bad_inputs(self):
        for y, p, ids in (
            ([0, 1], [0.1], [1, 2]),
            ([0, 2], [0.1, 0.2], [1, 2]),
            ([0, 1], [0.1, math.nan], [1, 2]),
        ):
            with self.assertRaises(ValueError):
                translation_details(y, p, ids)

    def test_time_steps_keep_their_patient(self):
        y_true, y_prob, patients = _pooled(
            [np.array([0, 1]), np.array([1])], [np.array([0.1, 0.9]), [0.5]], ["a", "b"]
        )
        self.assertEqual(y_true.tolist(), [0, 1, 1])
        self.assertEqual(y_prob.tolist(), [0.1, 0.9, 0.5])
        self.assertEqual(patients, ["a", "a", "b"])


class TestLoading(unittest.TestCase):
    def test_reads_dataset_task_and_model_from_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "m4" / "dka" / "gru" / "result.json"
            path.parent.mkdir(parents=True)
            seeds = {"42": {"metrics": {"roc_auc": 0.8}}}
            data = {"version": "v1", "metrics": {}, "metadata": {"seeds": seeds}}
            path.write_text(json.dumps(data))
            (result,) = load_results(root)
            self.assertEqual(result, SavedResult("m4", "dka", "gru", "v1", {}, seeds))
            path.write_text(json.dumps({"metrics": {}, "metadata": {}}))
            with self.assertRaisesRegex(ValueError, "metadata.seeds"):
                load_results(root)

    def test_example_config_is_valid(self):
        config = load_report_config(EXAMPLES / "rq7_report.yaml")
        self.assertEqual(config["rank_metrics"], ["roc_auc", "pr_auc"])

    def test_rejects_a_bad_config(self):
        bad = (
            {**CONFIG, "families": {}},
            {**CONFIG, "families": {"A": ["x"], "B": ["x"]}},
            {**CONFIG, "rank_metrics": ["accuracy"]},
            {**CONFIG, "tasks": {"existing": {"a/b": "x"}, "new": {"a/b": "x"}}},
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.yaml"
            for config in bad:
                path.write_text(yaml.safe_dump(config))
                with self.assertRaises(ValueError):
                    load_report_config(path)


class TestRankingTau(unittest.TestCase):
    def test_mean_rank_over_existing_tasks_and_hand_computed_tau(self):
        # Ranks 1,2,3,4 and 2,1,3,4: mean 1.5, 1.5, 3, 4. New ranks 1,2,4,3:
        # 4 concordant and 1 discordant pair, 1 tied on one side only.
        tau, ranks = ranking_tau(
            {
                "x": {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6},
                "y": {"a": 0.8, "b": 0.9, "c": 0.7, "d": 0.6},
            },
            {"a": 0.9, "b": 0.8, "c": 0.6, "d": 0.7},
        )
        self.assertAlmostEqual(tau, (4 - 1) / math.sqrt(5 * 6))
        self.assertEqual(ranks["b"], (1.5, 2.0))
        self.assertEqual(ranks["c"], (3.0, 4.0))

    def test_undefined(self):
        self.assertTrue(math.isnan(ranking_tau({"x": {"a": 1.0}}, {"a": 1.0})[0]))
        with self.assertRaises(ValueError):
            ranking_tau({"x": {"a": 1.0}}, {"b": 1.0})


class TestReport(unittest.TestCase):
    def planted(self, new_skills, **kwargs):
        """Three families, in the same clear order on both existing tasks."""
        results = [
            detailed(task, model, skill, data_seed=i)
            for i, task in enumerate(("mortality", "readmission"))
            for model, skill in (("lr", 0.3), ("gru", 1.5), ("tf", 4.0))
        ]
        results += [
            detailed("dka", model, skill, data_seed=5, **kwargs)
            for model, skill in zip(("lr", "gru", "tf"), new_skills)
        ]
        return build_translation_report(results, CONFIG)

    def test_planted_rankings(self):
        for skills, expected in (
            ((0.3, 1.5, 4.0), 1.0),
            ((4.0, 1.5, 0.3), -1.0),
            ((1.5, 0.3, 4.0), 1 / 3),
        ):
            (tau,) = self.planted(skills).taus
            self.assertAlmostEqual(tau["tau"], expected)
            self.assertAlmostEqual(tau["lower"], expected)
            self.assertAlmostEqual(tau["upper"], expected)
            self.assertEqual(tau["draws"], 30)

    def test_interval_is_wide_when_models_are_equally_good(self):
        (tau,) = self.planted((1.0, 1.01, 1.02)).taus
        self.assertGreater(tau["upper"] - tau["lower"], 0.5)

    def test_values_are_the_mean_over_seeds(self):
        report = build_translation_report([saved("dka", "lr", 0.6, 0.8)], CONFIG)
        value = report.rows[0]["metrics"]["roc_auc"]
        self.assertAlmostEqual(value["estimate"], 0.7)
        self.assertIsNone(value["lower"])

    def test_value_missing_in_a_seed_is_not_averaged(self):
        report = build_translation_report([saved("dka", "lr", 0.6, None)], CONFIG)
        self.assertIsNone(report.rows[0]["metrics"]["roc_auc"]["estimate"])
        self.assertIn("| n/a |", report.to_markdown())

    def test_first_listed_model_stands_for_the_family(self):
        better_second = [saved("dka", "gru", 0.6), saved("dka", "lstm", 0.9)]
        report = build_translation_report(better_second, CONFIG)
        self.assertEqual([row["model"] for row in report.rows], ["gru"])
        self.assertTrue(any("['lstm'] not shown" in note for note in report.notes))

    def test_family_missing_on_a_task_is_left_out_of_the_ranking(self):
        results = [
            saved(task, model, auroc)
            for task in ("mortality", "dka")
            for model, auroc in (("lr", 0.6), ("gru", 0.7), ("tf", 0.8))
        ]
        results += [saved("readmission", "lr", 0.6), saved("readmission", "tf", 0.8)]
        report = build_translation_report(results, CONFIG)
        self.assertEqual(set(report.taus[0]["ranks"]), {"Linear", "Transformer"})
        self.assertTrue(any("without RNN" in note for note in report.notes))

    def test_withheld_result_is_not_shown_or_ranked(self):
        report = self.planted((0.3, 1.5, 4.0), n=20)
        self.assertEqual(report.taus, [])
        dka = [row for row in report.rows if row["task"] == "m4/dka"]
        self.assertEqual({r["metrics"]["roc_auc"]["estimate"] for r in dka}, {None})
        self.assertTrue(any("withheld" in note for note in report.notes))

    def test_no_interval_when_the_test_patients_differ(self):
        results = [
            detailed(task, model, skill, data_seed=(model == "tf") and task == "dka")
            for task in ("mortality", "readmission", "dka")
            for model, skill in (("lr", 0.3), ("tf", 4.0))
        ]
        report = build_translation_report(results, CONFIG)
        self.assertEqual(report.taus[0]["tau"], 1.0)
        self.assertIsNone(report.taus[0]["lower"])
        self.assertTrue(any("same patients" in note for note in report.notes))

    def test_different_seeds_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "different seeds"):
            build_translation_report(
                [saved("dka", "lr", 0.6), saved("dka", "gru", 0.6, 0.7)], CONFIG
            )

    def test_no_results(self):
        report = build_translation_report([], CONFIG)
        self.assertIn("No results found", report.to_markdown())
        with tempfile.TemporaryDirectory() as root:
            names = [path.name for path in report.write(root)]
        self.assertEqual(names, ["rq7_table.md", "rq7_table.csv", "rq7_tau.csv"])


class TestFigure(unittest.TestCase):
    def test_labels_of_tied_families_do_not_overlap(self):
        families = {name: [name] for name in ("Logistic regression", "RNN", "Boosting",
                                              "Transformer", "StageNet", "Foundation")}
        config = {**CONFIG, "families": families}
        # On the new task: a tie of all six, or of the last four.
        for new in ([0.7] * 6, [0.9, 0.8, 0.7, 0.7, 0.7, 0.7]):
            results = [
                saved(task, model, auroc)
                for task, scores in (("mortality", np.linspace(0.6, 0.9, 6)), ("dka", new))
                for model, auroc in zip(families, scores)
            ]
            report = build_translation_report(results, config)
            with mock.patch.object(Figure, "savefig", autospec=True) as savefig:
                self.assertEqual(plot_translation_report(report, "unused.png"), 1)
            figure = savefig.call_args.args[0]
            figure.canvas.draw()
            labels = [t for t in figure.axes[0].texts if t.get_text() in families]
            self.assertEqual(len(labels), 6)
            boxes = [Text.get_window_extent(label) for label in labels]
            for a, b in itertools.combinations(boxes, 2):
                self.assertFalse(a.overlaps(b))


class TestCommand(unittest.TestCase):
    def run_script(self, *args):
        script = str(EXAMPLES / "rq7_report.py")
        with mock.patch.object(sys, "argv", [script, *map(str, args)]):
            runpy.run_path(script, run_name="__main__")

    def test_writes_table_and_figure_and_marks_synthetic_results(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for task in ("mortality", "readmission", "dka"):
                for model, auroc in (("lr", 0.6), ("gru", 0.7)):
                    folder = root / "in" / "m4" / task / model
                    folder.mkdir(parents=True)
                    seeds = {"42": {"metrics": {"roc_auc": auroc}}}
                    data = {"version": "synthetic", "metrics": {}}
                    data["metadata"] = {"seeds": seeds}
                    (folder / "result.json").write_text(json.dumps(data))
            (root / "config.yaml").write_text(yaml.safe_dump(CONFIG))
            self.run_script(
                "--results", root / "in", "--output", root / "out",
                "--config", root / "config.yaml",
            )
            table = (root / "out" / "rq7_table.md").read_text()
            self.assertIn("SYNTHETIC", table)
            self.assertIn("| AUROC | DKA | 2 | 2 | 1.00 [n/a] |", table)
            figure = (root / "out" / "rq7_ranks.png").read_bytes()
            self.assertTrue(figure.startswith(b"\x89PNG"))
            self.assertIn("True", (root / "out" / "rq7_tau.csv").read_text())

    def test_synthetic_option_simulates_and_marks_its_results(self):
        config = {
            "tasks": {"existing": {"m4/mortality": "Mortality"}, "new": {"m4/dka": "DKA"}},
            "families": {"Linear": ["lr"], "RNN": ["gru"]},
            "rank_metrics": ["roc_auc"],
        }
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "config.yaml").write_text(yaml.safe_dump(config))
            with mock.patch.object(
                Figure, "savefig", autospec=True, side_effect=Figure.savefig
            ) as savefig:
                self.run_script(
                    "--synthetic", "--output", root / "out",
                    "--config", root / "config.yaml",
                )
            simulated = load_results(root / "out" / "synthetic_results")
            self.assertEqual([r.version for r in simulated], ["synthetic"] * 4)
            table = (root / "out" / "rq7_table.md").read_text()
            self.assertIn("SYNTHETIC", table)
            # The last new task has the reversed order.
            self.assertIn("| AUROC | DKA | 1 | 2 | -1.00 [-1.00, -1.00] |", table)
            title = savefig.call_args.args[0].get_suptitle()
            self.assertIn("SYNTHETIC", title)
            self.assertTrue((root / "out" / "rq7_ranks.png").is_file())


class CodesTask(BaseTask):
    """Codes to a binary label."""

    task_name: str = "rq7_codes"
    input_schema: ClassVar[dict[str, Any]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        """Two samples per patient, whose last code gives the label away."""
        rng = random.Random(patient)
        samples = []
        for _ in range(2):
            label = int(rng.random() < 0.5)
            codes = [*rng.sample(["A", "B", "C"], 2), "X" if label else "Y"]
            samples.append(
                {"patient_id": f"p{patient}", "conditions": codes, "label": label}
            )
        return samples


class NoPatientTask(CodesTask):
    """Samples without a ``patient_id``, which ``SampleDataset`` allows."""

    task_name: str = "rq7_no_patient"

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        samples = super().__call__(patient)
        return [{k: v for k, v in s.items() if k != "patient_id"} for s in samples]


class ClassesTask(CodesTask):
    """A three-class label, which has no details."""

    task_name: str = "rq7_classes"
    output_schema: ClassVar[dict[str, Any]] = {"label": "multiclass"}

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        samples = super().__call__(patient)
        return [{**s, "label": (patient + i) % 3} for i, s in enumerate(samples)]


class HourlyTask(BaseTask):
    """A label per hour, as in the YAIB sepsis and kidney injury tasks."""

    task_name: str = "rq7_hourly"
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": ("jagged", {"levels": [{"ordering": "series", "values": [2]}]})
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "label": ("timeseries_binary", {"timeline": ["dynamic"]})
    }

    def __call__(self, patient: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(patient)
        hours = 3 + patient % 3
        time = [float(hour) for hour in range(hours)]
        labels = (rng.random(hours) < 0.4).astype(float)
        values = np.stack([labels + rng.normal(size=hours), rng.normal(size=hours)], 1)
        return [
            {
                "patient_id": f"p{patient}",
                "dynamic": {"time": time, "values": values},
                "label": {"time": time, "values": labels[:, None].tolist()},
            }
        ]


class SyntheticDataset:
    """80 patients, split and fitted on the training part like a BaseDataset."""

    def __init__(self, dev=False, cache_dir=None):
        self.patients = range(80)

    def set_task(self, task, split):
        samples = [task(patient) for patient in self.patients]
        parts, fitted = [], {}
        for part in split.split_indices({f"p{p}": [p] for p in self.patients}):
            dataset = create_sample_dataset(
                [sample for patient in part for sample in samples[patient]],
                task.input_schema,
                task.output_schema,
                in_memory=False,
                **fitted,
            )
            fitted = fitted or {
                "input_processors": dataset.input_processors,
                "output_processors": dataset.output_processors,
            }
            parts.append(dataset)
        return parts


class OtherModeMLP(MLP):
    """Trained on a binary label, but does not report a binary mode."""

    mode = "score"


def small_space() -> SearchSpace:
    dim = Param("int", 8, 8, default=8)
    return SearchSpace(
        models={
            "LogisticRegression": ModelSpec(
                "pyhealth.models.LogisticRegression", {"embedding_dim": dim}, rung=1
            )
        },
        train_params={
            "epochs": Param("int", 1, 1, default=1),
            "lr": Param("float", 1e-3, 1e-2, log=True, default=5e-3),
            "weight_decay": Param("float", 1e-6, 1e-4, log=True, default=1e-6),
            "batch_size": Param("choice", choices=(16,), default=16),
            "patience": Param("int", 1, 1, default=1),
        },
    )


class TestTranslationBenchmark(unittest.TestCase):
    """Real training runs on synthetic patients."""

    MLP: ClassVar[dict[str, Any]] = {
        "id": "mlp",
        "version": "v1",
        "target": "pyhealth.models.MLP",
        "params": {"embedding_dim": 8, "hidden_dim": 8, "n_layers": 1},
    }

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patcher = mock.patch.object(tempfile, "tempdir", folder.name)
        patcher.start()  # the sample datasets make their own temporary folders
        self.addCleanup(patcher.stop)

    def task(self, *models, target=CodesTask, metrics=("roc_auc", "pr_auc")):
        return {
            "task": {
                "id": "dka",
                "target": target,
                "dataset": {"target": SyntheticDataset},
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.4, 0.1, 0.5], "seeds": [42, 1337]},
            },
            "training": {
                "batch_size": 16,
                "epochs": 2,
                "metrics": list(metrics),
                "optimizer": {"params": {"lr": 0.01}},
                "trainer": {"monitor": "loss", "monitor_criterion": "min"},
            },
            "models": models,
        }

    def run_benchmark(self, cls, name, task, **kwargs):
        env = {"paths": {"output_dir": str(self.root / name / "m4")}}
        for result in cls(env, [task], **kwargs).run().values():
            self.assertEqual(result.status, "success", result.metadata)
        results = load_results(self.root / name)
        self.assertEqual(len(results), len(task["models"]))
        return results

    def assert_details_match_metrics(self, result):
        for entry in result.seeds.values():
            for name in ("roc_auc", "pr_auc"):
                estimate = entry["translation"]["metrics"][name]["estimate"]
                self.assertAlmostEqual(estimate, entry["metrics"][name], 4)

    def improver(self):
        return autoimprove_model_entry(
            model_id="auto",
            version="v1",
            config={
                "search": {"proposals_per_round": 1},
                "budget": {"rounds": 1, "patience": 1},
                "evaluation": {"check": False},
            },
            space={"target": f"{__name__}.small_space", "params": {}},
            n_boot=5,
        )

    def test_adds_details_and_changes_nothing_else(self):
        task = self.task(self.MLP, self.improver())
        plain = self.run_benchmark(ModelBenchmark, "plain", task)
        ours = self.run_benchmark(TranslationBenchmark, "ours", task, n_boot=10)
        for a, b in zip(plain, ours, strict=True):
            self.assert_details_match_metrics(b)
            for entry in b.seeds.values():
                entry.pop("translation")
        self.assertEqual(plain, ours)

        ours = load_results(self.root / "ours")
        # Both kinds of model were tested on the same patients.
        cohorts = [[s["translation"]["cohort"] for s in r.seeds.values()] for r in ours]
        self.assertEqual(cohorts[0], cohorts[1])
        for path in (self.root / "ours").rglob("result.json"):
            self.assertNotRegex(path.read_text(), r"\bp\d+\b")  # no patient ids

    def test_hourly_labels(self):
        model = {
            "id": "gru",
            "version": "v1",
            "target": "pyhealth.models.RNN_V2",
            "params": {
                "embedding_dim": {"dynamic": [{"values": 8}]},
                "hidden_dim": 8,
            },
        }
        task = self.task(model, target=HourlyTask)
        (result,) = self.run_benchmark(TranslationBenchmark, "hourly", task, n_boot=5)
        self.assert_details_match_metrics(result)

    def test_other_label_kinds_get_no_details(self):
        task = self.task(self.MLP, target=ClassesTask, metrics=["accuracy"])
        (result,) = self.run_benchmark(TranslationBenchmark, "classes", task)
        self.assertEqual({tuple(s) for s in result.seeds.values()}, {("metrics",)})

    def run_counting(self, cls, name, task, **kwargs):
        """The one result, and how many times its model was run for it."""
        with mock.patch.object(
            ModelBenchmark, "_evaluate_one", autospec=True,
            side_effect=ModelBenchmark._evaluate_one,
        ) as evaluate_one:
            (result,) = self.run_benchmark(cls, name, task, **kwargs)
        return result, evaluate_one.call_count

    def test_plain_results_in_the_same_folder_are_run_again_once(self):
        task = self.task(self.MLP)
        plain, _ = self.run_counting(ModelBenchmark, "same", task)
        self.assertNotIn("translation", plain.seeds["42"])
        ours, runs = self.run_counting(TranslationBenchmark, "same", task, n_boot=5)
        self.assertEqual(runs, 1)
        self.assert_details_match_metrics(ours)
        # The complete result is reused, by either benchmark.
        for cls in (TranslationBenchmark, ModelBenchmark):
            self.assertEqual(self.run_counting(cls, "same", task), (ours, 0))

    def test_failed_rerun_keeps_the_plain_result(self):
        task = self.task(self.MLP)
        self.run_benchmark(ModelBenchmark, "kept", task)
        folder = self.root / "kept" / "m4"

        def files():
            return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}

        before = files()
        self.assertIn(folder / "dka" / "mlp" / "seed42" / "best.ckpt", before)
        env = {"paths": {"output_dir": str(folder)}}
        with mock.patch.object(
            TranslationBenchmark, "_describe", side_effect=RuntimeError("no details")
        ):
            (result,) = TranslationBenchmark(env, [task]).run().values()
        self.assertEqual(result.status, "failed")
        self.assertIn("no details", result.metadata["error"])
        self.assertEqual(files(), before)
        # The next run tries again, and leaves only its own files.
        ours, runs = self.run_counting(TranslationBenchmark, "kept", task, n_boot=5)
        self.assertEqual(runs, 1)
        self.assert_details_match_metrics(ours)
        self.assertEqual([p.name for p in folder.iterdir()], ["dka"])
        self.assertEqual([p.name for p in (folder / "dka").iterdir()], ["mlp"])
        self.assertEqual(files().keys(), before.keys())

    def test_result_with_details_for_some_seeds_is_run_again(self):
        task = self.task(self.MLP)
        self.run_benchmark(TranslationBenchmark, "part", task, n_boot=5)
        (path,) = (self.root / "part").rglob("result.json")
        data = json.loads(path.read_text())
        del data["metadata"]["seeds"]["1337"]["translation"]
        path.write_text(json.dumps(data))
        ours, runs = self.run_counting(TranslationBenchmark, "part", task, n_boot=5)
        self.assertEqual(runs, 1)
        self.assert_details_match_metrics(ours)

    def test_withheld_details_are_reused(self):
        task = self.task(self.MLP)
        kwargs = {"n_boot": 5, "min_count": 1000}
        first, _ = self.run_counting(TranslationBenchmark, "few", task, **kwargs)
        self.assertEqual(first.seeds["42"]["translation"], {"suppressed": True})
        again = self.run_counting(TranslationBenchmark, "few", task, **kwargs)
        self.assertEqual(again, (first, 0))

    def test_plain_results_of_other_label_kinds_are_reused(self):
        task = self.task(self.MLP, target=ClassesTask, metrics=["accuracy"])
        plain, _ = self.run_counting(ModelBenchmark, "classes", task)
        ours = self.run_counting(TranslationBenchmark, "classes", task)
        self.assertEqual(ours, (plain, 0))

    def test_model_without_a_binary_mode_is_run_again_only_once(self):
        task = self.task({**self.MLP, "target": OtherModeMLP})
        self.run_benchmark(ModelBenchmark, "mode", task)
        for expected in (1, 0):
            ours, runs = self.run_counting(TranslationBenchmark, "mode", task)
            self.assertEqual(runs, expected)
            self.assertIsNone(ours.seeds["42"]["translation"])
        config = {**CONFIG, "families": {"MLP": ["mlp"]}}
        value = build_translation_report([ours], config).rows[0]["metrics"]["roc_auc"]
        self.assertIsNotNone(value["estimate"])
        self.assertIsNone(value["lower"])

    def test_samples_without_patient_ids_get_no_details(self):
        task = self.task(self.MLP, self.improver(), target=NoPatientTask)
        with self.assertLogs("pyhealth.benchmarks.translation", "WARNING") as logs:
            results = self.run_benchmark(TranslationBenchmark, "no_ids", task)
        self.assertEqual(len(logs.output), 4)  # two models, two seeds
        for result in results:
            for entry in result.seeds.values():
                self.assertIsNone(entry["translation"])
                self.assertIsNotNone(entry["metrics"]["roc_auc"])
        with mock.patch.object(ModelBenchmark, "_evaluate_one") as evaluate_one:
            again = self.run_benchmark(TranslationBenchmark, "no_ids", task)
        evaluate_one.assert_not_called()
        self.assertEqual(again, results)

    def test_keeps_a_plain_result_whose_task_cannot_be_built(self):
        task = self.task(self.MLP)
        plain, _ = self.run_counting(ModelBenchmark, "gone", task)
        task["task"]["target"] = "pyhealth.tasks.NoSuchTask"
        with self.assertLogs("pyhealth.benchmarks.translation", "ERROR"):
            ours = self.run_counting(TranslationBenchmark, "gone", task)
        self.assertEqual(ours, (plain, 0))

    def test_works_without_an_output_folder(self):
        bench = TranslationBenchmark({}, [self.task(self.MLP)], n_boot=2)
        (result,) = bench.run().values()
        self.assertEqual(result.status, "success", result.metadata)
        self.assertIn("translation", result.metadata["seeds"]["42"])

    def test_fails_if_the_checkpoint_is_not_the_tested_model(self):
        original = ModelBenchmark._train_and_test

        def other_loss(*args, **kwargs):
            scores = original(*args, **kwargs)
            return {**scores, "loss": scores["loss"] + 0.1}

        with mock.patch.object(ModelBenchmark, "_train_and_test", other_loss):
            bench = TranslationBenchmark({}, [self.task(self.MLP)], n_boot=2)
            (result,) = bench.run().values()
        self.assertEqual(result.status, "failed")
        self.assertIn("cannot be described", result.metadata["error"])


if __name__ == "__main__":
    unittest.main()
