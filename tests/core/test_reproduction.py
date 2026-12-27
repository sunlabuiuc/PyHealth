"""Synthetic tests for reproduction configuration, scoring and execution."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import yaml

from pyhealth.benchmarks import ModelBenchmark, Result
from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import BaseDataset, PhysioNet2012Dataset
from pyhealth.models import RNN, LogisticRegression
from pyhealth.reproductions import (
    ModelReproduction,
    Reproduction,
    load_experiment,
    validation,
)
from pyhealth.reproductions import __main__ as cli
from pyhealth.reproductions import (
    metrics as scoring,
)
from pyhealth.reproductions.checkpoints import SavedRun
from pyhealth.reproductions.results import collect_scores, compare
from pyhealth.tasks import BaseTask, PhysioNet2012Mortality
from pyhealth.trainer import Trainer


class TestReproduction(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "experiment.yaml"
        self.config = {
            "paper": {
                "title": "Synthetic binary study",
                "citation": "Example A. Synthetic binary study. 2025.",
                "dataset": "Test cohort",
                "task": "Test outcome",
                "metrics": [
                    {"name": "roc_auc", "reported_value": 0.84},
                    {"name": "pr_auc", "reported_value": 0.52},
                ],
            },
            "controls": {
                "dataset": "PhysioNet2012Dataset",
                "task": "PhysioNet2012Mortality",
                "split": {"strategy": "patient", "ratios": [0.8, 0.1, 0.1]},
                "deviations": [],
                "seeds": [42, 1337],
            },
            "reproduction": {"model": "pyhealth.models.rnn.RNN"},
            "baseline": {"model": "logistic_regression"},
        }

    def load(self):
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        return load_experiment(self.path)

    def test_saved_run_rejects_incompatible_experiment(self):
        run = Reproduction(self.load())
        root = self.path.parent
        (root / "result.json").write_text(
            json.dumps({"configuration": run.plan("revision"), "commit": "revision"})
        )
        for field in ("task", "split", "models"):
            requested = run.plan()
            if field == "task":
                requested["task"]["params"] = {"total_hours": 24}
            elif field == "split":
                requested["split"]["params"]["seeds"] = [42]
            else:
                requested["models"][0]["params"] = {"hidden_dim": 32}
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, f"Saved {field} differ"),
            ):
                SavedRun(root, requested)

    def test_saved_run_requires_each_best_checkpoint(self):
        plan = Reproduction(self.load()).plan("revision")
        root = self.path.parent
        (root / "result.json").write_text(
            json.dumps({"configuration": plan, "commit": "revision"})
        )
        for role in ["reproduction", "baseline"]:
            for seed in [42, 1337]:
                folder = root / "PhysioNet2012Mortality" / role / f"seed{seed}"
                folder.mkdir(parents=True)
                (folder / "best.ckpt").touch()
                (folder / "processors.pkl").touch()
                (folder / "split.json").touch()
        (root / "cache").mkdir()
        for key, invalid in [
            ("commit", True),
            ("commit", " "),
            ("mode", "draft"),
            ("mode", "evaluation"),
        ]:
            (root / "result.json").write_text(
                json.dumps({"commit": "revision", "configuration": plan, key: invalid})
            )
            with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                SavedRun(root, plan)
        (root / "result.json").write_text(
            json.dumps({"commit": "revision", "configuration": plan})
        )
        for name in ("processors.pkl", "split.json"):
            (folder / name).unlink()
            with self.assertRaisesRegex(ValueError, name):
                SavedRun(root, plan)
            (folder / name).touch()
        saved = SavedRun(root, plan)
        with (
            patch("pyhealth.reproductions.checkpoints.Trainer") as trainer,
            patch("pyhealth.reproductions.checkpoints.get_dataloader"),
            patch("pyhealth.reproductions.checkpoints._resolve"),
        ):
            trainer.return_value.evaluate.return_value = {"roc_auc": 0.8}
            self.assertEqual(
                saved.evaluate("baseline", 42, None, None, "cpu"), {"roc_auc": 0.8}
            )
            trainer.return_value.train.assert_not_called()
            self.assertEqual(
                Path(trainer.call_args.kwargs["checkpoint_path"]),
                saved.seed_dir("baseline", 42) / "best.ckpt",
            )
        (folder / "best.ckpt").rename(folder / "last.ckpt")
        with self.assertRaisesRegex(
            ValueError, "baseline seed 1337: missing best.ckpt"
        ):
            SavedRun(root, plan)

    def test_evaluation_input_is_exclusive(self):
        experiment = Reproduction(self.load())
        root = self.path.parent
        with self.assertRaisesRegex(ValueError, "exactly one"):
            experiment.run(data_root=root, evaluate_from=root, output_dir=root)
        for option in [["--data-root", str(root)], ["--validate-only"]]:
            with (
                self.subTest(option=option),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.main([str(self.path), "--evaluate-from", str(root), *option])
            self.assertEqual(error.exception.code, 2)

    def test_python_plan_is_independent_of_execution_paths(self):
        reproduction = Reproduction(self.load())
        plan = reproduction.plan("revision")
        self.assertEqual(plan["training"]["metrics"], ["roc_auc", "pr_auc"])
        self.assertEqual(
            [model["version"] for model in plan["models"]], ["revision"] * 2
        )
        plan["task"]["dataset"]["root"] = "private"
        self.assertNotIn("root", reproduction.plan()["task"]["dataset"])
        with self.assertRaisesRegex(ValueError, "paper metrics"):
            Reproduction(self.load(), exclude_paper_gap=["unknown"])

    def test_validate_only(self):
        experiment = self.load()
        self.assertEqual(experiment.metric_names, ["roc_auc", "pr_auc"])
        output = io.StringIO()
        with (
            patch.object(PhysioNet2012Dataset, "__init__") as data,
            patch.object(RNN, "__init__") as port,
            patch.object(LogisticRegression, "__init__") as baseline,
            patch.object(ModelBenchmark, "run") as run,
            patch.object(
                scoring, "get_metrics_fn", wraps=scoring.get_metrics_fn
            ) as scorer,
            redirect_stdout(output),
        ):
            cli.main([str(self.path), "--validate-only"])
        scorer.assert_called_once_with("binary")
        for method in (data, port, baseline, run):
            method.assert_not_called()
        self.assertIn("Synthetic binary study", output.getvalue())
        self.assertIn("passed", output.getvalue())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_constructor_settings(self):
        controls = self.config["controls"]
        controls["dataset"] = {
            "name": controls["dataset"],
            "params": {"tables": ["events"]},
        }
        controls["task"] = {"name": controls["task"], "params": {"total_hours": 24}}
        self.config["reproduction"]["params"] = {"hidden_dim": 32}
        self.config["baseline"]["params"] = {"embedding_dim": 16}
        plan = Reproduction(self.load()).plan()
        self.assertEqual(plan["task"]["dataset"]["tables"], ["events"])
        self.assertEqual(plan["task"]["params"], {"total_hours": 24})
        self.assertEqual(plan["models"][0]["params"], {"hidden_dim": 32})
        self.assertEqual(plan["models"][1]["params"], {"embedding_dim": 16})
        for key in [
            "dataset",
            "root",
            "dev",
            "cache_dir",
            "target",
            "device",
            "rnn_type",
            "_private",
        ]:
            self.config["baseline"]["params"] = {key: "override"}
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load()

    def test_params_allow_public_identifiers_and_uris(self):
        params = {
            "label": "ICD9/CM",
            "sources": ["https://example.org/codes", "urn:example:codes", r"A\B"],
        }
        self.config["reproduction"]["params"] = params
        self.assertEqual(self.load().reproduction.params, params)

    def test_params_reject_local_paths(self):
        for path in (
            "/tmp/data",
            "~/data",
            "./data",
            "../data",
            r"..\data",
            r"C:\data",
            "d:/data",
            r"\\server\share",
            "file:///tmp/data",
        ):
            for value in (path, ["ICD9/CM", path]):
                self.config["reproduction"]["params"] = {"source": value}
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex(ValueError, "Local paths"),
                ):
                    self.load()

    def test_one_metric_and_gru(self):
        self.config["paper"]["metrics"].pop()
        self.config["reproduction"]["model"] = "pyhealth.models.LogisticRegression"
        self.config["baseline"]["model"] = "gru"
        experiment = self.load()
        self.assertEqual(
            experiment.baseline.benchmark_config(),
            {"target": "pyhealth.models.RNN", "params": {"rnn_type": "GRU"}},
        )
        validation.preflight(experiment)
        self.config["baseline"]["params"] = {"rnn_type": "LSTM"}
        with self.assertRaisesRegex(ValueError, "rnn_type"):
            self.load()

    def test_split_translation(self):
        controls = self.config["controls"]
        controls["seeds"] = [0, 2**32 - 1]
        controls["split"]["ratios"] = [0.6, 0.25, 0.15]
        split = self.load().controls.benchmark_split()
        self.assertEqual(
            split,
            {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.6, 0.25, 0.15], "seeds": [0, 2**32 - 1]},
            },
        )
        params = split["params"]
        for seed in params.pop("seeds"):
            splitter = _resolve(split["target"])(seed=seed, **params)
            parts = splitter.split_indices({str(i): [i] for i in range(20)})
            self.assertEqual([len(part) for part in parts], [12, 5, 3])

    def test_split_mapping_required(self):
        for split in [
            "patient",
            {},
            {"strategy": "patient"},
            {"ratios": [0.8, 0.1, 0.1]},
            {"strategy": "official", "ratios": [0.8, 0.1, 0.1]},
        ]:
            self.config["controls"]["split"] = split
            with (
                self.subTest(split=split),
                self.assertRaisesRegex(ValueError, "controls.split"),
            ):
                self.load()

    def test_invalid_ratios(self):
        for ratios in [
            [0.9, 0.1],
            [0.25] * 4,
            [0.9, 0.1, 0],
            [0.9, 0.2, -0.1],
            [0.7, 0.2, 0.100002],
            [0.7, 0.2, 0.099998],
            [0.8, 0.1, float("nan")],
            [0.8, 0.1, float("inf")],
            [True, 0.1, 0.1],
            ["0.8", 0.1, 0.1],
        ]:
            self.config["controls"]["split"]["ratios"] = ratios
            with (
                self.subTest(ratios=ratios),
                self.assertRaisesRegex(ValueError, "controls.split.ratios"),
            ):
                self.load()
        self.config["controls"]["split"]["ratios"] = [0.7, 0.2, 0.1000005]
        self.load()

    def test_deviations(self):
        controls = self.config["controls"]
        del controls["deviations"]
        self.assertEqual(self.load().controls.deviations, [])
        controls["deviations"] = ["  Different cohort  ", "Shorter follow-up"]
        self.assertEqual(
            self.load().controls.deviations, ["Different cohort", "Shorter follow-up"]
        )
        for value in ["text", ["  "], [False], None]:
            controls["deviations"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "controls.deviations"),
            ):
                self.load()

    def test_invalid_fields(self):
        for section, field, value in [
            ("paper", "title", "  "),
            ("paper", "citation", ""),
            ("paper", "metrics", []),
            ("paper", "metrics", self.config["paper"]["metrics"] * 2),
            ("controls", "seeds", []),
            ("controls", "seeds", [42, 42]),
            ("controls", "seeds", [True]),
            ("controls", "seeds", [-1]),
            ("controls", "seeds", [2**32]),
            ("controls", "split", "unknown"),
            ("baseline", "model", "unknown"),
            ("controls", "output_dir", "/tmp"),
            ("controls", "typo", 1),
        ]:
            with (
                self.subTest(field=field, value=value),
                patch.dict(self.config[section], {field: value}),
                self.assertRaisesRegex(ValueError, field),
            ):
                self.load()
        del self.config["paper"]["citation"]
        with self.assertRaisesRegex(ValueError, "citation"):
            self.load()

    def test_invalid_metric(self):
        metric = self.config["paper"]["metrics"][0]
        for value in [True, ".85", float("nan"), float("inf"), None]:
            metric["reported_value"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "reported_value"),
            ):
                self.load()

    def test_duplicate_yaml_field(self):
        for content, key in [
            ("paper: {}\npaper: {}", "paper"),
            ("paper:\n  title: X\n  title: Y", "title"),
            ("paper:\n  metrics:\n    - {name: a, name: b}", "name"),
            ("controls:\n  split: {ratios: [], ratios: []}", "ratios"),
        ]:
            self.path.write_text(content, encoding="utf-8")
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(
                    ValueError, f"unique string key at line .*{key}"
                ),
            ):
                load_experiment(self.path)

    def test_invalid_targets(self):
        for section, field, value in [
            ("controls", "task", "_Private"),
            ("controls", "task", "pyhealth.tasks.PhysioNet2012Mortality"),
            ("controls", "dataset", "MissingDataset"),
            ("controls", "dataset", "PatientSplit"),
            ("reproduction", "model", "RNN"),
            ("reproduction", "model", "pyhealth.models._Private"),
            ("reproduction", "model", "pyhealth.tasks.PhysioNet2012Mortality"),
        ]:
            with (
                self.subTest(value=value),
                patch.dict(self.config[section], {field: value}),
                self.assertRaisesRegex(ValueError, f"{section}.{field}"),
            ):
                validation.preflight(self.load())

    def test_binary_processor_options(self):
        schema = {"label": ("binary", {"pos_weight": "balanced"})}
        with patch.object(PhysioNet2012Mortality, "output_schema", schema):
            validation.preflight(self.load())

    def test_probe_context_error(self):
        with patch.object(scoring, "get_metrics_fn") as get_scorer:
            get_scorer.return_value.side_effect = RuntimeError("missing model context")
            with self.assertRaisesRegex(
                ValueError, "binary preflight unsupported: missing model context"
            ) as error:
                validation.preflight(self.load())
            self.assertIsInstance(error.exception.__cause__, RuntimeError)

    def test_unsupported_output(self):
        for schema in [{}, {"a": "tensor"}, {"a": "binary", "b": "binary"}]:
            with (
                self.subTest(schema=schema),
                patch.object(PhysioNet2012Mortality, "output_schema", schema),
                self.assertRaisesRegex(ValueError, "unsupported output"),
            ):
                validation.preflight(self.load())

    def test_invalid_metric_exits_before_benchmark(self):
        self.config["paper"]["metrics"][1]["name"] = "roc_auc_macro"
        self.load()
        errors = io.StringIO()
        with (
            patch.object(ModelBenchmark, "run") as run,
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as caught,
        ):
            cli.main([str(self.path), "--validate-only"])
        run.assert_not_called()
        self.assertNotEqual(caught.exception.code, 0)
        self.assertIn("paper.metrics[1].name", errors.getvalue())
        self.assertIn(
            "Unknown metric for binary classification: roc_auc_macro", errors.getvalue()
        )

    def test_missing_score(self):
        with patch.object(scoring, "get_metrics_fn") as get_scorer:
            get_scorer.return_value.return_value = {"roc_auc": 0.75}
            with self.assertRaisesRegex(ValueError, "omitted 'pr_auc'"):
                validation.preflight(self.load())
            get_scorer.return_value.assert_called_once()

    def test_no_output_on_validation_or_invalid_parent(self):
        self.load()
        output = self.path.parent / "runs"
        args = [
            str(self.path),
            "--data-root",
            str(self.path.parent),
            "--output-dir",
            str(output),
        ]
        with (
            patch.object(ModelBenchmark, "run") as run,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            cli.main([str(self.path), "--output-dir", str(output), "--validate-only"])
            with self.assertRaises(SystemExit):
                cli.main(args + ["--validate-only"])
            self.assertFalse(output.exists())
            output.write_text("existing file")
            with self.assertRaises(SystemExit):
                cli.main(args)
            self.assertEqual(output.read_text(), "existing file")
            run.assert_not_called()

    def test_export_requires_clean_training_and_evaluation_sources(self):
        self.load()
        root = self.path.parent
        args = [str(self.path), "--export", "--output-dir", str(root / "runs")]
        with (
            patch.object(cli, "EXPORT_ROOT", root / "export"),
            patch("pyhealth.reproductions.base._source_revision") as revision,
            patch("pyhealth.reproductions.base.SavedRun") as saved,
            patch.object(ModelBenchmark, "run") as train,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
        ):
            revision.return_value = ("revision", True)
            with self.assertRaises(SystemExit):
                cli.main(args + ["--data-root", str(root)])
            self.assertIn("clean pyhealth/", errors.getvalue())
            revision.return_value = ("revision", False)
            for modified in (True, None):
                saved.return_value.training_modified = modified
                with self.subTest(modified=modified), self.assertRaises(SystemExit):
                    cli.main(args + ["--evaluate-from", str(root / "saved")])
            self.assertIn("trained with clean", errors.getvalue())
            train.assert_not_called()
            saved.return_value.rescore.assert_not_called()
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "export").exists())

    def test_existing_export_stops_before_training(self):
        self.load()
        destination = (
            self.path.parent
            / "PhysioNet2012Dataset"
            / "PhysioNet2012Mortality"
            / "pyhealth.models.rnn.RNN"
            / "result.json"
        )
        destination.parent.mkdir(parents=True)
        destination.write_text("existing")
        with (
            patch.object(cli, "EXPORT_ROOT", self.path.parent),
            patch.object(Reproduction, "run") as run,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            cli.main([str(self.path), "--export", "--data-root", str(self.path.parent)])
        run.assert_not_called()
        self.assertEqual(destination.read_text(), "existing")

    def test_invalid_membership(self):
        from pyhealth.reproductions.results import _partition

        for ids in [["p", "p"], [True], [{}], [[]]]:
            self.path.write_text(
                json.dumps({"train": ids, "val": ["v"], "test": ["t"]})
            )
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                _partition(self.path)

    def test_checkpoint_required_only_for_reproduction(self):
        task = Reproduction(self.load()).plan("version")
        args = (task, task["models"][0], 42, (None, None, None), self.path.parent)
        with (
            patch("pyhealth.datasets.get_dataloader"),
            patch("pyhealth.trainer.Trainer") as trainer,
            patch("pyhealth.reproductions.model._resolve"),
            patch("pyhealth.benchmarks.model._resolve"),
        ):
            model = trainer.return_value
            model.evaluate.return_value = {"roc_auc": 0.9}
            with self.assertRaisesRegex(ValueError, "best.ckpt"):
                ModelReproduction({}, [task])._train_and_test(*args)
            model.evaluate.assert_not_called()
            self.assertEqual(
                ModelBenchmark({}, [task])._train_and_test(*args), {"roc_auc": 0.9}
            )

    def test_processor_class_and_sequences(self):
        from pyhealth.processors import MultiLabelProcessor

        for mode, key in [
            (MultiLabelProcessor, "roc_auc_macro"),
            ("timeseries_binary", "f1"),
            ("timeseries_regression", "mae"),
        ]:
            with (
                self.subTest(mode=mode),
                patch.object(PhysioNet2012Mortality, "output_schema", {"y": mode}),
            ):
                self.config["paper"]["metrics"] = [{"name": key, "reported_value": 0.7}]
                validation.preflight(self.load())
                self.assertIn(key, scoring.DIRECTIONS)
                self.config["paper"]["metrics"][0]["name"] = "unsupported"
                with self.assertRaisesRegex(ValueError, "Unknown metric"):
                    validation.preflight(self.load())

    def test_modes(self):
        for mode, valid, invalid in [
            ("multiclass", "roc_auc_macro_ovr", "mse"),
            ("multilabel", "roc_auc_macro", "mae"),
            ("regression", "mae", "roc_auc"),
        ]:
            with (
                self.subTest(mode=mode),
                patch.object(PhysioNet2012Mortality, "output_schema", {"label": mode}),
            ):
                self.config["paper"]["metrics"] = [
                    {"name": valid, "reported_value": 0.7}
                ]
                validation.preflight(self.load())
                self.config["paper"]["metrics"][0]["name"] = invalid
                with self.assertRaisesRegex(ValueError, "Unknown metric"):
                    validation.preflight(self.load())
        with self.assertRaisesRegex(ValueError, "requires model-specific"):
            scoring._probe("multilabel", ["ddi"])

    def test_comparisons(self):
        scores = {
            "reproduction": {
                "42": {
                    "roc_auc": 0.75,
                    "brier": 0.2,
                    "oe_ratio": 0.9,
                    "calibration_intercept": -0.1,
                    "accuracy": 0.6,
                }
            },
            "baseline": {
                "42": {
                    "accuracy": 0.4,
                    "calibration_intercept": 0.1,
                    "oe_ratio": 1.3,
                    "brier": 0.1,
                    "roc_auc": 0.5,
                }
            },
        }
        rows = compare(
            scores, dict.fromkeys(scores["reproduction"]["42"], 0.8), {"accuracy"}
        )
        self.assertEqual(rows["roc_auc"]["winner"], "reproduction")
        self.assertAlmostEqual(rows["roc_auc"]["port_minus_paper"], -0.05)
        self.assertAlmostEqual(rows["brier"]["port_minus_baseline"], 0.1)
        self.assertEqual(rows["brier"]["winner"], "baseline")
        self.assertEqual(rows["oe_ratio"]["winner"], "reproduction")
        self.assertEqual(rows["calibration_intercept"]["winner"], "tie")
        self.assertEqual(rows["accuracy"]["winner"], "reproduction")
        self.assertIsNone(rows["accuracy"]["port_minus_paper"])

    def test_incomplete_scores(self):
        task = Reproduction(self.load()).plan("version")
        bench = ModelBenchmark({}, [task])
        port, baseline = bench.run_configs

        def success():
            return Result(
                "success",
                {"roc_auc": {"mean": 0.7}},
                {
                    "seeds": {
                        str(s): {"metrics": {"pr_auc": 0.4, "roc_auc": 0.7}}
                        for s in (42, 1337)
                    }
                },
            )

        for value in [None, False, float("nan"), float("inf"), "0.4"]:
            results = {port: success(), baseline: success()}
            results[baseline].metadata["seeds"]["1337"]["metrics"]["roc_auc"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "baseline seed 1337.*roc_auc"),
            ):
                collect_scores(results, task, self.path.parent)
        results = {port: success(), baseline: success()}
        del results[baseline].metadata["seeds"]["42"]["metrics"]["pr_auc"]
        with self.assertRaisesRegex(ValueError, "baseline seed 42.*pr_auc"):
            collect_scores(results, task, self.path.parent)
        del results[baseline].metadata["seeds"]["42"]
        with self.assertRaisesRegex(ValueError, "expected seeds"):
            collect_scores(results, task, self.path.parent)
        results[baseline] = Result(
            "failed", {}, {"error_type": "RuntimeError", "error": "original error"}
        )
        with self.assertRaisesRegex(
            ValueError, "baseline: RuntimeError: original error"
        ):
            collect_scores(results, task, self.path.parent)
        del results[baseline]
        with self.assertRaisesRegex(ValueError, "baseline: expected exactly one"):
            collect_scores(results, task, self.path.parent)

    def test_cached_partial_mean_is_rejected(self):
        task = Reproduction(self.load()).plan("unchanged")
        root = self.path.parent
        bench = ModelBenchmark({"paths": {"output_dir": str(root)}}, [task])
        for ev in bench.run_configs:
            folder = bench.run_output_dir(ev, root)
            folder.mkdir(parents=True)
            partial = ev.params["model_id"] == "baseline"
            cached = {
                "version": "unchanged",
                "metrics": {"roc_auc": {"mean": 0.7, "std": 0}},
                "metadata": {
                    "seeds": {
                        "42": {"metrics": {"roc_auc": 0.7, "pr_auc": 0.5}},
                        "1337": {
                            "metrics": {
                                "roc_auc": None if partial else 0.7,
                                "pr_auc": 0.5,
                            }
                        },
                    }
                },
            }
            (folder / "result.json").write_text(json.dumps(cached))
        with patch.object(bench, "_load_dataset") as load:
            results = bench.run()
        load.assert_not_called()
        with self.assertRaisesRegex(ValueError, "baseline seed 1337.*roc_auc"):
            collect_scores(results, task, root)

    def test_isolated_runs_and_export(self):
        self.load()
        base = self.path.parent
        args = [
            str(self.path),
            "--data-root",
            str(base),
            "--output-dir",
            str(base / "runs"),
        ]
        partitions = {"train": ["private1"], "val": ["private2"], "test": ["private3"]}
        bad_score = False

        def fake_run(bench):
            results = {}
            for ev, (task, model) in bench.run_configs.items():
                out = bench.run_output_dir(ev, Path(bench.env["paths"]["output_dir"]))
                seeds = {}
                for seed in task["split"]["params"]["seeds"]:
                    folder = out / f"seed{seed}"
                    folder.mkdir(parents=True)
                    groups = (
                        partitions
                        if model["id"] == "baseline"
                        else {
                            "train": ["private1"],
                            "val": ["private2"],
                            "test": ["private3"],
                        }
                    )
                    (folder / "split.json").write_text(json.dumps(groups))
                    score = 0.75 if seed == 42 else 0.5
                    if bad_score and model["id"] == "baseline" and seed == 1337:
                        score = None
                    seeds[str(seed)] = {
                        "metrics": {"pr_auc": 0.2, "roc_auc": score, "loss": 123}
                    }
                results[ev] = Result(
                    "success", {}, {"seeds": seeds, "secret": "private1"}
                )
            return results

        export = base / "export"
        with (
            patch.object(ModelBenchmark, "run", fake_run),
            patch.object(cli, "EXPORT_ROOT", export),
            patch(
                "pyhealth.reproductions.base._source_revision",
                return_value=("revision", False),
            ) as revision,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            cli.main(args)
            (first,) = (base / "runs").iterdir()
            original = (first / "result.json").read_text()
            self.assertEqual(
                json.loads(original)["summary"]["roc_auc"]["reproduction"], 0.625
            )
            bad_score = True
            with self.assertRaises(SystemExit):
                cli.main(args + ["--export"])
            bad_score = False
            for ids in [[], ["private1"], ["other"]]:
                partitions["test"] = ids
                with self.assertRaises(SystemExit):
                    cli.main(args + ["--export"])
            self.assertFalse(export.exists())
            partitions["test"] = ["private3"]
            self.config["controls"]["seeds"] = [42]
            self.load()
            cli.main(args)
            self.assertEqual(len(list((base / "runs").iterdir())), 6)
            self.assertEqual((first / "result.json").read_text(), original)
            self.config["controls"]["seeds"] = [42, 1337]
            self.load()
            for final_state in (("revision", True), ("other_revision", False)):
                revision.side_effect = [("revision", False), final_state]
                with (
                    self.subTest(final_state=final_state),
                    self.assertRaises(SystemExit),
                ):
                    cli.main(args + ["--export"])
                self.assertFalse(export.exists())
            revision.side_effect = None
            args[-1] = str(base / "other")
            cli.main(args + ["--export", "--exclude-paper-gap", "pr_auc"])
            (path,) = export.rglob("result.json")
            report = json.loads(path.read_text())
            self.assertEqual(
                json.loads(original)["configuration"], report["configuration"]
            )
            self.assertIsNone(report["summary"]["pr_auc"]["port_minus_paper"])
            self.assertNotIn(str(base), path.read_text())
            self.assertNotIn("private1", path.read_text())
            self.assertEqual(
                set(report["scores"]["baseline"]["42"]), {"pr_auc", "roc_auc"}
            )


class SyntheticCohort(BaseDataset):
    def __init__(self, root, **kwargs):
        super().__init__(
            root=root,
            tables=["events"],
            dataset_name="SyntheticCohort",
            config_path=str(Path(root) / "config.yaml"),
            num_workers=1,
            **kwargs,
        )


class SyntheticOutcome(BaseTask):
    task_name = "synthetic_outcome"
    input_schema: ClassVar = {"codes": "sequence"}
    output_schema: ClassVar = {"label": "binary"}

    def __call__(self, patient):
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": event["visit_id"],
                "codes": [event["code"]],
                "label": int(event["label"]),
            }
            for event in patient.get_events("events")
        ]


class TestRun(unittest.TestCase):
    def test_cpu_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text("""version: "1.0"
tables:
  events:
    file_path: events.csv
    patient_id: patient_id
    timestamp: timestamp
    attributes: [visit_id, code, label]
""")
            rows = ["patient_id,timestamp,visit_id,code,label"]
            for i in range(10):
                for label in (0, 1):
                    rows.append(
                        f"private{i},2024-01-01 00:00:00,v{i}_{label},code{label},{label}"
                    )
            (root / "events.csv").write_text("\n".join(rows) + "\n")
            config = {
                "paper": {
                    "title": "Test",
                    "citation": "Synthetic",
                    "dataset": "Synthetic",
                    "task": "Test",
                    "metrics": [
                        {"name": "roc_auc", "reported_value": 0.9},
                        {"name": "pr_auc", "reported_value": 0.8},
                    ],
                },
                "controls": {
                    "dataset": "SyntheticCohort",
                    "task": "SyntheticOutcome",
                    "split": {"strategy": "patient", "ratios": [0.6, 0.2, 0.2]},
                    "seeds": [42, 1337],
                },
                "reproduction": {
                    "model": "pyhealth.models.RNN",
                    "params": {"rnn_type": "GRU"},
                },
                "baseline": {"model": "logistic_regression"},
            }
            path = root / "test.yaml"
            path.write_text(yaml.safe_dump(config))
            output = root / "runs"
            with (
                patch.object(
                    Trainer, "load_ckpt", autospec=True, side_effect=Trainer.load_ckpt
                ) as restore,
                patch(
                    "pyhealth.datasets.SyntheticCohort", SyntheticCohort, create=True
                ),
                patch("pyhealth.tasks.SyntheticOutcome", SyntheticOutcome, create=True),
            ):
                cli.main([str(path), "--data-root", tmp, "--output-dir", str(output)])
            self.assertEqual(restore.call_count, 4)
            self.assertTrue(
                all(
                    Path(call.args[1]).name == "best.ckpt"
                    for call in restore.call_args_list
                )
            )
            (run,) = output.iterdir()
            report = json.loads((run / "result.json").read_text())
            self.assertEqual(
                report["configuration"]["models"][0]["params"]["rnn_type"], "GRU"
            )
            self.assertNotIn("private0", json.dumps(report))
            self.assertNotIn(tmp, json.dumps(report))
            for role in ("reproduction", "baseline"):
                self.assertEqual(set(report["scores"][role]), {"42", "1337"})
                for seed in ("42", "1337"):
                    self.assertEqual(
                        set(report["scores"][role][seed]), {"roc_auc", "pr_auc"}
                    )
                    checkpoint = (
                        run / "SyntheticOutcome" / role / f"seed{seed}" / "best.ckpt"
                    )
                    self.assertTrue(checkpoint.is_file())

            run = run.rename(root / "moved-run")

            def snapshot():
                return {
                    f.relative_to(run): (f.stat().st_size, f.stat().st_mtime_ns)
                    for f in run.rglob("*")
                    if f.is_file()
                }

            report["configuration"]["training"]["epochs"] = 17
            (run / "result.json").write_text(json.dumps(report))
            original = snapshot()
            config["paper"]["metrics"].append({"name": "brier", "reported_value": 0.15})
            path.write_text(yaml.safe_dump(config))
            with (
                patch(
                    "pyhealth.datasets.SyntheticCohort", SyntheticCohort, create=True
                ),
                patch("pyhealth.tasks.SyntheticOutcome", SyntheticOutcome, create=True),
                patch.object(
                    Trainer, "train", side_effect=AssertionError("unexpected training")
                ),
                patch.object(
                    SyntheticCohort,
                    "__init__",
                    side_effect=AssertionError("raw dataset loaded"),
                ),
                patch.object(
                    Trainer, "load_ckpt", autospec=True, side_effect=Trainer.load_ckpt
                ) as reload_weights,
            ):
                cli.main(
                    [
                        str(path),
                        "--evaluate-from",
                        str(run),
                        "--output-dir",
                        str(output),
                    ]
                )
            self.assertEqual(reload_weights.call_count, 4)
            self.assertEqual(snapshot(), original)
            (rescored,) = output.iterdir()
            replay = json.loads((rescored / "result.json").read_text())
            self.assertEqual(
                replay["configuration"]["training"], report["configuration"]["training"]
            )
            self.assertEqual(replay["mode"], "evaluation")
            self.assertEqual(replay["training_metrics"], ["roc_auc", "pr_auc"])
            self.assertEqual(
                replay["evaluation_metrics"],
                ["roc_auc", "pr_auc", "brier"],
            )
            self.assertIn('--evaluate-from "$SAVED_RUN"', replay["command"])
            self.assertNotIn(tmp, json.dumps(replay))
            self.assertEqual(replay["training_commit"], report["commit"])
            for role, seeds in report["scores"].items():
                for seed, metrics in seeds.items():
                    actual = replay["scores"][role][seed]
                    self.assertIn("brier", actual)
                    for key, value in metrics.items():
                        self.assertAlmostEqual(actual[key], value)
            saved = SavedRun(run, report["configuration"])
            for seed in (42, 1337):
                samples = saved.samples(seed)
                self.assertEqual(samples.fit_split["seed"], seed)
                self.assertIn("codes", samples.input_processors)
                self.assertIn("label", samples.output_processors)
                self.assertEqual(len(samples), 20)
            train, val, test = saved.partitions(42)
            self.assertEqual([len(train), len(val), len(test)], [12, 4, 4])
            self.assertTrue(
                set(train.patient_to_index).isdisjoint(test.patient_to_index)
            )
            membership = saved.seed_dir("baseline", 1337) / "split.json"
            membership.write_text("{}")
            with self.assertRaisesRegex(ValueError, "baseline seed 1337.*membership"):
                saved.partitions(1337)
            archive = Path(train.path) / "split.npz"
            with np.load(archive) as parts:
                indices = [parts[f"arr_{i}"] for i in range(3)]
            np.savez(archive, indices[0], indices[2], indices[1])
            with self.assertRaisesRegex(ValueError, "inconsistent saved partition"):
                saved.partitions(42)
            archive.write_bytes(b"PK\x03\x04truncated")
            with self.assertRaisesRegex(ValueError, "invalid split.npz"):
                saved.partitions(42)
            processors = saved.seed_dir("baseline", 42) / "processors.pkl"
            processors.write_bytes(b"wrong processors")
            with self.assertRaisesRegex(ValueError, "processors differ"):
                saved.samples(42)
