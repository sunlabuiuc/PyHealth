"""Synthetic RQ5 configuration and binary preflight tests."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from pyhealth.benchmarks import ModelBenchmark
from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import PhysioNet2012Dataset
from pyhealth.models import RNN, LogisticRegression
from pyhealth.reproductions import rq5
from pyhealth.tasks import PhysioNet2012Mortality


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
        return rq5.load_experiment(self.path)

    def test_validate_only(self):
        experiment = self.load()
        self.assertEqual(experiment.metric_names, ["roc_auc", "pr_auc"])
        output = io.StringIO()
        with (
            patch.object(PhysioNet2012Dataset, "__init__") as data,
            patch.object(RNN, "__init__") as port,
            patch.object(LogisticRegression, "__init__") as baseline,
            patch.object(ModelBenchmark, "run") as run,
            patch.object(rq5, "get_metrics_fn", wraps=rq5.get_metrics_fn) as scorer,
            redirect_stdout(output),
        ):
            rq5.main([str(self.path), "--validate-only"])
        scorer.assert_called_once_with("binary")
        for method in (data, port, baseline, run):
            method.assert_not_called()
        self.assertIn("Synthetic binary study", output.getvalue())
        self.assertIn("passed", output.getvalue())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_one_metric_and_gru(self):
        self.config["paper"]["metrics"].pop()
        self.config["reproduction"]["model"] = "pyhealth.models.LogisticRegression"
        self.config["baseline"]["model"] = "gru"
        experiment = self.load()
        self.assertEqual(
            experiment.baseline.benchmark_config(),
            {"target": "pyhealth.models.RNN", "params": {"rnn_type": "GRU"}},
        )
        rq5.preflight(experiment)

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
                rq5.load_experiment(self.path)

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
                rq5.preflight(self.load())

    def test_binary_processor_options(self):
        schema = {"label": ("binary", {"pos_weight": "balanced"})}
        with patch.object(PhysioNet2012Mortality, "output_schema", schema):
            rq5.preflight(self.load())

    def test_probe_context_error(self):
        with patch.object(rq5, "get_metrics_fn") as get_scorer:
            get_scorer.return_value.side_effect = RuntimeError("missing model context")
            with self.assertRaisesRegex(
                ValueError, "binary preflight unsupported: missing model context"
            ) as error:
                rq5.preflight(self.load())
            self.assertIsInstance(error.exception.__cause__, RuntimeError)

    def test_unsupported_output(self):
        for schema in [{}, {"a": "multilabel"}, {"a": "binary", "b": "binary"}]:
            with (
                self.subTest(schema=schema),
                patch.object(PhysioNet2012Mortality, "output_schema", schema),
                self.assertRaisesRegex(ValueError, "unsupported output"),
            ):
                rq5.preflight(self.load())

    def test_invalid_metric_exits_before_benchmark(self):
        self.config["paper"]["metrics"][1]["name"] = "roc_auc_macro"
        self.load()
        errors = io.StringIO()
        with (
            patch.object(ModelBenchmark, "run") as run,
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as caught,
        ):
            rq5.main([str(self.path), "--validate-only"])
        run.assert_not_called()
        self.assertNotEqual(caught.exception.code, 0)
        self.assertIn("paper.metrics[1].name", errors.getvalue())
        self.assertIn(
            "Unknown metric for binary classification: roc_auc_macro", errors.getvalue()
        )

    def test_missing_score(self):
        with patch.object(rq5, "get_metrics_fn") as get_scorer:
            get_scorer.return_value.return_value = {"roc_auc": 0.75}
            with self.assertRaisesRegex(ValueError, "omitted 'pr_auc'"):
                rq5.preflight(self.load())
            get_scorer.return_value.assert_called_once()
