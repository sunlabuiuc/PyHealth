"""Synthetic tests for reproduction configuration, scoring and execution."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from pyhealth.benchmarks import ModelBenchmark, Result
from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import PhysioNet2012Dataset
from pyhealth.models import RNN, LogisticRegression
from pyhealth.reproductions import (
    ModelReproduction,
    Reproduction,
    Variant,
    load_experiment,
    load_variants,
    validation,
)
from pyhealth.reproductions import __main__ as cli
from pyhealth.reproductions import (
    metrics as scoring,
)
from pyhealth.reproductions.checkpoints import SavedRun, _validate_training
from pyhealth.reproductions.config import PaperTraining
from pyhealth.reproductions.provenance import TrainingProvenance
from pyhealth.reproductions.results import collect_scores, compare
from pyhealth.reproductions.training import DEFAULT_TRAINING
from pyhealth.tasks import PhysioNet2012Mortality
from pyhealth.trainer import Trainer
from tests.core.reproduction_test_utils import (
    SyntheticCohort,
    synthetic_classes,
    synthetic_cohort,
)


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
                "seeds": [42, 1337],
            },
            "reproduction": {"model": "pyhealth.models.rnn.RNN"},
            "baseline": {"model": "logistic_regression"},
        }

    def load(self):
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        return load_experiment(self.path)

    def test_experiment_id_validation(self):
        for invalid in ("", "../local", "two words", 42, "a" * 129):
            self.config["experiment_id"] = invalid
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "experiment_id"),
            ):
                self.load()

    def test_training_provenance_disclosure_validation(self):
        paper = self.load().paper.model_dump()
        metrics = ["roc_auc", "pr_auc"]
        original = {
            "paper": paper,
            "deviations": ["Different definition"],
            "summary": {
                "roc_auc": {"port_minus_paper": 0.01},
                "pr_auc": {"port_minus_paper": None},
            },
        }
        provenance = TrainingProvenance(original, metrics)
        reordered = dict(reversed(list(original.items())))
        self.assertEqual(
            provenance.run_id, TrainingProvenance(reordered, metrics).run_id
        )
        for excluded, reinstated, reason in (
            (set(), {"roc_auc"}, "Not withheld"),
            ({"pr_auc"}, {"pr_auc"}, "Conflicting"),
            (set(), {"pr_auc"}, None),
            (set(), set(), "Forgot to request reinstatement"),
        ):
            with (
                self.subTest(excluded=excluded, reinstated=reinstated, reason=reason),
                self.assertRaises(ValueError),
            ):
                provenance.evaluation_disclosures(
                    paper, self.load().documentation, excluded, reinstated, reason
                )
        with self.assertRaisesRegex(ValueError, "Invalid saved withheld"):
            TrainingProvenance({**original, "excluded_paper_gaps": []}, metrics)
        unknown = TrainingProvenance({}, metrics)
        self.assertIsNone(unknown.snapshot()["excluded_paper_gaps"])
        self.assertEqual(
            unknown.evaluation_disclosures(
                paper, self.load().documentation, set(), set(), None
            )[1],
            set(metrics),
        )

    def test_replay_deviation_changes(self):
        first = {
            "scope": "paper",
            "parameter": "metrics",
            "reason": "Different PR definition",
        }
        second = {
            "scope": "controls",
            "parameter": "training.batch_size",
            "reason": "Reduced batch size",
        }
        extra = {"scope": "baseline", "reason": "Different baseline"}
        self.config["deviations"] = [first, second]
        experiment = self.load()
        original = experiment.deviation_summaries
        report = {
            "documentation": experiment.documentation.model_dump(exclude_none=True),
            "deviations": original,
            "excluded_paper_gaps": ["pr_auc"],
        }
        saved = TrainingProvenance(report, experiment.metric_names)

        def evaluate(entries, corrections=None, reason=None):
            self.config["deviations"] = entries
            return saved.evaluation_disclosures(
                experiment.paper.model_dump(),
                self.load().documentation,
                set(),
                set(),
                reason,
                corrections,
            )

        effective, gaps, correction, changes = evaluate([second, first])
        self.assertEqual(effective, original)
        self.assertEqual(gaps, {"pr_auc"})
        self.assertIsNone(correction)
        self.assertEqual(
            changes,
            {"inherited": original, "omitted": [], "added": [], "corrected": []},
        )
        effective, _, _, changes = evaluate([first, second, extra])
        self.assertEqual(changes["added"], ["baseline: Different baseline"])
        self.assertEqual(effective, original + changes["added"])
        with self.assertWarnsRegex(UserWarning, "omitted 1"):
            effective, _, _, changes = evaluate([second])
        self.assertEqual(changes["omitted"], [original[0]])
        self.assertEqual(effective, original)

        replacement = {**first, "reason": "Different interpolation"}
        for mapping, reason in (
            ({1: 1}, None),
            ({1: 1}, " "),
            ({0: 1}, "bad"),
            ({1: 4}, "bad"),
            ({2: 1}, "still present"),
            ({1: 2}, "existing"),
        ):
            with (
                self.subTest(mapping=mapping, reason=reason),
                self.assertRaises(ValueError),
            ):
                evaluate([replacement, second], mapping, reason)
        effective, gaps, correction, changes = evaluate(
            [extra, replacement, second], {1: 2}, "Checked the original scoring code"
        )
        self.assertEqual(
            effective,
            [
                original[1],
                "baseline: Different baseline",
                "paper.metrics: Different interpolation",
            ],
        )
        self.assertEqual(gaps, {"pr_auc"})
        self.assertEqual(correction["reason"], "Checked the original scoring code")
        self.assertEqual(
            changes,
            {
                "inherited": [original[1]],
                "added": ["baseline: Different baseline"],
                "omitted": [],
                "corrected": [{"training_index": 1, "evaluation_index": 2}],
            },
        )
        self.assertEqual(saved.snapshot()["deviations"], original)
        self.assertEqual(saved.snapshot()["documentation"], report["documentation"])

    def test_legacy_deviation_matches_scoped_reason(self):
        self.config["deviations"] = [{"scope": "controls", "reason": "Other cohort"}]
        experiment = self.load()
        saved = TrainingProvenance(
            {"deviations": ["Other cohort"]}, experiment.metric_names
        )
        effective, _, _, changes = saved.evaluation_disclosures(
            experiment.paper.model_dump(), experiment.documentation, set(), set(), None
        )
        self.assertEqual(effective, ["Other cohort"])
        self.assertEqual(changes["added"], [])
        self.assertEqual(changes["omitted"], [])

    def test_legacy_reinstatement_eligibility(self):
        paper = self.load().paper.model_dump()
        for report, metrics, requested, reason in (
            (
                {"excluded_paper_gaps": []},
                ["roc_auc", "pr_auc"],
                "pr_auc",
                "Already eligible",
            ),
            ({}, ["roc_auc"], "pr_auc", "New scoring key"),
            ({}, ["roc_auc", "pr_auc", "brier"], "brier", "Not being scored"),
            ({}, ["roc_auc", "pr_auc"], "pr_auc", None),
        ):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                TrainingProvenance(report, metrics).evaluation_disclosures(
                    paper, self.load().documentation, set(), {requested}, reason
                )

    def test_saved_paper_rejects_unrecognized_fields(self):
        paper = self.load().paper.model_dump()
        paper["unrecognized"] = "extra metadata"
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            TrainingProvenance({"paper": paper}, ["roc_auc", "pr_auc"])

    def test_saved_learning_rate_must_be_finite(self):
        plan = Reproduction(self.load()).plan("revision")
        root = self.path.parent
        for lr in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(lr=lr):
                plan["training"]["optimizer"]["params"]["lr"] = lr
                with self.assertRaisesRegex(
                    ValueError, "lr must be positive and finite"
                ):
                    _validate_training(plan["training"], "shared")
                (root / "result.json").write_text(
                    json.dumps({"configuration": plan, "commit": "revision"})
                )
                with self.assertRaisesRegex(
                    ValueError, "lr must be positive and finite"
                ):
                    SavedRun(root, plan)

    def test_saved_documentation_requires_complete_consistent_notes(self):
        notes = {"assumptions": [], "deviations": [], "changelog": []}
        for invalid in (
            None,
            {"deviations": []},
            {**notes, "unknown": "unrecognized metadata"},
            {**notes, "assumptions": [{"scope": "controls"}]},
            {
                **notes,
                "deviations": [{"scope": "paper", "reason": "Missing from summary"}],
            },
        ):
            with self.subTest(notes=invalid), self.assertRaises(ValueError):
                TrainingProvenance(
                    {"deviations": [], "documentation": invalid}, ["roc_auc"]
                )
        saved = TrainingProvenance(
            {"deviations": [], "documentation": notes}, ["roc_auc"]
        )
        self.assertEqual(saved.snapshot()["documentation"], notes)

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

    def test_variant_mismatch_precedes_artifact_checks_and_output(self):
        experiment = self.load()
        root = self.path.parent / "fit"
        root.mkdir()
        output = self.path.parent / "rejected"
        reference = Variant(name="reference")
        plain = Reproduction(experiment)
        report = {"configuration": plain.plan("revision"), "commit": "revision"}
        path = root / "result.json"
        path.write_text(json.dumps(report))
        with (
            patch.object(SavedRun, "rescore") as rescore,
            patch("pyhealth.reproductions.checkpoints.checkpoint_hashes") as hashes,
            patch(
                "pyhealth.reproductions.base._source_revision",
                return_value=("revision", False),
            ),
            patch.object(cli, "EXPORT_ROOT", root / "export"),
            patch.object(cli, "_announce") as announce,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
        ):
            with self.assertRaisesRegex(ValueError, "original training run"):
                Reproduction(experiment, variant=reference).run(
                    evaluate_from=root, output_dir=output
                )
            report["variant"] = {"name": "reference"}
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "original training run"):
                plain.run(evaluate_from=root, output_dir=output)
            with self.assertRaises(SystemExit):
                cli.main(
                    [
                        str(self.path),
                        "--evaluate-from",
                        str(root),
                        "--output-dir",
                        str(output),
                        "--export",
                    ]
                )
            self.assertIn("original training run", errors.getvalue())
            rescore.assert_not_called()
            hashes.assert_not_called()
            announce.assert_not_called()
            self.assertFalse(output.exists())
            self.assertFalse((root / "export").exists())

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

    def test_variant_overlay_is_independent(self):
        self.config["controls"]["training"] = {
            "batch_size": 16,
            "optimizer": {"params": {"lr": 0.002, "amsgrad": True}},
            "trainer": {"weight_decay": 0.01},
        }
        self.config["reproduction"]["params"] = {"hidden_dim": 32}
        experiment = self.load()
        original = Reproduction(experiment).plan()
        variant = Variant.model_validate(
            {
                "name": "sgd",
                "controls": {
                    "training": {
                        "optimizer": {
                            "target": "torch.optim.SGD",
                            "params": {"lr": 0.01},
                        },
                        "trainer": {"max_grad_norm": None},
                    }
                },
                "reproduction": {"params": {"hidden_dim": 64}},
                "baseline": {"controls_override": {"training": {"epochs": 2}}},
            }
        )
        plan = Reproduction(experiment, variant=variant).plan()
        self.assertEqual(plan["training"]["optimizer"]["params"], {"lr": 0.01})
        self.assertEqual(plan["training"]["trainer"]["weight_decay"], 0.01)
        self.assertIsNone(plan["training"]["trainer"]["max_grad_norm"])
        self.assertEqual(plan["training"]["batch_size"], 16)
        self.assertEqual(plan["models"][0]["params"]["hidden_dim"], 64)
        self.assertEqual(plan["training_by_role"]["baseline"]["epochs"], 2)
        self.assertEqual(plan["training_by_role"]["reproduction"]["epochs"], 10)
        self.assertEqual(Reproduction(experiment).plan(), original)
        self.assertEqual(
            Reproduction(experiment, variant=Variant(name="reference")).plan(), original
        )

    def test_variant_file_rejects_ambiguous_or_out_of_scope_changes(self):
        path = self.path.parent / "variants.yaml"
        for variants in (
            [],
            [{"name": "same"}, {"name": "same"}],
            [{"name": "../private"}],
            [{"name": "bad", "paper": {"title": "Different"}}],
            [{"name": "bad", "controls": {"seeds": [12]}}],
            [{"name": "bad", "baseline": {"model": "gru"}}],
            [{"name": "bad", "reproduction": None}],
        ):
            path.write_text(yaml.safe_dump({"variants": variants}))
            with self.subTest(variants=variants), self.assertRaises(ValueError):
                load_variants(path)
        path.write_text("variants:\n  - name: first\n    name: repeated\n")
        with self.assertRaisesRegex(ValueError, "unique string key"):
            load_variants(path)

    def test_preflight_all_selected_variants_before_training(self):
        self.load()
        root = self.path.parent
        path = root / "variants.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "variants": [
                        {"name": "first"},
                        {
                            "name": "broken",
                            "controls": {
                                "training": {"optimizer": {"params": {"lr": -1.0}}}
                            },
                        },
                    ]
                }
            )
        )
        args = [str(self.path), "--variants", str(path)]
        with (
            patch.object(Reproduction, "run") as run,
            redirect_stdout(io.StringIO()) as output,
            redirect_stderr(io.StringIO()) as errors,
        ):
            with self.assertRaises(SystemExit):
                cli.main(
                    [
                        *args,
                        "--data-root",
                        str(root),
                        "--output-dir",
                        str(root / "runs"),
                    ]
                )
            self.assertIn("lr", errors.getvalue())
            self.assertIn("variant broken", errors.getvalue())
            self.assertFalse((root / "runs").exists())
            for option in (
                ["--export"],
                ["--variant", "unknown"],
                ["--evaluate-from", str(root)],
            ):
                with self.subTest(option=option), self.assertRaises(SystemExit):
                    cli.main([*args, *option])
            cli.main([*args, "--variant", "first", "--validate-only"])
            self.assertIn("Preflight passed", output.getvalue())
            run.assert_not_called()

    def test_execution_error_identifies_failing_variant(self):
        self.load()
        root = self.path.parent
        path = root / "variants.yaml"
        path.write_text(
            yaml.safe_dump({"variants": [{"name": "first"}, {"name": "second"}]})
        )
        with (
            patch.object(
                cli, "_execute", side_effect=[None, RuntimeError("fit failed")]
            ),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit),
        ):
            cli.main(
                [str(self.path), "--variants", str(path), "--data-root", str(root)]
            )
        self.assertIn("(variant second): fit failed", errors.getvalue())

    def test_variant_optimizer_reset_explains_missing_rate(self):
        self.config["baseline"]["controls_override"] = {
            "training": {"optimizer": {"target": "torch.optim.AdamW"}}
        }
        variant = Variant(
            name="sgd",
            controls={
                "training": {
                    "optimizer": {"target": "torch.optim.SGD", "params": {"lr": 0.01}}
                }
            },
        )
        with self.assertRaisesRegex(
            ValueError, "baseline.*lr.*AdamW.*resets inherited parameters"
        ):
            Reproduction(self.load(), variant=variant).plan()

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
        self.assertEqual(self.load().deviations, [])
        self.config["deviations"] = [
            {"scope": "controls", "reason": "  Different cohort  "}
        ]
        self.assertEqual(
            self.load().deviation_summaries, ["controls: Different cohort"]
        )
        for value in ["text", ["  "], [False], None]:
            self.config["deviations"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "deviations"),
            ):
                self.load()

    def test_documentation_does_not_configure_training(self):
        original = Reproduction(self.load()).plan()
        self.config["assumptions"] = [
            {
                "scope": "controls",
                "parameter": "training.optimizer.params.lr",
                "availability": "code_unavailable",
                "reason": "Use the inherited rate until the script is available.",
                "reference": "Methods, section 2",
            },
            {
                "scope": "paper",
                "parameter": "training.schedule.warmup",
                "availability": "ambiguous",
                "reason": "The source does not identify the warmup unit.",
            },
        ]
        self.config["deviations"] = [
            {"scope": "reproduction", "reason": "Encoder dropout is disabled."},
            {
                "scope": "baseline",
                "parameter": "controls_override.training.epochs",
                "reason": "Use the shared epoch budget.",
            },
        ]
        self.config["changelog"] = [
            {
                "scope": "reproduction",
                "parameter": "removed_option",
                "finding": "The earlier option duplicated a default.",
                "decision": "Remove the override.",
            }
        ]
        experiment = self.load()
        self.assertEqual(original, Reproduction(experiment).plan())
        self.assertEqual(experiment.changelog[0].parameter, "removed_option")
        self.assertEqual(
            experiment.deviation_summaries,
            [
                "reproduction: Encoder dropout is disabled.",
                "baseline.controls_override.training.epochs: Use the shared epoch budget.",
            ],
        )
        with redirect_stdout(io.StringIO()) as output:
            cli.main([str(self.path), "--validate-only"])
        self.assertIn("Assumption (code_unavailable)", output.getvalue())
        self.assertIn("Deviation: reproduction: Encoder dropout", output.getvalue())

    def test_invalid_documentation(self):
        note = {"scope": "controls", "reason": "Different protocol"}
        for section, entry in [
            ("deviations", "text"),
            ("deviations", {**note, "scope": "trainer"}),
            ("deviations", {**note, "reason": " "}),
            ("deviations", {**note, "reference": " "}),
            ("deviations", {**note, "parameter": "training.epohs"}),
            ("deviations", {**note, "parameter": "training.epochs.extra"}),
            ("deviations", {**note, "parameter": "training..epochs"}),
            ("deviations", {**note, "parameter": "training.optimizer.params.lr.extra"}),
            ("assumptions", note),
            ("assumptions", {**note, "availability": "guess"}),
            ("changelog", {"scope": "paper", "finding": "Missing citation"}),
            ("changelog", {"scope": "paper", "finding": " ", "decision": "Keep"}),
        ]:
            with (
                self.subTest(entry=entry),
                patch.dict(self.config, {section: [entry]}),
                self.assertRaises(ValueError),
            ):
                self.load()

    def test_invalid_fields(self):
        for section, field, value in [
            ("paper", "title", "  "),
            ("paper", "citation", ""),
            ("paper", "metrics", []),
            ("paper", "metrics", self.config["paper"]["metrics"] * 2),
            ("controls", "deviations", []),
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

    def test_missing_role_does_not_use_shared_plan(self):
        from pyhealth.reproductions.model import _plan

        plan = Reproduction(self.load()).plan()
        model = plan["models"][0]
        del plan["training_by_role"][model["id"]]
        with self.assertRaisesRegex(ValueError, "training_by_role.*reproduction"):
            _plan(plan, model)
        del plan["training_by_role"]
        self.assertEqual(_plan(plan, model), plan["training"])

    def test_selection_separates_tasks_with_the_same_role_and_seed(self):
        task = Reproduction(self.load()).plan()
        other = copy.deepcopy(task)
        other["task"]["id"] = "second"
        runner = ModelReproduction({}, [task, other])
        with (
            patch("pyhealth.datasets.get_dataloader"),
            patch("pyhealth.reproductions.model._SelectionTrainer") as trainer,
            patch("pyhealth.reproductions.model._resolve"),
        ):
            trainer.return_value.evaluate.return_value = {"roc_auc": 0.9}
            for epoch, current in enumerate((task, other)):
                trainer.return_value.evidence = {"best_epoch": epoch}
                output = self.path.parent / current["task"]["id"]

                def save(output=output, **kwargs):
                    (output / "seed42").mkdir(parents=True)
                    (output / "seed42" / "best.ckpt").touch()

                trainer.return_value.train.side_effect = save
                runner._train_and_test(
                    current, current["models"][0], 42, (None, None, None), output
                )
        self.assertEqual(
            runner.selection,
            {
                ("PhysioNet2012Mortality", "reproduction", 42): {"best_epoch": 0},
                ("second", "reproduction", 42): {"best_epoch": 1},
            },
        )

    def test_checkpoint_required_only_for_reproduction(self):
        task = Reproduction(self.load()).plan("version")
        args = (task, task["models"][0], 42, (None, None, None), self.path.parent)
        with (
            patch("pyhealth.datasets.get_dataloader"),
            patch("pyhealth.trainer.Trainer") as trainer,
            patch("pyhealth.reproductions.model._SelectionTrainer") as observed,
            patch("pyhealth.reproductions.model._resolve"),
            patch("pyhealth.benchmarks.model._resolve"),
        ):
            model = trainer.return_value
            observed.return_value = model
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

    def test_training_plans(self):
        controls = self.config["controls"]
        before = Reproduction(self.load()).plan()
        controls["training"] = {
            "epochs": 50,
            "optimizer": {"params": {"lr": 0.001, "betas": [0.9, 0.99]}},
        }
        self.config["baseline"]["controls_override"] = {
            "training": {"optimizer": {"params": {"lr": 0.0005}}}
        }
        experiment = self.load()
        plan = Reproduction(experiment).plan()
        shared, roles = plan["training"], plan["training_by_role"]
        self.assertEqual(shared["epochs"], 50)
        self.assertEqual(
            shared["optimizer"]["params"], {"lr": 0.001, "betas": [0.9, 0.99]}
        )
        # A partial override inherits the shared epochs, optimizer class and betas.
        self.assertEqual(roles["reproduction"], shared)
        self.assertEqual(
            roles["baseline"],
            {
                **shared,
                "optimizer": {
                    "target": "torch.optim.AdamW",
                    "params": {"lr": 0.0005, "betas": [0.9, 0.99]},
                },
            },
        )
        for role in roles:
            self.assertIsNot(
                roles[role]["optimizer"]["params"], shared["optimizer"]["params"]
            )
        self.assertIsNot(
            roles["reproduction"]["optimizer"]["params"],
            roles["baseline"]["optimizer"]["params"],
        )
        self.assertEqual(
            plan["training_by_role"]["reproduction"]["trainer"]["max_grad_norm"], 5.0
        )
        self.assertEqual(before["training_by_role"]["reproduction"]["epochs"], 10)

        shared["optimizer"]["params"]["betas"][0] = 0.5
        self.assertEqual(experiment.controls.training.optimizer.params["betas"][0], 0.9)
        for role in roles:
            self.assertEqual(roles[role]["optimizer"]["params"]["betas"][0], 0.9)

        # Paper metadata is a record. It never changes a training plan.
        self.config["paper"]["training"] = {
            "epochs": 50,
            "optimizer": "Adam",
            "comment": "Section 4.2 reports 50 epochs.",
        }
        self.load()
        del controls["training"]["epochs"]
        experiment = self.load()
        plan = Reproduction(experiment).plan()
        self.assertEqual(plan["training"]["epochs"], 10)
        self.assertEqual(experiment.paper.training.epochs, 50)
        self.assertEqual(
            experiment.paper.training.comment, "Section 4.2 reports 50 epochs."
        )
        self.assertEqual(
            experiment.paper.model_dump()["training"],
            {
                "comment": "Section 4.2 reports 50 epochs.",
                "epochs": 50,
                "optimizer": "Adam",
            },
        )

        # Naming a different optimizer class starts a fresh parameter set.
        self.config["reproduction"]["controls_override"] = {
            "training": {
                "optimizer": {"target": "torch.optim.SGD", "params": {"lr": 0.1}}
            }
        }
        roles = Reproduction(self.load()).plan()["training_by_role"]
        self.assertEqual(
            roles["reproduction"]["optimizer"],
            {"target": "torch.optim.SGD", "params": {"lr": 0.1}},
        )
        self.assertEqual(
            roles["baseline"]["optimizer"],
            {
                "target": "torch.optim.AdamW",
                "params": {"lr": 0.0005, "betas": [0.9, 0.99]},
            },
        )

    def test_clipping_options(self):
        trainer = Reproduction(self.load()).plan()["training"]["trainer"]
        self.assertEqual(trainer["max_grad_norm"], 5.0)
        self.config["controls"]["training"] = {"trainer": {"max_grad_norm": None}}
        self.assertIsNone(
            Reproduction(self.load()).plan()["training"]["trainer"]["max_grad_norm"]
        )
        self.config["reproduction"]["controls_override"] = {
            "training": {"trainer": {"max_grad_norm": 1.5}}
        }
        roles = Reproduction(self.load()).plan()["training_by_role"]
        self.assertEqual(
            [roles[role]["trainer"]["max_grad_norm"] for role in roles], [1.5, None]
        )

    def test_paper_training_rejects_non_string_nested_keys(self):
        with self.assertRaisesRegex(ValueError, "public Python identifier"):
            PaperTraining(optimizer={1: 0.001})

    def test_invalid_training_settings(self):
        for section, field, value, message in [
            ("controls", "training", {"trainer": {"monitor": None}}, "monitor"),
            (
                "controls",
                "training",
                {"trainer": {"monitor_criterion": None}},
                "monitor_criterion",
            ),
            ("controls", "training", {"epochs": None}, "epochs"),
            ("controls", "training", {"batch_size": None}, "batch_size"),
            ("controls", "training", {"optimizer": None}, "optimizer"),
            ("controls", "training", {"trainer": None}, "trainer"),
            (
                "baseline",
                "controls_override",
                {"training": {"trainer": {"weight_decay": None}}},
                "weight_decay",
            ),
            ("controls", "training", {"epochs": 0}, "epochs"),
            ("controls", "training", {"epochs": 1.5}, "epochs"),
            ("controls", "training", {"epochs": True}, "epochs"),
            ("controls", "training", {"batch_size": 0}, "batch_size"),
            (
                "controls",
                "training",
                {"trainer": {"max_grad_norm": 0}},
                "max_grad_norm",
            ),
            (
                "controls",
                "training",
                {"trainer": {"max_grad_norm": -1}},
                "max_grad_norm",
            ),
            (
                "controls",
                "training",
                {"trainer": {"max_grad_norm": float("nan")}},
                "max_grad_norm",
            ),
            (
                "controls",
                "training",
                {"trainer": {"weight_decay": -0.1}},
                "weight_decay",
            ),
            (
                "controls",
                "training",
                {"trainer": {"max_grad_norm": "1"}},
                "max_grad_norm",
            ),
            ("controls", "training", {"optimizer": {"target": "AdamW"}}, "target"),
            (
                "controls",
                "training",
                {"optimizer": {"params": {"lr": 0.1, "weight_decay": 0.01}}},
                "trainer.weight_decay",
            ),
            ("controls", "training", {"metrics": ["roc_auc"]}, "metrics"),
            ("controls", "training", {"seeds": [7]}, "seeds"),
            (
                "controls",
                "training",
                {"trainer": {"load_best_model_at_last": False}},
                "load_best",
            ),
            ("paper", "training", {"epochs": float("inf")}, "epochs"),
            ("paper", "training", {"optimizer": "   "}, "nonblank"),
            ("paper", "training", {"optimizer": {"names": ["Adam", ""]}}, "nonblank"),
            ("paper", "training", {"epochs": [["a"]]}, "epochs"),
            ("paper", "training", {"checkpoint": "/private/file.ckpt"}, "paths"),
            ("paper", "training", {"files": {"names": [r"C:\private\file"]}}, "paths"),
            ("paper", "training", {"_private": 1}, "_private"),
            (
                "baseline",
                "controls_override",
                {"training": {"trainer": {"monitor": "roc_auc"}}},
                "(?s)controls_override.*monitor",
            ),
            (
                "baseline",
                "controls_override",
                {"training": {"trainer": {"monitor_criterion": "max"}}},
                "(?s)controls_override.*monitor_criterion",
            ),
            (
                "baseline",
                "controls_override",
                {"training": {"metrics": ["roc_auc"]}},
                "(?s)controls_override.*metrics",
            ),
            (
                "baseline",
                "controls_override",
                {"split": {"strategy": "patient", "ratios": [0.8, 0.1, 0.1]}},
                "(?s)controls_override.*split",
            ),
            (
                "baseline",
                "controls_override",
                {"seeds": [7]},
                "(?s)controls_override.*seeds",
            ),
            (
                "baseline",
                "controls_override",
                {"params": {"hidden_dim": 8}},
                "(?s)controls_override.*params",
            ),
            ("controls", "training", {"optimizer": {"target": None}}, "target"),
        ]:
            with (
                self.subTest(section=section, value=value),
                patch.dict(self.config[section], {field: value}),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.load()

    def test_shared_optimizer_checked_even_when_both_roles_override_it(self):
        self.config["controls"]["training"] = {
            "optimizer": {"target": "torch.optim.Missing", "params": {"lr": 0.1}}
        }
        for role in ("reproduction", "baseline"):
            self.config[role]["controls_override"] = {
                "training": {
                    "optimizer": {"target": "torch.optim.SGD", "params": {"lr": 0.1}}
                }
            }
        with self.assertRaisesRegex(ValueError, "controls.training.optimizer.*Missing"):
            validation.preflight(self.load())

    def test_unsupported_weight_decay(self):
        self.config["controls"]["training"] = {
            "optimizer": {"target": "torch.optim.Rprop", "params": {"lr": 0.01}}
        }
        validation.preflight(self.load())
        self.config["baseline"]["controls_override"] = {
            "training": {"trainer": {"weight_decay": 0.01}}
        }
        with self.assertRaisesRegex(ValueError, "baseline.*Rprop.*weight_decay"):
            validation.preflight(self.load())
        self.config["controls"]["training"]["trainer"] = {"weight_decay": 0.01}
        with self.assertRaisesRegex(
            ValueError, "controls.training.*Rprop.*weight_decay"
        ):
            validation.preflight(self.load())

    def test_lower_validation_monitor(self):
        trainer = {"monitor": "brier", "monitor_criterion": "min"}
        self.config["controls"]["training"] = {"trainer": trainer}
        validation.preflight(self.load())
        trainer["monitor_criterion"] = "max"
        with self.assertRaisesRegex(ValueError, "monitor_criterion.*min"):
            validation.preflight(self.load())

    def test_optimizer_constructor_values(self):
        for optimizer in (
            {"params": {"betas": [0.9, 2.0]}},
            {"params": {"betas": [0.9]}},
            {"params": {"eps": "tiny"}},
            {"target": "torch.optim.SGD", "params": {"lr": 0.1, "nesterov": True}},
        ):
            with self.subTest(optimizer=optimizer):
                self.config["baseline"]["controls_override"] = {
                    "training": {"optimizer": optimizer}
                }
                with self.assertRaisesRegex(
                    ValueError, "baseline.controls_override.training.optimizer.params"
                ):
                    validation.preflight(self.load())

    def test_unusable_training_plans(self):
        for settings, message in [
            (
                {"optimizer": {"target": "torch.optim.LBFGS", "params": {"lr": 0.1}}},
                "cannot step without",
            ),
            (
                {
                    "optimizer": {
                        "target": "torch.optim.Optimizer",
                        "params": {"lr": 0.1},
                    }
                },
                "concrete torch.optim.Optimizer",
            ),
            (
                {
                    "optimizer": {
                        "target": "torch.optim.lr_scheduler.StepLR",
                        "params": {"lr": 0.1},
                    }
                },
                "concrete torch.optim.Optimizer",
            ),
            (
                {"optimizer": {"target": "torch.optim.Missing", "params": {"lr": 0.1}}},
                "controls.training.optimizer",
            ),
            (
                {"optimizer": {"target": "torch.optim.SGD"}},
                "lr must be a positive finite",
            ),
            ({"optimizer": {"params": {"lr": 0}}}, "lr must be a positive finite"),
            ({"optimizer": {"params": {"lr": -0.1}}}, "lr must be a positive finite"),
            ({"optimizer": {"params": {"lr": "0.1"}}}, "lr must be a positive finite"),
            ({"optimizer": {"params": {"lr": True}}}, "lr must be a positive finite"),
            (
                {
                    "optimizer": {
                        "target": "torch.optim.SGD",
                        "params": {"lr": 0.1, "betas": [0.9, 0.99]},
                    }
                },
                "unexpected keyword argument 'betas'",
            ),
            ({"trainer": {"monitor": "not_a_metric"}}, "trainer.monitor"),
            (
                {"trainer": {"monitor": "roc_auc", "monitor_criterion": "min"}},
                "monitor_criterion",
            ),
            (
                {"trainer": {"monitor": "loss", "monitor_criterion": "max"}},
                "monitor_criterion",
            ),
            (
                {"trainer": {"monitor": "oe_ratio", "monitor_criterion": "max"}},
                "no supported selection direction",
            ),
        ]:
            with (
                self.subTest(settings=settings),
                patch.dict(
                    self.config["controls"], {"training": settings}, clear=False
                ),
                self.assertRaisesRegex(ValueError, message),
            ):
                validation.preflight(self.load())
        # A role override that names an unusable optimizer names that role.
        self.config["baseline"]["controls_override"] = {
            "training": {
                "optimizer": {
                    "target": "torch.optim.SGD",
                    "params": {"lr": 0.1, "amsgrad": True},
                }
            }
        }
        with self.assertRaisesRegex(
            ValueError, "baseline.controls_override.training.optimizer.params.*amsgrad"
        ):
            validation.preflight(self.load())

        # Neither role starts when the plan is invalid.
        self.config["baseline"]["controls_override"] = {
            "training": {
                "optimizer": {"target": "torch.optim.LBFGS", "params": {"lr": 0.1}}
            }
        }
        self.load()
        errors = io.StringIO()
        with (
            patch.object(PhysioNet2012Dataset, "__init__") as data,
            patch.object(ModelBenchmark, "run") as run,
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as caught,
        ):
            cli.main([str(self.path), "--validate-only"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(
            "baseline.controls_override.training.optimizer", errors.getvalue()
        )
        self.assertIn("cannot step without", errors.getvalue())
        data.assert_not_called()
        run.assert_not_called()

    def test_selection_trainer_evidence(self):
        from pyhealth.reproductions.model import _SelectionTrainer

        validation = object()
        with (
            patch.object(Trainer, "evaluate") as scores,
            patch.object(Trainer, "save_ckpt"),
        ):
            trainer = _SelectionTrainer(
                torch.nn.Linear(1, 1),
                validation=validation,
                monitor="loss",
                criterion="min",
                enable_logging=False,
            )
            # Trainer saves best.ckpt only after a strict improvement.
            scores.return_value = {"loss": 0.5}
            trainer.evaluate(validation)
            trainer.save_ckpt("best.ckpt")
            scores.return_value = {"roc_auc": 0.9, "loss": 0.5}
            trainer.evaluate(validation)
            self.assertEqual(
                trainer.evidence,
                {
                    "monitor": "loss",
                    "monitor_criterion": "min",
                    "validations": 2,
                    "best_epoch": 0,
                    "best_score": 0.5,
                },
            )
            scores.return_value = {"loss": 0.4}
            trainer.evaluate(validation)
            trainer.save_ckpt("last.ckpt")
            self.assertEqual(trainer.evidence["best_epoch"], 0)
            trainer.save_ckpt("best.ckpt")
            self.assertEqual(
                (trainer.evidence["best_epoch"], trainer.evidence["best_score"]),
                (2, 0.4),
            )
            # Held-out evaluation is never selection evidence.
            trainer.evaluate(object())
            self.assertEqual(trainer.evidence["validations"], 3)
            for invalid in [
                {"loss": float("inf")},
                {"loss": float("nan")},
                {"loss": -float("inf")},
                {"roc_auc": 0.5},
                {"loss": True},
                {"loss": None},
            ]:
                scores.return_value = invalid
                with (
                    self.subTest(invalid=invalid),
                    self.assertRaisesRegex(
                        ValueError, "missing or not finite at epoch 3"
                    ),
                ):
                    trainer.evaluate(validation)

    def test_saved_selection_requires_matching_roles_and_seeds(self):
        run = Reproduction(self.load())
        root = self.path.parent
        report = {"commit": "revision", "configuration": run.plan("revision")}
        seeds = {"42": {}, "1337": {}}
        for selection in (
            {"baseline": seeds},
            {"baseline": seeds, "reproduction": {"42": {}, "99": {}}},
            {"baseline": seeds, "reproduction": None},
        ):
            report["selection"] = selection
            (root / "result.json").write_text(json.dumps(report))
            with (
                self.subTest(selection=selection),
                self.assertRaisesRegex(ValueError, "Invalid saved selection evidence"),
            ):
                SavedRun(root, run.plan())

    def test_invalid_saved_role_plan(self):
        run = Reproduction(self.load())
        root = self.path.parent
        plan = run.plan("revision")
        baseline = plan["training_by_role"]["baseline"]
        for field, value in (("batch_size", 64.0), ("epochs", None), ("metrics", [])):
            with self.subTest(field=field), patch.dict(baseline, {field: value}):
                (root / "result.json").write_text(
                    json.dumps({"configuration": plan, "commit": "revision"})
                )
                with self.assertRaisesRegex(
                    ValueError, "Invalid saved baseline training"
                ):
                    SavedRun(root, run.plan())

    def test_replay_requires_matching_training(self):
        def saved_run(config, legacy=False):
            folder = Path(tempfile.mkdtemp(dir=self.path.parent))
            path = folder / "experiment.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            plan = Reproduction(load_experiment(path)).plan("revision")
            if legacy:
                del plan["training_by_role"]
            report = {"commit": "revision", "configuration": plan}
            (folder / "run" / "cache").mkdir(parents=True)
            (folder / "run" / "result.json").write_text(json.dumps(report))
            for role in ("reproduction", "baseline"):
                for seed in (42, 1337):
                    artifacts = (
                        folder / "run" / "PhysioNet2012Mortality" / role / f"seed{seed}"
                    )
                    artifacts.mkdir(parents=True)
                    for name in ("best.ckpt", "processors.pkl", "split.json"):
                        (artifacts / name).touch()
            return folder / "run", path

        configured = {
            **self.config,
            "controls": {**self.config["controls"], "training": {"epochs": 50}},
        }
        legacy_run, default_path = saved_run(self.config, legacy=True)
        configured_run, configured_path = saved_run(configured)
        default, request = (
            Reproduction(load_experiment(p)).plan()
            for p in (default_path, configured_path)
        )
        # Ordinary 104a replay: a run recorded before per-role settings.
        legacy_plan = json.loads((legacy_run / "result.json").read_text())[
            "configuration"
        ]
        self.assertEqual(
            SavedRun(legacy_run, legacy_plan).training_by_role,
            default["training_by_role"],
        )
        saved = SavedRun(legacy_run, default)
        self.assertEqual(saved.batch_sizes, {"reproduction": 64, "baseline": 64})
        experiment = load_experiment(default_path)
        with patch.dict(DEFAULT_TRAINING, epochs=20):
            current = Reproduction(experiment).plan()
            self.assertEqual(current["training"]["epochs"], 20)
            replay = SavedRun(legacy_run, current, experiment=experiment)
            self.assertEqual(replay.training["epochs"], 10)
        # A configured request cannot claim an older run trained with defaults.
        with self.assertRaisesRegex(ValueError, "Saved training settings differ"):
            SavedRun(legacy_run, request)
        # A default request cannot claim a configured run trained with defaults.
        with self.assertRaisesRegex(ValueError, "Saved training settings differ"):
            SavedRun(configured_run, default)
        saved = SavedRun(configured_run, request)
        self.assertEqual(saved.training_by_role["reproduction"]["epochs"], 50)
        # The same settings under the other role are different training facts.
        swapped = copy.deepcopy(configured)
        swapped["controls"].pop("training")
        swapped["baseline"]["controls_override"] = {"training": {"epochs": 50}}
        swapped_run, _ = saved_run(swapped)
        with self.assertRaisesRegex(ValueError, "Saved training settings differ"):
            SavedRun(swapped_run, request)
        # A mismatch stops before any output directory or report is created.
        with self.assertRaisesRegex(ValueError, "Saved training settings differ"):
            Reproduction(load_experiment(default_path)).run(
                evaluate_from=configured_run, output_dir=self.path.parent / "rescored"
            )
        self.assertFalse((self.path.parent / "rescored").exists())

    def test_isolated_runs_and_export(self):
        self.config["changelog"] = [
            {
                "scope": "baseline",
                "finding": "The reference omits a baseline.",
                "decision": "Include logistic regression.",
            }
        ]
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
                    (folder / "best.ckpt").touch()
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
            self.assertEqual(
                report["documentation"],
                {
                    "assumptions": [],
                    "deviations": [],
                    "changelog": self.config["changelog"],
                },
            )
            self.assertIsNone(report["summary"]["pr_auc"]["port_minus_paper"])
            self.assertNotEqual(
                report["training_run_id"], json.loads(original)["training_run_id"]
            )
            self.assertEqual(
                report["experiment_id"], json.loads(original)["experiment_id"]
            )
            self.assertNotIn(str(base), path.read_text())
            self.assertNotIn("private1", path.read_text())
            self.assertEqual(
                set(report["scores"]["baseline"]["42"]), {"pr_auc", "roc_auc"}
            )


class TestRun(unittest.TestCase):
    def test_variant_training_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp, synthetic_classes():
            root = Path(tmp)
            config = synthetic_cohort(root)
            config["controls"]["seeds"] = [42]
            config["controls"]["training"] = {"epochs": 1}
            path = root / "experiment.yaml"
            path.write_text(yaml.safe_dump(config))
            variants = [
                {"name": "reference"},
                {
                    "name": "lower-rate",
                    "description": "Explore a slower update.",
                    "reproduction": {
                        "controls_override": {
                            "training": {"optimizer": {"params": {"lr": 0.0001}}}
                        }
                    },
                },
            ]
            trials = root / "variants.yaml"
            trials.write_text(yaml.safe_dump({"variants": variants}))
            args = [str(path), "--variants", str(trials)]
            output = root / "runs"
            cli.main([*args, "--data-root", tmp, "--output-dir", str(output)])
            runs = {}
            for folder in output.iterdir():
                report = json.loads((folder / "result.json").read_text())
                runs[report["variant"]["name"]] = (folder, report)
            self.assertEqual(set(runs), {"reference", "lower-rate"})
            reference_folder, reference = runs["reference"]
            folder, trial = runs["lower-rate"]
            renamed = Reproduction(
                load_experiment(path), variant=Variant(name="renamed")
            )
            with self.assertRaisesRegex(ValueError, "original training run"):
                renamed.run(
                    evaluate_from=reference_folder, output_dir=root / "rejected"
                )
            self.assertFalse((root / "rejected").exists())
            changed = Variant(name="lower-rate", controls={"training": {"epochs": 2}})
            with self.assertRaisesRegex(ValueError, "Saved training settings differ"):
                Reproduction(load_experiment(path), variant=changed).run(
                    evaluate_from=folder, output_dir=root / "rejected"
                )
            self.assertFalse((root / "rejected").exists())
            self.assertEqual(trial["variant"], variants[1])
            self.assertEqual(trial["experiment_id"], reference["experiment_id"])
            self.assertNotEqual(trial["training_run_id"], reference["training_run_id"])
            self.assertEqual(
                trial["configuration"]["split"], reference["configuration"]["split"]
            )
            roles = trial["configuration"]["training_by_role"]
            self.assertEqual(roles["reproduction"]["optimizer"]["params"]["lr"], 0.0001)
            self.assertEqual(
                roles["baseline"],
                reference["configuration"]["training_by_role"]["baseline"],
            )
            self.assertIn(
                '--variants "$VARIANTS" --variant lower-rate', trial["command"]
            )
            self.assertNotIn(tmp, json.dumps(trial))
            replay = root / "replay"
            with patch.object(
                Trainer, "train", side_effect=AssertionError("unexpected training")
            ):
                cli.main(
                    [
                        *args,
                        "--variant",
                        "lower-rate",
                        "--evaluate-from",
                        str(folder),
                        "--output-dir",
                        str(replay),
                    ]
                )
            (rescored,) = replay.iterdir()
            report = json.loads((rescored / "result.json").read_text())
            self.assertIn(
                '--variants "$VARIANTS" --variant lower-rate', report["command"]
            )
            self.assertEqual(report["variant"], trial["variant"])
            self.assertEqual(report["training_run_id"], trial["run_id"])
            self.assertEqual(report["scores"], trial["scores"])

    def test_cpu_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = synthetic_cohort(root)
            config["assumptions"] = [
                {
                    "scope": "controls",
                    "parameter": "training.optimizer.params.lr",
                    "availability": "unreported",
                    "reference": "Methods, section 2",
                    "reason": "Use the inherited rate.",
                }
            ]
            config["changelog"] = [
                {
                    "scope": "paper",
                    "finding": "PR area definitions differ.",
                    "decision": "Withhold the comparison.",
                }
            ]
            config["deviations"] = [
                {
                    "scope": "paper",
                    "parameter": "metrics",
                    "reason": "Paper PR area uses a different definition",
                }
            ]
            path = root / "test.yaml"
            path.write_text(yaml.safe_dump(config))
            output = root / "runs"
            with (
                patch.object(
                    Trainer, "load_ckpt", autospec=True, side_effect=Trainer.load_ckpt
                ) as restore,
                synthetic_classes(),
            ):
                cli.main(
                    [
                        str(path),
                        "--data-root",
                        tmp,
                        "--output-dir",
                        str(output),
                        "--exclude-paper-gap",
                        "pr_auc",
                    ]
                )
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
            report["configuration"]["training_by_role"]["baseline"]["comment"] = (
                "fit note"
            )
            (run / "result.json").write_text(json.dumps(report))
            original = snapshot()
            self.assertEqual(
                report["documentation"],
                {
                    key: config[key]
                    for key in ("assumptions", "deviations", "changelog")
                },
            )
            del config["assumptions"]
            config["changelog"][0]["decision"] = "Revisit after checking the scorer."
            config["deviations"] = [
                {
                    "scope": "paper",
                    "parameter": "metrics",
                    "reason": "Additional scoring note",
                }
            ]
            config["paper"]["metrics"].append({"name": "brier", "reported_value": 0.15})
            path.write_text(yaml.safe_dump(config))
            with (
                synthetic_classes(),
                self.assertWarnsRegex(UserWarning, "omitted 1 training deviation"),
                patch.dict(DEFAULT_TRAINING, batch_size=99),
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
            self.assertEqual(replay["experiment_id"], report["experiment_id"])
            self.assertEqual(replay["training_defaults"], report["training_defaults"])
            self.assertEqual(replay["checkpoint_sha256"], report["checkpoint_sha256"])
            self.assertEqual(
                replay["configuration"]["training_by_role"],
                report["configuration"]["training_by_role"],
            )
            self.assertEqual(report["run_id"], report["training_run_id"])
            self.assertEqual(replay["training_run_id"], report["run_id"])
            self.assertNotEqual(replay["run_id"], report["run_id"])
            self.assertEqual(replay["training_provenance"]["paper"], report["paper"])
            self.assertEqual(
                replay["training_provenance"]["documentation"], report["documentation"]
            )
            self.assertEqual(
                replay["documentation"],
                {
                    "assumptions": [],
                    "deviations": config["deviations"],
                    "changelog": config["changelog"],
                },
            )
            self.assertEqual(
                replay["training_provenance"]["deviations"], report["deviations"]
            )
            self.assertEqual(
                replay["training_provenance"]["excluded_paper_gaps"], ["pr_auc"]
            )
            self.assertEqual(
                replay["deviations"],
                report["deviations"] + ["paper.metrics: Additional scoring note"],
            )
            self.assertEqual(replay["excluded_paper_gaps"], ["pr_auc"])
            self.assertIsNone(replay["summary"]["pr_auc"]["port_minus_paper"])
            self.assertNotIn("correction", replay)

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
            self.assertEqual(replay["selection"], report["selection"])
            with synthetic_classes():
                config["paper"]["citation"] = "Revised citation"
                config["paper"]["metrics"][1]["reported_value"] = 0.75
                path.write_text(yaml.safe_dump(config))
                runner = Reproduction(load_experiment(path))
                with self.assertRaisesRegex(ValueError, "correction reason"):
                    runner.run(evaluate_from=run, output_dir=root / "rejected")
                self.assertFalse((root / "rejected").exists())
                with self.assertWarnsRegex(
                    UserWarning, "Reinstated paper comparisons.*pr_auc"
                ):
                    corrected = runner.run(
                        evaluate_from=run,
                        output_dir=root / "corrected",
                        correct_deviations={1: 1},
                        reinstate_paper_gap=["pr_auc"],
                        correction_reason="Verified average precision",
                    )
            self.assertEqual(
                corrected["deviations"], ["paper.metrics: Additional scoring note"]
            )
            self.assertEqual(
                corrected["deviation_changes"]["corrected"],
                [{"training_index": 1, "evaluation_index": 1}],
            )
            self.assertEqual(corrected["deviation_changes"]["added"], [])
            self.assertEqual(corrected["deviation_changes"]["omitted"], [])
            self.assertEqual(corrected["experiment_id"], replay["experiment_id"])
            self.assertEqual(corrected["training_run_id"], replay["training_run_id"])
            self.assertNotEqual(corrected["run_id"], replay["run_id"])
            self.assertEqual(
                corrected["training_report_sha256"], replay["training_report_sha256"]
            )
            self.assertEqual(
                corrected["training_provenance"], replay["training_provenance"]
            )
            self.assertEqual(
                corrected["correction"]["paper_fields"],
                ["citation", "metrics.pr_auc.reported_value"],
            )
            self.assertEqual(
                corrected["correction"]["reinstated_paper_gaps"], ["pr_auc"]
            )
            self.assertIsNotNone(corrected["summary"]["pr_auc"]["port_minus_paper"])
            self.assertEqual(snapshot(), original)
            for field, value in (
                ("best_epoch", -1),
                ("monitor", "unknown"),
                ("best_score", None),
            ):
                with patch.dict(
                    report["selection"]["baseline"]["1337"], {field: value}
                ):
                    (run / "result.json").write_text(json.dumps(report))
                    with (
                        self.subTest(field=field),
                        self.assertRaisesRegex(ValueError, "selection evidence"),
                    ):
                        SavedRun(run, report["configuration"])
            (run / "result.json").write_text(json.dumps(report))
            saved = SavedRun(run, report["configuration"])
            checkpoint = saved.seed_dir("baseline", 1337) / "best.ckpt"
            checkpoint.write_bytes(b"replaced weights")
            with self.assertRaisesRegex(ValueError, "checkpoint fingerprints"):
                SavedRun(run, report["configuration"])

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

    def test_legacy_replay_omits_selection(self):
        with tempfile.TemporaryDirectory() as tmp, synthetic_classes():
            root = Path(tmp)
            config = synthetic_cohort(root)
            config["controls"]["seeds"] = [42]
            path = root / "test.yaml"
            path.write_text(yaml.safe_dump(config))
            runner = Reproduction(load_experiment(path), exclude_paper_gap=["pr_auc"])
            report = runner.run(data_root=root, output_dir=root / "runs")
            (run,) = (root / "runs").iterdir()
            del report["documentation"]
            report["deviations"] = ["Originally disclosed"]
            del report["configuration"]["training_by_role"]
            del report["selection"]
            for key in (
                "experiment_id",
                "training_defaults",
                "checkpoint_sha256",
                "run_id",
                "training_run_id",
                "excluded_paper_gaps",
            ):
                del report[key]
            (run / "result.json").write_text(json.dumps(report))
            with self.assertWarnsRegex(UserWarning, "omitted 1"):
                replay = Reproduction(load_experiment(path)).run(
                    evaluate_from=run, output_dir=root / "rescored"
                )
            self.assertEqual(
                replay["deviation_changes"]["omitted"], ["Originally disclosed"]
            )
            (rescored,) = (root / "rescored").iterdir()
            with self.assertRaisesRegex(ValueError, "Select the original training run"):
                SavedRun(rescored, runner.plan())
            self.assertTrue(replay["training_run_id"].startswith("legacy-sha256:"))
            self.assertNotIn("checkpoint_sha256", replay)
            self.assertEqual(
                replay["training_provenance"]["excluded_paper_gaps"], ["pr_auc"]
            )
            self.assertIsNone(replay["training_provenance"]["documentation"])
            self.assertEqual(
                replay["documentation"],
                {"assumptions": [], "deviations": [], "changelog": []},
            )
            self.assertEqual(replay["deviations"], ["Originally disclosed"])
            self.assertIsNone(replay["summary"]["pr_auc"]["port_minus_paper"])
            self.assertNotIn("selection", replay)
            self.assertEqual(replay["scores"], report["scores"])

            del report["summary"]
            (run / "result.json").write_text(json.dumps(report))
            output = root / "restored"
            args = [
                str(path),
                "--evaluate-from",
                str(run),
                "--output-dir",
                str(output),
                "--correction-reason",
                "Verified average precision",
            ]
            with (
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                cli.main(args)
            self.assertIn("--reinstate-paper-gap", errors.getvalue())
            for invalid in (
                ["1", "remove"],
                ["1", "remove", "--correct-deviation", "1", "remove"],
                ["1", "invalid"],
            ):
                with (
                    self.subTest(invalid=invalid),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    cli.main(args[:-2] + ["--correct-deviation", *invalid])
            self.assertFalse(output.exists())
            with self.assertWarnsRegex(
                UserWarning, "Reinstated paper comparisons.*pr_auc"
            ):
                cli.main(
                    args
                    + ["--correct-deviation", "1", "remove"]
                    + ["--reinstate-paper-gap", "pr_auc"] * 2
                )
            (result,) = output.glob("*/result.json")
            restored = json.loads(result.read_text())
            self.assertIsNone(restored["training_provenance"]["excluded_paper_gaps"])
            self.assertEqual(restored["deviations"], [])
            self.assertEqual(
                restored["training_provenance"]["deviations"], ["Originally disclosed"]
            )
            self.assertEqual(
                restored["deviation_changes"]["corrected"],
                [{"training_index": 1, "evaluation_index": None}],
            )
            self.assertIn("--correct-deviation 1 remove", restored["command"])
            self.assertEqual(restored["excluded_paper_gaps"], ["roc_auc"])
            self.assertIsNone(restored["summary"]["roc_auc"]["port_minus_paper"])
            self.assertIsNotNone(restored["summary"]["pr_auc"]["port_minus_paper"])
            self.assertEqual(
                restored["correction"]["reinstated_paper_gaps"], ["pr_auc"]
            )
            self.assertEqual(restored["command"].count("--reinstate-paper-gap"), 1)

    def test_replay_uses_fit_time_optimizer_defaults(self):
        with tempfile.TemporaryDirectory() as tmp, synthetic_classes():
            root = Path(tmp)
            config = synthetic_cohort(root)
            config["controls"].update(seeds=[42], training={"epochs": 1})
            path = root / "experiment.yaml"
            sgd = {"optimizer": {"target": "torch.optim.SGD", "params": {"lr": 0.01}}}
            for case, variant in (
                ("plain", None),
                ("shared", Variant(name="shared", controls={"training": sgd})),
                (
                    "role",
                    Variant(
                        name="role", baseline={"controls_override": {"training": sgd}}
                    ),
                ),
            ):
                with self.subTest(case=case):
                    recipe = copy.deepcopy(config)
                    training = recipe["controls"]["training"]
                    if case == "role":
                        training = {}
                        recipe["baseline"]["controls_override"] = {"training": training}
                    training["optimizer"] = {"params": {"amsgrad": True}}
                    path.write_text(yaml.safe_dump(recipe))
                    experiment = load_experiment(path)
                    output = root / case
                    fit = Reproduction(experiment, variant=variant).run(
                        data_root=root, output_dir=output
                    )
                    (run,) = output.iterdir()
                    with patch.dict(
                        DEFAULT_TRAINING["optimizer"], target="torch.optim.SGD"
                    ):
                        runner = Reproduction(experiment, variant=variant)
                        # The same YAML is invalid for a new fit under today's default.
                        with self.assertRaisesRegex(ValueError, "amsgrad"):
                            runner.plan()
                        with self.assertRaisesRegex(ValueError, "amsgrad"):
                            runner.run(data_root=root, output_dir=root / "rejected")
                        self.assertFalse((root / "rejected").exists())
                        with (
                            patch.object(
                                validation,
                                "_optimizer",
                                side_effect=AssertionError(
                                    "unexpected optimizer probe"
                                ),
                            ),
                            patch.object(
                                Trainer,
                                "train",
                                side_effect=AssertionError("unexpected training"),
                            ),
                        ):
                            replay = runner.run(
                                evaluate_from=run, output_dir=root / "rescored"
                            )
                    self.assertEqual(replay["configuration"], fit["configuration"])
                    self.assertEqual(
                        replay["training_defaults"], fit["training_defaults"]
                    )
                    self.assertEqual(replay["scores"], fit["scores"])

    def test_configured_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = synthetic_cohort(root)
            config["experiment_id"] = "synthetic-table-1"
            config["paper"]["training"] = {"epochs": 50, "comment": "Section 4.2"}
            config["controls"]["training"] = {
                "epochs": 2,
                "batch_size": 8,
                "optimizer": {"params": {"lr": 0.002}},
                "trainer": {"weight_decay": 0.01, "max_grad_norm": None},
            }
            config["reproduction"]["controls_override"] = {
                "training": {"batch_size": 4}
            }
            config["baseline"]["controls_override"] = {
                "training": {
                    "optimizer": {"params": {"lr": 0.0005}},
                    "trainer": {"max_grad_norm": 0.5},
                }
            }
            path = root / "test.yaml"
            path.write_text(yaml.safe_dump(config))
            fits, groups, held_out = {}, [], []
            real_evaluate = Trainer.evaluate
            real_init = torch.optim.Optimizer.__init__
            # Scripted validation loss makes epoch 0 win every fit.
            losses = iter([0.1, 0.9] * 4)

            def evaluate(trainer, dataloader):
                scores = real_evaluate(trainer, dataloader)
                if dataloader is trainer._validation:
                    scores["loss"] = next(losses)
                else:
                    held_out.append(
                        {k: v.clone() for k, v in trainer.model.state_dict().items()}
                    )
                return scores

            def construct(optimizer, parameters, defaults):
                # What Trainer hands the optimizer: parameter groups and options.
                groups.append(
                    (
                        [(g["weight_decay"], len(g["params"])) for g in parameters],
                        defaults,
                    )
                )
                real_init(optimizer, parameters, defaults)

            real_train = Trainer.train

            def record_fit(*args, **kwargs):
                # Observe only fitted groups, excluding preflight probes.
                with patch.object(torch.optim.Optimizer, "__init__", construct):
                    return real_train(*args, **kwargs)

            with (
                synthetic_classes(),
                patch.object(
                    Trainer, "train", autospec=True, side_effect=record_fit
                ) as train,
                patch.object(Trainer, "evaluate", autospec=True, side_effect=evaluate),
                redirect_stdout(io.StringIO()),
            ):
                cli.main(
                    [str(path), "--data-root", tmp, "--output-dir", str(root / "runs")]
                )
            for call in train.call_args_list:
                options = call.kwargs
                fits.setdefault(type(call.args[0].model).__name__, []).append(
                    (
                        options["epochs"],
                        options["optimizer_params"],
                        options["weight_decay"],
                        options["max_grad_norm"],
                        options["train_dataloader"].batch_size,
                        options["val_dataloader"].batch_size,
                    )
                )
            # Each role runs the exported plan for both seeds.
            self.assertEqual(
                fits,
                {
                    "RNN": [(2, {"lr": 0.002}, 0.01, None, 4, 4)] * 2,
                    "LogisticRegression": [(2, {"lr": 0.0005}, 0.01, 0.5, 8, 8)] * 2,
                },
            )
            self.assertEqual(
                [defaults["lr"] for _, defaults in groups],
                [0.002] * 2 + [0.0005] * 2,
            )
            # Trainer.weight_decay reaches the parameter groups it applies to.
            for parameters, _ in groups:
                self.assertEqual([decay for decay, _ in parameters], [0.01, 0.0])
                self.assertTrue(all(size for _, size in parameters))

            (run,) = (root / "runs").iterdir()
            report = json.loads((run / "result.json").read_text())
            roles = report["configuration"]["training_by_role"]
            self.assertEqual([roles[role]["batch_size"] for role in roles], [4, 8])
            self.assertEqual(
                [roles[role]["trainer"]["max_grad_norm"] for role in roles], [None, 0.5]
            )
            self.assertEqual(
                [roles[role]["optimizer"]["params"]["lr"] for role in roles],
                [0.002, 0.0005],
            )
            self.assertEqual(report["paper"]["training"]["comment"], "Section 4.2")
            self.assertNotIn(tmp, json.dumps(report))
            self.assertNotIn("private0", json.dumps(report))
            index = 0
            for role in roles:
                for seed in ("42", "1337"):
                    evidence = report["selection"][role][seed]
                    self.assertEqual(
                        (
                            evidence["monitor"],
                            evidence["validations"],
                            evidence["best_epoch"],
                        ),
                        ("loss", 2, 0),
                    )
                    self.assertEqual(evidence["best_score"], 0.1)
                    weights = run / "SyntheticOutcome" / role / f"seed{seed}"
                    best = torch.load(weights / "best.ckpt", weights_only=True)
                    last = torch.load(weights / "last.ckpt", weights_only=True)
                    scored = held_out[index]
                    index += 1
                    # Held-out scoring used the weights selected at epoch 0,
                    # not the weights of the last epoch.
                    self.assertTrue(all(torch.equal(scored[k], best[k]) for k in best))
                    self.assertFalse(all(torch.equal(scored[k], last[k]) for k in last))

            # A subset of the cited metrics leaves the fitted settings intact.
            config["paper"]["metrics"].pop()
            path.write_text(yaml.safe_dump(config))
            with (
                synthetic_classes(),
                patch.object(
                    Trainer, "train", side_effect=AssertionError("unexpected training")
                ),
                redirect_stdout(io.StringIO()),
            ):
                cli.main(
                    [
                        str(path),
                        "--evaluate-from",
                        str(run),
                        "--output-dir",
                        str(root / "rescored"),
                    ]
                )
            (rescored,) = (root / "rescored").iterdir()
            replay = json.loads((rescored / "result.json").read_text())
            self.assertEqual(replay["configuration"]["training_by_role"], roles)
            self.assertEqual(replay["selection"], report["selection"])
            self.assertEqual(replay["training_metrics"], ["roc_auc", "pr_auc"])

            self.assertEqual(replay["evaluation_metrics"], ["roc_auc"])
            for seeds in replay["scores"].values():
                for scores in seeds.values():
                    self.assertEqual(set(scores), {"roc_auc"})

            self.assertEqual(replay["experiment_id"], "synthetic-table-1")
            with (
                patch.dict(config, experiment_id="different-claim"),
                synthetic_classes(),
            ):
                path.write_text(yaml.safe_dump(config))
                with self.assertRaisesRegex(ValueError, "experiment_id"):
                    Reproduction(load_experiment(path)).run(
                        evaluate_from=run, output_dir=root / "rejected"
                    )
            # Dropping an override changes the requested training settings.
            del config["baseline"]["controls_override"]
            path.write_text(yaml.safe_dump(config))
            errors = io.StringIO()
            with (
                synthetic_classes(),
                patch.object(
                    Trainer, "train", side_effect=AssertionError("unexpected training")
                ),
                redirect_stdout(io.StringIO()),
                redirect_stderr(errors),
                self.assertRaises(SystemExit),
            ):
                cli.main(
                    [
                        str(path),
                        "--evaluate-from",
                        str(run),
                        "--output-dir",
                        str(root / "rejected"),
                    ]
                )
            self.assertIn("Saved training settings differ", errors.getvalue())
            self.assertFalse((root / "rejected").exists())

    def test_validation_only_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = synthetic_cohort(root)
            config["paper"]["metrics"] = [{"name": "pr_auc", "reported_value": 0.8}]
            config["controls"]["seeds"] = [42]
            config["controls"]["training"] = {
                "epochs": 2,
                "trainer": {"monitor": "roc_auc", "monitor_criterion": "max"},
            }
            path = root / "test.yaml"
            path.write_text(yaml.safe_dump(config))
            scored, validated = [], []
            real_evaluate = Trainer.evaluate

            def evaluate(trainer, dataloader):
                metrics = list(trainer.metrics)
                (validated if dataloader is trainer._validation else scored).append(
                    metrics
                )
                return real_evaluate(trainer, dataloader)

            with (
                synthetic_classes(),
                patch.object(
                    Trainer, "train", autospec=True, side_effect=Trainer.train
                ) as train,
                patch.object(Trainer, "evaluate", autospec=True, side_effect=evaluate),
                redirect_stdout(io.StringIO()),
            ):
                cli.main(
                    [str(path), "--data-root", tmp, "--output-dir", str(root / "runs")]
                )
            # The monitor is scored on validation samples only. Held-out scoring
            # and every comparison row keep the paper's metric list.
            self.assertEqual(validated, [["pr_auc", "roc_auc"]] * 4)
            self.assertEqual(scored, [["pr_auc"]] * 2)
            self.assertEqual(train.call_count, 2)
            (run,) = (root / "runs").iterdir()
            report = json.loads((run / "result.json").read_text())
            self.assertEqual(list(report["summary"]), ["pr_auc"])
            self.assertEqual(report["configuration"]["training"]["metrics"], ["pr_auc"])
            for role in ("reproduction", "baseline"):
                self.assertEqual(set(report["scores"][role]["42"]), {"pr_auc"})
                evidence = report["selection"][role]["42"]
                self.assertEqual(
                    (
                        evidence["monitor"],
                        evidence["monitor_criterion"],
                        evidence["validations"],
                    ),
                    ("roc_auc", "max", 2),
                )
