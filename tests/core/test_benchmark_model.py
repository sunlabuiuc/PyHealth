# Author: YuXuan Jiang
# Description: End-to-end synthetic tests for ModelBenchmark uncertainty and calibration.

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock, patch

import numpy as np

from pyhealth.benchmarks import Evaluation, ModelBenchmark, Result
from pyhealth.benchmarks.model import _write_json
from pyhealth.datasets import PatientSplit, create_sample_dataset
from pyhealth.tasks import BaseTask

PATIENT_IDS = [f"SYN_PT_{i:03d}" for i in range(20)]


class SyntheticBenchmarkDataset:
    """Lightweight synthetic dataset implementing ``set_task(task, split)``."""

    def __init__(
        self, root: str | None = None, dev: bool = False, cache_dir: str | None = None
    ):
        self.root = root
        self.dev = dev
        self.cache_dir = cache_dir

    def set_task(self, task: Any, split: Any) -> tuple[Any, Any, Any]:
        samples = task.build_samples()
        patient_to_index: dict[str, list[int]] = {}
        for idx, sample in enumerate(samples):
            patient_to_index.setdefault(sample["patient_id"], []).append(idx)
        parts_idx = split.split_indices(patient_to_index)
        train_samples = [samples[int(i)] for i in parts_idx[0]]
        train_ds = create_sample_dataset(
            train_samples,
            task.input_schema,
            task.output_schema,
            dataset_name="synthetic_bty96",
            task_name=task.task_name,
            in_memory=False,
        )
        other_parts = [
            create_sample_dataset(
                [samples[int(i)] for i in idx_arr],
                task.input_schema,
                task.output_schema,
                dataset_name="synthetic_bty96",
                task_name=task.task_name,
                input_processors=train_ds.input_processors,
                output_processors=train_ds.output_processors,
                in_memory=False,
            )
            for idx_arr in parts_idx[1:]
        ]
        return (train_ds, *other_parts)


class SyntheticBinaryTask(BaseTask):
    """Synthetic binary classification task."""

    task_name: str = "synthetic_binary_bty96"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return []

    def build_samples(self) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": pid,
                "visit_id": f"{pid}-v0",
                "conditions": [f"C{i % 2}", f"C{(i % 3) + 2}"],
                "label": i % 2,
            }
            for i, pid in enumerate(PATIENT_IDS)
        ]


class SyntheticMulticlassTask(BaseTask):
    """Synthetic 3-class classification task."""

    task_name: str = "synthetic_multiclass_bty96"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "multiclass"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return []

    def build_samples(self) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": pid,
                "visit_id": f"{pid}-v0",
                "conditions": [f"C{i % 3}", f"C{(i + 1) % 3 + 3}"],
                "label": i % 3,
            }
            for i, pid in enumerate(PATIENT_IDS)
        ]


class SyntheticRegressionTask(BaseTask):
    """Synthetic regression task."""

    task_name: str = "synthetic_regression_bty96"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "regression"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return []

    def build_samples(self) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": pid,
                "visit_id": f"{pid}-v0",
                "conditions": [f"C{i % 2}", f"C{(i % 4) + 2}"],
                "label": 1.0 + 0.5 * i,
            }
            for i, pid in enumerate(PATIENT_IDS)
        ]


class SyntheticMultilabelTask(BaseTask):
    """Synthetic multilabel task to verify graceful fallback."""

    task_name: str = "synthetic_multilabel_bty96"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "multilabel"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return []

    def build_samples(self) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": pid,
                "visit_id": f"{pid}-v0",
                "conditions": [f"C{i % 2}", f"C{(i % 3) + 2}"],
                "label": [f"M{i % 2}", f"M{(i + 1) % 3}"],
            }
            for i, pid in enumerate(PATIENT_IDS)
        ]


class SyntheticTimeseriesBinaryTask(BaseTask):
    """Synthetic per-step timeseries_binary task."""

    task_name: str = "synthetic_ts_binary_bty96"
    input_schema: ClassVar[dict[str, str]] = {"dynamic": "timeseries"}
    output_schema: ClassVar[dict[str, Any]] = {
        "label": ("timeseries_binary", {"timeline": ["dynamic"]})
    }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return []

    def build_samples(self) -> list[dict[str, Any]]:
        t0 = datetime(2025, 1, 1, 0, 0, 0)
        samples = []
        for idx, pid in enumerate(PATIENT_IDS):
            n_steps = 3 + (idx % 2)
            times = [t0 + timedelta(hours=h) for h in range(n_steps)]
            vals = np.array([[float(idx % 3), float(h)] for h in range(n_steps)])
            labels = [float((idx + h) % 2) for h in range(n_steps)]
            samples.append(
                {
                    "patient_id": pid,
                    "dynamic": (times, vals),
                    "label": {
                        "time": [float(h) for h in range(n_steps)],
                        "values": labels,
                    },
                }
            )
        return samples


def _load_leaderboard_run_module():
    run_path = Path(__file__).resolve().parents[2] / "leaderboard" / "model" / "run.py"
    spec = importlib.util.spec_from_file_location("leaderboard_model_run", run_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_task_config(
    *,
    task_id: str,
    task_target: str,
    metrics: list[str] | None,
    model_target: str = "pyhealth.models.MLP",
    model_params: dict[str, Any] | None = None,
    seeds: list[int] | None = None,
    evaluation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "task": {
            "id": task_id,
            "target": task_target,
            "params": {},
            "dataset": {
                "target": f"{__name__}.SyntheticBenchmarkDataset",
            },
        },
        "split": {
            "target": "pyhealth.datasets.PatientSplit",
            "params": {
                "ratios": [0.6, 0.2, 0.2],
                "seeds": seeds if seeds is not None else [42, 1337],
            },
        },
        "training": {
            "batch_size": 4,
            "epochs": 1,
            "metrics": metrics,
            "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.01}},
            "trainer": {"load_best_model_at_last": False},
        },
        "models": [
            {
                "id": "test_model",
                "name": "Test Model",
                "version": "v1",
                "target": model_target,
                "params": model_params
                if model_params is not None
                else {"embedding_dim": 8, "hidden_dim": 8, "n_layers": 1},
            }
        ],
    }
    if evaluation is not None:
        cfg["evaluation"] = evaluation
    return cfg


class TestModelBenchmarkUncertainty(unittest.TestCase):
    """End-to-end ModelBenchmark tests for bootstrap CIs and calibration."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.cache_dir = self.tmp / "cache"
        self.output_dir = self.tmp / "out"
        self.env = {
            "compute": {"device": "cpu"},
            "paths": {
                "cache_dir": str(self.cache_dir),
                "output_dir": str(self.output_dir),
            },
            "dev": False,
        }

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_binary_result_json_saved_roundtrip_and_leaderboard_compat(self):
        task_cfg = _make_task_config(
            task_id="syn_binary",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc", "pr_auc"],
            evaluation={"bootstrap": {"n_boot": 25, "alpha": 0.05}},
        )
        bench = ModelBenchmark(self.env, [task_cfg])
        results = bench.run()
        ev, res = next(iter(results.items()))
        self.assertEqual(res.status, "success", msg=res.metadata)

        for metric in ("roc_auc", "pr_auc", "ECE", "brier", "loss"):
            self.assertIn(metric, res.metrics)
            self.assertIn("mean", res.metrics[metric])
            self.assertIn("std", res.metrics[metric])

        # Per-seed bootstrap CIs are present; no invalid cross-seed CI average.
        self.assertNotIn("bootstrap_ci", res.metadata)
        self.assertIn("evaluation_config", res.metadata)
        for seed_key in ("42", "1337"):
            seed_entry = res.metadata["seeds"][seed_key]
            self.assertIn("bootstrap_ci", seed_entry)
            for metric in ("roc_auc", "pr_auc", "ECE", "brier"):
                ci = seed_entry["bootstrap_ci"][metric]
                self.assertEqual(
                    sorted(ci),
                    [
                        "alpha",
                        "estimate",
                        "lower",
                        "n_boot",
                        "n_clusters",
                        "n_nonfinite",
                        "n_skipped",
                        "resampling_unit",
                        "upper",
                    ],
                )
                self.assertEqual(ci["resampling_unit"], "patient")

        # Written result.json is strict JSON and never leaks patient IDs.
        result_path = bench.run_output_dir(ev, self.output_dir) / "result.json"
        raw_text = result_path.read_text(encoding="utf-8")
        self.assertNotIn("SYN_PT_", raw_text)
        parsed = json.loads(raw_text)
        json.dumps(parsed, allow_nan=False)

        # saved() round-trips identically and same-config run hits cache.
        cached = bench.saved(ev, self.output_dir)
        self.assertIsNotNone(cached)
        self.assertEqual(cached.metrics, res.metrics)
        self.assertEqual(cached.metadata, res.metadata)

        bench_hit = ModelBenchmark(self.env, [task_cfg])
        bench_hit._evaluate_one = Mock(side_effect=AssertionError("should hit cache"))
        hit_res = next(iter(bench_hit.run().values()))
        self.assertEqual(hit_res.metrics, res.metrics)

        # leaderboard/model/run.py build_leaderboards remains backward-compatible.
        run_mod = _load_leaderboard_run_module()
        built = run_mod.build_leaderboards(
            [
                {
                    "id": "syn_board",
                    "name": "Synthetic Binary",
                    "tags": ["binary"],
                    "columns": [{"task": "syn_binary", "label": "Synthetic"}],
                }
            ],
            {"syn_binary": task_cfg},
            bench,
            self.output_dir,
        )
        model_entry = built[0]["models"][0]["results"]["syn_binary"]
        self.assertEqual(sorted(model_entry["metrics"]), ["pr_auc", "roc_auc"])
        self.assertAlmostEqual(
            model_entry["metrics"]["roc_auc"]["mean"], res.metrics["roc_auc"]["mean"]
        )

    def test_cache_invalidates_when_bootstrap_config_changes_or_is_legacy(self):
        cfg_a = _make_task_config(
            task_id="syn_cache",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 20, "alpha": 0.1}},
        )
        bench_a = ModelBenchmark(self.env, [cfg_a])
        ev = next(iter(bench_a.run_configs))
        first = next(iter(bench_a.run().values()))
        self.assertEqual(
            first.metadata["seeds"]["42"]["bootstrap_ci"]["ECE"]["alpha"], 0.1
        )

        # Changing n_boot and alpha forces recomputation even with same version.
        cfg_b = _make_task_config(
            task_id="syn_cache",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 35, "alpha": 0.05}},
        )
        bench_b = ModelBenchmark(self.env, [cfg_b])
        second = next(iter(bench_b.run().values()))
        self.assertEqual(
            second.metadata["seeds"]["42"]["bootstrap_ci"]["ECE"]["alpha"], 0.05
        )
        self.assertEqual(
            second.metadata["seeds"]["42"]["bootstrap_ci"]["ECE"]["n_boot"], 35
        )

        # Corrupted cache containing NaN is rejected by saved().
        result_path = bench_b.run_output_dir(ev, self.output_dir) / "result.json"
        result_path.write_text(
            '{"version":"v1","metrics":{"roc_auc":{"mean":NaN,"std":0}},"metadata":{}}',
            encoding="utf-8",
        )
        self.assertIsNone(bench_b.saved(ev, self.output_dir))

    def test_timeseries_binary_end_to_end_with_rnn_v2(self):
        task_cfg = _make_task_config(
            task_id="syn_ts_binary",
            task_target=f"{__name__}.SyntheticTimeseriesBinaryTask",
            metrics=["roc_auc", "pr_auc"],
            model_target="pyhealth.models.RNN_V2",
            model_params={
                "embedding_dim": {"dynamic": [{"values": 4}]},
                "hidden_dim": 8,
                "rnn_type": "GRU",
            },
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 20, "alpha": 0.05}},
        )
        bench = ModelBenchmark(self.env, [task_cfg])
        _, res = next(iter(bench.run().items()))
        self.assertEqual(res.status, "success", msg=res.metadata)
        for metric in ("roc_auc", "pr_auc", "ECE", "brier"):
            self.assertIn(metric, res.metrics)
            self.assertIn(metric, res.metadata["seeds"]["42"]["bootstrap_ci"])

    def test_multiclass_and_regression_modes(self):
        mc_cfg = _make_task_config(
            task_id="syn_multiclass",
            task_target=f"{__name__}.SyntheticMulticlassTask",
            metrics=["accuracy"],
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 20}},
        )
        reg_cfg = _make_task_config(
            task_id="syn_regression",
            task_target=f"{__name__}.SyntheticRegressionTask",
            metrics=["mae", "mse"],
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 20}},
        )
        bench = ModelBenchmark(self.env, [mc_cfg, reg_cfg])
        results = {ev.params["task_id"]: res for ev, res in bench.run().items()}

        mc = results["syn_multiclass"]
        self.assertEqual(mc.status, "success", msg=mc.metadata)
        for metric in ("accuracy", "ECE", "brier_top1"):
            self.assertIn(metric, mc.metrics)
            self.assertIn(metric, mc.metadata["seeds"]["42"]["bootstrap_ci"])

        reg = results["syn_regression"]
        self.assertEqual(reg.status, "success", msg=reg.metadata)
        for metric in ("mae", "mse"):
            self.assertIn(metric, reg.metrics)
            self.assertIn(metric, reg.metadata["seeds"]["42"]["bootstrap_ci"])
        self.assertNotIn("ECE", reg.metrics)
        self.assertNotIn("brier", reg.metrics)

    def test_bootstrap_disabled_and_default_metrics_none(self):
        task_cfg = _make_task_config(
            task_id="syn_no_boot",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=None,
            seeds=[42],
            evaluation={"bootstrap": {"enabled": False}},
        )
        bench = ModelBenchmark(self.env, [task_cfg])
        _, res = next(iter(bench.run().items()))
        self.assertEqual(res.status, "success", msg=res.metadata)
        for metric in ("pr_auc", "roc_auc", "f1", "ECE", "brier"):
            self.assertIn(metric, res.metrics)
        self.assertNotIn("bootstrap_ci", res.metadata["seeds"]["42"])

    def test_subclass_direct_call_and_override_of_train_and_test(self):
        task_cfg = _make_task_config(
            task_id="syn_subclass_contract",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42],
        )
        bench = ModelBenchmark(self.env, [task_cfg])
        dataset = bench._load_dataset(task_cfg, self.cache_dir)
        parts = dataset.set_task(
            SyntheticBinaryTask(), split=PatientSplit(ratios=[0.6, 0.2, 0.2], seed=42)
        )
        scores = bench._train_and_test(
            task_cfg, task_cfg["models"][0], 42, parts, None
        )
        self.assertIsInstance(scores, dict)
        self.assertIn("roc_auc", scores)
        self.assertIn("ECE", scores)
        self.assertIn("brier", scores)

        # Subclass overriding _train_and_test must have its override invoked.
        class LegacyDerived(ModelBenchmark):
            calls = 0

            def _train_and_test(self, task, model, seed, parts, output_dir):
                self.calls += 1
                return {"custom_metric": 0.777}

        derived = LegacyDerived(self.env, [task_cfg])
        derived._train_and_evaluate_seed = Mock(
            side_effect=AssertionError("should invoke overridden _train_and_test")
        )
        _, res = next(iter(derived.run().items()))
        self.assertEqual(derived.calls, 1)
        self.assertIn("custom_metric", res.metrics)

    def test_missing_patient_ids_never_silently_fallback_to_iid(self):
        trainer = Mock()
        trainer.model = SimpleNamespace(mode="binary")
        trainer.inference.return_value = [np.array([0, 1]), np.array([0.2, 0.8]), 0.1]
        bench = ModelBenchmark({}, [])

        # Missing patient_id on one sample skips patient-clustered CI.
        scores, cis = bench._evaluate_test(
            trainer,
            [{}, {"patient_id": "p1"}],
            2,
            ["accuracy"],
            42,
            {"bootstrap": {"n_boot": 10}},
        )
        self.assertIn("ECE", scores)
        self.assertEqual(cis, {})

        # Explicit sample-level opt-in runs bootstrap and records resampling_unit.
        _, sample_cis = bench._evaluate_test(
            trainer,
            [{}, {}],
            2,
            ["accuracy"],
            42,
            {"bootstrap": {"n_boot": 10, "resampling_unit": "sample"}},
        )
        self.assertEqual(sample_cis["ECE"]["resampling_unit"], "sample")

        # Empty test split raises ValueError instead of ZeroDivisionError.
        with self.assertRaises(ValueError):
            bench._evaluate_test(trainer, [], 2, ["accuracy"], 42, {})

    def test_failed_result_and_write_error_isolation(self):
        # Returned failed Result must never persist error metadata to result.json.
        class ReturnsFailure(ModelBenchmark):
            def _load_dataset(self, task, cache_dir):
                return None

            def _evaluate_one(self, task, model, dataset, output_dir):
                return Result(
                    "failed",
                    {},
                    {"error_type": "ValueError", "error": "patient_id=SECRET_ID"},
                )

        cfg = _make_task_config(
            task_id="syn_fail",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42],
        )
        fail_bench = ReturnsFailure(self.env, [cfg])
        ev, res = next(iter(fail_bench.run().items()))
        self.assertEqual(res.status, "failed")
        self.assertFalse(
            (fail_bench.run_output_dir(ev, self.output_dir) / "result.json").exists()
        )
        self.assertIsNone(fail_bench.saved(ev, self.output_dir))

        # Write error on model 1 must not abort model 2.
        cfg_two = _make_task_config(
            task_id="syn_two",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42],
        )
        cfg_two["models"].append(
            {
                "id": "second_model",
                "name": "Second",
                "version": "v1",
                "target": "pyhealth.models.MLP",
                "params": {},
            }
        )
        iso_bench = ModelBenchmark(self.env, [cfg_two])
        iso_bench._load_dataset = Mock(return_value=None)
        iso_bench._evaluate_one = Mock(
            side_effect=[
                Result("success", {}, {"bad": float("inf")}),
                Result("success", {"roc_auc": {"mean": 0.9, "std": 0.0}}, {"seeds": {}}),
            ]
        )
        results = list(iso_bench.run().values())
        self.assertEqual(results[0].status, "failed")
        self.assertEqual(results[1].status, "success")

        # Strict JSON validation rejects forbidden keys and non-finite floats atomically.
        good_path = self.tmp / "strict.json"
        _write_json(good_path, {"ok": 1})
        with self.assertRaises(ValueError):
            _write_json(good_path, {"error": "leak"})
        with self.assertRaises(ValueError):
            _write_json(good_path, {"val": float("nan")})
        self.assertEqual(json.loads(good_path.read_text(encoding="utf-8")), {"ok": 1})

    def test_strict_bootstrap_config_validation_and_duplicate_seeds(self):
        bad_cfg = _make_task_config(
            task_id="syn_bad_cfg",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42, 42],
        )
        res_dup = next(iter(ModelBenchmark(self.env, [bad_cfg]).run().values()))
        self.assertEqual(res_dup.status, "failed")
        self.assertEqual(res_dup.metadata["error_type"], "ValueError")

        bad_bool = _make_task_config(
            task_id="syn_bad_bool",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42],
            evaluation={"bootstrap": {"enabled": "false"}},
        )
        res_bool = next(iter(ModelBenchmark(self.env, [bad_bool]).run().values()))
        self.assertEqual(res_bool.status, "failed")
        self.assertEqual(res_bool.metadata["error_type"], "TypeError")

    def test_unsupported_mode_falls_back_gracefully(self):
        task_cfg = _make_task_config(
            task_id="syn_multilabel",
            task_target=f"{__name__}.SyntheticMultilabelTask",
            metrics=["f1_micro"],
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 10}},
        )
        bench = ModelBenchmark(self.env, [task_cfg])
        _, res = next(iter(bench.run().items()))
        self.assertEqual(res.status, "success", msg=res.metadata)
        self.assertIn("f1_micro", res.metrics)
        self.assertNotIn("bootstrap_ci", res.metadata["seeds"]["42"])

    def test_example_cli_preserves_yaml_n_boot_and_exits_nonzero_on_failure(self):
        from examples import benchmark_uncertainty_calibration as demo

        task_path = self.tmp / "task.yaml"
        env_path = self.tmp / "env.yaml"
        cfg = _make_task_config(
            task_id="syn_cli",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["roc_auc"],
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 777}},
        )
        task_path.write_text(json.dumps(cfg), encoding="utf-8")
        env_path.write_text(
            json.dumps({"paths": {"output_dir": str(self.output_dir)}}),
            encoding="utf-8",
        )
        fake_bench = Mock()
        fake_bench.return_value.run.return_value = {
            Evaluation({"task_id": "syn_cli", "model_id": "m"}): Result(
                "failed", {}, {"error_type": "RuntimeError"}
            )
        }
        with (
            patch.object(demo, "ModelBenchmark", fake_bench),
            patch.object(
                sys,
                "argv",
                ["demo", "--task-yaml", str(task_path), "--env", str(env_path)],
            ),
        ):
            code = demo.main()
        self.assertEqual(code, 1)
        self.assertEqual(
            fake_bench.call_args.args[1][0]["evaluation"]["bootstrap"]["n_boot"], 777
        )

    def test_failed_refresh_preserves_checkpoint_and_hides_stale_leaderboard_row(self):
        cfg = _make_task_config(
            task_id="syn_atomic",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["accuracy"],
            seeds=[7],
            evaluation={"bootstrap": {"n_boot": 10, "alpha": 0.05}},
        )
        bench = ModelBenchmark(self.env, [cfg])
        ev = next(iter(bench.run_configs))
        expected = bench._expected_evaluation_config(*bench.run_configs[ev])
        bench._load_dataset = Mock(return_value=object())
        bench._evaluate_one = Mock(
            return_value=Result(
                "success",
                {"accuracy": {"mean": 0.5, "std": 0.0}},
                {"evaluation_config": expected, "seeds": {"7": {"metrics": {"accuracy": 0.5}}}},
            )
        )
        first = bench.run()[ev]
        self.assertEqual(first.status, "success")
        out_dir = bench.run_output_dir(ev, self.output_dir)
        result_path = out_dir / "result.json"
        original_bytes = result_path.read_bytes()
        ckpt_path = out_dir / "seed7" / "best.ckpt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_bytes(b"old-checkpoint")

        # Refresh with new n_boot fails: old checkpoint and result.json stay intact.
        cfg["evaluation"]["bootstrap"]["n_boot"] = 11
        bench2 = ModelBenchmark(self.env, [cfg])
        ev2 = next(iter(bench2.run_configs))
        bench2._load_dataset = Mock(return_value=object())
        bench2._evaluate_one = Mock(side_effect=RuntimeError("boom"))
        failed = bench2.run()[ev2]
        self.assertEqual(failed.status, "failed")
        self.assertEqual(result_path.read_bytes(), original_bytes)
        self.assertEqual(ckpt_path.read_bytes(), b"old-checkpoint")

        # Historical saved() still reads it, but match_config=True and leaderboard hide it.
        self.assertIsNotNone(bench2.saved(ev2, self.output_dir))
        self.assertIsNone(bench2.saved(ev2, self.output_dir, match_config=True))

        run_py = Path(__file__).resolve().parents[2] / "leaderboard" / "model" / "run.py"
        spec = importlib.util.spec_from_file_location("bty96_r2_lb_stale", run_py)
        lb_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lb_mod)
        boards = [
            {"id": "b", "name": "B", "columns": [{"task": "syn_atomic", "label": "S"}]}
        ]
        built = lb_mod.build_leaderboards(boards, {"syn_atomic": cfg}, bench2, self.output_dir)
        self.assertIsNone(built[0]["models"][0]["results"]["syn_atomic"])

    def test_split_change_legacy_cache_isolation_and_public_whitelist(self):
        cfg = _make_task_config(
            task_id="syn_cache_iso",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["accuracy"],
            seeds=[7],
            evaluation={"bootstrap": {"n_boot": 10, "alpha": 0.05}},
        )
        bench = ModelBenchmark(self.env, [cfg])
        ev = next(iter(bench.run_configs))
        bench._load_dataset = Mock(return_value=object())
        bench._evaluate_one = Mock(
            return_value=Result(
                "success",
                {"accuracy": {"mean": 0.5, "std": 0.0}},
                {
                    "evaluation_config": bench._expected_evaluation_config(*bench.run_configs[ev]),
                    "seeds": {"7": {"metrics": {"accuracy": 0.5}}},
                },
            )
        )
        self.assertEqual(bench.run()[ev].metrics["accuracy"]["mean"], 0.5)

        # Changing split ratios invalidates cache even with same version and n_boot.
        cfg["split"]["params"]["ratios"] = [0.8, 0.1, 0.1]
        bench_split = ModelBenchmark(self.env, [cfg])
        ev_split = next(iter(bench_split.run_configs))
        bench_split._load_dataset = Mock(return_value=object())
        bench_split._evaluate_one = Mock(
            return_value=Result(
                "success",
                {"accuracy": {"mean": 0.9, "std": 0.0}},
                {
                    "evaluation_config": bench_split._expected_evaluation_config(
                        *bench_split.run_configs[ev_split]
                    ),
                    "seeds": {"7": {"metrics": {"accuracy": 0.9}}},
                },
            )
        )
        self.assertEqual(bench_split.run()[ev_split].metrics["accuracy"]["mean"], 0.9)

        # Unwhitelisted debug lists and extra metric keys are rejected before persistence.
        cfg_priv = _make_task_config(
            task_id="syn_priv_wl",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["accuracy"],
            seeds=[7],
        )
        bench_priv = ModelBenchmark(self.env, [cfg_priv])
        ev_priv = next(iter(bench_priv.run_configs))
        bench_priv._load_dataset = Mock(return_value=object())
        bench_priv._evaluate_one = Mock(
            return_value=Result(
                "success",
                {"accuracy": {"mean": 0.5, "std": 0.0, "per_patient": [{"subject_id": "X"}]}},
                {"debug": {"subject_ids": ["SYN_SECRET"]}},
            )
        )
        res_priv = bench_priv.run()[ev_priv]
        self.assertEqual(res_priv.status, "failed")
        self.assertFalse((bench_priv.run_output_dir(ev_priv, self.output_dir) / "result.json").exists())

    def test_mixed_id_order_real_collator_and_multiclass_val_missing_class(self):
        # Mixed patient_id order with real get_dataloader/collate_fn_dict_with_padding.
        for first_has_id in (True, False):
            trainer = Mock()
            trainer.model = SimpleNamespace(mode="binary")
            trainer.inference.side_effect = lambda loader: (
                list(loader),
                np.arange(2),
                np.array([0.2, 0.8]),
                0.1,
            )[1:]
            samples = [{"x": 1, "patient_id": "a"}, {"x": 2}]
            if not first_has_id:
                samples.reverse()
            scores, cis = ModelBenchmark({}, [])._evaluate_test(
                trainer, samples, 2, ["accuracy"], 42, {"bootstrap": {"n_boot": 5}}
            )
            self.assertEqual(scores["accuracy"], 1.0)
            self.assertEqual(cis, {})

        # Validation split missing a class does not crash multiclass training.
        task_cfg = _make_task_config(
            task_id="syn_mc_val_missing",
            task_target=f"{__name__}.SyntheticMulticlassTask",
            metrics=["accuracy", "roc_auc_macro_ovr"],
            seeds=[1],
            evaluation={"bootstrap": {"n_boot": 10}},
        )
        bench = ModelBenchmark(self.env, [task_cfg])
        _, res = next(iter(bench.run().items()))
        self.assertEqual(res.status, "success", msg=res.metadata)
        self.assertIn("accuracy", res.metrics)
        self.assertIn("ECE", res.metrics)

    def test_leaderboard_default_metrics_and_aliases(self):
        run_py = Path(__file__).resolve().parents[2] / "leaderboard" / "model" / "run.py"
        spec = importlib.util.spec_from_file_location("bty96_r2_lb_def", run_py)
        lb_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lb_mod)

        cfg = _make_task_config(
            task_id="syn_lb_def",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=None,
            seeds=[7],
        )
        bench = ModelBenchmark(self.env, [cfg])
        ev = next(iter(bench.run_configs))
        bench._load_dataset = Mock(return_value=object())
        bench._evaluate_one = Mock(
            return_value=Result(
                "success",
                {"roc_auc": {"mean": 0.85, "std": 0.03}},
                {
                    "evaluation_config": bench._expected_evaluation_config(*bench.run_configs[ev]),
                    "seeds": {"7": {"metrics": {"roc_auc": 0.85}}},
                },
            )
        )
        self.assertEqual(bench.run()[ev].status, "success")
        boards = [
            {"id": "b", "name": "B", "columns": [{"task": "syn_lb_def", "label": "S"}]}
        ]
        built = lb_mod.build_leaderboards(boards, {"syn_lb_def": cfg}, bench, self.output_dir)
        self.assertEqual(built[0]["columns"][0]["metrics"], ["roc_auc"])
        self.assertEqual(
            built[0]["models"][0]["results"]["syn_lb_def"]["metrics"]["roc_auc"],
            {"mean": 0.85, "std": 0.03},
        )
        self.assertEqual(
            lb_mod._expand_metric_aliases(["hits@n", "mean_rank"]),
            ["HITS@1", "HITS@5", "HITS@10", "mean_rank", "mean_reciprocal_rank"],
        )

    def test_gold_test_split_never_leaks_subject_ids_into_result_json(self):
        cfg = _make_task_config(
            task_id="syn_gold_privacy",
            task_target=f"{__name__}.SyntheticBinaryTask",
            metrics=["accuracy"],
            seeds=[42],
            evaluation={"bootstrap": {"n_boot": 10}},
        )
        cfg["split"] = {
            "target": "pyhealth.datasets.GoldTestSplit",
            "params": {"seeds": [42], "gold_subjects": PATIENT_IDS[:2]},
        }
        bench = ModelBenchmark(self.env, [cfg])
        ev = next(iter(bench.run_configs))
        res = bench.run()[ev]
        self.assertEqual(res.status, "success", msg=res.metadata)
        self.assertIsNotNone(bench.saved(ev, self.output_dir, match_config=True))
        raw = (bench.run_output_dir(ev, self.output_dir) / "result.json").read_text(
            encoding="utf-8"
        )
        for pid in PATIENT_IDS:
            self.assertNotIn(pid, raw)

    def test_trainer_loss_only_custom_processor_and_monitor_checks(self):
        import torch
        from torch.utils.data import DataLoader

        from pyhealth.processors.label_processor import BinaryLabelProcessor
        from pyhealth.trainer import Trainer

        class _ToyBinary(torch.nn.Module):
            mode = "binary"

            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, y: torch.Tensor) -> dict[str, torch.Tensor]:
                return {
                    "loss": self.w**2,
                    "y_true": y,
                    "y_prob": torch.sigmoid(self.w * y),
                }

        def _dl(vals=(0.0, 1.0)):
            return DataLoader([{"y": torch.tensor([v])} for v in vals], batch_size=2)

        # metrics=[] remains loss-only.
        loss_only = Trainer(_ToyBinary(), metrics=[], device="cpu", enable_logging=False)
        self.assertEqual(loss_only.evaluate(_dl()), {"loss": 1.0})

        # Custom LabelProcessor.metrics_fn is respected.
        class _CustomBin(BinaryLabelProcessor):
            @classmethod
            def metrics_fn(cls, y_true, y_prob, metrics=None):
                return {"accuracy": 0.123}

        m_custom = _ToyBinary()
        m_custom.label_processors = {"label": _CustomBin()}
        tr_custom = Trainer(m_custom, metrics=["accuracy"], device="cpu", enable_logging=False)
        self.assertEqual(tr_custom.evaluate(_dl())["accuracy"], 0.123)

        # Unknown monitor raises KeyError instead of silently continuing.
        tr_typo = Trainer(_ToyBinary(), metrics=["accuracy"], device="cpu", enable_logging=False)
        with self.assertRaises(KeyError):
            tr_typo.train(_dl(), _dl(), epochs=1, monitor="acc_typo")

        # All-undefined monitored metric never loads a stale best.ckpt from prior runs.
        stale_dir = self.tmp / "stale_ckpt"
        stale_dir.mkdir()
        torch.save({"w": torch.tensor(-23.0)}, stale_dir / "best.ckpt")
        tr_undef = Trainer(_ToyBinary(), metrics=["roc_auc"], device="cpu", enable_logging=False)
        tr_undef.exp_path = str(stale_dir)
        tr_undef.train(
            _dl(),
            _dl((0.0, 0.0)),
            epochs=1,
            monitor="roc_auc",
            load_best_model_at_last=True,
        )
        self.assertNotEqual(tr_undef.model.w.detach().item(), -23.0)


if __name__ == "__main__":
    unittest.main()
