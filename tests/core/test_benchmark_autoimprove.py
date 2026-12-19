# Author: Junwei He
# Description: Unit tests for running AutoImprover as a ModelBenchmark arm.

from __future__ import annotations

import doctest
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest import mock

import yaml

import pyhealth.benchmarks.autoimprove as autoimprove_bench_mod
import pyhealth.benchmarks.model as model_bench_mod
from pyhealth.autoimprove import (
    AutoImprover,
    ModelSpec,
    Param,
    PipelineConfig,
    ProposerConfig,
    RandomProposer,
    RunConfig,
    SearchSpace,
    SpaceConfig,
    Trial,
)
from pyhealth.benchmarks import (
    AUTOIMPROVE_TARGET,
    ModelBenchmark,
    autoimprove_model_entry,
    is_autoimprove_target,
    run_autoimprove_seed,
)
from pyhealth.models import MLP
from pyhealth.tasks import BaseTask

DATASET_CONFIG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "codes"
      - "bin_label"
      - "cls_label"
      - "reg_label"
"""

PATIENT_IDS = [f"SYN_PT_{i:03d}" for i in range(24)]


class SyntheticBinaryTask(BaseTask):
    """Synthetic binary classification task for fast ModelBenchmark tests."""

    task_name: str = "synthetic_binary_bty80"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        events = patient.get_events("events")
        if not events:
            return []
        ev = events[-1]
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": f"{patient.patient_id}-v0",
                "conditions": ev.codes.split("|"),
                "label": int(ev.bin_label),
            }
        ]


class SyntheticMulticlassTask(BaseTask):
    """Synthetic 3-class classification task for fast ModelBenchmark tests."""

    task_name: str = "synthetic_multiclass_bty80"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "multiclass"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        events = patient.get_events("events")
        if not events:
            return []
        ev = events[-1]
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": f"{patient.patient_id}-v0",
                "conditions": ev.codes.split("|"),
                "label": int(ev.cls_label),
            }
        ]


class SyntheticRegressionTask(BaseTask):
    """Synthetic regression task for fast ModelBenchmark tests."""

    task_name: str = "synthetic_regression_bty80"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "regression"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        events = patient.get_events("events")
        if not events:
            return []
        ev = events[-1]
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": f"{patient.patient_id}-v0",
                "conditions": ev.codes.split("|"),
                "label": float(ev.reg_label),
            }
        ]


class CustomAutoImprover(AutoImprover):
    """Subclass of AutoImprover to verify subclass target support."""


def tiny_search_space() -> SearchSpace:
    """Builds a minimal 2-model search space with tiny hidden dimensions."""
    dim = Param("int", 8, 8, default=8)
    models = {
        "LogisticRegression": ModelSpec(
            "pyhealth.models.LogisticRegression",
            {"embedding_dim": dim},
            rung=1,
        ),
        "MLP": ModelSpec(
            "pyhealth.models.MLP",
            {
                "embedding_dim": dim,
                "hidden_dim": dim,
                "n_layers": Param("int", 1, 1, default=1),
            },
            rung=3,
        ),
    }
    train_params = {
        "epochs": Param("int", 1, 2, default=1),
        "lr": Param("float", 1e-3, 1e-2, log=True, default=5e-3),
        "weight_decay": Param("float", 1e-6, 1e-4, log=True, default=1e-6),
        "batch_size": Param("choice", choices=(8,), default=8),
        "patience": Param("int", 1, 2, default=1),
    }
    return SearchSpace(models=models, train_params=train_params)


def _write_synthetic_dataset(root: Path) -> None:
    """Writes 24 synthetic patients with balanced binary & 3-class labels."""
    rng = random.Random(123)
    vocab = [f"C{i}" for i in range(6)]
    rows = ["patient_id,timestamp,codes,bin_label,cls_label,reg_label"]
    for idx, pid in enumerate(PATIENT_IDS):
        codes = rng.sample(vocab, 3)
        bin_label = idx % 2
        if bin_label == 1 and "C1" not in codes:
            codes[0] = "C1"
        cls_label = idx % 3
        reg_label = round(1.5 * bin_label + 0.25 * cls_label + 0.1, 3)
        rows.append(
            f"{pid},2025-01-{(idx % 24) + 1:02d} 09:00:00,"
            f"{'|'.join(codes)},{bin_label},{cls_label},{reg_label}"
        )
    root.mkdir(parents=True, exist_ok=True)
    (root / "events.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text(DATASET_CONFIG, encoding="utf-8")


def _load_leaderboard_module() -> Any:
    """Loads leaderboard/model/run.py by file path for integration testing."""
    repo_root = Path(__file__).resolve().parents[2]
    run_py = repo_root / "leaderboard" / "model" / "run.py"
    spec = importlib.util.spec_from_file_location("_leaderboard_model_run", run_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {run_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestBenchmarkAutoImprove(unittest.TestCase):
    """Tests AutoImprover integration into ModelBenchmark."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base_dir = Path(cls._tmp.name)
        cls.data_root = cls.base_dir / "data"
        cls.shared_cache = cls.base_dir / "shared_cache"
        _write_synthetic_dataset(cls.data_root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _dataset_cfg(self) -> dict[str, Any]:
        return {
            "target": "pyhealth.datasets.BaseDataset",
            "root": str(self.data_root),
            "tables": ["events"],
            "dataset_name": "SyntheticBTY80",
            "config_path": str(self.data_root / "config.yaml"),
            "num_workers": 1,
        }

    def test_helper_and_target_detection(self) -> None:
        entry = autoimprove_model_entry(
            model_id="auto_arm",
            version="sha123",
            config={"budget": {"rounds": 1}},
            name="AutoImprover Arm",
            n_boot=25,
        )
        self.assertEqual(entry["id"], "auto_arm")
        self.assertEqual(entry["name"], "AutoImprover Arm")
        self.assertEqual(entry["version"], "sha123")
        self.assertEqual(entry["target"], AUTOIMPROVE_TARGET)
        self.assertEqual(
            entry["params"],
            {"config": {"budget": {"rounds": 1}}, "n_boot": 25},
        )

        with self.assertRaises(ValueError):
            autoimprove_model_entry(unknown_option=1)
        for bad_boot in (0, -5, True, "20"):
            with self.subTest(bad_boot=bad_boot), self.assertRaises(ValueError):
                autoimprove_model_entry(n_boot=bad_boot)

        self.assertTrue(is_autoimprove_target(AUTOIMPROVE_TARGET))
        self.assertTrue(is_autoimprove_target("pyhealth.autoimprove.improver.AutoImprover"))
        self.assertTrue(is_autoimprove_target(AutoImprover))
        self.assertTrue(is_autoimprove_target(CustomAutoImprover))
        self.assertFalse(is_autoimprove_target("pyhealth.models.MLP"))
        self.assertFalse(is_autoimprove_target(MLP))
        self.assertFalse(is_autoimprove_target(model_bench_mod.deep_merge))
        with self.assertRaises(ValueError):
            is_autoimprove_target("pyhealth.benchmarks.NoSuchTarget")
        with self.assertRaises(TypeError):
            is_autoimprove_target(123)

    def test_identical_splits_selected_config_privacy_and_leaderboard(self) -> None:
        out_dir = self.base_dir / "out_binary"
        seeds = [42, 1337]
        metrics = ["roc_auc", "pr_auc", "accuracy"]

        task_cfg = {
            "task": {
                "id": "syn_binary",
                "target": SyntheticBinaryTask,
                "params": {},
                "dataset": self._dataset_cfg(),
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.5, 0.25, 0.25], "seeds": seeds},
            },
            "training": {
                "batch_size": 8,
                "epochs": 1,
                "metrics": metrics,
                "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.01}},
                "trainer": {"monitor": "loss", "monitor_criterion": "min"},
            },
            "models": [
                {
                    "id": "mlp",
                    "name": "MLP",
                    "version": "v1",
                    "target": "pyhealth.models.MLP",
                    "params": {"embedding_dim": 8, "hidden_dim": 8, "n_layers": 1},
                },
                autoimprove_model_entry(
                    model_id="autoimprove",
                    name="AutoImprover",
                    version="v1",
                    config={
                        "search": {"proposals_per_round": 2},
                        "budget": {"rounds": 1, "patience": 1},
                        "baseline": {
                            "model": "LogisticRegression",
                            "model_params": {"embedding_dim": 8},
                            "train_params": {"epochs": 1, "batch_size": 8, "lr": 0.01},
                        },
                        "evaluation": {"check": False},
                    },
                    space={
                        "target": f"{__name__}.tiny_search_space",
                        "params": {},
                    },
                    n_boot=20,
                ),
            ],
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {
                "cache_dir": str(self.shared_cache),
                "output_dir": str(out_dir),
            },
        }

        bench = ModelBenchmark(env, [task_cfg])
        results = bench.run()
        by_model = {ev.params["model_id"]: res for ev, res in results.items()}
        self.assertEqual(by_model["mlp"].status, "success")
        self.assertEqual(by_model["autoimprove"].status, "success")

        # 1. All requested task metrics computed with mean & std across seeds.
        self.assertTrue(set(metrics).issubset(by_model["mlp"].metrics))
        self.assertEqual(set(by_model["autoimprove"].metrics), set(metrics))
        for arm in ("mlp", "autoimprove"):
            for m in metrics:
                self.assertIn("mean", by_model[arm].metrics[m])
                self.assertIn("std", by_model[arm].metrics[m])

        # Standard arm keeps exact {"metrics": ...} per seed with no extra keys.
        for seed in seeds:
            self.assertEqual(
                set(by_model["mlp"].metadata["seeds"][str(seed)]),
                {"metrics"},
            )

        mlp_dir = out_dir / "syn_binary" / "mlp"
        auto_dir = out_dir / "syn_binary" / "autoimprove"
        result_json_path = auto_dir / "result.json"
        raw_result_text = result_json_path.read_text(encoding="utf-8")
        saved_result = json.loads(raw_result_text)

        # 2. Strict JSON (allow_nan=False) and zero patient IDs / predictions.
        json.dumps(saved_result, allow_nan=False)
        for pid in PATIENT_IDS:
            self.assertNotIn(pid, raw_result_text)
        self.assertNotIn('"predictions"', raw_result_text)
        self.assertNotIn('"patient_ids"', raw_result_text)

        # 3. Byte-for-byte identical splits + verified selected_config per seed.
        for seed in seeds:
            mlp_split_path = mlp_dir / f"seed{seed}" / "split.json"
            auto_split_path = auto_dir / f"seed{seed}" / "split.json"
            self.assertEqual(mlp_split_path.read_bytes(), auto_split_path.read_bytes())
            self.assertTrue((auto_dir / f"seed{seed}" / "processors.pkl").is_file())

            split_data = json.loads(auto_split_path.read_text(encoding="utf-8"))
            all_split_patients = (
                set(split_data["train"])
                | set(split_data["val"])
                | set(split_data["test"])
            )
            self.assertEqual(all_split_patients, set(PATIENT_IDS))

            seed_meta = by_model["autoimprove"].metadata["seeds"][str(seed)]
            self.assertEqual(set(seed_meta), {"metrics", "selected_config"})
            sel = seed_meta["selected_config"]
            for required_key in (
                "trial_id",
                "model",
                "model_params",
                "train_params",
                "features",
                "selection_metric",
                "selection_score",
                "selection_rule",
                "n_trials",
                "test_summary",
            ):
                self.assertIn(required_key, sel)
            self.assertIn(sel["model"], {"LogisticRegression", "MLP"})
            self.assertEqual(sel["selection_metric"], "roc_auc")
            self.assertEqual(sel["n_trials"], 3)  # baseline + 2 proposals
            self.assertEqual(sel["test_summary"]["metric"], "roc_auc")
            self.assertIsInstance(sel["test_summary"]["held_back"], list)

            sel_path = auto_dir / f"seed{seed}" / "selected_config.json"
            sel_text = sel_path.read_text(encoding="utf-8")
            for pid in PATIENT_IDS:
                self.assertNotIn(pid, sel_text)
            self.assertEqual(json.loads(sel_text), sel)
            self.assertEqual(
                saved_result["metadata"]["seeds"][str(seed)]["selected_config"],
                sel,
            )

            # Verify AutoImprover ran with this split seed in seed<N>/autoimprove.
            auto_run = json.loads(
                (auto_dir / f"seed{seed}" / "autoimprove" / "run.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(auto_run["seed"], seed)
            self.assertTrue(
                (auto_dir / f"seed{seed}" / "autoimprove" / "trials.jsonl").is_file()
            )
            self.assertTrue(
                (auto_dir / f"seed{seed}" / "autoimprove" / "test.json").is_file()
            )

        # 4. Cache hit on second run() without re-running, and rerun on version bump.
        with mock.patch.object(
            ModelBenchmark, "_evaluate_one", wraps=bench._evaluate_one
        ) as spy:
            cached_results = bench.run()
            spy.assert_not_called()
        cached_auto = next(
            r
            for ev, r in cached_results.items()
            if ev.params["model_id"] == "autoimprove"
        )
        self.assertEqual(
            cached_auto.metadata["seeds"]["42"]["selected_config"],
            by_model["autoimprove"].metadata["seeds"]["42"]["selected_config"],
        )

        # Leaderboard compatibility with leaderboard/model/run.py.
        lb_mod = _load_leaderboard_module()
        leaderboards = [
            {
                "id": "rq1_board",
                "name": "RQ1 Test Board",
                "tags": ["rq1"],
                "columns": [{"task": "syn_binary", "label": "Synthetic Outcome"}],
            }
        ]
        built = lb_mod.build_leaderboards(
            leaderboards, {"syn_binary": task_cfg}, bench, out_dir
        )
        self.assertEqual(len(built), 1)
        models_on_board = {m["id"]: m for m in built[0]["models"]}
        self.assertEqual(set(models_on_board), {"mlp", "autoimprove"})
        auto_board_metrics = models_on_board["autoimprove"]["results"]["syn_binary"][
            "metrics"
        ]
        self.assertEqual(set(auto_board_metrics), set(metrics))
        for m in metrics:
            self.assertIsNotNone(auto_board_metrics[m])

        # Bump only autoimprove's version -> mlp reuses cache, autoimprove reruns once.
        bumped_task = {
            **task_cfg,
            "models": [
                task_cfg["models"][0],
                {**task_cfg["models"][1], "version": "v2"},
            ],
        }
        bench_v2 = ModelBenchmark(env, [bumped_task])
        with mock.patch.object(
            ModelBenchmark, "_evaluate_one", wraps=bench_v2._evaluate_one
        ) as spy_v2:
            res_v2 = bench_v2.run()
            self.assertEqual(spy_v2.call_count, 1)
        self.assertTrue(all(r.status == "success" for r in res_v2.values()))
        saved_v2 = json.loads(result_json_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_v2["version"], "v2")

    def test_multiclass_regression_yaml_config_and_subclass(self) -> None:
        out_dir = self.base_dir / "out_multi_reg"
        yaml_path = self.base_dir / "auto_reg.yaml"
        yaml_path.write_text(
            yaml.safe_dump(
                {
                    "search": {"proposals_per_round": 1},
                    "budget": {"rounds": 0},
                    "baseline": {
                        "model": "MLP",
                        "model_params": {
                            "embedding_dim": 8,
                            "hidden_dim": 8,
                            "n_layers": 1,
                        },
                        "train_params": {"epochs": 1, "batch_size": 8, "lr": 0.01},
                    },
                    "evaluation": {"check": False},
                }
            ),
            encoding="utf-8",
        )

        multiclass_task = {
            "task": {
                "id": "syn_multiclass",
                "target": SyntheticMulticlassTask,
                "params": {},
                "dataset": self._dataset_cfg(),
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.5, 0.25, 0.25], "seeds": [42]},
            },
            "training": {
                "batch_size": 8,
                "epochs": 1,
                "metrics": ["accuracy", "f1_macro"],
            },
            "models": [
                {
                    "id": "auto_mc",
                    "name": "CustomAutoImprover",
                    "version": "1",
                    "target": CustomAutoImprover,
                    "params": {
                        "config": RunConfig(
                            search={"proposals_per_round": 1},
                            budget={"rounds": 1, "patience": 1},
                            evaluation={"check": False},
                        ),
                        "space": tiny_search_space,
                        "n_boot": 10,
                    },
                }
            ],
        }
        regression_task = {
            "task": {
                "id": "syn_regression",
                "target": SyntheticRegressionTask,
                "params": {},
                "dataset": self._dataset_cfg(),
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.5, 0.25, 0.25], "seeds": [42]},
            },
            "training": {
                "batch_size": 8,
                "epochs": 1,
                "metrics": ["mae", "mse"],
                "trainer": {"monitor": "mse", "monitor_criterion": "min"},
            },
            "models": [
                autoimprove_model_entry(
                    model_id="auto_reg",
                    version="1",
                    config=str(yaml_path),
                    space=tiny_search_space(),
                    n_boot=10,
                )
            ],
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {
                "cache_dir": str(self.shared_cache),
                "output_dir": str(out_dir),
            },
        }
        results = ModelBenchmark(env, [multiclass_task, regression_task]).run()
        by_task = {ev.params["task_id"]: res for ev, res in results.items()}

        mc_res = by_task["syn_multiclass"]
        self.assertEqual(mc_res.status, "success")
        self.assertEqual(set(mc_res.metrics), {"accuracy", "f1_macro"})
        mc_sel = mc_res.metadata["seeds"]["42"]["selected_config"]
        self.assertEqual(mc_sel["selection_metric"], "accuracy")

        reg_res = by_task["syn_regression"]
        self.assertEqual(reg_res.status, "success")
        self.assertEqual(set(reg_res.metrics), {"mae", "mse"})
        reg_sel = reg_res.metadata["seeds"]["42"]["selected_config"]
        self.assertEqual(reg_sel["selection_metric"], "mse")
        self.assertIsNotNone(reg_sel["test_summary"]["estimate"])

    def test_failure_isolation_and_nan_sanitization(self) -> None:
        task_cfg = {
            "task": {
                "id": "syn_fail_iso",
                "target": SyntheticBinaryTask,
                "params": {},
                "dataset": self._dataset_cfg(),
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.5, 0.25, 0.25], "seeds": [42]},
            },
            "training": {
                "batch_size": 8,
                "epochs": 1,
                "metrics": ["accuracy"],
                "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.01}},
            },
            "models": [
                {
                    "id": "bad_autoimprove",
                    "name": "Broken AutoImprover",
                    "version": "1",
                    "target": AUTOIMPROVE_TARGET,
                    "params": {"config": {"budget": {"nonexistent_key": 99}}},
                },
                {
                    "id": "good_mlp",
                    "name": "Good MLP",
                    "version": "1",
                    "target": "pyhealth.models.MLP",
                    "params": {"embedding_dim": 8, "hidden_dim": 8, "n_layers": 1},
                },
            ],
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {"cache_dir": str(self.shared_cache)},
        }
        results = ModelBenchmark(env, [task_cfg]).run()
        by_model = {ev.params["model_id"]: res for ev, res in results.items()}
        self.assertEqual(by_model["bad_autoimprove"].status, "failed")
        self.assertIn("error_type", by_model["bad_autoimprove"].metadata)
        self.assertEqual(by_model["good_mlp"].status, "success")
        self.assertIn("accuracy", by_model["good_mlp"].metrics)

        # Verify non-finite numbers and code configs sanitize cleanly to strict JSON.
        code_cfg = PipelineConfig("Code", code="def build_and_train():\n    pass\n")
        trial = Trial(
            0,
            0,
            "agent0",
            "explore",
            code_cfg,
            metric_name="roc_auc",
            score=float("nan"),
        )
        fake_improver = SimpleNamespace(
            metric="roc_auc",
            selection_rule=lambda: "best score",
        )
        fake_result = SimpleNamespace(best=trial, trials=[trial])
        fake_holdout = {
            "metric": "roc_auc",
            "held_back": ["unreviewed_feature"],
            "best": {
                "estimate": float("nan"),
                "lower": float("-inf"),
                "upper": float("inf"),
                "n_boot": 0,
            },
            "predictions": {"patient_ids": ["SYN_PT_000"]},
        }
        summary = autoimprove_bench_mod._build_selected_config(
            fake_improver, fake_result, fake_holdout
        )
        encoded = json.dumps(summary, allow_nan=False)
        self.assertNotIn("SYN_PT_000", encoded)
        self.assertEqual(summary["test_summary"]["held_back"], ["unreviewed_feature"])
        self.assertIsNone(summary["selection_score"])
        self.assertIsNone(summary["test_summary"]["estimate"])
        self.assertIsNone(summary["test_summary"]["lower"])
        self.assertIsNone(summary["test_summary"]["upper"])
        self.assertEqual(summary["code_sha"], code_cfg.code_sha)

        del fake_holdout["held_back"]
        unflagged = autoimprove_bench_mod._build_selected_config(
            fake_improver, fake_result, fake_holdout
        )
        self.assertEqual(unflagged["test_summary"]["held_back"], [])

        with self.assertRaises(ValueError):
            run_autoimprove_seed({}, {}, 42, ("only_train", "only_val"))

    def test_resolver_and_validation_branches(self) -> None:
        # Config defaults vs explicit overrides
        default_cfg = autoimprove_bench_mod._resolve_run_config(
            None,
            seed=99,
            device="cpu",
            seed_dir=self.base_dir / "seed99",
            training={},
        )
        self.assertEqual(default_cfg.search.seed, 99)
        self.assertEqual(default_cfg.proposer.seed, 99)
        self.assertEqual(default_cfg.search.device, "cpu")
        self.assertEqual(
            default_cfg.output.run_dir,
            str(self.base_dir / "seed99" / "autoimprove"),
        )

        explicit_cfg = autoimprove_bench_mod._resolve_run_config(
            {
                "search": {"seed": 7, "metric": "pr_auc", "device": "cpu"},
                "proposer": {"type": "random", "seed": 11},
                "output": {"run_dir": str(self.base_dir / "custom_run")},
            },
            seed=99,
            device="cuda:0",
            seed_dir=self.base_dir / "seed99",
            training={"metrics": ["roc_auc", "pr_auc"]},
        )
        self.assertEqual(explicit_cfg.search.seed, 7)
        self.assertEqual(explicit_cfg.proposer.seed, 11)
        self.assertEqual(explicit_cfg.search.metric, "pr_auc")
        self.assertEqual(explicit_cfg.search.device, "cpu")
        self.assertEqual(
            explicit_cfg.output.run_dir,
            str(self.base_dir / "custom_run"),
        )

        with self.assertRaises(TypeError):
            autoimprove_bench_mod._resolve_run_config(
                123, seed=0, device="cpu", seed_dir=None, training={}
            )

        # Proposer resolution variants
        rp = RandomProposer(seed=3)
        self.assertIs(autoimprove_bench_mod._resolve_proposer(rp), rp)
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_proposer(ProposerConfig(seed=3)),
            RandomProposer,
        )
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_proposer({"type": "random", "seed": 3}),
            RandomProposer,
        )
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_proposer(
                {"target": "pyhealth.autoimprove.RandomProposer", "params": {"seed": 5}}
            ),
            RandomProposer,
        )
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_proposer(
                "pyhealth.autoimprove.RandomProposer"
            ),
            RandomProposer,
        )
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_proposer(RandomProposer),
            RandomProposer,
        )
        duck = SimpleNamespace(propose=lambda ctx: None)
        self.assertIs(autoimprove_bench_mod._resolve_proposer(duck), duck)
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_proposer(lambda: RandomProposer(seed=1)),
            RandomProposer,
        )
        with self.assertRaises(TypeError):
            autoimprove_bench_mod._resolve_proposer(42)

        # Space & FeatureSpace resolution variants
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_space(SpaceConfig(models=["MLP"])),
            SearchSpace,
        )
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_space({"models": ["LogisticRegression"]}),
            SearchSpace,
        )
        self.assertIsInstance(
            autoimprove_bench_mod._resolve_space("pyhealth.autoimprove.SearchSpace"),
            SearchSpace,
        )
        with self.assertRaises(TypeError):
            autoimprove_bench_mod._resolve_space(42)

        sentinel_fs = object()
        self.assertIs(
            autoimprove_bench_mod._resolve_features(lambda: sentinel_fs),
            sentinel_fs,
        )
        with self.assertRaises(TypeError):
            autoimprove_bench_mod._resolve_features(42)

        # Strict JSON error handling
        with self.assertRaises(TypeError):
            autoimprove_bench_mod._sanitize_json(object())
        with self.assertRaises(ValueError):
            autoimprove_bench_mod._write_json_strict(
                self.base_dir / "bad_nan.json", {"bad": float("nan")}
            )
        self.assertFalse((self.base_dir / "bad_nan.json").exists())
        with self.assertRaises(ValueError):
            autoimprove_bench_mod._build_selected_config(
                SimpleNamespace(), SimpleNamespace(best=None), {}
            )

        # run_autoimprove_seed input validation errors
        with self.assertRaises(TypeError):
            run_autoimprove_seed(
                {}, {"target": "pyhealth.models.MLP"}, 0, ("tr", "va", "te")
            )
        with self.assertRaises(TypeError):
            run_autoimprove_seed(
                {}, {"params": "not-a-dict"}, 0, ("tr", "va", "te")
            )
        with self.assertRaises(TypeError):
            model_bench_mod._resolve_or_callable(123)

    def test_loss_exclusion_and_ddi_rejection(self) -> None:
        out_dir = self.base_dir / "out_loss_and_ddi"
        auto_arm = autoimprove_model_entry(
            model_id="auto_loss",
            version="v1",
            config={
                "search": {"proposals_per_round": 1},
                "budget": {"rounds": 1, "patience": 1},
                "baseline": {
                    "model": "LogisticRegression",
                    "model_params": {"embedding_dim": 8},
                    "train_params": {
                        "epochs": 1,
                        "batch_size": 8,
                        "lr": 0.01,
                    },
                },
                "evaluation": {"check": False},
            },
            space={
                "target": f"{__name__}.tiny_search_space",
                "params": {},
            },
            n_boot=10,
        )
        # Mixed lists keep prediction metrics. A loss-only override has none.
        task_with_loss = {
            "task": {
                "id": "syn_loss_check",
                "target": SyntheticBinaryTask,
                "params": {},
                "dataset": self._dataset_cfg(),
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.5, 0.25, 0.25], "seeds": [42]},
            },
            "training": {
                "batch_size": 8,
                "epochs": 1,
                "metrics": ["roc_auc", "pr_auc"],
                "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.01}},
                "trainer": {"monitor": "loss", "monitor_criterion": "min"},
            },
            "models": [
                {
                    "id": "mlp_loss",
                    "name": "MLP",
                    "version": "v1",
                    "target": "pyhealth.models.MLP",
                    "params": {"embedding_dim": 8, "hidden_dim": 8, "n_layers": 1},
                },
                {
                    **auto_arm,
                    "training": {"metrics": ["roc_auc", "pr_auc", "loss"]},
                },
                {
                    **auto_arm,
                    "id": "auto_defaults",
                    "training": {"metrics": None},
                },
                {
                    **auto_arm,
                    "id": "auto_only_loss",
                    "training": {"metrics": ["loss"]},
                },
                {
                    **auto_arm,
                    "id": "auto_empty",
                    "training": {"metrics": []},
                },
            ],
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {
                "cache_dir": str(self.shared_cache),
                "output_dir": str(out_dir),
            },
        }
        bench = ModelBenchmark(env, [task_with_loss])
        results = bench.run()
        by_model = {ev.params["model_id"]: res for ev, res in results.items()}
        self.assertEqual(by_model["mlp_loss"].status, "success")
        self.assertEqual(by_model["auto_loss"].status, "success")
        self.assertEqual(by_model["auto_defaults"].status, "success")
        self.assertEqual(
            set(by_model["auto_defaults"].metrics), {"roc_auc", "pr_auc", "f1"}
        )
        for arm in ("auto_only_loss", "auto_empty"):
            with self.subTest(arm=arm):
                failed = by_model[arm]
                self.assertEqual(failed.status, "failed")
                self.assertEqual(failed.metadata["error_type"], "ValueError")
                self.assertIn("prediction metric", failed.metadata["error"])
                self.assertIn("loss", failed.metadata["error"])
                self.assertFalse(failed.metrics)
        self.assertEqual(
            set(by_model["mlp_loss"].metrics),
            {"roc_auc", "pr_auc", "loss"},
        )
        self.assertEqual(
            set(by_model["auto_loss"].metrics),
            {"roc_auc", "pr_auc"},
        )

        # 2. Requesting 'ddi' on an AutoImprover arm fails fast with a clear ValueError.
        ddi_task = {
            **task_with_loss,
            "task": {**task_with_loss["task"], "id": "syn_ddi_reject"},
            "training": {
                **task_with_loss["training"],
                "metrics": ["roc_auc", "ddi"],
            },
            "models": [
                {
                    **auto_arm,
                    "id": "auto_ddi",
                }
            ],
        }
        ddi_results = ModelBenchmark(env, [ddi_task]).run()
        ddi_res = next(iter(ddi_results.values()))
        self.assertEqual(ddi_res.status, "failed")
        self.assertEqual(ddi_res.metadata["error_type"], "ValueError")
        self.assertIn("ddi", ddi_res.metadata["error"])

    def test_doctests(self) -> None:
        for mod in (autoimprove_bench_mod, model_bench_mod):
            with self.subTest(module=mod.__name__):
                failures, attempted = doctest.testmod(mod)
                self.assertEqual(failures, 0)
                self.assertGreater(attempted, 0)


if __name__ == "__main__":
    unittest.main()
