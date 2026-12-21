# Author: Junwei He
# Description: Unit tests for RQ2 StageNet + MIMIC-IV mortality attribution and cost benchmark (BTY-85).

"""Unit tests for :mod:`pyhealth.benchmarks.stagenet_attribution` (BTY-85)."""

from __future__ import annotations

import json
import pickle
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

import torch

from pyhealth.benchmarks import (
    RQ2_DEFAULT_METHODS,
    RQ2_PERCENTAGES,
    StageNetAttributionBenchmark,
    build_stagenet_interpreters,
    build_synthetic_stagenet_mortality_samples,
    evaluate_interpreter_faithfulness_and_cost,
    make_attribution_sample_filter,
    make_scripted_probing_llm,
    normalize_stagenet_interpreter_name,
    split_synthetic_stagenet_mortality,
)
from pyhealth.benchmarks.stagenet_attribution import (
    _assert_no_patient_identifiers,
    _detect_classifier_type,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.datasets.utils import save_processors
from pyhealth.interpret.methods import LLMAgentInterpreter, RandomBaseline
from pyhealth.models import StageNet

REPO_ROOT = Path(__file__).resolve().parents[2]
MIMIC4_DEMO_ROOT = REPO_ROOT / "test-resources" / "core" / "mimic4demo"


class TestInterpreterNormalizationAndFilters(unittest.TestCase):
    """Tests method-name canonicalization, error messages, and sample filters."""

    def test_normalize_supported_and_aliases(self) -> None:
        self.assertEqual(
            normalize_stagenet_interpreter_name("IntegratedGradients"), "ig"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("IntegratedGradientGIM"), "ig_gim"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("RandomBaseline"), "random"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("ShapExplainer"), "shap"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("LimeExplainer"), "lime"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("avg"), "avg_ensemble"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("CRH-Ensemble"), "crh_ensemble"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("VarEnsemble"), "var_ensemble"
        )
        self.assertEqual(
            normalize_stagenet_interpreter_name("LLMAgentInterpreter"), "llm_agent"
        )

    def test_normalize_rejects_incompatible_and_invalid(self) -> None:
        with self.assertRaises(TypeError):
            normalize_stagenet_interpreter_name(123)  # type: ignore[arg-type]

        for bad in (
            "basic_gradient",
            "BasicGradientSaliencyMaps",
            "GradCAM",
            "chefer",
            "CheferRelevance",
            "attention_rollout",
            "raw_attention",
            "tree_shap",
        ):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                normalize_stagenet_interpreter_name(bad)

        with self.assertRaisesRegex(ValueError, "Unknown StageNet interpreter"):
            normalize_stagenet_interpreter_name("nonexistent_explainer")

    def test_sample_filter_modes_and_validation(self) -> None:
        probs = torch.tensor([0.10, 0.45, 0.55, 0.90])

        pred_default = make_attribution_sample_filter("predicted")
        self.assertEqual(pred_default(probs, "binary").tolist(), [-1, -1, 1, 1])
        self.assertEqual(pred_default(probs, "multiclass").tolist(), [1, 1, 1, 1])

        pred_band = make_attribution_sample_filter(
            "predicted", pos_threshold=0.7, neg_threshold=0.3
        )
        self.assertEqual(pred_band(probs, "binary").tolist(), [-1, 0, 0, 1])

        pred_none_neg = make_attribution_sample_filter(
            "predicted", pos_threshold=0.6, neg_threshold=None
        )
        self.assertEqual(pred_none_neg(probs, "binary").tolist(), [-1, -1, -1, 1])

        pos_only = make_attribution_sample_filter("positive", pos_threshold=0.5)
        self.assertEqual(pos_only(probs, "binary").tolist(), [0, 0, 1, 1])

        with self.assertRaises(TypeError):
            make_attribution_sample_filter(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            make_attribution_sample_filter("predicted", pos_threshold=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            make_attribution_sample_filter("unknown_mode")
        with self.assertRaises(ValueError):
            make_attribution_sample_filter("predicted", pos_threshold=1.5)
        with self.assertRaises(ValueError):
            make_attribution_sample_filter(
                "predicted", pos_threshold=0.4, neg_threshold=0.6
            )


class TestScriptedProbingPolicyAndPrivacyAudit(unittest.TestCase):
    """Tests offline scripted probing policy branches and identifier leak checks."""

    def test_scripted_probing_policy_branches(self) -> None:
        with self.assertRaises(TypeError):
            make_scripted_probing_llm(max_probes=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            make_scripted_probing_llm(max_probes=0)

        stub = make_scripted_probing_llm(max_probes=2)
        self.assertTrue(getattr(stub, "is_scripted_stub", False))

        # 1) Zero-tools fallback branch (both 2D list and 1D int coordinates).
        zero_tools_reply = json.loads(
            stub(
                "sys",
                json.dumps(
                    {
                        "enabled_tools": [],
                        "cached_attributions": [],
                        "features": {
                            "icd_codes": {
                                "is_token": True,
                                "entries": [{"index": [0, 1], "value": 3}],
                            },
                            "flat_feat": {
                                "is_token": False,
                                "entries": [{"index": 2, "value": -1.5}],
                            },
                        },
                        "history": [],
                    }
                ),
            )
        )
        self.assertEqual(zero_tools_reply["action"], "final")
        self.assertEqual(zero_tools_reply["attributions"]["icd_codes"]["0,1"], 1.0)
        self.assertEqual(zero_tools_reply["attributions"]["flat_feat"]["2"], 1.5)

        # 2) Perturb-only branch without prior gradient observations -> probes entries, then final.
        pert_step1 = json.loads(
            stub(
                "sys",
                json.dumps(
                    {
                        "enabled_tools": ["perturb_inputs"],
                        "cached_attributions": [],
                        "features": {
                            "labs": {
                                "is_token": False,
                                "entries": [{"index": [1, 4], "value": 2.5}],
                            }
                        },
                        "history": [],
                    }
                ),
            )
        )
        self.assertEqual(pert_step1["tool"], "perturb_inputs")

        pert_step2 = json.loads(
            stub(
                "sys",
                json.dumps(
                    {
                        "enabled_tools": ["perturb_inputs"],
                        "cached_attributions": [],
                        "features": {"labs": {"is_token": False, "entries": []}},
                        "history": [
                            {
                                "tool": "perturb_inputs",
                                "observation": {
                                    "results": [
                                        {
                                            "feature": "labs",
                                            "indices": [[1, 4]],
                                            "logit_drop": 0.42,
                                        },
                                        {"feature": "", "indices": []},
                                    ]
                                },
                            }
                        ],
                    }
                ),
            )
        )
        self.assertEqual(pert_step2["action"], "final")
        self.assertAlmostEqual(pert_step2["attributions"]["labs"]["1,4"], 0.42)

        # 3) Final step warning with IG-only cache.
        warn_reply = json.loads(
            stub(
                "sys",
                json.dumps(
                    {
                        "enabled_tools": ["read_gradients", "call_interpreter"],
                        "cached_attributions": ["interpreter:integrated_gradients"],
                        "final_step_warning": True,
                        "features": {},
                        "history": [],
                    }
                ),
            )
        )
        self.assertEqual(warn_reply["action"], "final")
        self.assertEqual(
            warn_reply["weights"], {"interpreter:integrated_gradients": 1.0}
        )

    def test_privacy_identifier_audit(self) -> None:
        clean_payload = {
            "version": "v1",
            "metrics": {"ig/comprehensiveness": {"mean": 0.1, "std": 0.01}},
            "metadata": {"seeds": {"42": {"split_counts": {"n_test_patients": 4}}}},
        }
        _assert_no_patient_identifiers(clean_payload, {"10001", "10002"})

        with self.assertRaisesRegex(ValueError, "forbidden identifier key"):
            _assert_no_patient_identifiers(
                {"metadata": {"patient_id": "safe?"}}, {"10001"}
            )
        with self.assertRaisesRegex(ValueError, "leaked as key"):
            _assert_no_patient_identifiers(
                {"metadata": {"10001": 0.5}}, {"10001"}
            )
        with self.assertRaisesRegex(ValueError, "leaked as value"):
            _assert_no_patient_identifiers(
                {"metadata": {"notes": ["ok", "10002"]}}, {"10002"}
            )


class TestSyntheticLeakageAndInterpreters(unittest.TestCase):
    """Tests zero-leakage splitting, all 11 interpreters, and token telemetry."""

    def test_synthetic_split_has_zero_processor_leakage(self) -> None:
        with self.assertRaises(ValueError):
            build_synthetic_stagenet_mortality_samples(n_patients=4, seed=1)
        with self.assertRaises(ValueError):
            split_synthetic_stagenet_mortality([], padding=-1)
        with self.assertRaises(ValueError):
            split_synthetic_stagenet_mortality([], ratios=(0.8, 0.2))

        samples = build_synthetic_stagenet_mortality_samples(n_patients=24, seed=19)
        with self.assertRaises(ValueError):
            split_synthetic_stagenet_mortality(
                samples[:6], ratios=(0.99, 0.005, 0.005), seed=19
            )

        # Inject a unique code into whichever patient lands in test for seed=19.
        _, _, probe_test = split_synthetic_stagenet_mortality(samples, seed=19)
        test_pids = set(probe_test.patient_to_index)
        injected = []
        for row in samples:
            copied = dict(row)
            if copied["patient_id"] in test_pids:
                times, visits = copied["icd_codes"]
                new_visits = [list(v) for v in visits]
                new_visits[0] = ["TEST_ONLY_LEAK_TOKEN", *new_visits[0]]
                copied["icd_codes"] = (list(times), new_visits)
            injected.append(copied)

        train_ds, val_ds, test_ds = split_synthetic_stagenet_mortality(
            injected, seed=19, padding=2
        )
        self.assertTrue(
            set(train_ds.patient_to_index).isdisjoint(val_ds.patient_to_index)
        )
        self.assertTrue(
            set(train_ds.patient_to_index).isdisjoint(test_ds.patient_to_index)
        )
        self.assertTrue(
            set(val_ds.patient_to_index).isdisjoint(test_ds.patient_to_index)
        )
        vocab = train_ds.input_processors["icd_codes"].code_vocab
        self.assertNotIn("TEST_ONLY_LEAK_TOKEN", vocab)

    def test_build_all_11_interpreters_and_cost_telemetry(self) -> None:
        samples = build_synthetic_stagenet_mortality_samples(n_patients=20, seed=5)
        train_ds, _, test_ds = split_synthetic_stagenet_mortality(samples, seed=5)
        model = StageNet(
            dataset=train_ds, embedding_dim=16, chunk_size=8, levels=2, dropout=0.1
        )
        test_loader = get_dataloader(test_ds, batch_size=3, shuffle=False)

        # Validation error branches on build_stagenet_interpreters.
        with self.assertRaises(TypeError):
            build_stagenet_interpreters(model, methods="ig")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_stagenet_interpreters(model, methods=())
        with self.assertRaises(ValueError):
            build_stagenet_interpreters(model, methods=("llm_agent",), agent_llm=None)
        with self.assertRaises(TypeError):
            build_stagenet_interpreters(model, methods=("gim",), gim_temperature=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_stagenet_interpreters(model, methods=("gim",), gim_temperature=0.5)
        with self.assertRaises(TypeError):
            build_stagenet_interpreters(
                model, methods=("avg_ensemble",), ensemble_experts="ig"  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            build_stagenet_interpreters(
                model, methods=("avg_ensemble",), ensemble_experts=("ig", "gim")
            )
        with self.assertRaises(ValueError):
            build_stagenet_interpreters(
                model,
                methods=("avg_ensemble",),
                ensemble_experts=("ig", "deeplift", "avg_ensemble"),
            )

        interpreters = build_stagenet_interpreters(
            model,
            methods=RQ2_DEFAULT_METHODS,
            agent_llm=make_scripted_probing_llm(max_probes=4),
            agent_max_steps=4,
            credentialed_data=False,
            ig_steps=4,
            shap_background_samples=4,
            shap_max_coalitions=16,
            lime_n_samples=16,
            crh_n_iter=5,
            seed=5,
        )
        self.assertEqual(tuple(interpreters.keys()), RQ2_DEFAULT_METHODS)

        for key, interp in interpreters.items():
            report = evaluate_interpreter_faithfulness_and_cost(
                model,
                test_loader,
                interp,
                percentages=(10.0, 50.0),
            )
            self.assertEqual(report["n_test_samples"], len(test_ds))
            self.assertGreaterEqual(report["wall_time_seconds"], 0.0)
            if key == "llm_agent":
                self.assertGreater(report["llm_calls"], 0)
                self.assertGreater(report["total_tokens"], 0)
                self.assertEqual(
                    report["token_count_source"], "char_div_4_estimate"
                )
                self.assertGreater(sum(report["tool_calls"].values()), 0)
            else:
                self.assertEqual(report["llm_calls"], 0)
                self.assertEqual(report["total_tokens"], 0)
                self.assertEqual(report["token_count_source"], "none")

        # Exact provider token-telemetry override test.
        class _ProviderMeteredStub:
            def __init__(self) -> None:
                self.usage_history: list[dict[str, int]] = []
                self._inner = make_scripted_probing_llm(max_probes=2)

            def __call__(self, system: str, prompt: str) -> str:
                self.usage_history.append(
                    {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
                )
                return self._inner(system, prompt)

        metered_llm = _ProviderMeteredStub()
        metered_agent = LLMAgentInterpreter(
            model,
            metered_llm,
            tools=("read_gradients",),
            max_steps=3,
            credentialed_data=False,
        )
        metered_report = evaluate_interpreter_faithfulness_and_cost(
            model,
            test_loader,
            metered_agent,
            percentages=(20.0,),
        )
        self.assertEqual(metered_report["token_count_source"], "provider")
        self.assertEqual(
            metered_report["total_tokens"], 25 * metered_report["llm_calls"]
        )

        # Validation error branches on evaluate_interpreter_faithfulness_and_cost.
        rand_interp = RandomBaseline(model, random_seed=1)
        with self.assertRaises(TypeError):
            evaluate_interpreter_faithfulness_and_cost(
                model, test_loader, rand_interp, percentages="10"  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            evaluate_interpreter_faithfulness_and_cost(
                model, test_loader, rand_interp, percentages=(True,)  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            evaluate_interpreter_faithfulness_and_cost(
                model, test_loader, rand_interp, percentages=()
            )
        with self.assertRaises(ValueError):
            evaluate_interpreter_faithfulness_and_cost(
                model, test_loader, rand_interp, percentages=(10.0, 10.0)
            )
        with self.assertRaises(ValueError):
            evaluate_interpreter_faithfulness_and_cost(
                model, test_loader, rand_interp, percentages=(0.0,)
            )
        with self.assertRaises(ValueError):
            evaluate_interpreter_faithfulness_and_cost(
                model, test_loader, rand_interp, ablation_strategy="invalid"
            )

    def test_detect_classifier_type_fallbacks(self) -> None:
        class _DummyNoDataset:
            pass

        class _DummyEmptySchema:
            dataset = type("D", (), {"output_schema": {}})()

        class _DummyStrSchema:
            dataset = type("D", (), {"output_schema": {"y": "multiclass"}})()

        self.assertEqual(_detect_classifier_type(_DummyNoDataset()), "unknown")  # type: ignore[arg-type]
        self.assertEqual(_detect_classifier_type(_DummyEmptySchema()), "unknown")  # type: ignore[arg-type]
        self.assertEqual(_detect_classifier_type(_DummyStrSchema()), "multiclass")  # type: ignore[arg-type]


class TestStageNetAttributionBenchmarkEndToEnd(unittest.TestCase):
    """Tests StageNetAttributionBenchmark across synthetic, MIMIC-IV demo, and ckpt modes."""

    def test_benchmark_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            StageNetAttributionBenchmark({}, [])
        with self.assertRaises(ValueError):
            StageNetAttributionBenchmark({}, [{"dataset_id": "d"}])
        with self.assertRaises(TypeError):
            StageNetAttributionBenchmark(
                {},
                [
                    {
                        "dataset_id": "d",
                        "task_id": "t",
                        "model": {"id": "stagenet", "version": "v1"},
                        "split": {"seeds": "42"},
                    }
                ],
            )
        with self.assertRaises(ValueError):
            StageNetAttributionBenchmark(
                {},
                [
                    {
                        "dataset_id": "d",
                        "task_id": "t",
                        "model": {"id": "stagenet", "version": "v1"},
                        "split": {"seeds": [42, 42]},
                    }
                ],
            )
        with self.assertRaises(ValueError):
            StageNetAttributionBenchmark(
                {},
                [
                    {
                        "dataset_id": "d",
                        "task_id": "t",
                        "model": {"id": "stagenet", "version": "v1"},
                        "protocol": {"methods": ["llm_agent"]},
                    }
                ],
                agent_llm=None,
            )
        with self.assertRaises(ValueError):
            StageNetAttributionBenchmark(
                {},
                [
                    {
                        "dataset_id": "d",
                        "task_id": "t",
                        "model": {"id": "stagenet", "version": "v1"},
                        "data": {"mode": "synthetic", "ckpt_dir": "/tmp/unused"},
                        "protocol": {"methods": ["random"]},
                    }
                ],
            )

    def test_synthetic_multiseed_benchmark_and_version_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rq2_out"
            env = {
                "compute": {"device": "cpu"},
                "paths": {"output_dir": str(out_dir)},
            }
            run_cfg: dict[str, Any] = {
                "dataset_id": "synthetic_stagenet",
                "task_id": "mortality_stagenet",
                "data": {"mode": "synthetic", "n_patients": 24, "cohort_seed": 99},
                "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42, 1337]},
                "model": {
                    "id": "stagenet",
                    "version": "commit-v1",
                    "params": {
                        "embedding_dim": 16,
                        "chunk_size": 8,
                        "levels": 2,
                        "dropout": 0.1,
                    },
                },
                "training": {"batch_size": 8, "epochs": 2},
                "protocol": {
                    "methods": ["random", "ig", "avg_ensemble", "llm_agent"],
                    "percentages": list(RQ2_PERCENTAGES),
                    "ig_steps": 4,
                },
            }
            stub = make_scripted_probing_llm(max_probes=4)
            bench = StageNetAttributionBenchmark(env, [run_cfg], agent_llm=stub)
            results = bench.run()
            ev, res = next(iter(results.items()))
            self.assertEqual(res.status, "success")

            result_file = (
                out_dir
                / "synthetic_stagenet"
                / "mortality_stagenet"
                / "stagenet"
                / "result.json"
            )
            self.assertTrue(result_file.is_file())
            saved_json = json.loads(result_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_json["version"], "commit-v1")
            self.assertEqual(
                saved_json["metadata"]["protocol"]["percentages"],
                [1.0, 5.0, 10.0, 20.0, 50.0],
            )
            self.assertEqual(
                saved_json["metadata"]["protocol"]["agent_llm_kind"],
                "scripted_probing_stub",
            )
            self.assertEqual(
                saved_json["metadata"]["protocol"]["agent_stub_max_probes"],
                4,
            )
            self.assertIn("llm_agent", saved_json["metadata"]["methods"])
            self.assertGreater(
                saved_json["metadata"]["methods"]["llm_agent"]["total_tokens"]["mean"],
                0.0,
            )

            # Second run with identical version and identical config hits saved() cache.
            cached_res = bench.run()[ev]
            self.assertEqual(cached_res.status, "success")
            self.assertEqual(cached_res.metrics, res.metrics)

            # Changing stub max_probes at the same version invalidates cache.
            bench_diff_probes = StageNetAttributionBenchmark(
                env, [run_cfg], agent_llm=make_scripted_probing_llm(max_probes=8)
            )
            self.assertIsNone(bench_diff_probes.saved(ev, out_dir))

            # Same version with different protocol flags must invalidate cache
            # rather than silently returning stale results.
            changed_cfg = {
                **run_cfg,
                "protocol": {**run_cfg["protocol"], "methods": ["random"]},
            }
            bench_changed = StageNetAttributionBenchmark(env, [changed_cfg])
            ev_changed = next(iter(bench_changed.run_configs))
            self.assertIsNone(bench_changed.saved(ev_changed, out_dir))
            changed_res = bench_changed.run()[ev_changed]
            self.assertEqual(changed_res.status, "success")
            self.assertEqual(
                changed_res.metadata["protocol"]["methods"],
                ["random"],
            )

            # Version bump also triggers re-evaluation.
            bumped_cfg = {
                **run_cfg,
                "model": {**run_cfg["model"], "version": "commit-v2"},
                "protocol": {**run_cfg["protocol"], "methods": ["random"]},
            }
            bench_v2 = StageNetAttributionBenchmark(env, [bumped_cfg])
            ev2, res2 = next(iter(bench_v2.run().items()))
            self.assertEqual(res2.status, "success")
            self.assertEqual(
                json.loads(result_file.read_text(encoding="utf-8"))["version"],
                "commit-v2",
            )
            self.assertIsNotNone(bench_v2.saved(ev2, out_dir))

    @unittest.skipUnless(
        MIMIC4_DEMO_ROOT.is_dir(), "test-resources/core/mimic4demo not available"
    )
    def test_mimic4_demo_ckpt_and_privacy_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "cache"
            out_dir = tmp_path / "out"

            # 1) End-to-end MIMIC4EHRDataset run saving seed artifacts (processors.pkl + best.ckpt).
            env = {
                "compute": {"device": "cpu"},
                "paths": {
                    "cache_dir": str(cache_dir),
                    "output_dir": str(out_dir),
                },
            }
            base_cfg: dict[str, Any] = {
                "dataset_id": "mimic4_demo",
                "task_id": "mortality_stagenet",
                "save_seed_artifacts": True,
                "data": {"mode": "mimic4", "root": str(MIMIC4_DEMO_ROOT), "padding": 2},
                "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
                "model": {
                    "id": "stagenet",
                    "version": "demo-v1",
                    "params": {
                        "embedding_dim": 16,
                        "chunk_size": 8,
                        "levels": 2,
                        "dropout": 0.1,
                    },
                },
                "training": {"batch_size": 4, "epochs": 1},
                "protocol": {
                    "methods": ["random", "ig", "llm_agent"],
                    "percentages": [10.0, 50.0],
                    "ig_steps": 4,
                },
            }
            bench = StageNetAttributionBenchmark(
                env,
                [base_cfg],
                agent_llm=make_scripted_probing_llm(max_probes=3),
            )
            _, res = next(iter(bench.run().items()))
            self.assertEqual(res.status, "success")

            run_dir = out_dir / "mimic4_demo" / "mortality_stagenet" / "stagenet"
            seed_artifact_dir = run_dir / "seed42"
            self.assertTrue((seed_artifact_dir / "processors.pkl").is_file())
            self.assertTrue((seed_artifact_dir / "split.json").is_file())
            self.assertTrue((seed_artifact_dir / "best.ckpt").is_file())

            # Point ckpt_dir directly at run_dir (which contains seed42/):
            # _evaluate must preserve in-place checkpoints instead of wiping run_dir.
            ckpt_cfg = {
                **base_cfg,
                "save_seed_artifacts": False,
                "data": {**base_cfg["data"], "ckpt_dir": str(run_dir)},
                "model": {**base_cfg["model"], "version": "demo-ckpt-v1"},
                "protocol": {"methods": ["random", "deeplift"], "percentages": [20.0]},
            }
            bench_ckpt = StageNetAttributionBenchmark(env, [ckpt_cfg])
            _, ckpt_res = next(iter(bench_ckpt.run().items()))
            self.assertEqual(ckpt_res.status, "success")
            self.assertTrue((seed_artifact_dir / "processors.pkl").is_file())
            self.assertTrue((seed_artifact_dir / "best.ckpt").is_file())

            # Mismatched ratios or seed against saved split.json fails closed.
            mismatch_cfg = {
                **ckpt_cfg,
                "split": {"ratios": [0.5, 0.25, 0.25], "seeds": [42]},
                "model": {**base_cfg["model"], "version": "demo-ckpt-mismatch"},
            }
            _, mismatch_res = next(
                iter(StageNetAttributionBenchmark(env, [mismatch_cfg]).run().items())
            )
            self.assertEqual(mismatch_res.status, "failed")
            self.assertEqual(mismatch_res.metadata["error_type"], "ValueError")
            self.assertIn("split.json", mismatch_res.metadata["error"])

            # Also verify input_processors.pkl + output_processors.pkl format AND
            # rejection of single unseeded ckpt_dir across multiple seeds.
            legacy_ckpt_dir = tmp_path / "legacy_ckpt"
            legacy_ckpt_dir.mkdir(parents=True)
            with open(seed_artifact_dir / "processors.pkl", "rb") as f:
                schema = pickle.load(f)
            dummy_ds = create_sample_dataset(
                samples=build_synthetic_stagenet_mortality_samples(n_patients=8, seed=1),
                input_schema={"icd_codes": ("stagenet", {"padding": 2}), "labs": ("stagenet_tensor", {})},
                output_schema={"mortality": "binary"},
            )
            dummy_ds.input_processors = schema["input_processors"]
            dummy_ds.output_processors = schema["output_processors"]
            save_processors(dummy_ds, str(legacy_ckpt_dir))
            (legacy_ckpt_dir / "best.ckpt").write_bytes(
                (seed_artifact_dir / "best.ckpt").read_bytes()
            )

            legacy_single_cfg = {
                **ckpt_cfg,
                "data": {**base_cfg["data"], "ckpt_dir": str(legacy_ckpt_dir)},
                "model": {**base_cfg["model"], "version": "demo-legacy-v1"},
            }
            _, legacy_res = next(
                iter(StageNetAttributionBenchmark(env, [legacy_single_cfg]).run().items())
            )
            self.assertEqual(legacy_res.status, "success")

            multi_seed_bad_ckpt = {
                **legacy_single_cfg,
                "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42, 1337]},
                "model": {**base_cfg["model"], "version": "demo-bad-multiseed"},
            }
            _, bad_res = next(
                iter(StageNetAttributionBenchmark(env, [multi_seed_bad_ckpt]).run().items())
            )
            self.assertEqual(bad_res.status, "failed")
            self.assertEqual(bad_res.metadata["error_type"], "ValueError")

            # 2) Fail-closed privacy check: real OpenAILLM pointed at remote api.openai.com
            # on MIMIC-IV must fail closed with PermissionError before making any network call.
            from pyhealth.autoimprove.utils.llm import OpenAILLM

            class _FakeRemoteClient:
                base_url = "https://api.openai.com/v1"

            cloud_llm = OpenAILLM(model="gpt-6.3-astra", client=_FakeRemoteClient())
            cloud_cfg = {
                **base_cfg,
                "save_seed_artifacts": False,
                "model": {**base_cfg["model"], "version": "cloud-blocked"},
                "protocol": {"methods": ["llm_agent"], "percentages": [10.0]},
            }
            bench_cloud = StageNetAttributionBenchmark(
                env, [cloud_cfg], agent_llm=cloud_llm
            )
            _, cloud_res = next(iter(bench_cloud.run().items()))
            self.assertEqual(cloud_res.status, "failed")
            self.assertEqual(cloud_res.metadata["error_type"], "PermissionError")

            # Explicit credentialed_data=False cannot bypass MIMIC-IV fail-closed guard.
            bypass_cfg = {
                **cloud_cfg,
                "model": {**base_cfg["model"], "version": "cloud-bypass-blocked"},
                "protocol": {
                    "methods": ["llm_agent"],
                    "percentages": [10.0],
                    "credentialed_data": False,
                },
            }
            _, bypass_res = next(
                iter(
                    StageNetAttributionBenchmark(
                        env, [bypass_cfg], agent_llm=cloud_llm
                    )
                    .run()
                    .items()
                )
            )
            self.assertEqual(bypass_res.status, "failed")
            self.assertEqual(bypass_res.metadata["error_type"], "PermissionError")

    def test_cli_entrypoint_synthetic_smoke(self) -> None:
        from examples.interpretability.rq2_stagenet_attribution_benchmark import main

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cli_out"
            rc = main(
                [
                    "--synthetic",
                    "--n-patients",
                    "20",
                    "--epochs",
                    "1",
                    "--seeds",
                    "42",
                    "--methods",
                    "random,ig,llm_agent",
                    "--percentages",
                    "10,50",
                    "--ig-steps",
                    "4",
                    "--stub-max-probes",
                    "2",
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc, 0)
            result_path = (
                out_dir
                / "synthetic_stagenet"
                / "mortality_stagenet"
                / "stagenet"
                / "result.json"
            )
            self.assertTrue(result_path.is_file())
            saved = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved["metadata"]["wall_time_scope"],
                "interpreter_attribute_only",
            )
            self.assertIn("config_hash", saved["metadata"])

    def test_pure_attribution_timing_and_distinct_ig_gim_classes(self) -> None:
        import time

        from pyhealth.metrics.interpretability.evaluator import Evaluator

        samples = build_synthetic_stagenet_mortality_samples(n_patients=24, seed=9)
        train_ds, _, test_ds = split_synthetic_stagenet_mortality(samples, seed=9)
        model = StageNet(dataset=train_ds, embedding_dim=16, chunk_size=8, levels=2)
        interps = build_stagenet_interpreters(model, methods=["random", "ig", "ig_gim"], seed=9)
        self.assertIsNot(type(interps["ig"]), type(interps["ig_gim"]))

        class _TimedStub:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def attribute(self, **kwargs: Any) -> Any:
                time.sleep(0.02)
                return self._inner.attribute(**kwargs)

        orig_eval = Evaluator.evaluate

        def _slow_eval(self_eval: Any, *args: Any, **kwargs: Any) -> Any:
            time.sleep(0.08)
            return orig_eval(self_eval, *args, **kwargs)

        loader = get_dataloader(test_ds, batch_size=len(test_ds), shuffle=False)
        with unittest.mock.patch.object(Evaluator, "evaluate", _slow_eval):
            report = evaluate_interpreter_faithfulness_and_cost(
                model, loader, _TimedStub(interps["random"]), percentages=(10.0, 50.0)  # type: ignore[arg-type]
            )
        self.assertGreaterEqual(report["wall_time_seconds"], 0.015)
        self.assertLess(report["wall_time_seconds"], 0.07)
        self.assertGreaterEqual(
            report["eval_wall_time_seconds"] - report["wall_time_seconds"],
            0.06,
        )

    @unittest.skipUnless(
        MIMIC4_DEMO_ROOT.is_dir(), "test-resources/core/mimic4demo not available"
    )
    def test_ckpt_split_matches_patient_split_and_is_disjoint_from_train(self) -> None:
        from pyhealth.datasets import MIMIC4EHRDataset, PatientSplit, split_by_patient
        from pyhealth.tasks import MortalityPredictionStageNetMIMIC4

        base_ds = MIMIC4EHRDataset(
            root=str(MIMIC4_DEMO_ROOT),
            tables=["diagnoses_icd", "procedures_icd", "labevents"],
        )
        task = MortalityPredictionStageNetMIMIC4(padding=2)
        ratios = [0.6, 0.2, 0.2]
        seed = 42
        train_ds, _, test_ds = base_ds.set_task(
            task, split=PatientSplit(ratios=ratios, seed=seed)
        )
        full_ds = base_ds.set_task(
            task,
            input_processors=train_ds.input_processors,
            output_processors=train_ds.output_processors,
        )
        ckpt_train, _, ckpt_test = split_by_patient(full_ds, ratios, seed=seed)
        self.assertEqual(
            set(ckpt_test.patient_to_index.keys()),
            set(test_ds.patient_to_index.keys()),
        )
        self.assertEqual(
            set(ckpt_train.patient_to_index.keys()),
            set(train_ds.patient_to_index.keys()),
        )
        self.assertTrue(
            set(ckpt_test.patient_to_index.keys()).isdisjoint(
                set(ckpt_train.patient_to_index.keys())
            )
        )

    def test_cli_openai_backend_requires_explicit_model(self) -> None:
        from examples.interpretability.rq2_stagenet_attribution_benchmark import (
            _build_llm_backend,
            build_arg_parser,
            main,
        )

        parser = build_arg_parser()
        args = parser.parse_args(["--synthetic", "--llm-backend", "openai"])
        with (
            unittest.mock.patch.dict("os.environ", {}, clear=True),
            self.assertRaises(ValueError),
        ):
            _build_llm_backend(args)
        with self.assertRaises(SystemExit) as cm:
            main(["--synthetic", "--ckpt-dir", "/tmp/unused"])
        self.assertEqual(cm.exception.code, 2)
        with self.assertRaises(SystemExit) as cm2:
            main(["--synthetic", "--split-ratios", "0.5,0.5"])
        self.assertEqual(cm2.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
