# Author: Junwei He
# Description: Unit tests for RQ2 StageNet agent tool ablations and main paper table builder (BTY-86).

"""Tests for StageNetToolAblationBenchmark, run_python stub coverage, and RQ2 main table."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

from pyhealth.benchmarks import (
    RQ2_ALL_TOOL_ABLATIONS,
    RQ2_CANONICAL_TOOLS,
    RQ2_TOOL_ABLATIONS,
    StageNetAttributionBenchmark,
    StageNetToolAblationBenchmark,
    build_rq2_main_table,
    format_rq2_main_table_csv,
    format_rq2_main_table_latex,
    format_rq2_main_table_markdown,
    load_rq2_main_table_rows,
    make_scripted_probing_llm,
    resolve_rq2_ablation_tools,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MIMIC4_DEMO_ROOT = REPO_ROOT / "test-resources" / "core" / "mimic4demo"


class TestRQ2ToolAblationContracts(unittest.TestCase):
    """Tests canonical tool-ablation resolution, Evaluation isolation, and validation."""

    def test_resolve_ablation_tools_and_errors(self) -> None:
        self.assertEqual(resolve_rq2_ablation_tools("full"), RQ2_CANONICAL_TOOLS)
        self.assertEqual(
            resolve_rq2_ablation_tools("full_repeat"), RQ2_CANONICAL_TOOLS
        )
        self.assertEqual(
            resolve_rq2_ablation_tools("no_perturb_inputs"),
            ("read_gradients", "call_interpreter", "run_python"),
        )
        self.assertEqual(
            resolve_rq2_ablation_tools("no_read_gradients"),
            ("perturb_inputs", "call_interpreter", "run_python"),
        )
        self.assertEqual(
            resolve_rq2_ablation_tools("no_call_interpreter"),
            ("perturb_inputs", "read_gradients", "run_python"),
        )
        self.assertEqual(
            resolve_rq2_ablation_tools("no_run_python"),
            ("perturb_inputs", "read_gradients", "call_interpreter"),
        )
        self.assertEqual(resolve_rq2_ablation_tools("no_tools"), ())
        self.assertEqual(len(RQ2_TOOL_ABLATIONS), 5)
        self.assertEqual(len(RQ2_ALL_TOOL_ABLATIONS), 7)
        with self.assertRaises(ValueError):
            resolve_rq2_ablation_tools("unknown_variant")

    def test_stagenet_benchmark_rejects_colliding_agent_tools_and_supports_ablation_id(
        self,
    ) -> None:
        base = {
            "dataset_id": "synthetic_stagenet",
            "task_id": "mortality_stagenet",
            "model": {"id": "stagenet", "version": "v1"},
            "data": {"mode": "synthetic", "n_patients": 18},
            "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
            "protocol": {"methods": ["llm_agent"], "agent_tools": ["read_gradients"]},
        }
        other = {
            **base,
            "protocol": {"methods": ["llm_agent"], "agent_tools": ["perturb_inputs"]},
        }
        # Without distinct ablation_id or model.id, colliding Evaluation keys fail eagerly.
        with self.assertRaises(ValueError):
            StageNetAttributionBenchmark.build_run_configs([base, other])

        # With distinct ablation_id values, both evaluations get distinct keys and output paths.
        isolated_a = {**base, "ablation_id": "only_gradients"}
        isolated_b = {**other, "ablation_id": "only_perturb"}
        bench = StageNetAttributionBenchmark(
            {"compute": {"device": "cpu"}},
            [isolated_a, isolated_b],
            agent_llm=make_scripted_probing_llm(max_probes=2),
        )
        evs = list(bench.run_configs.keys())
        self.assertEqual(len(evs), 2)
        paths = [bench.run_output_dir(ev, Path("/tmp/rq2")).as_posix() for ev in evs]
        self.assertEqual(
            paths,
            [
                "/tmp/rq2/synthetic_stagenet/mortality_stagenet/stagenet/ablations/only_gradients",
                "/tmp/rq2/synthetic_stagenet/mortality_stagenet/stagenet/ablations/only_perturb",
            ],
        )

    def test_tool_ablation_benchmark_validation_errors(self) -> None:
        stub = make_scripted_probing_llm(max_probes=2, use_python=True)
        valid = {
            "dataset_id": "d",
            "task_id": "t",
            "model": {"id": "stagenet", "version": "v1"},
            "data": {"mode": "synthetic", "n_patients": 18},
            "split": {"seeds": [42]},
        }
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark({}, [], agent_llm=stub)
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark({}, [valid], agent_llm=None)
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark({}, [{"dataset_id": "d"}], agent_llm=stub)
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark(
                {}, [{**valid, "data": {"mode": "bogus"}}], agent_llm=stub
            )
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark(
                {},
                [{**valid, "data": {"mode": "synthetic", "ckpt_dir": "/tmp/x"}}],
                agent_llm=stub,
            )
        with self.assertRaises(TypeError):
            StageNetToolAblationBenchmark(
                {}, [{**valid, "split": {"seeds": "42"}}], agent_llm=stub
            )
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark(
                {}, [{**valid, "split": {"seeds": []}}], agent_llm=stub
            )
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark(
                {}, [{**valid, "split": {"seeds": [42, 42]}}], agent_llm=stub
            )
        with self.assertRaises(TypeError):
            StageNetToolAblationBenchmark(
                {}, [{**valid, "protocol": {"ablations": "full"}}], agent_llm=stub
            )
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark(
                {}, [{**valid, "protocol": {"ablations": []}}], agent_llm=stub
            )
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark(
                {},
                [{**valid, "protocol": {"ablations": ["full", "full"]}}],
                agent_llm=stub,
            )
        with self.assertRaises(TypeError):
            StageNetToolAblationBenchmark(
                {},
                [{**valid, "protocol": {"include_full_repeat": "yes"}}],
                agent_llm=stub,
            )
        with self.assertRaises(ValueError):
            StageNetToolAblationBenchmark(
                {}, [valid, valid], agent_llm=stub
            )


class TestRQ2ToolAblationsEndToEndAndMainTable(unittest.TestCase):
    """End-to-end tests for shared-checkpoint ablations, run_python usage, and main table."""

    def test_synthetic_all_five_ablations_shared_checkpoint_tool_counts_and_main_table(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rq2_out"
            env = {
                "compute": {"device": "cpu"},
                "paths": {"output_dir": str(out_dir)},
            }
            base_run_cfg: dict[str, Any] = {
                "dataset_id": "synthetic_stagenet",
                "task_id": "mortality_stagenet",
                "data": {"mode": "synthetic", "n_patients": 20, "cohort_seed": 77},
                "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42, 1337]},
                "model": {
                    "id": "stagenet",
                    "version": "bty86-v1",
                    "params": {
                        "embedding_dim": 16,
                        "chunk_size": 8,
                        "levels": 2,
                        "dropout": 0.1,
                    },
                },
                "training": {"batch_size": 8, "epochs": 2},
                "protocol": {
                    "methods": ["random", "ig", "deeplift", "llm_agent"],
                    "percentages": [10.0, 50.0],
                    "ig_steps": 4,
                    "agent_max_steps": 6,
                },
            }

            # 1) Run BTY-85 baseline benchmark first to produce base result.json.
            stub = make_scripted_probing_llm(max_probes=3, use_python=True)
            self.assertTrue(getattr(stub, "uses_python", False))
            self.assertIn("use_python=True", getattr(stub, "policy_name", ""))
            base_bench = StageNetAttributionBenchmark(env, [base_run_cfg], agent_llm=stub)
            _, base_res = next(iter(base_bench.run().items()))
            self.assertEqual(base_res.status, "success")

            # 2) Run BTY-86 tool ablations across all 5 canonical variants + no_tools.
            ab_cfg = {
                **base_run_cfg,
                "protocol": {
                    "ablations": list(RQ2_ALL_TOOL_ABLATIONS.keys()),
                    "percentages": [10.0, 50.0],
                    "agent_max_steps": 6,
                },
            }
            ab_bench = StageNetToolAblationBenchmark(env, [ab_cfg], agent_llm=stub)
            ab_results = ab_bench.run()
            self.assertEqual(len(ab_results), 7)

            by_ablation = {ev.params["ablation_id"]: res for ev, res in ab_results.items()}
            for ab_id, res in by_ablation.items():
                self.assertEqual(res.status, "success", msg=f"{ab_id} failed: {res.metadata}")

            # Every variant must share the exact same trained StageNet weights per seed.
            full_fps = by_ablation["full"].metadata["seed_model_fingerprints"]
            self.assertEqual(set(full_fps.keys()), {"42", "1337"})
            for ab_id, res in by_ablation.items():
                self.assertEqual(
                    res.metadata["seed_model_fingerprints"],
                    full_fps,
                    msg=f"{ab_id} did not reuse identical StageNet weights",
                )

            # Verify exact tool-usage counts: full and full_repeat invoke ALL 4 tools;
            # each single-tool ablation records 0 for the removed tool and >0 for the other 3.
            for full_key in ("full", "full_repeat"):
                full_tc = by_ablation[full_key].metadata["methods"]["llm_agent"][
                    "tool_calls"
                ]
                self.assertIsNone(by_ablation[full_key].metadata["removed_tool"])
                for tool_name in RQ2_CANONICAL_TOOLS:
                    self.assertGreater(
                        full_tc[tool_name],
                        0,
                        msg=f"{full_key} agent failed to invoke {tool_name}: {full_tc}",
                    )

            single_removals = {
                "no_perturb_inputs": "perturb_inputs",
                "no_read_gradients": "read_gradients",
                "no_call_interpreter": "call_interpreter",
                "no_run_python": "run_python",
            }
            for ab_id, removed in single_removals.items():
                tc = by_ablation[ab_id].metadata["methods"]["llm_agent"]["tool_calls"]
                self.assertEqual(tc[removed], 0, msg=f"{ab_id} still called {removed}: {tc}")
                for kept in RQ2_CANONICAL_TOOLS:
                    if kept != removed:
                        self.assertGreater(
                            tc[kept],
                            0,
                            msg=f"{ab_id} did not call kept tool {kept}: {tc}",
                        )

            no_tools_tc = by_ablation["no_tools"].metadata["methods"]["llm_agent"]["tool_calls"]
            self.assertTrue(all(v == 0 for v in no_tools_tc.values()))

            # 3) Cache hit on identical config; cache invalidation when stub config changes.
            cached_results = ab_bench.run()
            for ev, res in cached_results.items():
                self.assertEqual(res.metrics, ab_results[ev].metrics)

            diff_stub_bench = StageNetToolAblationBenchmark(
                env,
                [ab_cfg],
                agent_llm=make_scripted_probing_llm(max_probes=3, use_python=False),
            )
            first_ev = next(iter(diff_stub_bench.run_configs))
            self.assertIsNone(diff_stub_bench.saved(first_ev, out_dir))

            # 4) Build the RQ2 main paper table combining BTY-85 base result + BTY-86 ablations.
            model_dir = out_dir / "synthetic_stagenet" / "mortality_stagenet" / "stagenet"
            base_json = model_dir / "result.json"
            built = build_rq2_main_table(
                base_json,
                output_dir=model_dir,
                stem="main_table",
            )
            td = built["table_data"]
            self.assertTrue(td["shared_checkpoint_verified"])
            self.assertTrue(td["shared_split_verified"])
            keys = [r["key"] for r in td["rows"]]
            self.assertEqual(
                keys,
                [
                    "random",
                    "ig",
                    "deeplift",
                    "llm_agent:full",
                    "llm_agent:full_repeat",
                    "llm_agent:no_perturb_inputs",
                    "llm_agent:no_read_gradients",
                    "llm_agent:no_call_interpreter",
                    "llm_agent:no_run_python",
                    "llm_agent:no_tools",
                ],
            )
            # Deltas computed for every ablation row (including full_repeat) relative to full.
            for row in td["rows"]:
                if row["category"] == "agent_ablation":
                    self.assertIsNotNone(row["delta_comp_vs_full"])
                    self.assertIsNotNone(row["delta_suff_vs_full"])
                else:
                    self.assertIsNone(row["delta_comp_vs_full"])

            # Verify Markdown, LaTeX, and CSV files were written atomically and parse cleanly.
            self.assertTrue((model_dir / "main_table.md").is_file())
            self.assertTrue((model_dir / "main_table.tex").is_file())
            self.assertTrue((model_dir / "main_table.csv").is_file())
            self.assertIn("Agent Tool-Usage Audit", built["markdown"])
            self.assertIn("LLM Agent (all tools, repeat)", built["markdown"])
            self.assertIn(r"\begin{table}", built["latex"])
            self.assertIn(r"\textbf{LLM Agent (all tools)}", built["latex"])

            csv_rows = list(csv.DictReader(io.StringIO(built["csv"])))
            self.assertEqual(len(csv_rows), 10)
            full_csv = next(r for r in csv_rows if r["key"] == "llm_agent:full")
            self.assertGreater(int(full_csv["calls_run_python"]), 0)
            repeat_csv = next(
                r for r in csv_rows if r["key"] == "llm_agent:full_repeat"
            )
            self.assertEqual(repeat_csv["removed_tool"], "")
            self.assertGreater(int(repeat_csv["calls_run_python"]), 0)
            no_py_csv = next(r for r in csv_rows if r["key"] == "llm_agent:no_run_python")
            self.assertEqual(int(no_py_csv["calls_run_python"]), 0)

            # Ablation-only and base-only loading modes both work.
            ab_only = load_rq2_main_table_rows(ablation_dir=model_dir / "ablations")
            self.assertEqual(len(ab_only["rows"]), 7)
            self.assertIn("LLM Agent (-run_python)", format_rq2_main_table_markdown(ab_only))
            self.assertIn("LLM Agent", format_rq2_main_table_latex(ab_only))
            self.assertIn("llm_agent:full", format_rq2_main_table_csv(ab_only))

            # Mismatched protocol/metadata fields fail closed; mismatched fingerprints suppress deltas.
            full_raw = json.loads(
                (model_dir / "ablations" / "full" / "result.json").read_text(encoding="utf-8")
            )
            nopy_raw = json.loads(
                (model_dir / "ablations" / "no_run_python" / "result.json").read_text(encoding="utf-8")
            )

            def _write_pair(root: Path, a: dict[str, Any], b: dict[str, Any]) -> None:
                (root / "full").mkdir(parents=True, exist_ok=True)
                (root / "no_run_python").mkdir(parents=True, exist_ok=True)
                (root / "full" / "result.json").write_text(json.dumps(a), encoding="utf-8")
                (root / "no_run_python" / "result.json").write_text(json.dumps(b), encoding="utf-8")

            for tag, mutate in (
                ("dataset", lambda d: d["metadata"].__setitem__("dataset_id", "other")),
                ("model", lambda d: d["metadata"].__setitem__("model_id", "other_model")),
                ("ab_id", lambda d: d["metadata"].__setitem__("ablation_id", "wrong_dir")),
                ("filter", lambda d: d["metadata"]["protocol"].__setitem__("sample_filter_mode", "positive")),
                ("ratios", lambda d: d["metadata"]["protocol"].__setitem__("split_ratios", [0.6, 0.2, 0.2])),
                ("llm", lambda d: d["metadata"]["protocol"].__setitem__("agent_llm_name", "other-llm")),
            ):
                bad_dir = Path(tmp) / f"bad_{tag}"
                mutated = json.loads(json.dumps(nopy_raw))
                mutate(mutated)
                _write_pair(bad_dir, full_raw, mutated)
                with self.assertRaises(ValueError, msg=f"expected ValueError for {tag}"):
                    load_rq2_main_table_rows(base_json, ablation_dir=bad_dir)

            # Weight mismatch sets shared_checkpoint_verified=False and suppresses deltas.
            w_dir = Path(tmp) / "mismatch_weights"
            w_mut = json.loads(json.dumps(nopy_raw))
            w_mut["metadata"]["seed_model_fingerprints"]["42"] = "0000000000000000"
            _write_pair(w_dir, full_raw, w_mut)
            w_td = load_rq2_main_table_rows(base_json, ablation_dir=w_dir)
            self.assertFalse(w_td["shared_checkpoint_verified"])
            self.assertTrue(w_td["shared_split_verified"])
            for row in w_td["rows"]:
                self.assertIsNone(row["delta_comp_vs_full"])
                self.assertIsNone(row["delta_suff_vs_full"])

            # Split mismatch sets shared_split_verified=False and suppresses deltas.
            s_dir = Path(tmp) / "mismatch_split"
            s_mut = json.loads(json.dumps(nopy_raw))
            s_mut["metadata"]["seed_split_fingerprints"]["42"] = "ffffffffffffffff"
            _write_pair(s_dir, full_raw, s_mut)
            s_td = load_rq2_main_table_rows(base_json, ablation_dir=s_dir)
            self.assertTrue(s_td["shared_checkpoint_verified"])
            self.assertFalse(s_td["shared_split_verified"])
            for row in s_td["rows"]:
                self.assertIsNone(row["delta_comp_vs_full"])
                self.assertIsNone(row["delta_suff_vs_full"])

            with self.assertRaises(FileNotFoundError):
                load_rq2_main_table_rows(Path(tmp) / "missing.json")
            with self.assertRaises(FileNotFoundError):
                load_rq2_main_table_rows(ablation_dir=Path(tmp) / "missing_dir")
            with self.assertRaises(FileNotFoundError):
                load_rq2_main_table_rows()

    def test_run_python_succeeds_populates_cache_and_rejects_bad_mask_and_budget_hash(
        self,
    ) -> None:
        import numpy as np

        from pyhealth.benchmarks.stagenet_attribution import (
            _SCRIPTED_PYTHON_ANALYSIS_CODE,
            build_stagenet_interpreters,
            build_synthetic_stagenet_mortality_samples,
            split_synthetic_stagenet_mortality,
        )
        from pyhealth.datasets import get_dataloader
        from pyhealth.models import StageNet

        # 1) Verify run_python succeeds on real StageNet (T, 10) labs + (T,) mask,
        # populates cached_attributions["python"], and is selected in the final turn.
        samples = build_synthetic_stagenet_mortality_samples(n_patients=18, seed=17)
        train_ds, _, test_ds = split_synthetic_stagenet_mortality(samples, seed=17)
        model = StageNet(dataset=train_ds, embedding_dim=16, chunk_size=8, levels=2)
        base_stub = make_scripted_probing_llm(max_probes=2, use_python=True)

        py_observations: list[dict[str, Any]] = []
        final_replies: list[dict[str, Any]] = []

        def spy_llm(system: str, prompt: str) -> str:
            state = json.loads(prompt)
            for item in state.get("history", []):
                if isinstance(item, dict) and item.get("tool") == "run_python":
                    py_observations.append(dict(item.get("observation", {})))
            reply = base_stub(system, prompt)
            parsed = json.loads(reply)
            if parsed.get("action") == "final":
                final_replies.append(parsed)
            return reply

        interp = build_stagenet_interpreters(
            model,
            methods=("llm_agent",),
            agent_llm=spy_llm,
            agent_max_steps=6,
            seed=17,
        )["llm_agent"]
        batch = next(iter(get_dataloader(test_ds, batch_size=2, shuffle=False)))
        attrs = interp.attribute(**batch)
        self.assertEqual(set(attrs.keys()), {"icd_codes", "labs"})
        self.assertEqual(len(py_observations), 2)
        self.assertTrue(all(obs.get("ok") is True and obs.get("cached_as") == "python" for obs in py_observations))
        self.assertEqual(len(final_replies), 2)
        self.assertTrue(all(rep.get("use_cached") == "python" for rep in final_replies))

        # 2) Injected mask-shape mismatch fails in the real sandbox instead of silently succeeding.
        from pyhealth.autoimprove.utils.sandbox import SandboxError, run_sandboxed

        bad_ctx = {
            "shapes": {"labs": (5, 10)},
            "masks": {"labs": np.ones((7,), dtype=np.float32)},
            "values": {"labs": np.ones((5, 10), dtype=np.float32)},
            "is_token": {"labs": False},
            "cached_attributions": {"gradients": {"labs": np.ones((5, 10), dtype=np.float32)}},
            "perturbations": [],
        }
        with self.assertRaises(SandboxError):
            run_sandboxed(
                _SCRIPTED_PYTHON_ANALYSIS_CODE,
                "pyhealth.interpret.methods.llm_agent:_run_agent_python",
                {"context": bad_ctx},
                timeout=15.0,
                label="test_bad_mask",
            )

        # 3) Cache identity covers effective generation budget (max_tokens) and backend class.
        class _MockBackendA:
            def __init__(self, max_tokens: int) -> None:
                self.model = "same-model"
                self.max_tokens = max_tokens

            def __call__(self, system: str, prompt: str) -> str:
                return json.dumps({"action": "final", "attributions": {}})

        class _MockBackendB(_MockBackendA):
            pass

        cfg = {
            "dataset_id": "synthetic_stagenet",
            "task_id": "mortality_stagenet",
            "model": {"id": "stagenet", "version": "budget-v1"},
            "data": {"mode": "synthetic", "n_patients": 18},
            "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
            "protocol": {"ablations": ["full"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "budget_cache"
            env = {"compute": {"device": "cpu"}, "paths": {"output_dir": str(out_dir)}}
            b512 = StageNetToolAblationBenchmark(env, [cfg], agent_llm=_MockBackendA(512))
            b4096 = StageNetToolAblationBenchmark(env, [cfg], agent_llm=_MockBackendA(4096))
            b_other_cls = StageNetToolAblationBenchmark(env, [cfg], agent_llm=_MockBackendB(512))
            ev = next(iter(b512.run_configs))
            h512 = b512._config_hash_for_variant(cfg, "full")
            h4096 = b4096._config_hash_for_variant(cfg, "full")
            h_cls = b_other_cls._config_hash_for_variant(cfg, "full")
            self.assertNotEqual(h512, h4096)
            self.assertNotEqual(h512, h_cls)
            res_path = b512.run_output_dir(ev, out_dir) / "result.json"
            res_path.parent.mkdir(parents=True, exist_ok=True)
            res_path.write_text(
                json.dumps({"version": "budget-v1", "metrics": {}, "metadata": {"config_hash": h512}}),
                encoding="utf-8",
            )
            self.assertIsNotNone(b512.saved(ev, out_dir))
            self.assertIsNone(b4096.saved(ev, out_dir))
            self.assertIsNone(b_other_cls.saved(ev, out_dir))

    @unittest.skipUnless(
        MIMIC4_DEMO_ROOT.is_dir(), "test-resources/core/mimic4demo not available"
    )
    def test_mimic4_demo_ckpt_split_verification_and_privacy_guard(self) -> None:
        from pyhealth.autoimprove.utils.llm import OpenAILLM

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            env = {
                "compute": {"device": "cpu"},
                "paths": {
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(out_dir),
                },
            }
            stub = make_scripted_probing_llm(max_probes=2, use_python=True)
            base_cfg: dict[str, Any] = {
                "dataset_id": "mimic4_demo",
                "task_id": "mortality_stagenet",
                "save_seed_artifacts": True,
                "data": {"mode": "mimic4", "root": str(MIMIC4_DEMO_ROOT), "padding": 2},
                "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
                "model": {
                    "id": "stagenet",
                    "version": "demo-ab-v1",
                    "params": {
                        "embedding_dim": 16,
                        "chunk_size": 8,
                        "levels": 2,
                        "dropout": 0.1,
                    },
                },
                "training": {"batch_size": 4, "epochs": 1},
                "protocol": {
                    "ablations": ["full", "no_run_python"],
                    "percentages": [20.0],
                    "agent_max_steps": 6,
                },
            }
            bench = StageNetToolAblationBenchmark(env, [base_cfg], agent_llm=stub)
            res_map = bench.run()
            self.assertTrue(all(r.status == "success" for r in res_map.values()))

            model_dir = out_dir / "mimic4_demo" / "mortality_stagenet" / "stagenet"
            self.assertTrue((model_dir / "seed42" / "best.ckpt").is_file())
            self.assertTrue((model_dir / "seed42" / "split.json").is_file())

            # Reuse the saved checkpoint directory for another ablation variant.
            ckpt_cfg = {
                **base_cfg,
                "save_seed_artifacts": False,
                "data": {**base_cfg["data"], "ckpt_dir": str(model_dir)},
                "model": {**base_cfg["model"], "version": "demo-ab-ckpt-v1"},
                "protocol": {
                    "ablations": ["no_perturb_inputs"],
                    "percentages": [20.0],
                    "agent_max_steps": 6,
                },
            }
            _, ckpt_res = next(
                iter(
                    StageNetToolAblationBenchmark(env, [ckpt_cfg], agent_llm=stub)
                    .run()
                    .items()
                )
            )
            self.assertEqual(ckpt_res.status, "success")

            # Mismatched split ratios against split.json fails closed.
            bad_split_cfg = {
                **ckpt_cfg,
                "split": {"ratios": [0.5, 0.25, 0.25], "seeds": [42]},
                "model": {**base_cfg["model"], "version": "demo-ab-bad-split"},
            }
            _, bad_split_res = next(
                iter(
                    StageNetToolAblationBenchmark(env, [bad_split_cfg], agent_llm=stub)
                    .run()
                    .items()
                )
            )
            self.assertEqual(bad_split_res.status, "failed")
            self.assertEqual(bad_split_res.metadata["error_type"], "ValueError")

            # Explicit credentialed_data=False or cloud API on MIMIC-IV fails closed.
            class _FakeRemoteClient:
                base_url = "https://api.openai.com/v1"

            cloud_llm = OpenAILLM(model="local-test", client=_FakeRemoteClient())
            bypass_cfg = {
                **base_cfg,
                "save_seed_artifacts": False,
                "model": {**base_cfg["model"], "version": "demo-ab-bypass"},
                "protocol": {
                    "ablations": ["full"],
                    "percentages": [20.0],
                    "credentialed_data": False,
                },
            }
            _, bypass_res = next(
                iter(
                    StageNetToolAblationBenchmark(env, [bypass_cfg], agent_llm=cloud_llm)
                    .run()
                    .items()
                )
            )
            self.assertEqual(bypass_res.status, "failed")
            self.assertEqual(bypass_res.metadata["error_type"], "PermissionError")

    def test_cli_full_run_table_only_and_error_handling(self) -> None:
        from examples.interpretability.rq2_tool_ablations_and_main_table import (
            _build_llm_backend,
            build_arg_parser,
            main,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cli_rq2"
            rc = main(
                [
                    "--synthetic",
                    "--n-patients",
                    "18",
                    "--epochs",
                    "1",
                    "--seeds",
                    "42",
                    "--ablations",
                    "full,no_run_python",
                    "--percentages",
                    "20,50",
                    "--stub-max-probes",
                    "2",
                    "--output-dir",
                    str(out_dir),
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc, 0)
            model_dir = out_dir / "synthetic_stagenet" / "mortality_stagenet" / "stagenet"
            self.assertTrue((model_dir / "ablations" / "full" / "result.json").is_file())
            self.assertTrue((model_dir / "ablations" / "no_run_python" / "result.json").is_file())
            self.assertTrue((model_dir / "main_table.md").is_file())
            self.assertTrue((model_dir / "main_table.tex").is_file())
            self.assertTrue((model_dir / "main_table.csv").is_file())

            # Rebuild table in --table-only mode without running training.
            rc2 = main(
                [
                    "--table-only",
                    "--ablation-dir",
                    str(model_dir / "ablations"),
                    "--table-output-dir",
                    str(Path(tmp) / "rebuilt"),
                    "--table-stem",
                    "paper_table",
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue((Path(tmp) / "rebuilt" / "paper_table.tex").is_file())

            # Validation errors exit cleanly with parser.error (exit code 2).
            for bad_argv in (
                ["--synthetic", "--ckpt-dir", "/tmp/unused"],
                ["--synthetic", "--split-ratios", "0.5,0.5"],
                ["--synthetic", "--ablations", "bogus_ablation"],
                ["--table-only"],
            ):
                with self.assertRaises(SystemExit) as cm:
                    main(bad_argv)
                self.assertEqual(cm.exception.code, 2)

            parser = build_arg_parser()
            args = parser.parse_args(["--synthetic", "--llm-backend", "openai"])
            with (
                unittest.mock.patch.dict("os.environ", {}, clear=True),
                self.assertRaises(ValueError),
            ):
                _build_llm_backend(args)

    def test_stochastic_live_llm_full_repeat_retest_row_and_cli_defaults(
        self,
    ) -> None:
        from examples.interpretability.rq2_tool_ablations_and_main_table import (
            _resolve_cli_ablations,
            build_arg_parser,
        )

        # CLI defaults: stub runs 5 ablations (6 with --include-full-repeat);
        # live LLM backends include full_repeat automatically unless --no-full-repeat.
        parser = build_arg_parser()
        stub_default = _resolve_cli_ablations(parser.parse_args(["--synthetic"]))
        self.assertEqual(stub_default, list(RQ2_TOOL_ABLATIONS.keys()))
        stub_with_rep = _resolve_cli_ablations(
            parser.parse_args(["--synthetic", "--include-full-repeat"])
        )
        self.assertEqual(stub_with_rep[:2], ["full", "full_repeat"])
        live_default = _resolve_cli_ablations(
            parser.parse_args(["--synthetic", "--llm-backend", "claude"])
        )
        self.assertEqual(
            live_default,
            ["full", "full_repeat"] + [k for k in RQ2_TOOL_ABLATIONS if k != "full"],
        )
        live_no_rep = _resolve_cli_ablations(
            parser.parse_args(
                ["--synthetic", "--llm-backend", "claude", "--no-full-repeat"]
            )
        )
        self.assertEqual(live_no_rep, list(RQ2_TOOL_ABLATIONS.keys()))

        # Stochastic live LLM backend: two full-tool passes on the identical
        # checkpoint and split produce a non-zero retest delta on full_repeat.
        class _StochasticLiveBackend:
            def __init__(self) -> None:
                self.model = "stochastic-mock-v1"
                self.max_tokens = 1024
                self.calls = 0

            def __call__(self, system: str, prompt: str) -> str:
                self.calls += 1
                state = json.loads(prompt)
                flip = (self.calls % 3 == 0) or (self.calls > 6)
                out: dict[str, dict[str, float]] = {}
                for feat_key, meta in state.get("features", {}).items():
                    entries = list(meta.get("entries", []))
                    scores: dict[str, float] = {}
                    for rank, item in enumerate(entries):
                        coord = item["index"]
                        ck = (
                            ",".join(str(int(c)) for c in coord)
                            if isinstance(coord, list)
                            else str(int(coord))
                        )
                        scores[ck] = float(
                            (len(entries) - rank) if not flip else (rank + 1)
                        )
                    out[feat_key] = scores
                return json.dumps({"action": "final", "attributions": out})

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "stochastic_rq2"
            env = {
                "compute": {"device": "cpu"},
                "paths": {"output_dir": str(out_dir)},
            }
            cfg: dict[str, Any] = {
                "dataset_id": "synthetic_stagenet",
                "task_id": "mortality_stagenet",
                "data": {"mode": "synthetic", "n_patients": 24, "cohort_seed": 77},
                "split": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
                "model": {
                    "id": "stagenet",
                    "version": "retest-v1",
                    "params": {
                        "embedding_dim": 16,
                        "chunk_size": 8,
                        "levels": 2,
                        "dropout": 0.1,
                    },
                },
                "training": {"batch_size": 8, "epochs": 2},
                "protocol": {
                    "ablations": ["full", "full_repeat"],
                    "percentages": [10.0, 50.0],
                    "agent_max_steps": 2,
                },
            }
            live_llm = _StochasticLiveBackend()
            bench = StageNetToolAblationBenchmark(env, [cfg], agent_llm=live_llm)
            self.assertNotEqual(
                bench._config_hash_for_variant(cfg, "full"),
                bench._config_hash_for_variant(cfg, "full_repeat"),
            )
            res_map = bench.run()
            self.assertEqual(len(res_map), 2)
            self.assertTrue(all(r.status == "success" for r in res_map.values()))

            ab_dir = (
                out_dir
                / "synthetic_stagenet"
                / "mortality_stagenet"
                / "stagenet"
                / "ablations"
            )
            td = load_rq2_main_table_rows(ablation_dir=ab_dir)
            self.assertTrue(td["shared_checkpoint_verified"])
            self.assertTrue(td["shared_split_verified"])
            self.assertEqual(
                [r["key"] for r in td["rows"]],
                ["llm_agent:full", "llm_agent:full_repeat"],
            )
            rep_row = td["rows"][1]
            self.assertEqual(rep_row["display_name"], "LLM Agent (all tools, repeat)")
            self.assertIsNone(rep_row["removed_tool"])
            self.assertIsNotNone(rep_row["delta_comp_vs_full"])
            self.assertIsNotNone(rep_row["delta_suff_vs_full"])
            self.assertTrue(
                abs(rep_row["delta_comp_vs_full"]) > 0.0
                or abs(rep_row["delta_suff_vs_full"]) > 0.0,
                msg=f"Expected non-zero retest delta from stochastic LLM, got {rep_row}",
            )


if __name__ == "__main__":
    unittest.main()
