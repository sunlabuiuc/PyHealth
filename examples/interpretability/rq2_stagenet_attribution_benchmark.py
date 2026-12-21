# Author: Junwei He
# Description: One-command CLI for RQ2 StageNet + MIMIC-IV mortality attribution and cost benchmark (BTY-85).

"""RQ2 StageNet + MIMIC-IV mortality attribution faithfulness and cost benchmark.

Scores all 11 StageNet-compatible attribution methods in ``pyhealth.interpret.methods``
(``random``, ``ig``, ``deeplift``, ``gim``, ``ig_gim``, ``shap``, ``lime``,
``avg_ensemble``, ``crh_ensemble``, ``var_ensemble``, and ``llm_agent``) using
``evaluate_attribution`` (comprehensiveness and sufficiency at 1%, 5%, 10%, 20%,
and 50%) on ``StageNet`` for ``MortalityPredictionStageNetMIMIC4`` (or a credential-free
multi-visit StageNet synthetic mortality cohort), reports LLM token usage and wall-clock
time, and writes an aggregate privacy-checked ``result.json`` under
``leaderboard/research/rq2/<dataset>/<task>/<model>/result.json``.

Note:
    When ``--llm-backend stub`` (the default for credential-free reproducibility) is
    selected, ``llm_agent`` uses :func:`~pyhealth.benchmarks.make_scripted_probing_llm`,
    a deterministic offline probing policy (``agent_llm_kind="scripted_probing_stub"``)
    that exercises ``read_gradients``, ``call_interpreter``, and ``perturb_inputs``
    rather than live language-model reasoning. For credentialed MIMIC-IV runs with a
    real LLM, serve a local model (e.g., vLLM or Ollama) and pass
    ``--llm-backend openai --llm-base-url http://127.0.0.1:8000/v1 --llm-model <local-model>``;
    third-party cloud endpoints are blocked fail-closed on credentialed data.

Examples:
    1) Credential-free 3-seed synthetic StageNet benchmark across all 11 interpreters:
        python examples/interpretability/rq2_stagenet_attribution_benchmark.py --synthetic

    2) Built-in MIMIC-IV demo cohort smoke check:
        python examples/interpretability/rq2_stagenet_attribution_benchmark.py \\
            --mimic4-root test-resources/core/mimic4demo --epochs 3

    3) Full credentialed MIMIC-IV v2.2 with a local vLLM endpoint:
        python examples/interpretability/rq2_stagenet_attribution_benchmark.py \\
            --mimic4-root /path/to/mimiciv/2.2 \\
            --llm-backend openai \\
            --llm-base-url http://127.0.0.1:8000/v1 \\
            --llm-model Qwen/Qwen2.5-Coder-32B-Instruct \\
            --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from pyhealth.benchmarks import (
    RQ2_DEFAULT_METHODS,
    RQ2_PERCENTAGES,
    RQ2_SEEDS,
    StageNetAttributionBenchmark,
    make_scripted_probing_llm,
)


def _current_git_sha() -> str:
    """Returns the current repository HEAD commit SHA, or ``'local'`` outside git."""
    repo_root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out or "local"
    except (OSError, subprocess.SubprocessError):
        return "local"


def _parse_csv_strings(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _build_llm_backend(args: argparse.Namespace) -> Any:
    """Constructs the requested LLM callable for ``LLMAgentInterpreter``."""
    backend = args.llm_backend.strip().lower()
    if backend == "stub":
        return make_scripted_probing_llm(max_probes=args.stub_max_probes)

    from pyhealth.autoimprove.utils.llm import ClaudeLLM, GeminiLLM, OpenAILLM

    if backend == "openai":
        resolved_model = args.llm_model or os.environ.get("OPENAI_MODEL")
        if not resolved_model:
            raise ValueError(
                "Specify --llm-model (or set OPENAI_MODEL) when using --llm-backend openai."
            )
        return OpenAILLM(
            model=resolved_model,
            max_tokens=args.llm_max_tokens,
            base_url=args.llm_base_url,
        )
    if backend == "claude":
        kwargs: dict[str, Any] = {"max_tokens": args.llm_max_tokens}
        if args.llm_model:
            kwargs["model"] = args.llm_model
        return ClaudeLLM(**kwargs)
    if backend == "gemini":
        return GeminiLLM(
            model=args.llm_model,
            max_tokens=args.llm_max_tokens,
        )
    raise ValueError(f"Unsupported --llm-backend {args.llm_backend!r}.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for the RQ2 StageNet attribution benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "RQ2 StageNet + MIMIC-IV mortality attribution faithfulness "
            "and token/wall-time cost benchmark (BTY-85)."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--mimic4-root",
        type=Path,
        help="Path to MIMIC-IV v2.2 hosp root (or test-resources/core/mimic4demo).",
    )
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a credential-free multi-visit StageNet synthetic mortality cohort.",
    )

    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help=(
            "Optional pre-trained StageNet checkpoint directory "
            "(<ckpt-dir>/seed<N>/best.ckpt or single-seed <ckpt-dir>/best.ckpt). "
            "Verified against split.json when present; otherwise --split-ratios and "
            "--seeds must match checkpoint training."
        ),
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=None,
        help="Dataset identifier under output-dir (default: inferred from data source).",
    )
    parser.add_argument(
        "--task-id",
        type=str,
        default="mortality_stagenet",
        help="Task identifier under output-dir (default: mortality_stagenet).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="stagenet",
        help="Model identifier under output-dir (default: stagenet).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help=(
            "Result version tag (default: current git commit SHA; cached results are "
            "automatically invalidated whenever the run configuration hash changes)."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore any matching cached result.json and re-run the benchmark.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="all",
        help=(
            "Comma-separated StageNet interpreters or 'all' "
            f"(default: all 11 methods: {','.join(RQ2_DEFAULT_METHODS)})."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in RQ2_SEEDS),
        help="Comma-separated PatientSplit integer seeds (default: 42,1337,2024).",
    )
    parser.add_argument(
        "--split-ratios",
        type=str,
        default="0.7,0.15,0.15",
        help="Comma-separated train,val,test PatientSplit ratios summing to 1.0 (default: 0.7,0.15,0.15).",
    )
    parser.add_argument(
        "--percentages",
        type=str,
        default=",".join(str(int(p)) for p in RQ2_PERCENTAGES),
        help="Comma-separated removal/retention percentages (default: 1,5,10,20,50).",
    )
    parser.add_argument(
        "--sample-filter-mode",
        choices=("predicted", "positive"),
        default="predicted",
        help=(
            "Sample filter mode: 'predicted' scores both predicted-positive and "
            "predicted-negative binary predictions; 'positive' scores P(y=1)>=0.5 only."
        ),
    )
    parser.add_argument(
        "--n-patients",
        type=int,
        default=120,
        help="Synthetic cohort patient count when --synthetic is set (default: 120).",
    )
    parser.add_argument(
        "--cohort-seed",
        type=int,
        default=2026,
        help="Synthetic cohort generation seed (default: 2026).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="StageNet training epochs per seed when --ckpt-dir is unset (default: 8).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training mini-batch size (default: 16).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=16,
        help="Evaluation mini-batch size (default: 16).",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=64,
        help="StageNet embedding dimension (default: 64; use 128 for full MIMIC-IV).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=32,
        help="StageNet chunk size (default: 32; use 128 for full MIMIC-IV).",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=3,
        help="StageNet levels (default: 3).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="StageNet dropout rate (default: 0.3).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=32,
        help="Interpolation steps for IG and IG-GIM (default: 32).",
    )
    parser.add_argument(
        "--shap-background-samples",
        type=int,
        default=24,
        help="Background samples for Kernel SHAP (default: 24).",
    )
    parser.add_argument(
        "--shap-max-coalitions",
        type=int,
        default=128,
        help="Maximum sampled coalitions for Kernel SHAP (default: 128).",
    )
    parser.add_argument(
        "--lime-n-samples",
        type=int,
        default=128,
        help="Neighborhood perturbations per sample for LIME (default: 128).",
    )
    parser.add_argument(
        "--crh-n-iter",
        type=int,
        default=20,
        help="CRH ensemble truth-discovery iterations (default: 20).",
    )
    parser.add_argument(
        "--llm-backend",
        choices=("stub", "openai", "claude", "gemini"),
        default="stub",
        help=(
            "LLM backend for LLMAgentInterpreter (default: 'stub' offline deterministic "
            "probing policy; use 'openai' with --llm-base-url http://127.0.0.1:8000/v1 "
            "for local vLLM/Ollama on credentialed MIMIC-IV)."
        ),
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Model identifier for --llm-backend openai/claude/gemini.",
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1 for local vLLM).",
    )
    parser.add_argument(
        "--llm-max-tokens",
        type=int,
        default=4096,
        help="Max reply tokens per LLM call (default: 4096).",
    )
    parser.add_argument(
        "--agent-max-steps",
        type=int,
        default=5,
        help="Max tool/reasoning turns per sample for LLMAgentInterpreter (default: 5).",
    )
    parser.add_argument(
        "--agent-tools",
        type=str,
        default=None,
        help="Optional comma-separated tool subset for LLMAgentInterpreter.",
    )
    parser.add_argument(
        "--stub-max-probes",
        type=int,
        default=16,
        help="Max coordinates probed per sample when --llm-backend stub (default: 16).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("leaderboard/research/rq2"),
        help="Root output directory for aggregate result.json (default: leaderboard/research/rq2).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for PyHealth dataset preprocessing cache.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device for StageNet training and attribution (default: cuda:0 or cpu).",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Enable PyHealth dev mode when loading MIMIC4EHRDataset.",
    )
    return parser


def _format_mean_std(entry: dict[str, float] | None, digits: int = 4) -> str:
    if not entry:
        return "N/A"
    return f"{entry['mean']:.{digits}f}±{entry['std']:.{digits}f}"


def _print_summary_table(
    result_metrics_meta: dict[str, Any],
    result_path: Path,
) -> None:
    pred = result_metrics_meta.get("predictive_metrics", {})
    methods_meta = result_metrics_meta.get("methods", {})
    protocol = result_metrics_meta.get("protocol", {})

    print("\n" + "=" * 108)
    print(
        f"RQ2 StageNet Attribution & Cost Benchmark | "
        f"dataset={result_metrics_meta['dataset_id']} | "
        f"task={result_metrics_meta['task_id']} | "
        f"seeds={protocol.get('seeds')}"
    )
    print(
        f"Predictive StageNet Test Metrics: "
        f"ROC-AUC={_format_mean_std(pred.get('roc_auc'))} | "
        f"PR-AUC={_format_mean_std(pred.get('pr_auc'))}"
    )
    if protocol.get("agent_llm_kind") == "scripted_probing_stub":
        print(
            "NOTE: llm_agent ran with 'scripted_probing_stub' (deterministic offline "
            "tool-probing policy, not live LLM reasoning)."
        )
    print("-" * 108)
    print(
        f"{'Method':<15} {'Comp (higher)':>16} {'Suff (lower)':>16} "
        f"{'LLM Calls':>11} {'Total Tokens':>14} {'Tok/Sample':>12} "
        f"{'Wall (s)':>11} {'s/Sample':>10}"
    )
    print("-" * 108)

    for method_key, summary in methods_meta.items():
        comp_str = _format_mean_std(summary.get("comprehensiveness"))
        suff_str = _format_mean_std(summary.get("sufficiency"))
        calls_mean = summary.get("llm_calls", {}).get("mean", 0.0)
        tok_mean = summary.get("total_tokens", {}).get("mean", 0.0)
        tps_mean = summary.get("tokens_per_sample", {}).get("mean", 0.0)
        wall_mean = summary.get("wall_time_seconds", {}).get("mean", 0.0)
        wps_mean = summary.get("wall_time_per_sample_seconds", {}).get("mean", 0.0)
        print(
            f"{method_key:<15} {comp_str:>16} {suff_str:>16} "
            f"{calls_mean:>11.1f} {tok_mean:>14.1f} {tps_mean:>12.1f} "
            f"{wall_mean:>11.3f} {wps_mean:>10.4f}"
        )
    print("-" * 108)
    print(f"Aggregate result written to: {result_path}")
    print("=" * 108 + "\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.synthetic and args.ckpt_dir is not None:
        parser.error("--ckpt-dir cannot be combined with --synthetic.")

    methods = (
        list(RQ2_DEFAULT_METHODS)
        if args.methods.strip().lower() == "all"
        else _parse_csv_strings(args.methods)
    )
    seeds = [int(s) for s in _parse_csv_strings(args.seeds)]
    try:
        split_ratios = [float(r) for r in _parse_csv_strings(args.split_ratios)]
    except ValueError:
        parser.error("--split-ratios must be three comma-separated floats.")
    if len(split_ratios) != 3 or any(r <= 0 for r in split_ratios) or abs(sum(split_ratios) - 1.0) > 1e-6:
        parser.error("--split-ratios must be three positive floats summing to 1.0.")
    percentages = [float(p) for p in _parse_csv_strings(args.percentages)]
    agent_tools = (
        _parse_csv_strings(args.agent_tools) if args.agent_tools is not None else None
    )

    if args.synthetic:
        dataset_id = args.dataset_id or "synthetic_stagenet"
        data_cfg: dict[str, Any] = {
            "mode": "synthetic",
            "n_patients": args.n_patients,
            "cohort_seed": args.cohort_seed,
            "padding": 2,
        }
        credentialed: bool | None = False
    else:
        assert args.mimic4_root is not None
        root_resolved = args.mimic4_root.resolve()
        is_demo = "mimic4demo" in root_resolved.as_posix().lower()
        dataset_id = args.dataset_id or ("mimic4_demo" if is_demo else "mimic4")
        data_cfg = {
            "mode": "mimic4",
            "root": str(root_resolved),
            "padding": 2,
        }
        if args.ckpt_dir is not None:
            data_cfg["ckpt_dir"] = str(args.ckpt_dir.resolve())
        credentialed = True

    agent_llm = _build_llm_backend(args)
    version = args.version or _current_git_sha()

    env: dict[str, Any] = {
        "compute": {"device": args.device},
        "paths": {
            "output_dir": str(args.output_dir),
            **(
                {"cache_dir": str(args.cache_dir)}
                if args.cache_dir is not None
                else {}
            ),
        },
        "dev": bool(args.dev),
        "force": bool(args.force),
    }

    run_cfg: dict[str, Any] = {
        "dataset_id": dataset_id,
        "task_id": args.task_id,
        "is_smoke_test": bool(not args.synthetic and is_demo),
        "data": data_cfg,
        "split": {
            "ratios": split_ratios,
            "seeds": seeds,
        },
        "model": {
            "id": args.model_id,
            "version": version,
            "params": {
                "embedding_dim": args.embedding_dim,
                "chunk_size": args.chunk_size,
                "levels": args.levels,
                "dropout": args.dropout,
            },
        },
        "training": {
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "epochs": args.epochs,
            "metrics": ["roc_auc", "pr_auc"],
            "optimizer": {"params": {"lr": args.lr}},
        },
        "protocol": {
            "methods": methods,
            "percentages": percentages,
            "ablation_strategy": "zero",
            "sample_filter_mode": args.sample_filter_mode,
            "credentialed_data": credentialed,
            "ig_steps": args.ig_steps,
            "shap_background_samples": args.shap_background_samples,
            "shap_max_coalitions": args.shap_max_coalitions,
            "lime_n_samples": args.lime_n_samples,
            "crh_n_iter": args.crh_n_iter,
            "agent_max_steps": args.agent_max_steps,
            "agent_tools": agent_tools,
            "quiet": True,
        },
    }

    bench = StageNetAttributionBenchmark(env, [run_cfg], agent_llm=agent_llm)
    results = bench.run()
    ev, res = next(iter(results.items()))
    if res.status != "success":
        print(
            f"Benchmark failed ({res.metadata.get('error_type')}): "
            f"{res.metadata.get('error')}",
            file=sys.stderr,
        )
        return 1

    result_path = bench.run_output_dir(ev, args.output_dir) / "result.json"
    _print_summary_table(dict(res.metadata), result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
