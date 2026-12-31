# Author: Junwei He
# Description: One-command CLI for RQ2 agent tool ablations and main paper table generation (BTY-86).

"""RQ2 LLM-agent tool ablations and main paper table builder (BTY-86).

Runs :class:`~pyhealth.benchmarks.StageNetToolAblationBenchmark` across the full
four-tool ``LLMAgentInterpreter`` and all four single-tool removals
(``no_perturb_inputs``, ``no_read_gradients``, ``no_call_interpreter``,
``no_run_python``) on the exact same StageNet checkpoint and patient split per
seed, then builds the RQ2 paper's main table in Markdown, LaTeX, and CSV.

Supports two workflows in one command:
1. **Run ablations + build main table** (pass ``--synthetic`` or ``--mimic4-root``).
2. **Build main table only** from existing ``result.json`` and ``ablations/``
   directories (pass ``--table-only``).

Examples:
    1) Credential-free 3-seed synthetic tool ablations + main table:
        python examples/interpretability/rq2_tool_ablations_and_main_table.py \\
            --synthetic --n-patients 80 --epochs 8 --device cpu

    2) Built-in MIMIC-IV demo smoke ablations + main table:
        python examples/interpretability/rq2_tool_ablations_and_main_table.py \\
            --mimic4-root test-resources/core/mimic4demo --epochs 4 --device cpu

    3) Rebuild the paper's main table from committed aggregate JSONs (no training):
        python examples/interpretability/rq2_tool_ablations_and_main_table.py \\
            --table-only \\
            --base-result leaderboard/research/rq2/synthetic_stagenet/mortality_stagenet/stagenet/result.json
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
    RQ2_PERCENTAGES,
    RQ2_SEEDS,
    RQ2_TOOL_ABLATIONS,
    StageNetToolAblationBenchmark,
    build_rq2_main_table,
    make_scripted_probing_llm,
)


def _current_git_sha() -> str:
    """Returns the current git HEAD commit SHA, or ``'local'`` outside git."""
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


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _build_llm_backend(args: argparse.Namespace) -> Any:
    """Constructs the requested LLM callable for ``LLMAgentInterpreter``."""
    backend = args.llm_backend.strip().lower()
    if backend == "stub":
        return make_scripted_probing_llm(
            max_probes=args.stub_max_probes,
            use_python=not args.no_stub_python,
        )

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
    """Builds the CLI parser for RQ2 tool ablations and main table generation."""
    parser = argparse.ArgumentParser(
        description=(
            "RQ2 LLM-agent single-tool ablations on StageNet and one-command "
            "paper main table builder (BTY-86)."
        )
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--mimic4-root",
        type=Path,
        help="Path to MIMIC-IV v2.2 hosp root (or test-resources/core/mimic4demo).",
    )
    mode_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Run ablations on the credential-free multi-visit StageNet synthetic cohort.",
    )
    mode_group.add_argument(
        "--table-only",
        action="store_true",
        help="Skip benchmark execution and build the main table from existing JSON files.",
    )

    parser.add_argument(
        "--base-result",
        type=Path,
        default=None,
        help="Path to BTY-85 baseline result.json (auto-detected under output-dir if present).",
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=None,
        help="Directory holding <ablation_id>/result.json files (used with --table-only).",
    )
    parser.add_argument(
        "--table-output-dir",
        type=Path,
        default=None,
        help="Directory for main_table.{md,tex,csv} (defaults to model output directory).",
    )
    parser.add_argument(
        "--table-stem",
        type=str,
        default="main_table",
        help="Filename stem for exported table files (default: main_table).",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help=(
            "Optional pre-trained StageNet checkpoint directory (<ckpt-dir>/seed<N>/best.ckpt). "
            "Verified against split.json when present."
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
        help="Result version tag (default: current git commit SHA).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached ablation result.json files and rerun.",
    )
    parser.add_argument(
        "--ablations",
        type=str,
        default=None,
        help=(
            "Comma-separated ablation IDs "
            f"(default: {','.join(RQ2_TOOL_ABLATIONS.keys())} for --llm-backend stub, "
            "plus full_repeat for live LLM backends; optional: full_repeat, no_tools)."
        ),
    )
    repeat_group = parser.add_mutually_exclusive_group()
    repeat_group.add_argument(
        "--include-full-repeat",
        action="store_true",
        help=(
            "Run a second independent full-agent pass per seed (ablation_id='full_repeat') "
            "to measure run-to-run variance when no tool is removed (enabled by default "
            "for live --llm-backend models)."
        ),
    )
    repeat_group.add_argument(
        "--no-full-repeat",
        action="store_true",
        help="Skip the default full_repeat retest pass when using a live --llm-backend.",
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
        help="Comma-separated train,val,test ratios summing to 1.0 (default: 0.7,0.15,0.15).",
    )
    parser.add_argument(
        "--percentages",
        type=str,
        default=",".join(str(int(p)) for p in RQ2_PERCENTAGES),
        help="Comma-separated ablation percentages (default: 1,5,10,20,50).",
    )
    parser.add_argument(
        "--sample-filter-mode",
        choices=("predicted", "positive"),
        default="predicted",
        help="Sample filter mode for evaluate_attribution (default: predicted).",
    )
    parser.add_argument(
        "--n-patients",
        type=int,
        default=120,
        help="Synthetic cohort size when --synthetic is set (default: 120).",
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
        help="StageNet embedding dimension (default: 64).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=32,
        help="StageNet chunk size (default: 32).",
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
        "--llm-backend",
        choices=("stub", "openai", "claude", "gemini"),
        default="stub",
        help="LLM backend for LLMAgentInterpreter (default: stub with run_python enabled).",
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
        help="OpenAI-compatible loopback base URL (e.g. http://127.0.0.1:8000/v1).",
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
        default=6,
        help="Max tool/reasoning turns per sample (default: 6, covers all 4 tools + final).",
    )
    parser.add_argument(
        "--stub-max-probes",
        type=int,
        default=16,
        help="Max coordinates probed per sample when --llm-backend stub (default: 16).",
    )
    parser.add_argument(
        "--no-stub-python",
        action="store_true",
        help="Disable run_python invocation in the offline stub policy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("leaderboard/research/rq2"),
        help="Root output directory (default: leaderboard/research/rq2).",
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
        help="Torch device for StageNet training and attribution.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Enable PyHealth dev mode when loading MIMIC4EHRDataset.",
    )
    return parser


def _resolve_cli_ablations(args: argparse.Namespace) -> list[str]:
    """Resolves CLI ablation IDs, enabling ``full_repeat`` by default on live LLMs."""
    if args.ablations is not None:
        ablations = _parse_csv(args.ablations)
    else:
        ablations = list(RQ2_TOOL_ABLATIONS.keys())
    is_live = args.llm_backend.strip().lower() != "stub"
    want_repeat = bool(
        args.include_full_repeat
        or (is_live and args.ablations is None and not args.no_full_repeat)
    )
    if want_repeat and "full_repeat" not in ablations:
        insert_at = ablations.index("full") + 1 if "full" in ablations else 0
        ablations.insert(insert_at, "full_repeat")
    return ablations


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.table_only:
        base_res = args.base_result
        ab_dir = args.ablation_dir
        if base_res is None and ab_dir is None:
            parser.error("--table-only requires --base-result and/or --ablation-dir.")
        table_out = args.table_output_dir
        if table_out is None:
            table_out = base_res.parent if base_res is not None else ab_dir.parent
        try:
            built = build_rq2_main_table(
                base_res,
                ablation_dir=ab_dir,
                output_dir=table_out,
                stem=args.table_stem,
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        print(built["markdown"])
        for fmt, path in built["written_files"].items():
            print(f"Wrote {fmt}: {path}")
        return 0

    if args.synthetic and args.ckpt_dir is not None:
        parser.error("--ckpt-dir cannot be combined with --synthetic.")

    try:
        seeds = [int(s) for s in _parse_csv(args.seeds)]
        split_ratios = [float(r) for r in _parse_csv(args.split_ratios)]
        percentages = [float(p) for p in _parse_csv(args.percentages)]
    except ValueError:
        parser.error("--seeds, --split-ratios, and --percentages must be numeric CSV lists.")
    if (
        len(split_ratios) != 3
        or any(r <= 0 for r in split_ratios)
        or abs(sum(split_ratios) - 1.0) > 1e-6
    ):
        parser.error("--split-ratios must be three positive floats summing to 1.0.")

    ablations = _resolve_cli_ablations(args)
    try:
        agent_llm = _build_llm_backend(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.synthetic:
        dataset_id = args.dataset_id or "synthetic_stagenet"
        data_cfg: dict[str, Any] = {
            "mode": "synthetic",
            "n_patients": args.n_patients,
            "cohort_seed": args.cohort_seed,
            "padding": 2,
        }
        credentialed: bool | None = False
        is_demo = False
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
        "split": {"ratios": split_ratios, "seeds": seeds},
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
            "ablations": ablations,
            "percentages": percentages,
            "ablation_strategy": "zero",
            "sample_filter_mode": args.sample_filter_mode,
            "credentialed_data": credentialed,
            "agent_max_steps": args.agent_max_steps,
            "quiet": True,
        },
    }

    try:
        bench = StageNetToolAblationBenchmark(env, [run_cfg], agent_llm=agent_llm)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))

    results = bench.run()
    failed = [
        (ev.params["ablation_id"], res)
        for ev, res in results.items()
        if res.status != "success"
    ]
    if failed:
        ab_id, res = failed[0]
        print(
            f"Tool ablation {ab_id!r} failed ({res.metadata.get('error_type')}): "
            f"{res.metadata.get('error')}",
            file=sys.stderr,
        )
        return 1

    root = args.output_dir / "dev" if args.dev else args.output_dir
    model_dir = root / dataset_id / args.task_id / args.model_id
    ab_dir = model_dir / "ablations"
    base_res = args.base_result
    if base_res is None and (model_dir / "result.json").is_file():
        base_res = model_dir / "result.json"
    table_out = args.table_output_dir or model_dir
    built = build_rq2_main_table(
        base_res,
        ablation_dir=ab_dir,
        output_dir=table_out,
        stem=args.table_stem,
    )
    print(built["markdown"])
    for fmt, path in built["written_files"].items():
        print(f"Wrote {fmt}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
