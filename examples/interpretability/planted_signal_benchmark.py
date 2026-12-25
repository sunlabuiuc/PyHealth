# Author: Yuzhe Zhao
# Description: Runnable CLI for the RQ2 planted-signal benchmark (BTY-87).

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pyhealth.benchmarks import (
    DEFAULT_INTERPRETER_SPECS,
    PLANTED_SIGNAL_KS,
    PLANTED_SIGNAL_PERCENTAGES,
    PLANTED_SIGNAL_SEEDS,
    Evaluation,
    PlantedSignalBenchmark,
    Result,
)
from pyhealth.tasks import PLANTED_SIGNAL_COMPLEXITIES

DEFAULT_CLI_METHODS: tuple[str, ...] = tuple(DEFAULT_INTERPRETER_SPECS)


def _split_csv(raw: str) -> list[str]:
    """Splits a comma-separated CLI argument into non-empty tokens."""
    return [token.strip() for token in raw.split(",") if token.strip()]


def _parse_fixed_tuple(
    raw: str, expected_len: int, cast: Callable[[str], Any]
) -> tuple[Any, ...]:
    """Parses a fixed-arity comma-separated numeric CLI tuple."""
    values = tuple(cast(item) for item in _split_csv(raw))
    if len(values) != expected_len:
        raise ValueError(f"Expected {expected_len} values, got {raw!r}.")
    return values


def _format_metric(metrics: Mapping[str, object], key: str) -> str:
    """Formats a ``{mean, std}`` benchmark summary entry."""
    entry = metrics.get(key)
    if isinstance(entry, Mapping):
        mean_val, std_val = entry.get("mean"), entry.get("std")
        if type(mean_val) in (int, float) and type(std_val) in (int, float):
            return f"{mean_val:.3f}+/-{std_val:.3f}"
    return "n/a"


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for the RQ2 planted-signal benchmark."""
    parser = argparse.ArgumentParser(description="Run RQ2 planted-signal benchmark.")
    for flag in ("--output-dir", "--cache-dir"):
        parser.add_argument(flag, type=Path, default=None)
    int_defaults = (
        ("--n-patients", 200),
        ("--vocab-size", 32),
        ("--dataset-seed", 42),
        ("--epochs", 20),
        ("--batch-size", 32),
    )
    for flag, default in int_defaults:
        parser.add_argument(flag, type=int, default=default)
    parser.add_argument("--lr", type=float, default=3e-3)
    str_defaults = (
        ("--seq-len-range", "8,14"),
        ("--ratios", "0.7,0.15,0.15"),
        ("--seeds", ",".join(map(str, PLANTED_SIGNAL_SEEDS))),
        ("--complexities", ",".join(PLANTED_SIGNAL_COMPLEXITIES)),
        ("--models", "mlp,transformer"),
        ("--methods", ",".join(DEFAULT_CLI_METHODS)),
        ("--ks", ",".join(map(str, PLANTED_SIGNAL_KS))),
        ("--percentages", ",".join(map(str, PLANTED_SIGNAL_PERCENTAGES))),
        ("--device", "cpu"),
    )
    for flag, default in str_defaults:
        parser.add_argument(flag, default=default)
    parser.add_argument(
        "--ablation-strategy", default="zero", choices=("zero", "mean", "noise")
    )
    parser.add_argument("--use-abs", action="store_true")
    parser.add_argument("--no-faithfulness", action="store_true")
    return parser


def format_summary_table(
    results: Mapping[Evaluation, Result],
    ks: Sequence[int],
    include_faithfulness: bool,
) -> str:
    """Formats benchmark results into a fixed-width ASCII summary table."""
    cols = ("ROC-AUC", "Precision@k", "Recall@k", "F1@k", "Comp", "Suff")
    header = " | ".join(
        [
            f"{'Complexity':<15}",
            f"{'Model':<11}",
            f"{'Method':<16}",
            "k",
            *(f"{col:>13}" for col in cols),
            f"{'Wall(s)':>9}",
        ]
    )
    separator = "-" * len(header)
    rows = [separator, header, separator]
    for evaluation, result in results.items():
        complexity = str(evaluation.params["complexity"])
        target_k = 1 if complexity == "single" else 2
        report_k = target_k if target_k in ks else int(ks[0])
        model_id = str(evaluation.params["model_id"])
        method_id = str(evaluation.params["method_id"])
        prefix = (
            f"{complexity:<15} | {model_id:<11} | {method_id:<16} | {report_k:>1} | "
        )
        if result.status != "success":
            rows.append(
                f"{prefix}FAILED ({result.metadata.get('error_type', 'Error')})"
            )
            continue
        metrics = result.metrics
        faith_cols = (
            [
                _format_metric(metrics, key)
                for key in ("comprehensiveness", "sufficiency")
            ]
            if include_faithfulness
            else ["skip", "skip"]
        )
        wall_entry = metrics.get("wall_time_seconds")
        wall_mean = wall_entry.get("mean") if isinstance(wall_entry, Mapping) else None
        wall_str = f"{wall_mean:.3f}" if type(wall_mean) in (int, float) else "n/a"
        keys = (
            "roc_auc",
            f"precision@{report_k}",
            f"recall@{report_k}",
            f"f1@{report_k}",
        )
        vals = [*(_format_metric(metrics, key) for key in keys), *faith_cols]
        rows.append(
            prefix + " | ".join(f"{val:>13}" for val in vals) + f" | {wall_str:>9}"
        )
    return "\n".join([*rows, separator])


def summarize_git_commits(results: Mapping[Evaluation, Result]) -> str:
    """Summarizes unique Git commit SHAs recorded across benchmark result metadata."""
    if not results:
        return "unknown"
    commits = {
        sha[:12]
        if isinstance(
            sha := (res.metadata if isinstance(res.metadata, Mapping) else {}).get(
                "git_commit"
            ),
            str,
        )
        and sha
        else "unknown"
        for res in results.values()
    }
    ordered = sorted(commits - {"unknown"}) + (
        ["unknown"] if "unknown" in commits else []
    )
    return ordered[0] if len(ordered) == 1 else f"mixed({','.join(ordered)})"


def main(argv: Sequence[str] | None = None) -> dict[Evaluation, Result]:
    """Parses CLI options, executes the benchmark grid, and prints the summary table."""
    args = build_arg_parser().parse_args(argv)
    seeds = [int(item) for item in _split_csv(args.seeds)]
    ks = [int(item) for item in _split_csv(args.ks)]
    percentages = [
        int(val) if (val := float(item)).is_integer() else val
        for item in _split_csv(args.percentages)
    ]
    include_faithfulness = not args.no_faithfulness
    paths = {
        key: str(path)
        for key, path in (
            ("cache_dir", args.cache_dir),
            ("output_dir", args.output_dir),
        )
        if path is not None
    }
    benchmark = PlantedSignalBenchmark(
        env={"compute": {"device": args.device}, "paths": paths, "dev": False},
        complexities=_split_csv(args.complexities),
        models=_split_csv(args.models),
        methods=_split_csv(args.methods),
        n_patients=args.n_patients,
        seq_len_range=_parse_fixed_tuple(args.seq_len_range, 2, int),
        vocab_size=args.vocab_size,
        dataset_seed=args.dataset_seed,
        ratios=_parse_fixed_tuple(args.ratios, 3, float),
        seeds=seeds,
        training={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": {"params": {"lr": args.lr}},
        },
        ks=ks,
        include_faithfulness=include_faithfulness,
        percentages=percentages,
        ablation_strategy=args.ablation_strategy,
        use_abs=args.use_abs,
    )
    results = benchmark.run()
    out_label = args.output_dir.as_posix() if args.output_dir else "in-memory"
    commit = summarize_git_commits(results)
    print(
        f"\nRQ2 Planted-Signal Benchmark (n_patients={args.n_patients}, "
        f"epochs={args.epochs}, seeds={seeds}, commit={commit}, "
        f"output_dir={out_label})"
    )
    print(format_summary_table(results, ks, include_faithfulness))
    return results


if __name__ == "__main__":
    raise SystemExit(
        1 if any(res.status != "success" for res in main().values()) else 0
    )
