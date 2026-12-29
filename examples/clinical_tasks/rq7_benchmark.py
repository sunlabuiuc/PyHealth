"""Runs the RQ7 clinical translation benchmark suite and optional report.

On credentialed MIMIC-IV (using ``leaderboard/model/rq7/*.yaml``):

    python examples/clinical_tasks/rq7_benchmark.py \
        --config-dir leaderboard/model/rq7 \
        --report-output rq7_report

On synthetic cohorts (CPU-friendly end-to-end verification across all six
RQ1 model families, existing tasks and DKA, plus ``rq7_report`` output):

    python examples/clinical_tasks/rq7_benchmark.py \
        --synthetic --output rq7_synthetic_run
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from pyhealth.benchmarks import (
    RQ7_SEEDS,
    RQ7BenchmarkSuite,
    build_translation_report,
    load_report_config,
    load_results,
    load_rq7_suite_configs,
    run_rq7_synthetic_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = REPO_ROOT / "leaderboard" / "model" / "rq7"
DEFAULT_REPORT_CONFIG = Path(__file__).with_name("rq7_report.yaml")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run the full suite end-to-end on synthetic MIMIC-IV-like cohorts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output folder for --synthetic runs (writes results/ and report/).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="Directory holding env.yaml and RQ7 task YAMLs.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional subset of task IDs to execute (e.g. mortality dka).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override compute.device from env.yaml (e.g. cpu or cuda:0).",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Override env dev: true for small debugging runs.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=500,
        help="Patient-level bootstrap draws per seed (default: 500; 50 in synthetic).",
    )
    parser.add_argument(
        "--n-patients",
        type=int,
        default=360,
        help="Synthetic cohort size when --synthetic is set.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Training epochs per PyTorch model when --synthetic is set.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(RQ7_SEEDS),
        help="Patient-split seeds when --synthetic is set (default: 42 1337 2024).",
    )
    parser.add_argument(
        "--include-hourly",
        action="store_true",
        help="Also include the per-hour YAIB AKI task in --synthetic runs.",
    )
    parser.add_argument(
        "--report-config",
        type=Path,
        default=DEFAULT_REPORT_CONFIG,
        help="Path to rq7_report.yaml.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional output directory for rq7_table/rq7_tau/rq7_ranks report.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.synthetic:
        if args.output is None:
            raise SystemExit("--output is required with --synthetic.")
        n_boot = min(args.n_boot, 50)
        summary = run_rq7_synthetic_suite(
            args.output,
            n_patients=args.n_patients,
            seeds=tuple(args.seeds),
            n_boot=n_boot,
            epochs=args.epochs,
            include_hourly=args.include_hourly,
            run_report=True,
            report_config_path=args.report_config,
        )
        failed = 0
        for ev, res in summary["evaluations"].items():
            label = f"{ev.params['task_id']} / {ev.params['model_id']}"
            if res.status != "success":
                failed += 1
                print(f"{label}: FAILED ({res.metadata.get('error_type')})")
            else:
                metrics = ", ".join(
                    f"{k} {v['mean']:.4f}+/-{v['std']:.4f}"
                    for k, v in res.metrics.items()
                    if k != "loss"
                )
                print(f"{label}: {metrics}")
        for path in summary["report_files"]:
            print(f"wrote {path}")
        return 1 if failed else 0

    env, tasks = load_rq7_suite_configs(args.config_dir, task_ids=args.tasks)
    if args.device:
        env.setdefault("compute", {})["device"] = args.device
    if args.dev:
        env["dev"] = True
    for name, value in (env.get("env") or {}).items():
        os.environ[name] = str(value)

    suite = RQ7BenchmarkSuite(env, tasks, n_boot=args.n_boot)
    results = suite.run()
    failed = 0
    for ev, res in results.items():
        label = f"{ev.params['task_id']} / {ev.params['model_id']}"
        if res.status != "success":
            failed += 1
            print(f"{label}: FAILED ({res.metadata.get('error_type')})")
            continue
        metrics = ", ".join(
            f"{k} {v['mean']:.4f}+/-{v['std']:.4f}"
            for k, v in res.metrics.items()
            if k != "loss"
        )
        print(f"{label}: {metrics}")

    if args.report_output is not None and not env.get("dev", False):
        output_dir = Path(env["paths"]["output_dir"])
        results_root = output_dir.parent
        report_cfg = load_report_config(args.report_config)
        report = build_translation_report(load_results(results_root), report_cfg)
        for path in report.write(args.report_output):
            print(f"wrote {path}")

    return 1 if failed else 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
