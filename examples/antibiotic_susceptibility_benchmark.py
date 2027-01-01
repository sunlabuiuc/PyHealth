"""One-command RQ7 / BTY-122 benchmark: respiratory antibiotic susceptibility.

Runs per-antibiotic susceptibility prediction across LogisticRegression, MLP,
RNN, and Transformer on either a deterministic synthetic MIMIC-IV cohort
(default, no credentialed data needed) or a local credentialed MIMIC-IV folder
(``--mimic4-root /path/to/mimic-iv``), writing aggregate ``result.json`` files
under ``leaderboard/research/rq7/``.

Example:
    python examples/antibiotic_susceptibility_benchmark.py \\
        --output-dir leaderboard/research/rq7
"""

from __future__ import annotations

import argparse
import json
import shlex
import tempfile
from pathlib import Path

from pyhealth.benchmarks.antibiotic_susceptibility import (
    DEFAULT_SYNTHETIC_ANTIBIOTICS,
    RQ7_SEEDS,
    generate_synthetic_mimic4_microbiology,
    run_antibiotic_susceptibility_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mimic4-root",
        type=str,
        default=None,
        help="Path to local MIMIC-IV directory (if omitted, runs synthetic cohort).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="leaderboard/research/rq7",
        help="Output directory for aggregate result.json files.",
    )
    parser.add_argument(
        "--antibiotics",
        nargs="+",
        default=list(DEFAULT_SYNTHETIC_ANTIBIOTICS),
        help="Empirical antibiotics to benchmark.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["LogisticRegression", "MLP", "RNN", "Transformer"],
        help="Model families to compare.",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--n-synthetic-patients", type=int, default=180)
    args = parser.parse_args()

    # Record the effective options, not the local path to a credentialed dataset.
    options = [
        "python", "examples/antibiotic_susceptibility_benchmark.py",
        "--output-dir", args.output_dir,
        "--antibiotics", *args.antibiotics,
        "--models", *args.models,
        "--epochs", str(args.epochs),
    ]
    if not args.mimic4_root:
        options.extend(["--n-synthetic-patients", str(args.n_synthetic_patients)])
    cmd = shlex.join(options)

    if args.mimic4_root:
        summary = run_antibiotic_susceptibility_benchmark(
            dataset_root=args.mimic4_root,
            output_dir=args.output_dir,
            antibiotics=args.antibiotics,
            models=args.models,
            seeds=RQ7_SEEDS,
            epochs=args.epochs,
            dataset_label="mimic4",
            command=cmd + ' --mimic4-root "$MIMIC4_ROOT"',
        )
    else:
        with tempfile.TemporaryDirectory(prefix="pyhealth_bty122_") as tmp:
            syn_root = generate_synthetic_mimic4_microbiology(
                Path(tmp),
                n_patients=args.n_synthetic_patients,
                antibiotics=args.antibiotics,
                seed=42,
            )
            summary = run_antibiotic_susceptibility_benchmark(
                dataset_root=syn_root,
                output_dir=args.output_dir,
                antibiotics=args.antibiotics,
                models=args.models,
                seeds=RQ7_SEEDS,
                epochs=args.epochs,
                dataset_label="mimic4_synthetic",
                command=cmd,
            )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
