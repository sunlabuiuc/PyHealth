"""Run the RQ4 label-audit suite on PyHealth's bundled demo datasets (BTY-102).

Audits task labels across ``mimic3demo``, ``mimic4demo``, ``eicudemo`` and
``support2`` for prevalence/degeneracy, clinical label-direction mismatches and
input-fixed or shortcut-determined labels. Writes an aggregate-only JSON report
(no patient IDs or patient values).

Usage:
    python examples/label_audit_demo.py \
        --output-dir leaderboard/research/rq4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyhealth.benchmarks import run_demo_label_audits

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESOURCES = REPO_ROOT / "test-resources" / "core"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--resources-dir",
        type=Path,
        default=DEFAULT_RESOURCES,
        help="Directory holding PyHealth's open demo datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "leaderboard" / "research" / "rq4",
        help="Root output directory for aggregate RQ4 audit results.",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    result = run_demo_label_audits(args.resources_dir, cache_dir=args.cache_dir)
    out_path = args.output_dir / "label_audit" / "result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"Audited {result['n_tasks_audited']} tasks "
        f"({result['n_tasks_passed']} without errors, "
        f"{result['n_tasks_clean']} clean, "
        f"{result['n_tasks_flagged']} flagged)."
    )
    for task in result["tasks"]:
        flags = [f for f in task["findings"] if f["status"] == "flag"]
        tag = "PASS" if task["passed"] else "FAIL"
        summary = "; ".join(f"{f['check']}({f['field']}): {f['detail']}" for f in flags)
        print(
            f"  [{tag}] {task['dataset_name']}/{task['task_name']} "
            f"(n={task['n_samples']}): {summary or 'no findings'}"
        )
    print(f"Wrote aggregate report to {out_path}")


if __name__ == "__main__":
    main()
