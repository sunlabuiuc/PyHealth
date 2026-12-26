"""Builds the RQ4 tables from saved result.json files (BTY-98).

Reads <results>/<dataset>/<task>/<model>/result.json, and paired_gaps.json next to
the model folders if there is one, and writes rq4_report.json, rq4_report.md and
rq4_report.png. Name the trivial baselines, so they are compared with the best model
instead of being ranked as one:

    python examples/rq4_report.py --results leaderboard/research/rq4 \
        --baselines sequence_length --output rq4_report
"""

import argparse
from pathlib import Path

from pyhealth.benchmarks.model import _write_json
from pyhealth.benchmarks.trust_report import (
    TRUST_CRITERIA,
    format_trust_report,
    load_gaps,
    load_results,
    plot_trust_report,
    trust_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ4 main analysis")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baselines", nargs="*", default=[])
    parser.add_argument("--metric", default="roc_auc")
    parser.add_argument("--criteria", nargs="*", default=list(TRUST_CRITERIA))
    args = parser.parse_args()

    results = load_results(args.results)
    if not results:
        parser.error(f"no <dataset>/<task>/<model>/result.json under {args.results}")
    gaps = load_gaps(args.results)
    report = trust_report(results, args.baselines, args.metric, args.criteria, gaps)
    _write_json(args.output / "rq4_report.json", report)
    tables = format_trust_report(report)
    (args.output / "rq4_report.md").write_text(tables, encoding="utf-8")
    plot_trust_report(report, args.output / "rq4_report.png")
    print(tables)


if __name__ == "__main__":
    main()
