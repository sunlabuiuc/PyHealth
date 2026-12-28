# Author: Valmik Nahata
# Description: Builds the RQ5 main table and figure from saved results (BTY-105).
"""Builds the RQ5 main table and figure from saved ``result.json`` files.

Writes ``rq5_report.md``, ``rq5_report.json`` and, if matplotlib is installed,
``rq5_report.png`` to ``--output``.

Usage:
    python examples/rq5_report.py --results leaderboard/research/rq5
"""

import argparse
import importlib.util
import json
from pathlib import Path

import yaml

from pyhealth.benchmarks import (
    format_port_report,
    load_port_results,
    plot_port_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ5 main table and figure")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--domains", type=Path, default=Path(__file__).with_name("rq5_domains.yaml")
    )
    parser.add_argument("--output", type=Path, default=Path("rq5_report"))
    args = parser.parse_args()

    domains = yaml.safe_load(args.domains.read_text(encoding="utf-8"))
    rows = load_port_results(args.results, domains)
    if not rows:
        parser.error(f"no <dataset>/<task>/<port>/result.json under {args.results}")
    args.output.mkdir(parents=True, exist_ok=True)
    table = format_port_report(rows)
    (args.output / "rq5_report.md").write_text(table, encoding="utf-8")
    (args.output / "rq5_report.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8"
    )
    if importlib.util.find_spec("matplotlib") is None:
        print("matplotlib is not installed: no rq5_report.png")
    else:
        plot_port_report(rows, args.output / "rq5_report.png")
    print(table)


if __name__ == "__main__":
    main()
