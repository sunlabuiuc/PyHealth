# Author: Derek Jiu
# Description: Command that builds the RQ1 main table and figure.
"""Build the RQ1 main table and figure from saved benchmark results.

Usage:
    python examples/rq1_report.py --results output/rq1 --output output/report
"""

import argparse
import logging
from pathlib import Path

from pyhealth.benchmarks import build_arm_report, load_arms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--arms",
        type=Path,
        default=Path(__file__).with_name("rq1_arms.yaml"),
        help="which arm each model belongs to (default: %(default)s)",
    )
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = build_arm_report(
        args.results, args.output, load_arms(args.arms), args.n_boot
    )
    print(paths["main_table.md"].read_text(encoding="utf-8"))
    print("Written:", *paths.values(), sep="\n")


if __name__ == "__main__":
    main()
