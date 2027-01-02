# Author: Aditya Kumar
# Description: Builds the RQ6 main table and figure from saved results (BTY-111).
"""Builds the RQ6 main table and figure from saved ``result.json`` files.

Writes to ``--output``:

- ``main_table.md`` and ``main_table.csv``: each score against the learned model.
- ``subgroups.csv``: AUROC and AUPRC by subgroup, e.g. age group and sex.
- ``decision_curves.csv``, and ``decision_curves.png`` if matplotlib is installed.

Usage:
    python examples/clinical_scores/rq6_report.py --results leaderboard/research/rq6
"""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import yaml

from pyhealth.benchmarks import build_score_report

# Okabe-Ito colours, which stay apart for colour-blind readers.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def plot_curves(curves: pd.DataFrame, path: Path) -> None:
    """One panel per task: net benefit of every strategy by risk threshold."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(dict.fromkeys(curves["task"]))
    fig, axes = plt.subplots(
        1,
        len(tasks),
        figsize=(5.5 * len(tasks), 4),
        squeeze=False,
        layout="constrained",
    )
    for ax, task in zip(axes[0], tasks, strict=True):
        rows = curves[curves["task"] == task]
        colors = iter(COLORS)
        shown = []
        for strategy, points in rows.groupby("strategy", sort=False):
            points = points.dropna(subset="net_benefit")
            if points.empty:
                continue
            style = {"treat all": ("0.6", "--"), "treat none": ("0.3", ":")}.get(
                strategy
            )
            color, line = style or (next(colors), "-")
            marker = None if style else "o"
            ax.plot(
                points["threshold"], points["net_benefit"],
                color=color, linestyle=line, marker=marker, markersize=4, label=strategy,
            )  # fmt: skip
            if strategy != "treat all":
                shown.extend(points["net_benefit"])
        # Treating everyone falls steeply, so do not let it set the scale.
        top = max(rows["net_benefit"].max(), 0.05)
        ax.set_ylim(min([*shown, 0]) - 0.08 * top, 1.08 * top)
        ax.set(title=task, xlabel="Risk threshold", ylabel="Net benefit")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ6 main table and figure")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("rq6_report.yaml")
    )
    parser.add_argument("--output", type=Path, default=Path("rq6_report"))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        report = build_score_report(args.results, yaml.safe_load(f)["tasks"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "main_table.md").write_text(report.to_markdown(), encoding="utf-8")
    for name, rows in (
        ("main_table", report.main),
        ("subgroups", report.subgroups),
        ("decision_curves", report.curves),
    ):
        pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False)
    if importlib.util.find_spec("matplotlib") is None:
        print("matplotlib is not installed: no decision_curves.png")
    elif report.curves:
        plot_curves(pd.DataFrame(report.curves), args.output / "decision_curves.png")
    print(report.to_markdown())
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
