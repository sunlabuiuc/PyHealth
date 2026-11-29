"""Export scientific figures from completed DuETT evaluation artifacts.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
Requires optional matplotlib; never trains, selects or evaluates models.

    python examples/duett_evaluation_plot.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path(".artifacts/duett/evaluation")
    )
    args = parser.parse_args()
    if not json.loads((args.results_dir / "complete.json").read_text())["complete"]:
        raise ValueError("Evaluation must complete before generating figures")
    rows = json.loads((args.results_dir / "metrics.json").read_text())
    summaries = json.loads((args.results_dir / "missingness_summary.json").read_text())
    paired = json.loads(
        (args.results_dir / "paired_count_minus_presence.json").read_text()
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "A": "A: 32 bins, counts",
        "B": "B: 16 bins, counts",
        "C": "C: 32 bins, presence",
        "XGB_counts": "XGBoost: counts",
        "XGB_presence": "XGBoost: presence",
    }
    colors = {
        "A": "tab:blue",
        "B": "tab:orange",
        "C": "tab:green",
        "XGB_counts": "tab:purple",
        "XGB_presence": "tab:red",
    }

    def export(fig: Figure, name: str) -> None:
        for extension in ("png", "svg"):
            fig.savefig(args.results_dir / f"{name}.{extension}", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    clean = [row for row in rows if row["missingness_rate"] == 0]
    for row in clean:
        prediction = Path(row["predictions"])
        with np.load(prediction.with_name(prediction.stem + "_curves.npz")) as curve:
            name, color = labels[row["run_id"]], colors[row["run_id"]]
            axes[0].step(
                curve["recall"],
                curve["precision"],
                where="post",
                color=color,
                label=f"{name} (AP {row['pr_auc']:.3f})",
            )
            axes[1].plot(
                curve["fpr"],
                curve["tpr"],
                color=color,
                label=f"{name} (AUC {row['roc_auc']:.3f})",
            )
    with np.load(clean[0]["predictions"]) as prediction:
        prevalence = prediction["y_true"].mean()
    axes[0].axhline(
        prevalence,
        linestyle="--",
        color="gray",
        linewidth=1,
        label=f"Prevalence {prevalence:.3f}",
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set(
        xlabel="Recall", ylabel="Precision", title="Clean held-out precision-recall"
    )
    axes[1].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title="Clean held-out ROC",
    )
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("DuETT reduced-budget evaluation · training seed 2020")
    export(fig, "clean_curves")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for run_id in ("A", "C"):
        entries = sorted(
            [row for row in summaries if row["run_id"] == run_id],
            key=lambda row: row["missingness_rate"],
        )
        for ax, metric, title in zip(
            axes, ("pr_auc", "roc_auc"), ("Average precision", "ROC-AUC")
        ):
            ax.errorbar(
                [row["missingness_rate"] * 100 for row in entries],
                [row[f"{metric}_mean"] for row in entries],
                yerr=[row[f"{metric}_std"] or 0.0 for row in entries],
                marker="o",
                capsize=4,
                color=colors[run_id],
                label=labels[run_id],
            )
            ax.set(xlabel="Additional raw-observation removal (%)", ylabel=title)
            ax.set_xticks([0, 10, 30, 50])
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle(
        "Paired missingness · mean ± sample SD over 3 corruption seeds\n"
        "Clean evaluated once; one training seed, no retraining"
    )
    export(fig, "missingness")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, metric, title in zip(
        axes, ("pr_auc", "roc_auc"), ("Average precision", "ROC-AUC")
    ):
        ax.errorbar(
            [row["missingness_rate"] * 100 for row in paired],
            [row[f"{metric}_mean"] for row in paired],
            yerr=[row[f"{metric}_std"] or 0.0 for row in paired],
            marker="o",
            capsize=4,
            color="tab:blue",
        )
        ax.axhline(0, linestyle="--", color="gray")
        ax.set(
            xlabel="Additional raw-observation removal (%)",
            ylabel=f"A minus C: {title}",
        )
        ax.set_xticks([0, 10, 30, 50])
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Counts minus presence on shared corrupted inputs\n"
        "Mean ± sample SD across corruption seeds; not a significance interval"
    )
    export(fig, "paired_differences")


if __name__ == "__main__":
    main()
