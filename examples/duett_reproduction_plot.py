"""Plot saved DuETT A/B/C histories without running training or evaluation.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
Requires the optional matplotlib package. From the checkout root:

    python examples/duett_reproduction_plot.py
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path(".artifacts/duett/reproduction")
    )
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    for row, run_id in enumerate(("A", "B", "C")):
        folder = args.results_dir / run_id
        result = json.loads((folder / "results.json").read_text())
        for column, stage in enumerate(("ssl", "finetune")):
            history = json.loads((folder / f"{stage}_history.json").read_text())
            epochs = [entry["epoch"] for entry in history]
            ax = axes[row, column]
            for partition in ("train", "validation"):
                ax.plot(
                    epochs,
                    [entry[partition]["loss"] for entry in history],
                    label=partition,
                )
            ax.set_title(
                f"{run_id}: {'SSL four-head loss' if column == 0 else 'Mortality BCE'}"
            )
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend(fontsize=8)
        ax = axes[row, 2]
        ax.plot(
            epochs,
            [entry["validation"]["pr_auc"] for entry in history],
            label="epoch validation AP",
        )
        selected = set(result["finetune"]["selected_epochs"])
        retained = [entry for entry in history if entry["epoch"] in selected]
        ax.scatter(
            [entry["epoch"] for entry in retained],
            [entry["validation"]["pr_auc"] for entry in retained],
            marker="o",
            color="tab:orange",
            label="selected for averaging",
        )
        ax.axhline(
            result["finetune"]["validation"]["pr_auc"],
            linestyle="--",
            color="tab:green",
            label="averaged model validation AP",
        )
        ax.set_title(f"{run_id}: {result['bins']} bins, {result['count_mode']}")
        ax.set_xlabel("Fine-tuning epoch")
        ax.set_ylabel("Average precision")
        ax.legend(fontsize=8)
        for ax in axes[row]:
            ax.grid(alpha=0.2)
    fig.suptitle("DuETT reduced-budget reproduction · training seed 2020")
    for extension in ("png", "svg"):
        fig.savefig(args.results_dir / f"training_curves.{extension}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
