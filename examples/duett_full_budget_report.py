"""Export aggregate full-budget DuETT tables and scientific figures.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

From the checkout root, after a complete matrix::

    python examples/duett_full_budget_report.py \
        --results-dir .artifacts/duett/full-budget

Exports contain aggregate metrics and provenance, never patient identifiers,
predictions, fitted normalization arrays or checkpoints. Error bars across
training seeds and variation across corruptions are kept separate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _spread(values: list[float]) -> tuple[float, float | None]:
    return float(np.mean(values)), (
        float(np.std(values, ddof=1)) if len(values) > 1 else None
    )


def _missingness_summary(results: dict) -> tuple[list[dict], list[dict]]:
    """Average corruptions within each fitted model before training-seed SD."""
    clean = {(row["run_id"], row["seed"]): row["test"] for row in results["neural"]}
    grouped: dict[tuple, list] = {}
    seen = set()
    for row in results["missingness"]:
        identity = (
            row["run_id"],
            row["seed"],
            row["missingness_rate"],
            row["corruption_seed"],
        )
        if identity in seen:
            raise ValueError("Duplicate corruption evaluation")
        seen.add(identity)
        grouped.setdefault(identity[:3], []).append(row)
    per_seed = []
    models = sorted({key[0] for key in grouped})
    for model in models:
        seeds = sorted(seed for run, seed in clean if run == model)
        rates = sorted({key[2] for key in grouped if key[0] == model})
        for rate in [0.0, *rates]:
            for seed in seeds:
                baseline = clean[model, seed]
                rows = grouped.get((model, seed, rate), [])
                if rate and len(rows) != 3:
                    raise ValueError("Each nonzero condition needs three corruptions")
                record = dict(
                    run_id=model,
                    training_seed=seed,
                    missingness_rate=rate,
                    corruption_seed_count=len(rows),
                )
                for metric in ["pr_auc", "roc_auc"]:
                    values = [row[metric] for row in rows] or [baseline[metric]]
                    mean, sd = _spread(values)
                    record[metric] = mean
                    record[metric + "_delta"] = mean - baseline[metric]
                    record[metric + "_corruption_sd"] = sd
                per_seed.append(record)
    summaries = []
    groups = sorted({(r["run_id"], r["missingness_rate"]) for r in per_seed})
    for model, rate in groups:
        rows = [
            r for r in per_seed if (r["run_id"], r["missingness_rate"]) == (model, rate)
        ]
        summary = dict(
            run_id=model, missingness_rate=rate, training_seed_count=len(rows)
        )
        for metric in ["pr_auc", "roc_auc"]:
            mean, sd = _spread([r[metric] for r in rows])
            delta, delta_sd = _spread([r[metric + "_delta"] for r in rows])
            within = [r[metric + "_corruption_sd"] for r in rows]
            summary.update(
                {
                    metric + "_mean": mean,
                    metric + "_training_sd": sd,
                    metric + "_delta_mean": delta,
                    metric + "_delta_training_sd": delta_sd,
                    metric + "_mean_corruption_sd": float(np.mean(within))
                    if rate
                    else None,
                }
            )
        summaries.append(summary)
    return summaries, per_seed


def _clean_rows(results: dict) -> list[dict]:
    rows = []
    for row in results["neural"]:
        rows.append(
            dict(
                run_id=row["run_id"],
                model="DuETT",
                bins=row["bins"],
                count_mode=row["mode"],
                training_seed=row["seed"],
                selection="top-five validation checkpoint weight average",
                pr_auc=row["test"]["pr_auc"],
                roc_auc=row["test"]["roc_auc"],
            )
        )
    for row in results["trees"]:
        for kind in ["fixed", "selected"]:
            rows.append(
                dict(
                    run_id=f"XGB_{row['mode']}_{kind}",
                    model="XGBoostModel",
                    bins=32,
                    count_mode=row["mode"],
                    training_seed=row["seed"],
                    selection="fixed PR recipe"
                    if kind == "fixed"
                    else "validation search",
                    pr_auc=row[kind]["pr_auc"],
                    roc_auc=row[kind]["roc_auc"],
                )
            )
    return rows


def _cohort(folder: Path, override: Path | None) -> dict:
    candidates = (
        [override] if override else [folder / "data32", folder.parent.parent / "data32"]
    )
    for candidate in candidates:
        if candidate and (candidate / "cohort.json").exists():
            data = _read(candidate / "cohort.json")
            return dict(
                eligible_records=data["eligible_records"],
                excluded_record_count=len(data["excluded_records"]),
                partitions=data["partitions"],
            )
    return {}


def _export(folder: Path, output: Path, data32: Path | None = None) -> dict:
    if _read(folder / "status.json")["state"] != "complete":
        raise ValueError("Export only a completed experiment")
    output.mkdir(parents=True, exist_ok=True)
    results, original = _read(folder / "results.json"), _read(folder / "manifest.json")
    clean = _clean_rows(results)
    missing, by_seed = _missingness_summary(results)
    _csv(output / "clean_metrics.csv", clean)
    _json(output / "summary.json", results["summary"])
    _json(output / "missingness_summary.json", missing)
    _csv(output / "missingness_by_training_seed.csv", by_seed)
    conditions = [
        dict(
            run_id=r["run_id"],
            training_seed=r["training_seed"],
            missingness_rate=0.0,
            corruption_seed=None,
            pr_auc=r["pr_auc"],
            roc_auc=r["roc_auc"],
        )
        for r in clean
    ]
    conditions.extend(
        dict(
            run_id=r["run_id"],
            training_seed=r["seed"],
            missingness_rate=r["missingness_rate"],
            corruption_seed=r["corruption_seed"],
            pr_auc=r["pr_auc"],
            roc_auc=r["roc_auc"],
        )
        for r in results["missingness"]
    )
    _csv(output / "condition_metrics.csv", conditions)
    search = []
    for path in sorted(folder.glob("xgb_*/trials.json")):
        for row in _read(path):
            search.append(
                dict(
                    group=path.parent.name,
                    trial=row["trial"],
                    kind=row["kind"],
                    validation_ap=row["validation"]["pr_auc"],
                    validation_roc_auc=row["validation"]["roc_auc"],
                    training_seconds=row["seconds"],
                    parameters=json.dumps(row["config"], sort_keys=True),
                )
            )
    _csv(output / "baseline_search.csv", search)
    timings = []
    for model in sorted({r["run_id"] for r in results["neural"]}):
        files = [folder / model / "ssl/ssl_summary.json"]
        files += sorted((folder / model).glob("seed*/finetune_summary.json"))
        for path in files:
            row = _read(path)
            cfg = row["training_config"]
            timings.append(
                dict(
                    run_id=model,
                    stage="ssl" if path.parent.name == "ssl" else "finetune",
                    seed=cfg["seed"],
                    epochs=cfg["epochs"],
                    selected_epoch=row["best_epoch"],
                    optimizer_updates=row["completed_optimizer_updates"],
                    training_seconds=row["training_seconds"],
                    validation_seconds=row["validation_seconds"],
                    stage_processing_seconds=row["elapsed_seconds"],
                )
            )
    _csv(output / "training_times.csv", timings)
    # Select aggregate fields; never copy preprocessing/patient-ID payloads.
    commit = original.get("source_commit") or original.get("pr", {}).get("head")
    provenance = dict(
        training_source_commit=commit,
        full_budget=not original["smoke"],
        smoke=original["smoke"],
        cohort=_cohort(folder, data32),
        seeds=original["seeds"],
        configs=original["configs"],
        budget={
            k: original[k]
            for k in [
                "ssl_epochs",
                "finetune_epochs",
                "batch_size",
                "ssl_warmup_steps",
                "finetune_warmup_steps",
                "xgb_random_trials_per_seed",
            ]
        },
        source_fingerprints=original["source_hashes"],
        data_fingerprints=original["data_hashes"],
        torch=original["torch"],
        normalization=original["normalization"],
        methodology=original["methodology"],
        test_policy=original["test_policy"],
        uncertainty=(
            "Sample SD over training seeds; corruption means computed within seed first"
        ),
        baseline_fits=len(search),
        corrupted_evaluations=len(results["missingness"]),
        notes=[
            "Original training hashes retained; "
            "public runner is a portable packaging adaptation",
            "Three supervised seeds share one SSL encoder per configuration",
            "No confidence interval or significance claim",
            "Pilot and full-budget experiments reuse held-out patients",
            "Peak GPU memory was not captured for these full matrix runs",
        ],
    )
    _json(output / "experiment_manifest.json", provenance)
    return dict(results=results, missingness=missing)


def _plots(folder: Path, output: Path, data: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def export(fig: Any, name: str) -> None:
        fig.tight_layout()
        for suffix in ["png", "svg"]:
            path = output / f"{name}.{suffix}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            if suffix == "svg":
                path.write_text(
                    "\n".join(
                        line.rstrip()
                        for line in path.read_text(encoding="utf-8").splitlines()
                    )
                    + "\n",
                    encoding="utf-8",
                )
        plt.close(fig)

    summary = data["results"]["summary"]
    labels = list(summary)
    seeds = sorted({r["seed"] for r in data["results"]["neural"]})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, metric, title in zip(
        axes, ["pr_auc", "roc_auc"], ["Average precision", "ROC-AUC"]
    ):
        axis.bar(
            range(len(labels)),
            [summary[k][metric]["mean"] for k in labels],
            yerr=[summary[k][metric]["sample_sd"] or 0 for k in labels],
            capsize=3,
        )
        axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        axis.set_ylabel(title)
        lower = min(
            summary[k][metric]["mean"] - (summary[k][metric]["sample_sd"] or 0)
            for k in labels
        )
        upper = max(
            summary[k][metric]["mean"] + (summary[k][metric]["sample_sd"] or 0)
            for k in labels
        )
        margin = max(0.01, 0.2 * (upper - lower))
        axis.set_ylim(max(0, lower - margin), min(1, upper + margin))
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Clean test: mean +/- sample SD across {len(seeds)} training seeds")
    export(fig, "clean_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, seed in enumerate(seeds):
        for label, color, path in [
            (
                "A counts",
                "tab:blue",
                folder / "A" / f"seed{seed}" / "test_predictions.npz",
            ),
            (
                "XGB counts selected",
                "tab:orange",
                folder / f"xgb_counts_{seed}" / "selected_test_predictions.npz",
            ),
        ]:
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as z:
                precision, recall, _ = precision_recall_curve(z["y_true"], z["y_prob"])
                fpr, tpr, _ = roc_curve(z["y_true"], z["y_prob"])
            style = ["-", "--", ":"][i % 3]
            axes[0].plot(
                recall,
                precision,
                style,
                color=color,
                alpha=0.75,
                label=f"{label}, {seed}",
            )
            axes[1].plot(fpr, tpr, style, color=color, alpha=0.75)
    axes[0].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    if axes[0].lines:
        axes[0].legend(fontsize=8)
        fig.suptitle("Primary comparison: each training seed shown separately")
        export(fig, "clean_curves")
    else:
        plt.close(fig)

    for delta in [False, True] if data["missingness"] else []:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for model, color in [
            ("A", "tab:blue"),
            ("C", "tab:green"),
            ("D", "tab:purple"),
        ]:
            rows = [r for r in data["missingness"] if r["run_id"] == model]
            if not rows:
                continue
            for axis, metric in zip(axes, ["pr_auc", "roc_auc"]):
                mean = metric + ("_delta_mean" if delta else "_mean")
                sd = metric + ("_delta_training_sd" if delta else "_training_sd")
                axis.errorbar(
                    [100 * r["missingness_rate"] for r in rows],
                    [r[mean] for r in rows],
                    yerr=[r[sd] or 0 for r in rows],
                    marker="o",
                    capsize=3,
                    label=model,
                    color=color,
                )
        for axis, metric in zip(axes, ["AP", "ROC-AUC"]):
            axis.set(
                xlabel="Raw observations removed (%)",
                ylabel=("Change in " if delta else "") + metric,
            )
            axis.grid(alpha=0.2)
            axis.legend()
            if delta:
                axis.axhline(0, color="gray", lw=0.7)
        fig.suptitle(
            "Mean ± training-seed SD; three corruptions averaged within each seed"
        )
        export(fig, "missingness_deltas" if delta else "indicator_missingness")

    fig, axis = plt.subplots(figsize=(7, 4))
    models = [k for k in ["A", "C", "D"] if k in summary]
    axis.bar(
        models,
        [summary[k]["pr_auc"]["mean"] for k in models],
        yerr=[summary[k]["pr_auc"]["sample_sd"] or 0 for k in models],
        capsize=4,
    )
    axis.set(
        ylabel="Clean average precision",
        title="Observation input: mean ± sample SD over training seeds",
    )
    export(fig, "indicator_comparison")

    models = sorted({r["run_id"] for r in data["results"]["neural"]})
    fig, axes = plt.subplots(
        2, len(models), figsize=(3.1 * len(models), 6), squeeze=False
    )
    for col, model in enumerate(models):
        history = _read(folder / model / "ssl/ssl_history.json")
        axes[0, col].plot(
            [r["epoch"] for r in history], [r["validation"]["loss"] for r in history]
        )
        axes[0, col].set(
            title=f"{model}: SSL", xlabel="Epoch", ylabel="Validation loss"
        )
        for seed in seeds:
            history = _read(folder / model / f"seed{seed}" / "finetune_history.json")
            axes[1, col].plot(
                [r["epoch"] for r in history],
                [r["validation"]["pr_auc"] for r in history],
                label=str(seed),
            )
        axes[1, col].set(xlabel="Fine-tune epoch", ylabel="Validation AP")
        axes[1, col].legend(fontsize=7)
    export(fig, "training_curves")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-dir32", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or args.results_dir / "report"
    data = _export(args.results_dir, output, args.data_dir32)
    if not args.no_plots:
        _plots(args.results_dir, output, data)
    print(f"Aggregate report written to {output}")


if __name__ == "__main__":
    _main()
