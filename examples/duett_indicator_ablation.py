"""Compare counts, presence and no explicit observation indicator in DuETT.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

Train D with the canonical example's --count-mode none, then run::

    python examples/duett_indicator_ablation.py --device cuda --plot \
        --evaluation-dir .artifacts/duett/evaluation

A/C predictions are reused from the completed reference runs. D is evaluated
from its checkpoint, optionally on the same saved raw-corruption exports.
Original artifacts and their source fingerprints are preserved. Comparisons
use one training seed; corruption-seed SD is not training uncertainty.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from duett_evaluation import (
    array_dataset,
    binary_scores,
    fingerprint,
    load_arrays,
    predict_binary,
    save_predictions,
    summarize_conditions,
)
from duett_reproduction import _result_row
from duett_training import _json

from pyhealth.models import DuETT


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_recipe(reference: dict, ablation: dict) -> None:
    """Allow only count mode and recorded source provenance to differ."""
    for key in (
        "bins",
        "seed",
        "training_records",
        "validation_records",
        "test_records",
        "ssl_epochs",
        "finetune_epochs",
        "batch_size",
        "warmup_steps",
        "data_fingerprints",
        "optimizer_updates",
        "architecture_version",
        "synthetic",
        "tiny_model",
        "torch",
    ):
        if reference[key] != ablation[key]:
            raise ValueError(f"A/C/D training recipe mismatch: {key}")
    configs = [
        {
            key: value
            for key, value in run["model_config"].items()
            if key != "count_mode"
        }
        for run in (reference, ablation)
    ]
    if configs[0] != configs[1]:
        raise ValueError("A/C/D model configurations differ beyond count mode")
    for stage in ("ssl", "finetune"):
        configs = [
            {
                key: value
                for key, value in run[stage]["training_config"].items()
                if key != "source_fingerprints"
            }
            for run in (reference, ablation)
        ]
        if configs[0] != configs[1]:
            raise ValueError(f"A/C/D {stage} training configurations differ")


def _prediction(path: Path, arrays: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        ids, labels, probabilities = (
            archive[key] for key in ("patient_ids", "y_true", "y_prob")
        )
    np.testing.assert_array_equal(ids, arrays["patient_ids"])
    np.testing.assert_array_equal(labels, arrays["mortality"])
    binary_scores(labels, probabilities)
    return ids, labels, probabilities


def _plot(output: Path, rows: list, summary: list) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"A": "Counts", "C": "Presence", "D": "No indicator"}
    colors = {"A": "tab:blue", "C": "tab:green", "D": "tab:purple"}
    clean = [row for row in rows if row["missingness_rate"] == 0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, metric, title in zip(
        axes, ("pr_auc", "roc_auc"), ("Average precision", "ROC-AUC")
    ):
        ax.bar(
            [names[row["run_id"]] for row in clean],
            [row[metric] for row in clean],
            color=[colors[row["run_id"]] for row in clean],
        )
        ax.set(ylabel=title, ylim=(0, 1))
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Observation indicator ablation · one training seed")
    for extension in ("png", "svg"):
        fig.savefig(output / f"indicator_comparison.{extension}", dpi=160)
    plt.close(fig)
    if not any(row["missingness_rate"] for row in rows):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for run_id in ("A", "C", "D"):
        entries = sorted(
            [row for row in summary if row["run_id"] == run_id],
            key=lambda row: row["missingness_rate"],
        )
        for ax, metric, title in zip(
            axes, ("pr_auc", "roc_auc"), ("Average precision", "ROC-AUC")
        ):
            ax.errorbar(
                [row["missingness_rate"] * 100 for row in entries],
                [row[f"{metric}_mean"] for row in entries],
                yerr=[row[f"{metric}_std"] or 0.0 for row in entries],
                label=names[run_id],
                color=colors[run_id],
                marker="o",
                capsize=3,
            )
            ax.set(xlabel="Additional raw-observation removal (%)", ylabel=title)
            ax.set_xticks([0, 10, 30, 50])
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle(
        "Mean ± sample SD over corruption seeds\n"
        "One training seed; clean evaluated once"
    )
    for extension in ("png", "svg"):
        fig.savefig(output / f"indicator_missingness.{extension}", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-runs-dir", type=Path, default=Path(".artifacts/duett/reproduction")
    )
    parser.add_argument(
        "--none-run-dir",
        type=Path,
        default=Path(".artifacts/duett/indicator-ablation/D"),
    )
    parser.add_argument(
        "--preprocessed-dir", type=Path, default=Path(".artifacts/duett/real32")
    )
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        help="Include the nine saved paired raw-corruption conditions",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".artifacts/duett/indicator-ablation/comparison"),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--plot", action="store_true", help="Requires optional matplotlib"
    )
    args = parser.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory to preserve existing results")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    schema = _read(args.preprocessed_dir / "preprocessing.json")
    cohort = _read(args.preprocessed_dir / "cohort.json")
    metadata = {"schema": schema, "cohort": cohort, "split_seed": cohort["split_seed"]}
    clean_path = args.preprocessed_dir / "test.npz"
    clean = load_arrays(clean_path)
    folders = {
        "A": args.reference_runs_dir / "A",
        "C": args.reference_runs_dir / "C",
        "D": args.none_run_dir,
    }
    results = {key: _read(folder / "results.json") for key, folder in folders.items()}
    for run_id, expected in (("A", "counts"), ("C", "presence"), ("D", "none")):
        if (
            results[run_id]["count_mode"] != expected
            or results[run_id]["model_config"]["count_mode"] != expected
        ):
            raise ValueError(f"Wrong indicator configuration in {run_id}")
        _check_recipe(results[run_id], results["D"])
        for name, sha in results[run_id]["data_fingerprints"].items():
            if fingerprint(args.preprocessed_dir / name) != sha:
                raise ValueError(f"Prepared data changed: {run_id}/{name}")
    model_source = Path(__file__).resolve().parents[1] / "pyhealth/models/duett.py"
    if (
        fingerprint(model_source)
        != results["D"]["source_fingerprints"]["pyhealth/models/duett.py"]
    ):
        raise ValueError("D model source differs from its training implementation")
    saved = torch.load(
        args.none_run_dir / "finetune_averaged.pt",
        map_location="cpu",
        weights_only=True,
    )
    if (
        saved["model_config"] != results["D"]["model_config"]
        or saved["preprocessing"] != schema
        or saved["architecture_version"] != DuETT.architecture_version
        or saved["model_config"]["pretrain"]
        or not saved.get("inference_only")
    ):
        raise ValueError("D checkpoint configuration/preprocessing mismatch")
    train = array_dataset(load_arrays(args.preprocessed_dir / "train.npz"))
    model = DuETT(train, **saved["model_config"]).to(args.device)
    model.load_state_dict(saved["model_state"], strict=True)
    conditions = [
        (
            0.0,
            None,
            clean_path,
            {key: folders[key] / "test_predictions.npz" for key in ("A", "C")},
        )
    ]
    if args.evaluation_dir:
        if not _read(args.evaluation_dir / "complete.json")["complete"]:
            raise ValueError("Reference evaluation must be complete")
        rows = _read(args.evaluation_dir / "metrics.json")
        for rate in (0.1, 0.3, 0.5):
            for seed in (0, 1, 2):
                pair = {
                    row["run_id"]: row
                    for row in rows
                    if row["run_id"] in ("A", "C")
                    and row["missingness_rate"] == rate
                    and row["corruption_seed"] == seed
                }
                if set(pair) != {"A", "C"}:
                    raise ValueError("Missing paired A/C corruption condition")
                paths = {key: Path(pair[key]["test_data"]) for key in pair}
                if not all(
                    fingerprint(paths[key])
                    == pair[key]["test_data_sha256"]
                    == pair["A"]["test_data_sha256"]
                    for key in pair
                ):
                    raise ValueError(
                        "A/C corrupted inputs do not share the recorded hash"
                    )
                for key in pair:
                    if pair[key]["checkpoint_sha256"] != fingerprint(
                        folders[key] / "finetune_averaged.pt"
                    ):
                        raise ValueError(
                            "Reference checkpoint changed since evaluation"
                        )
                conditions.append(
                    (
                        rate,
                        seed,
                        paths["A"],
                        {key: Path(pair[key]["predictions"]) for key in pair},
                    )
                )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _json(
        args.output_dir / "comparison_config.json",
        {
            "reference_source": "saved A/C predictions; historical provenance retained",
            "indicator_definition": (
                "constant zero second MLP input; raw counts retained"
            ),
            "duett_retraining_during_evaluation": False,
            "training_source_fingerprints": {
                key: result["source_fingerprints"] for key, result in results.items()
            },
            "report_source_sha256": fingerprint(Path(__file__)),
            "note": (
                "Shared parameter shapes/initialization; "
                "all SSL targets and augmentation retained"
            ),
        },
    )
    rows = []
    for rate, seed, test_path, references in conditions:
        arrays = load_arrays(test_path)
        for key in ("patient_ids", "mortality", "bin_times", "static"):
            np.testing.assert_array_equal(arrays[key], clean[key])
        dataset = array_dataset(arrays, train)
        outputs = {key: _prediction(path, arrays) for key, path in references.items()}
        outputs["D"] = predict_binary(model, dataset, results["D"]["batch_size"])
        for run_id in ("A", "C", "D"):
            name = "clean" if rate == 0 else f"missing{int(rate * 100)}_seed{seed}"
            prediction = args.output_dir / f"{run_id}_{name}.npz"
            scores = save_predictions(prediction, *outputs[run_id])
            if rate == 0:
                for metric, value in scores.items():
                    if value != results[run_id]["test"][metric]:
                        raise ValueError(
                            f"Clean score replay differs: {run_id}/{metric}"
                        )
            row = _result_row(run_id, results[run_id], metadata)
            row.update(
                scores,
                missingness_rate=rate,
                corruption_seed=seed,
                test_data=str(test_path),
                test_data_sha256=fingerprint(test_path),
                predictions=str(prediction),
                prediction_origin="checkpoint" if run_id == "D" else "saved_reference",
            )
            rows.append(row)
        print(json.dumps({"rate": rate, "seed": seed, "D": scores}), flush=True)
    summary = summarize_conditions(rows)
    _json(args.output_dir / "metrics.json", rows)
    _json(args.output_dir / "missingness_summary.json", summary)
    for reference in ("A", "C"):
        differences = []
        for rate, seed, _, _ in conditions:
            pair = {
                row["run_id"]: row
                for row in rows
                if row["missingness_rate"] == rate and row["corruption_seed"] == seed
            }
            differences.append(
                {
                    "run_id": f"D_minus_{reference}",
                    "missingness_rate": rate,
                    "corruption_seed": seed,
                    **{
                        metric: pair["D"][metric] - pair[reference][metric]
                        for metric in ("pr_auc", "roc_auc")
                    },
                }
            )
        _json(
            args.output_dir / f"differences_vs_{reference}.json",
            summarize_conditions(differences),
        )
    with (args.output_dir / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        _plot(args.output_dir, rows, summary)
    _json(
        args.output_dir / "complete.json",
        {
            "complete": True,
            "metric_rows": len(rows),
            "corrupted_conditions": len(conditions) - 1,
            "training_seeds": [results["D"]["seed"]],
        },
    )


if __name__ == "__main__":
    main()
