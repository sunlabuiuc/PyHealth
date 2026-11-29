"""Validation-selected learning-rate and training-budget study for LifeSnaps.

Authors: Xiangwen Wang (xw120@illinois.edu), Qichang Liu (qichang4@illinois.edu).
Paper: Contrastive Pretraining for Stress Detection with Multimodal Wearable
Sensor Data and Surveys (Yang, Yu, and Sano, CHIL 2025).
https://proceedings.mlr.press/v287/yang25a.html

Run from the repository root::

    python examples/lifesnaps_stressdetection_wearable_clsp_grid.py \
        --root /path/to/rais_anonymized --output /tmp/lifesnaps-hyperparameters

The default grid has learning rates 0.0003/0.001/0.003 and epoch-budget
multipliers 1/3, with seeds 0/1/2. It holds participant splits, training-only
preprocessing, 256 pretraining days, reference targets and pretrained BERT fixed.
Each candidate trains both supervised and CLSP models without test evaluation.
Selection is per model/seed by validation AUC; ties favor smaller budgets then
smaller learning rates. Selection is saved before evaluating selected and
prespecified default checkpoints on the test set. No test-based reselection.

Use --synthetic --seeds 0 for an offline software check. It uses random text
vectors and one epoch per base stage; its scores are not scientific results.
Outputs include a prespecified plan, validation grid/curves, selected settings
and aggregate test comparisons. Raw runs and prediction files remain local.
This reuses previously examined test participants; it is not a fresh holdout.
"""

import argparse
import contextlib
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any


def select_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose one model/seed candidate using only finite validation AUC.

    Args:
        rows: Candidate records containing validation_auc, budget_scale and lr.

    Returns:
        Best validation record; ties favor the smaller budget, then rate.

    Raises:
        ValueError: If candidates are absent or contain undefined scores.
    """
    if not rows or any(
        r["validation_auc"] is None or not math.isfinite(r["validation_auc"])
        for r in rows
    ):
        raise ValueError("All candidates need a finite validation AUC")
    return min(
        rows,
        key=lambda r: (-r["validation_auc"], r["budget_scale"], r["lr"]),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write identifier-free aggregate rows in a stable field order."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_selected(
    root: str, output: Path, rows: list[dict[str, Any]], seeds: list[int]
) -> list[dict[str, Any]]:
    """Evaluate saved selections and the prespecified baseline without training."""
    import numpy as np
    from lifesnaps_clsp_utils import TrainOnlyNormalizer
    from lifesnaps_stressdetection_wearable_clsp import metrics

    from pyhealth.datasets import LifeSnapsDataset, create_sample_dataset
    from pyhealth.models import WearableCLSP
    from pyhealth.tasks import StressDetectionLifeSnaps

    dataset = LifeSnapsDataset(root=root, cache_dir=output / "evaluation-cache")
    samples = dataset.set_task(StressDetectionLifeSnaps())
    records = [dict(samples[i]) for i in range(len(samples))]
    ids = np.asarray([str(r["patient_id"]) for r in records])
    sensors = np.stack([np.asarray(r["sensors"]) for r in records])
    context = np.stack([np.asarray(r["context"]) for r in records])
    labels = np.asarray([int(r["stress"]) for r in records])
    test_rows = []
    private_predictions = []
    selections = json.loads((output / "selection.json").read_text())
    for seed in seeds:
        for model_name in ["supervised", "clsp"]:
            candidates = [
                r for r in rows if r["seed"] == seed and r["model"] == model_name
            ]
            baseline = next(
                r for r in candidates if r["lr"] == 0.001 and r["budget_scale"] == 1
            )
            selected = selections[f"{seed}/{model_name}"]
            for role, choice in [("default", baseline), ("selected", selected)]:
                directory = output / choice["run_id"]
                run = json.loads((directory / "metrics.json").read_text())
                transform = TrainOnlyNormalizer.from_dict(
                    json.loads((directory / "preprocessing.json").read_text())
                )
                ts, tab = transform.transform(sensors, context)
                split = {
                    part: np.flatnonzero(np.isin(ids, info["participants"]))
                    for part, info in run["split"].items()
                }
                for part, indices in split.items():
                    assert len(indices) == run["split"][part]["labeled_days"]
                    assert int(labels[indices].sum()) == run["split"][part]["positives"]
                schema = create_sample_dataset(
                    [
                        {
                            "patient_id": ids[i],
                            "sensors": ts[i].tolist(),
                            "context": tab[i].tolist(),
                            "stress": int(labels[i]),
                        }
                        for i in split["train"]
                    ],
                    {"sensors": "tensor", "context": "tensor"},
                    {"stress": "binary"},
                )
                model = WearableCLSP.load_checkpoint(
                    directory / f"{model_name}.pt", schema
                ).eval()
                va, te = split["validation"], split["test"]
                validation = metrics(model, ts[va], tab[va], labels[va])
                np.testing.assert_allclose(
                    validation["roc_auc"], choice["validation_auc"], atol=1e-12
                )
                test = metrics(model, ts[te], tab[te], labels[te])
                test_rows.append(
                    {
                        "seed": seed,
                        "model": model_name,
                        "role": role,
                        "run_id": choice["run_id"],
                        "lr": choice["lr"],
                        "budget_scale": choice["budget_scale"],
                        "validation_auc": validation["roc_auc"],
                        "test_auc": test["roc_auc"],
                        "test_n": test["n"],
                        "test_positives": test["positives"],
                    }
                )
                private_predictions.append(
                    {
                        "seed": seed,
                        "model": model_name,
                        "role": role,
                        "patient_ids": ids[te].tolist(),
                        "labels": labels[te].tolist(),
                        "probabilities": test["probabilities"],
                    }
                )
    (output / "private_test_predictions.json").write_text(
        json.dumps(private_predictions, indent=2)
    )
    return test_rows


def main() -> None:
    """Run the prespecified grid, lock validation selection, then evaluate."""
    import lifesnaps_stressdetection_wearable_clsp as pipeline
    import torch
    from lifesnaps_stressdetection_mlp import make_synthetic_root

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root")
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--learning-rates", type=float, nargs="+", default=[0.0003, 0.001, 0.003]
    )
    parser.add_argument("--budget-scales", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--text-cache-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        0.001 not in args.learning_rates
        or 1 not in args.budget_scales
        or any(not math.isfinite(lr) or lr <= 0 for lr in args.learning_rates)
        or any(scale < 1 for scale in args.budget_scales)
        or len(set(args.seeds)) != len(args.seeds)
        or len(set(args.learning_rates)) != len(args.learning_rates)
        or len(set(args.budget_scales)) != len(args.budget_scales)
    ):
        parser.error("Use unique seeds/rates/budgets; include lr0.001/budget1")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    code_files = [Path(__file__), Path(pipeline.__file__)]
    plan = {
        "seeds": args.seeds,
        "learning_rates": args.learning_rates,
        "budget_scales": args.budget_scales,
        "base_epochs": [1, 1, 1, 1] if args.synthetic else [30, 30, 10, 20],
        "epoch_order": ["supervised", "pretrain", "probe", "finetune"],
        "synthetic": args.synthetic,
        "data_root": None if args.synthetic else str(Path(args.root).resolve()),
        "reference_target": "reference",
        "pretraining_days": 256,
        "batch_size": 512,
        "dropout": 0.1,
        "selection": "max validation AUC per seed/model; ties budget then lr",
        "holdout_limit": "test participants already examined in earlier studies",
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files
        },
    }
    plan_path = args.output / "plan.json"
    if plan_path.exists():
        if not args.resume or json.loads(plan_path.read_text()) != plan:
            raise ValueError("Existing study requires --resume and an identical plan")
    else:
        plan_path.write_text(json.dumps(plan, indent=2))
    root = make_synthetic_root() if args.synthetic else args.root
    rows, curves = [], []
    try:
        for seed in args.seeds:
            matching = None
            for scale in args.budget_scales:
                for lr in args.learning_rates:
                    run_id = f"seed{seed}_lr{lr:g}_budget{scale}"
                    directory = args.output / run_id
                    epochs = [n * scale for n in plan["base_epochs"]]
                    config = argparse.Namespace(
                        root=root,
                        synthetic=args.synthetic,
                        output=directory,
                        validation_only=True,
                        seed=seed,
                        device="cpu",
                        max_pretrain_days=256,
                        text_cache=(args.text_cache_root or args.output)
                        / f"text_seed{seed}",
                        text_model="bert-base-uncased",
                        text_batch_size=16,
                        text_encoder="pretrained",
                        random_encoder_seed=20261125,
                        allow_download=False,
                        supervised_epochs=epochs[0],
                        pretrain_epochs=epochs[1],
                        probe_epochs=epochs[2],
                        finetune_epochs=epochs[3],
                        lr=lr,
                        dropout=0.1,
                        batch_size=512,
                        contrastive_target="reference",
                        delays=[0],
                    )
                    metric_file = directory / "metrics.json"
                    print(f"START {run_id}", flush=True)
                    if metric_file.exists() and args.resume:
                        result = json.loads(metric_file.read_text())
                    else:
                        with (
                            (args.output / f"{run_id}.log").open("w") as log,
                            contextlib.redirect_stdout(log),
                        ):
                            result = pipeline.run(config, root)
                    assert result["evaluation_partition"] == "validation"
                    assert all("test" not in m for m in result["models"].values())
                    identity = {
                        "split": result["split"],
                        "preprocessing": json.loads(
                            (directory / "preprocessing.json").read_text()
                        ),
                        "text_key": result["text"].get("cache_key"),
                        "pretraining_days": result["pretraining_days"],
                    }
                    if matching is None:
                        matching = identity
                    else:
                        assert identity == matching, "Unmatched within-seed inputs"
                    for model_name, model in result["models"].items():
                        stage = (
                            "supervised" if model_name == "supervised" else "finetune"
                        )
                        stage_history = model["history"][stage]
                        best = max(stage_history, key=lambda r: r["validation_auc"])
                        rows.append(
                            {
                                "seed": seed,
                                "model": model_name,
                                "run_id": run_id,
                                "lr": lr,
                                "budget_scale": scale,
                                "validation_auc": model["validation"]["roc_auc"],
                                "best_epoch": best["epoch"],
                                "max_epochs": len(stage_history),
                                "training_seconds": model["training_seconds"],
                            }
                        )
                        for stage_name, history in model["history"].items():
                            for row in history:
                                curves.append(
                                    {
                                        "seed": seed,
                                        "model": model_name,
                                        "run_id": run_id,
                                        "stage": stage_name,
                                        "epoch": row["epoch"],
                                        "loss": row["loss"],
                                        "validation_auc": row.get("validation_auc"),
                                    }
                                )
                    print(f"DONE {run_id} (validation only)", flush=True)
        selections = {
            f"{seed}/{model}": select_candidate(
                [r for r in rows if r["seed"] == seed and r["model"] == model]
            )
            for seed in args.seeds
            for model in ["supervised", "clsp"]
        }
        write_csv(args.output / "validation_grid.csv", rows)
        write_csv(args.output / "learning_curves.csv", curves)
        (args.output / "selection.json").write_text(json.dumps(selections, indent=2))
        print(
            "Selection locked; evaluating default and selected checkpoints", flush=True
        )
        tests = evaluate_selected(root, args.output, rows, args.seeds)
        write_csv(args.output / "selected_test.csv", tests)
        print("Study complete", flush=True)
    finally:
        if args.synthetic:
            shutil.rmtree(root)


if __name__ == "__main__":
    main()
