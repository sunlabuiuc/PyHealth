"""Paired lead-removal experiment for the ProtoECGNet rhythm branch.

Lawson Darrow (ldarrow2). Based on Sethi et al., "ProtoECGNet: Case-Based
Interpretable Deep Learning for Multi-Label ECG Classification with Contrastive
Learning" (MLHC 2025), https://proceedings.mlr.press/v298/sethi25a.html.

From a PyHealth checkout with the ptbxl extra installed, run::

    python examples/ptbxl_reduced_lead_rhythm_protoecgnet.py --synthetic
    python examples/ptbxl_reduced_lead_rhythm_protoecgnet.py --root /data/ptb-xl

Train on complete 100 Hz ECGs from folds 1–8, select the classifier head on
fold 9, and evaluate all masks on the same fold-10 recordings. Macro AUROC
averages labels with positives and negatives. Prototype agreement is the
fraction of recordings whose highest-similarity prototype matches the one
selected using all leads (first index breaks ties). Only the input changes.
The CPU defaults use a narrower ResNet1D-18, two prototypes per observed label,
and a short training schedule. Repeat with --no-contrastive to measure the
effect of the Jaccard-based loss under the same lead masks and training budget.

PTB-XL 1.0.3 results (CPU, seed 17, --train-fraction 0.1, all other defaults).
The 1,676 training ECGs yielded a training match for 28 of 32 prototypes.
Fold 9 contained 2,111 eligible ECGs and fold 10 contained 2,108. All 16
rhythm labels had positives and negatives on fold 10.

================  ========================  ========================
Input at test     AUROC (loss on / off)     Top-1 agreement (on/off)
================  ========================  ========================
All 12 leads      0.5615 / 0.5656           1.0000 / 1.0000
Six limb leads    0.6846 / 0.6519           0.0550 / 0.0996
Lead II           0.4772 / 0.4662           0.0119 / 0.0176
================  ========================  ========================

The limb-only mask increased AUROC in both runs, even though it frequently
changed the top prototype. Agreement measures the model's selected prototype
index, including the four prototypes without a projection match. Table 1 of
Sethi et al. reports full-lead rhythm AUROCs of 0.9064 / 0.8903. This smaller,
single-seed experiment did not reproduce that accuracy or the full-lead gain
from contrastive training. Masked inputs simulate lead loss on these recordings.
"""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from pyhealth.datasets import PTBXLDataset, get_dataloader
from pyhealth.datasets.splitter import split_by_strat_fold
from pyhealth.models import ProtoECGNet
from pyhealth.tasks import PTBXLReducedLeadRhythm


@torch.no_grad()
def evaluate(model, loader, tasks):
    """Score all conditions in a single pass, pairing each ECG with itself."""
    model.eval()
    targets = []
    scores = {name: [] for name in tasks}
    matches = dict.fromkeys(tasks, 0)
    for batch in loader:
        signal = batch["signal"].cpu().numpy()
        targets.append(batch["labels"].cpu().numpy())
        reference = model(signal=batch["signal"])
        reference_id = reference["similarity"].argmax(1)
        for name, task in tasks.items():
            output = reference
            if name != "all":
                output = model(signal=torch.from_numpy(task.mask_signal(signal)))
            scores[name].append(output["logit"].cpu().numpy())
            matches[name] += (
                (output["similarity"].argmax(1) == reference_id).sum().item()
            )
    y = np.concatenate(targets)
    eligible = (y.min(axis=0) < y.max(axis=0)).nonzero()[0]
    rows = {}
    for name in tasks:
        logits = np.concatenate(scores[name])
        per_label = {
            model.label_names[j]: float(roc_auc_score(y[:, j], logits[:, j]))
            for j in eligible
        }
        rows[name] = {
            "macro_auroc": float(np.mean(list(per_label.values())))
            if per_label
            else None,
            "per_label_auroc": per_label,
            "prototype_agreement": matches[name] / len(y),
        }
    return rows


def run(args, root):
    """Fit the full-lead model once and evaluate paired test conditions."""
    torch.manual_seed(args.seed)
    dataset = PTBXLDataset(root=str(root), sampling_rate=100)
    tasks = {
        name: PTBXLReducedLeadRhythm(dataset.scp_statements_path, name)
        for name in ("all", "limb", "II")
    }
    samples = dataset.set_task(tasks["all"], num_workers=1)
    train, val, test = split_by_strat_fold(samples, check_patient_disjoint=True)
    if args.train_fraction < 1:
        ids = sorted(train.patient_to_index)
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(
            ids, max(1, int(len(ids) * args.train_fraction)), replace=False
        )
        train = train.subset(
            sorted(i for pid in keep for i in train.patient_to_index[pid])
        )

    def loader(data, shuffle=False):
        return get_dataloader(data, batch_size=args.batch_size, shuffle=shuffle)

    ordered = loader(train)
    labels = torch.cat([batch["labels"] for batch in ordered])
    weights, cooccurrence = ProtoECGNet.compute_label_statistics(labels)
    model = ProtoECGNet(
        samples,
        base_width=8,
        proto_dim=32,
        prototypes_per_label=2,
        class_weights=weights,
        label_cooccurrence=cooccurrence,
        lam_cnrst=0.0 if args.no_contrastive else 300.0,
    ).to(args.device)
    best_loss = float("inf")
    best_head = None
    for stage in ("feature_extractor", "joint", "classifier"):
        if stage == "classifier":
            projection = model.project_prototypes(ordered)
            projected = sum(
                item is not None for group in projection.values() for item in group
            )
            total = sum(len(group) for group in projection.values())
        model.set_stage(stage)
        optimizer = torch.optim.Adam(
            (p for p in model.parameters() if p.requires_grad), lr=args.lr
        )
        for _ in range(args.epochs):
            model.train()
            for batch in loader(train, shuffle=True):
                optimizer.zero_grad()
                loss = model(**batch)["loss"]
                loss.backward()
                optimizer.step()
            if stage == "classifier":
                model.eval()
                with torch.no_grad():
                    losses = [
                        model(**b)["loss"].item() * len(b["labels"])
                        for b in loader(val)
                    ]
                val_loss = sum(losses) / len(val)
                if val_loss < best_loss:
                    best_head = copy.deepcopy(model.state_dict())
                    best_loss = val_loss
    if best_head is None:
        raise RuntimeError("No finite validation loss during classifier training")
    model.load_state_dict(best_head)
    return {
        "data": "synthetic" if args.synthetic else "PTB-XL",
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "epochs_per_stage": args.epochs,
        "contrastive_loss": not args.no_contrastive,
        "train_ecgs": len(train),
        "validation_ecgs": len(val),
        "test_ecgs": len(test),
        "projected_prototypes": projected,
        "total_prototypes": total,
        "test": evaluate(model, loader(test), tasks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--root", type=Path)
    data.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument(
        "--epochs", type=int, default=3, help="Epochs per training stage"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-contrastive", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Optional path for the JSON results"
    )
    args = parser.parse_args()
    if not 0 < args.train_fraction <= 1 or min(args.epochs, args.batch_size) < 1:
        parser.error("train fraction must be in (0, 1] and epochs/batch size positive")
    if args.synthetic:
        from ptbxl_label_group_classification_ecg_branch_resnet import (
            build_synthetic_ptbxl,
        )

        with TemporaryDirectory() as tmp:
            build_synthetic_ptbxl(tmp, seed=args.seed)
            results = run(args, tmp)
    else:
        results = run(args, args.root)
    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
