"""Supervised MIMIC-III evaluation for BiteNet (Peng et al., ICDM 2020).

Reference https://github.com/Xueping/BiteNet/blob/f9760e5/utils/evaluation.py
Run from the PyHealth checkout with a local MIMIC-III v1.4 directory.
See docs/api/tasks/pyhealth.tasks.bitenet_mimic3.rst for the protocol.
The final JSON line contains aggregate metrics for the full test partition.
"""

import argparse
import json
import sys

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve


def _paired_arrays(y_true, y_prob):
    """Validate a complete evaluation set before any aggregation."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_prob, dtype=float)
    if labels.shape != scores.shape or not labels.size:
        raise ValueError("Labels and predictions must have matching nonempty shapes")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Expected binary labels and finite predictions")
    return labels, scores


def readmission_pr_auc(y_true, y_prob) -> float:
    """Integrate precision over recall by trapezoids, as in metric_pred."""
    labels, scores = _paired_arrays(y_true, y_prob)
    if labels.ndim != 1 and not (labels.ndim == 2 and labels.shape[1] == 1):
        raise ValueError("Expected one readmission prediction per patient")
    if np.unique(labels).size != 2:
        raise ValueError("Readmission evaluation requires both classes")
    precision, recall, _ = precision_recall_curve(labels.ravel(), scores.ravel())
    return float(auc(recall, precision))


def diagnosis_precision_at_k(y_true, y_prob) -> dict[str, float]:
    """Return the paper's precision@k and population SD across patients.

    The authors call this recall_top. Each row is one patient's final visit.
    Ties retain category order, matching heapq.nlargest in BiteNet_mh_DX.py.
    """
    labels, scores = _paired_arrays(y_true, y_prob)
    if labels.ndim != 2:
        raise ValueError("Expected patient-by-category matrices")
    # Count hits as integers so float32 model labels yield double-precision ratios.
    labels = labels.astype(np.int64, copy=False)
    counts = labels.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("Each patient needs at least one true category")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :30]
    hits = np.take_along_axis(labels, order, axis=1).cumsum(axis=1)
    results = {}
    for k in (5, 10, 15, 20, 25, 30):
        values = hits[:, min(k, hits.shape[1]) - 1] / np.minimum(k, counts)
        results[f"precision@{k}"] = float(values.mean())
        results[f"precision@{k}_std"] = float(values.std())
    return results


def _prepare_data(args):
    """Freeze the cohort vocabulary before partitioning patients."""
    from pyhealth.datasets import MIMIC3Dataset, PatientSplit
    from pyhealth.tasks import (
        BiteNetConfig,
        BiteNetDiagnosisMIMIC3,
        BiteNetOriginalReadmissionMIMIC3,
        BiteNetPaperReadmissionMIMIC3,
    )

    tables = ["diagnoses_icd"]
    if args.procedures:
        tables.append("procedures_icd")
    data = MIMIC3Dataset(root=args.root, tables=tables, cache_dir=args.cache_dir)
    options = {
        "events": data.global_event_df,
        "include_procedures": args.procedures,
        "config": BiteNetConfig(visit_threshold=args.visit_threshold),
    }
    if args.task == "diagnosis":
        task = BiteNetDiagnosisMIMIC3(args.hierarchy, **options)
    elif args.task == "original":
        task = BiteNetOriginalReadmissionMIMIC3(**options)
    else:
        task = BiteNetPaperReadmissionMIMIC3(**options)
    train, valid, test = data.set_task(
        task, split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed)
    )
    parts = [train, valid, test]
    if any(len(part) == 0 for part in parts):
        raise ValueError("Need a nonempty training, validation and test partition")
    if len(set().union(*(part.patient_to_index for part in parts))) != sum(
        map(len, parts)
    ):
        raise ValueError("Expected one sample per unique patient across partitions")
    return task, train, valid, test


def main(argv=None):
    """Train for a fixed number of epochs and score the final model once."""
    from pyhealth.datasets import get_dataloader
    from pyhealth.models import BiteNet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", help="Local directory containing MIMIC-III .csv.gz tables"
    )
    parser.add_argument(
        "--task", choices=["diagnosis", "original", "paper"], required=True
    )
    parser.add_argument("--hierarchy", help="Local codes_2L.json for diagnosis")
    parser.add_argument("--procedures", action="store_true", help="Use Dx&Tx inputs")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visit-threshold", type=int, default=2)
    parser.add_argument("--cache-dir", help="Private directory for PyHealth caches")
    args = parser.parse_args(argv)
    diagnosis = args.task == "diagnosis"
    if diagnosis and not args.hierarchy:
        parser.error("diagnosis requires --hierarchy")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.visit_threshold < 2:
        parser.error("visit threshold must be at least two")
    torch.manual_seed(args.seed)
    task, train, valid, test = _prepare_data(args)
    model = BiteNet(
        train,
        embedding_dim=128,
        heads=4,
        num_layers=1,
        dropout=0.1,
        pos_encoding="sinusoidal",
        code_attention=True,
        feature_wise_pooling=True,
        reference_encoder=True,
        reference_embeddings=True,
    )
    optimizer = (torch.optim.RMSprop if diagnosis else torch.optim.Adam)(
        model.parameters(), lr=0.001
    )
    batches = get_dataloader(train, batch_size=32, shuffle=True)
    for epoch in range(args.epochs):
        model.train()
        for batch in batches:
            optimizer.zero_grad()
            loss = model(**batch)["loss"]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        print(f"Completed epoch {epoch + 1}/{args.epochs}", file=sys.stderr)

    model.eval()
    labels, scores = [], []
    with torch.no_grad():
        for batch in get_dataloader(test, batch_size=32, shuffle=False):
            result = model(**batch)
            labels.append(result["y_true"].cpu())
            scores.append(result["y_prob"].cpu())
    y, p = torch.cat(labels).numpy(), torch.cat(scores).numpy()
    if diagnosis:
        metrics = diagnosis_precision_at_k(y, p)
    elif np.unique(y).size == 2:
        metrics = {"pr_auc": readmission_pr_auc(y.flatten(), p.flatten())}
    else:
        metrics = {"pr_auc": None, "reason": "single class in test partition"}
    print(
        json.dumps(
            {
                "task": args.task,
                "device": str(model.device),
                "optimizer": type(optimizer).__name__,
                "interval_mode": model.pos_encoding,
                "retained_diagnoses": len(task.schema.diagnoses),
                "retained_procedures": len(task.schema.procedures or {}),
                "procedures": args.procedures,
                "seed": args.seed,
                "epochs": args.epochs,
                "visit_threshold": args.visit_threshold,
                "split_sizes": [len(train), len(valid), len(test)],
                "output_width": p.shape[-1] if diagnosis else 1,
                "metrics": metrics,
            }
        )
    )


if __name__ == "__main__":
    main()
