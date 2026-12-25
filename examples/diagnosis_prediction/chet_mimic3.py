"""CHET next-visit heart failure prediction on MIMIC-III or MIMIC-IV, end to end.

Contributor: Derek Jiu (GitHub: DerekJiu)

Paper: Chang Lu, Tian Han, Yue Ning. Context-aware Health Event Prediction via
Transition Functions on Dynamic Disease Graphs. AAAI 2022.
https://arxiv.org/abs/2112.05195

Pipeline:
    1. Build one sample per patient: the codes of all admissions but the last,
       and whether heart failure is recorded at the last one
       (``NextVisitHeartFailurePredictionMIMIC3`` / ``MIMIC4``).
    2. Split by patient 7:1:2. Vocabularies are fitted on the training part.
    3. Build CHET's disease co-occurrence graph from the training part only.
    4. Train CHET and keep the epoch with the lowest validation loss.
    5. Report F1 and AUROC on the test part, the paper's heart failure metrics.

Usage:
    # MIMIC-III demo shipped with PyHealth, a few seconds of training.
    python examples/diagnosis_prediction/chet_mimic3.py

    # Full data (credentialed) and the paper's 200 epochs; a GPU is recommended.
    python examples/diagnosis_prediction/chet_mimic3.py \\
        --root /path/to/mimic-iii/1.4 --epochs 200
    python examples/diagnosis_prediction/chet_mimic3.py \\
        --dataset mimic4 --root /path/to/mimic-iv/2.2 --epochs 200

Settings: code size 48, graph size 32, attention size 32, no dropout, batch
size 32 and hidden size 100 (MIMIC-III) or 150 (MIMIC-IV) follow the paper and
the authors' code. What differs:
    - Learning rate: the paper gives 1e-2, which the authors' code lowers to
      1e-3, 1e-4 and 1e-5 at epochs 2, 3 and 20. The Trainer has no schedule,
      so this script uses a constant 1e-3.
    - Split: 7:1:2 instead of fixed patient counts, and codes seen only in the
      validation or test part are unknown to the model. The authors choose the
      training patients so that they cover every code.
    - Graph: the authors drop rare code pairs (threshold 0.01), which PyHealth's
      graph keeps. Their code also counts the training patients' last
      admissions; this script, like the paper, uses only the input admissions.
    - Data: see the differences listed in the task's documentation.

Scores on the demo data do not reproduce the paper. The demos give 14 (MIMIC-III)
and 5 (MIMIC-IV) samples, so the test part holds three patients or one.
"""

import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import UndefinedMetricWarning

from pyhealth.datasets import (
    MIMIC3Dataset,
    MIMIC4EHRDataset,
    PatientSplit,
    get_dataloader,
)
from pyhealth.models import CHET, compute_cooccurrence_adj
from pyhealth.tasks import (
    NextVisitHeartFailurePredictionMIMIC3,
    NextVisitHeartFailurePredictionMIMIC4,
)
from pyhealth.trainer import Trainer

RESOURCES = Path(__file__).resolve().parents[2] / "test-resources" / "core"
DEMO_ROOTS = {"mimic3": RESOURCES / "mimic3demo", "mimic4": RESOURCES / "mimic4demo"}
PAPER_HIDDEN_DIMS = {"mimic3": 100, "mimic4": 150}


def load_splits(args: argparse.Namespace) -> tuple:
    """Builds the samples and returns the train, validation and test parts."""
    root = args.root or str(DEMO_ROOTS[args.dataset])
    if args.dataset == "mimic3":
        dataset_class, task = MIMIC3Dataset, NextVisitHeartFailurePredictionMIMIC3()
    else:
        dataset_class, task = MIMIC4EHRDataset, NextVisitHeartFailurePredictionMIMIC4()
    dataset = dataset_class(
        root=root, tables=["diagnoses_icd"], cache_dir=args.cache_dir
    )
    split = PatientSplit(ratios=(0.7, 0.1, 0.2), seed=args.seed)
    try:
        return dataset.set_task(task, num_workers=args.num_workers, split=split)
    except ValueError as error:
        if "unique labels" not in str(error):
            raise
        raise SystemExit(
            "The training part needs patients with and without heart failure. "
            "Try another --seed or more data."
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=("mimic3", "mimic4"), default="mimic3")
    parser.add_argument(
        "--root", default=None, help="Dataset root; the demo if not set."
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Where to keep processed data; the user cache if not set.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

    train, val, test = load_splits(args)
    print(f"Samples: train {len(train)}, validation {len(val)}, test {len(test)}")
    if not len(val) or not len(test):
        raise SystemExit("Not enough patients for a validation and a test part.")

    model = CHET(
        train,
        code_size=48,
        graph_size=32,
        hidden_dim=PAPER_HIDDEN_DIMS[args.dataset],
        attention_size=32,
        adj=compute_cooccurrence_adj(train, "conditions", self_loop=False),
        dropout=0.0,
    )
    trainer = Trainer(model, metrics=["f1", "roc_auc"], enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(train, args.batch_size, shuffle=True),
        val_dataloader=get_dataloader(val, args.batch_size),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="loss",
        monitor_criterion="min",
    )

    scores = trainer.evaluate(get_dataloader(test, args.batch_size))
    positives = sum(int(sample["heart_failure"]) for sample in test)
    print(f"\nTest: {len(test)} patients, {positives} with heart failure")
    print(f"F1 {scores['f1']:.4f}  AUROC {scores['roc_auc']:.4f}")
    if positives in (0, len(test)):
        print("All test patients have the same label, so AUROC is undefined (nan).")
    if args.root is None:
        print(
            "NOTE: this is the tiny demo. The scores only show that the pipeline "
            "runs; they are not comparable with the paper."
        )


if __name__ == "__main__":
    main()
