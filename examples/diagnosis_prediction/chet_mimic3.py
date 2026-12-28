"""CHET next-visit heart failure or diagnosis prediction on MIMIC, end to end.

Contributor: Derek Jiu (GitHub: DerekJiu)

Paper: Chang Lu, Tian Han, Yue Ning. Context-aware Health Event Prediction via
Transition Functions on Dynamic Disease Graphs. AAAI 2022.
https://arxiv.org/abs/2112.05195

Pipeline:
    1. Build one sample per patient: the codes of all admissions but the last,
       and from the last one either whether heart failure is recorded (default)
       or all its codes (``--task diagnosis``).
    2. Split by patient 7:1:2. The input codes are those of the training part.
    3. Build CHET's disease co-occurrence graph from the training part only.
    4. Train CHET and keep the epoch with the lowest validation loss.
    5. Report the paper's metrics on the test part: F1 and AUROC for heart
       failure, weighted F1 and recall@10 and @20 for diagnoses.

Usage:
    # MIMIC-III demo shipped with PyHealth, a few seconds of training.
    python examples/diagnosis_prediction/chet_mimic3.py
    python examples/diagnosis_prediction/chet_mimic3.py --task diagnosis

    # Full data (credentialed) and the paper's 200 epochs; a GPU is recommended.
    python examples/diagnosis_prediction/chet_mimic3.py \\
        --root /path/to/mimic-iii/1.4 --epochs 200
    python examples/diagnosis_prediction/chet_mimic3.py \\
        --dataset mimic4 --root /path/to/mimic-iv/2.2 --epochs 200

Settings: code size 48, graph size 32, attention size 32, batch size 32, and the
hidden sizes and dropout in ``RUNS`` follow the paper and the authors' code. What
differs:
    - Learning rate: the paper gives 1e-2, which the authors' code lowers to
      1e-3, 1e-4 and 1e-5 at epochs 2, 3 and 20 (diagnoses: to 1e-3 and 1e-5 at
      epochs 20 and 30). The Trainer has no schedule, so this script uses a
      constant 1e-3.
    - Training: 20 epochs unless ``--epochs`` is set, and one run. The paper
      trains for 200 epochs and averages five runs.
    - Split: 7:1:2 instead of fixed patient counts. Codes seen only in the
      validation or test part are unknown as inputs; as targets of the diagnosis
      task they are scored but cannot be learned. The authors choose the
      training patients so that they cover every code.
    - Graph: the authors drop rare code pairs (threshold 0.01), which PyHealth's
      graph keeps. Their code also counts the training patients' last
      admissions; this script, like the paper, uses only the input admissions.
    - Data: see the differences listed in the heart failure task's documentation.
      The diagnosis task for MIMIC-IV uses only the ICD-9 codes.

Scores on the demo data do not reproduce the paper. The demos give 14 (MIMIC-III)
and 5 (MIMIC-IV) heart failure samples, so the test part holds three patients or
one. The MIMIC-IV demo has one diagnosis sample, too few for ``--task diagnosis``.
"""

import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import f1_score

from pyhealth.datasets import (
    MIMIC3Dataset,
    MIMIC4EHRDataset,
    PatientSplit,
    get_dataloader,
)
from pyhealth.models import CHET, compute_cooccurrence_adj
from pyhealth.tasks import (
    NextVisitDiagnosisPredictionMIMIC3,
    NextVisitDiagnosisPredictionMIMIC4,
    NextVisitHeartFailurePredictionMIMIC3,
    NextVisitHeartFailurePredictionMIMIC4,
)
from pyhealth.trainer import Trainer

RESOURCES = Path(__file__).resolve().parents[2] / "test-resources" / "core"
DEMO_ROOTS = {"mimic3": RESOURCES / "mimic3demo", "mimic4": RESOURCES / "mimic4demo"}
# (task, dataset) -> task class, hidden size, dropout.
RUNS = {
    ("heart_failure", "mimic3"): (NextVisitHeartFailurePredictionMIMIC3, 100, 0.0),
    ("heart_failure", "mimic4"): (NextVisitHeartFailurePredictionMIMIC4, 150, 0.0),
    ("diagnosis", "mimic3"): (NextVisitDiagnosisPredictionMIMIC3, 256, 0.45),
    ("diagnosis", "mimic4"): (NextVisitDiagnosisPredictionMIMIC4, 350, 0.45),
}
METRICS = {
    "heart_failure": ["f1", "roc_auc"],
    "diagnosis": ["recall@10", "recall@20"],
}


def weighted_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Weighted F1 as in the authors' code.

    A patient with n true codes gets the n highest-scored codes as prediction,
    so no probability threshold is needed.
    """
    y_pred = np.zeros_like(y_true)
    for i, ranking in enumerate((-y_prob).argsort(axis=1)):
        n = int(y_true[i].sum())
        y_pred[i, ranking[:n]] = 1
    return f1_score(y_true, y_pred, average="weighted", zero_division=0)


def load_splits(args: argparse.Namespace) -> tuple:
    """Builds the samples and returns the train, validation and test parts."""
    root = args.root or str(DEMO_ROOTS[args.dataset])
    dataset_class = MIMIC3Dataset if args.dataset == "mimic3" else MIMIC4EHRDataset
    task = RUNS[args.task, args.dataset][0]()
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
    parser.add_argument("--task", choices=tuple(METRICS), default="heart_failure")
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
    # If a part has only one label, AUROC is nan with this warning, not an error
    # (scikit-learn 1.6 and later, which PyHealth requires).
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

    train, val, test = load_splits(args)
    print(f"Samples: train {len(train)}, validation {len(val)}, test {len(test)}")
    if not (len(train) and len(val) and len(test)):
        raise SystemExit("Not enough patients for all three parts.")

    _, hidden_dim, dropout = RUNS[args.task, args.dataset]
    model = CHET(
        train,
        code_size=48,
        graph_size=32,
        hidden_dim=hidden_dim,
        attention_size=32,
        adj=compute_cooccurrence_adj(train, "conditions", self_loop=False),
        dropout=dropout,
    )
    trainer = Trainer(model, metrics=METRICS[args.task], enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(train, args.batch_size, shuffle=True),
        val_dataloader=get_dataloader(val, args.batch_size),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="loss",
        monitor_criterion="min",
    )

    test_loader = get_dataloader(test, args.batch_size)
    scores = trainer.evaluate(test_loader)
    print(f"\nTest: {len(test)} patients")
    if args.task == "heart_failure":
        positives = sum(int(sample["heart_failure"]) for sample in test)
        print(f"With heart failure: {positives}")
        print(f"F1 {scores['f1']:.4f}  AUROC {scores['roc_auc']:.4f}")
        if positives in (0, len(test)):
            print("All test patients have the same label: AUROC is undefined (nan).")
    else:
        y_true, y_prob, _ = trainer.inference(test_loader)
        print(
            f"Weighted F1 {weighted_f1(y_true, y_prob):.4f}  "
            f"recall@10 {scores['recall@10']:.4f}  recall@20 {scores['recall@20']:.4f}"
        )
    if args.root is None:
        print(
            "NOTE: this is the tiny demo. The scores only show that the pipeline "
            "runs; they are not comparable with the paper."
        )


if __name__ == "__main__":
    main()
