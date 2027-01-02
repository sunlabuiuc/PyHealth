"""BEHRT next-visit diagnosis prediction on MIMIC, end to end.

Paper: Yikuan Li et al. BEHRT: Transformer for Electronic Health Records.
Scientific Reports 10, 7155 (2020).
https://www.nature.com/articles/s41598-020-62922-y

Pipeline:
    1. Build one sample per patient: the diagnosis codes of all admissions but
       the last, laid out as BEHRT's token sequence ``[CLS] visit 1 [SEP]
       visit 2 [SEP] ...`` with the patient's age and the visit segment of each
       token, and the codes of the last admission as the label
       (:class:`~pyhealth.tasks.BEHRTNextVisitDiagnosisMIMIC3` or ``MIMIC4``).
    2. Split by patient 7:1:2 (the paper tests on 20% of the patients).
    3. Train BEHRT and keep the epoch with the lowest validation loss.
    4. Report the paper's metrics on the test part: average precision score
       (APS) and AUROC, each computed per patient over the codes and then
       averaged over patients.

Usage:
    # MIMIC-III demo shipped with PyHealth, a minute or two on a CPU.
    python examples/diagnosis_prediction/behrt_mimic3.py

    # Full data (credentialed) and the paper's filter of five visits.
    python examples/diagnosis_prediction/behrt_mimic3.py \\
        --root /path/to/mimic-iii/1.4 --min-visits 5
    python examples/diagnosis_prediction/behrt_mimic3.py \\
        --dataset mimic4 --root /path/to/mimic-iv/2.2 --min-visits 5

What differs from the paper:
    - Data: the paper used UK primary-care records (CPRD) with ICD-10 codes
      grouped into Caliber disease codes; this uses MIMIC ICD-9 codes (see the
      tasks' documentation).
    - Cohort: the paper keeps patients with at least five visits and predicts a
      randomly chosen visit. This predicts the last admission, and keeps
      patients with ``--min-visits`` admissions (default 2, so that the demo
      has patients; use 5 on the full data).
    - Model size: 6 layers, 12 heads and a hidden size of 288, as in the paper.
      PyHealth's BEHRT has no separate intermediate size (the paper uses 512).
    - Pretraining: the paper pretrains with masked-code prediction before
      fine-tuning; this trains from scratch. (Masked-code pretraining is not in
      PyHealth yet.)
    - Optimization: the paper used BertAdam and does not give the learning
      rate or the number of epochs for this task. This uses Adam, ``--lr 1e-4``
      and 20 epochs; neither is tuned.
    - Tasks: only the next-visit task (T1). The 6-month and 12-month tasks
      depend on CPRD's visit dates.

The demo has too few patients for the scores to mean anything: they only show
that the pipeline runs, and they do not compare with the paper.
"""

import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from pyhealth.datasets import (
    MIMIC3Dataset,
    MIMIC4EHRDataset,
    PatientSplit,
    get_dataloader,
)
from pyhealth.models import BEHRT
from pyhealth.tasks import (
    BEHRTNextVisitDiagnosisMIMIC3,
    BEHRTNextVisitDiagnosisMIMIC4,
)
from pyhealth.trainer import Trainer

RESOURCES = Path(__file__).resolve().parents[2] / "test-resources" / "core"
DEMO_ROOTS = {"mimic3": RESOURCES / "mimic3demo", "mimic4": RESOURCES / "mimic4demo"}
TASKS = {
    "mimic3": BEHRTNextVisitDiagnosisMIMIC3,
    "mimic4": BEHRTNextVisitDiagnosisMIMIC4,
}


def per_patient_scores(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Average precision score and AUROC, per patient, then averaged.

    Patients whose true codes are all or none of the vocabulary have no
    defined score and are left out.

    Args:
        y_true: ``(patients, codes)`` 0/1 matrix of the codes of the next visit.
        y_prob: the predicted probabilities, same shape.

    Returns:
        The mean APS and the mean AUROC, ``nan`` if no patient counts.
    """
    aps, aucs = [], []
    for true, prob in zip(y_true, y_prob):
        if 0 < true.sum() < len(true):
            aps.append(average_precision_score(true, prob))
            aucs.append(roc_auc_score(true, prob))
    if not aps:
        return float("nan"), float("nan")
    return float(np.mean(aps)), float(np.mean(aucs))


def load_splits(args: argparse.Namespace) -> tuple:
    """Builds the samples and returns the train, validation and test parts."""
    root = args.root or str(DEMO_ROOTS[args.dataset])
    dataset_class = MIMIC3Dataset if args.dataset == "mimic3" else MIMIC4EHRDataset
    task = TASKS[args.dataset](min_visits=args.min_visits, max_tokens=args.max_seq_len)
    dataset = dataset_class(
        root=root,
        tables=["patients", "admissions", "diagnoses_icd"],
        cache_dir=args.cache_dir,
    )
    split = PatientSplit(ratios=(0.7, 0.1, 0.2), seed=args.seed)
    return dataset.set_task(task, num_workers=args.num_workers, split=split)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=tuple(TASKS), default="mimic3")
    parser.add_argument(
        "--root", default=None, help="Dataset root; the demo if not set."
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Where to keep processed data; the user cache if not set.",
    )
    parser.add_argument("--min-visits", type=int, default=2, help="Paper: 5.")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--embedding-dim", type=int, default=288, help="Paper: 288.")
    parser.add_argument("--heads", type=int, default=12, help="Paper: 12.")
    parser.add_argument("--layers", type=int, default=6, help="Paper: 6.")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    warnings.filterwarnings("ignore", category=UserWarning)

    train, val, test = load_splits(args)
    print(f"Samples: train {len(train)}, validation {len(val)}, test {len(test)}")
    if not (len(train) and len(val) and len(test)):
        raise SystemExit("Not enough patients for all three parts.")

    model = BEHRT(
        train,
        embedding_dim=args.embedding_dim,
        heads=args.heads,
        num_layers=args.layers,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
    )
    trainer = Trainer(model, enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(train, args.batch_size, shuffle=True),
        val_dataloader=get_dataloader(val, args.batch_size),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="loss",
        monitor_criterion="min",
    )

    y_true, y_prob, _ = trainer.inference(get_dataloader(test, args.batch_size))
    aps, auroc = per_patient_scores(y_true, y_prob)
    print(f"\nTest: {len(test)} patients")
    print(f"APS {aps:.4f}  AUROC {auroc:.4f}")
    if args.root is None:
        print(
            "NOTE: this is the tiny demo. The scores only show that the pipeline "
            "runs; they are not comparable with the paper."
        )


if __name__ == "__main__":
    main()
