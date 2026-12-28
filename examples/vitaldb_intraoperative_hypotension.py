"""Intraoperative hypotension from VitalDB waveforms: samples and a baseline.

Contributor: Md Ahsan Karim.
Reference: Lee et al., "Deep learning models for the prediction of
intraoperative hypotension", British Journal of Anaesthesia 126(4):808-817
(2021), https://doi.org/10.1016/j.bja.2020.12.035.
Data: https://physionet.org/content/vitaldb/1.0.0/ (open access).

What it shows:
    VitalDBDataset -> IntraoperativeHypotensionPrediction -> samples, the class
    balance, and the score of the baseline every model has to beat: predicting
    hypotension from the current MAP alone. The task stores that reading as
    ``current_map`` and keeps it out of the model input for exactly this
    comparison.

How to run:
    Download vitaldb 1.0.0 from PhysioNet, then::

        python examples/vitaldb_intraoperative_hypotension.py \\
            --root /data/vitaldb/1.0.0 --dev

    ``--dev`` limits how many cases are read, which is the quick way to see the
    pipeline work. Reading the waveforms is the slow part, so raise
    ``--num-workers`` on a machine with cores to spare.

Notes:
    Reading recordings needs the optional dependency::

        pip install "pyhealth[vitaldb]"

    Cases without an arterial line produce no samples, so a small ``--dev`` run
    can return nothing. The split is by subject, because one case's windows
    overlap heavily and would otherwise leak across the split.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from pyhealth.datasets import VitalDBDataset, split_by_patient
from pyhealth.tasks import IntraoperativeHypotensionPrediction

logger = logging.getLogger(__name__)


def current_map_baseline(samples) -> tuple[float, float]:
    """Returns the best accuracy and the AUROC of thresholding the current MAP.

    A low MAP predicts an event, so the score is the negated reading. The
    threshold is chosen on these same samples, so the accuracy is the most this
    baseline could reach, not an honest estimate of it.
    """
    maps = np.array([float(s["current_map"]) for s in samples], dtype=float)
    labels = np.array([int(s["label"]) for s in samples], dtype=int)
    if labels.min() == labels.max():
        return float("nan"), float("nan")
    scores = -maps
    positives, negatives = int(labels.sum()), int(len(labels) - labels.sum())

    # Sweep the thresholds: predict 1 for the k highest scores. Only a k that
    # falls between two different scores is reachable, since a threshold cannot
    # split readings that are equal.
    order = np.argsort(-scores, kind="stable")
    ordered = labels[order]
    true_positive = np.concatenate([[0], np.cumsum(ordered)])
    false_positive = np.concatenate([[0], np.cumsum(1 - ordered)])
    correct = true_positive + (negatives - false_positive)
    reachable = np.concatenate(
        [[0], np.flatnonzero(np.diff(scores[order])) + 1, [len(labels)]]
    )
    accuracy = correct[reachable].max() / len(labels)

    # AUROC as the rank statistic, with ties sharing their average rank.
    ranks = np.empty(len(scores), dtype=float)
    ascending = np.argsort(scores, kind="stable")
    ranks[ascending] = np.arange(1, len(scores) + 1)
    sorted_scores = scores[ascending]
    edges = np.flatnonzero(np.diff(sorted_scores)) + 1
    for group in np.split(ascending, edges):
        ranks[group] = ranks[group].mean()
    auroc = (ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (
        positives * negatives
    )
    return float(accuracy), float(auroc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="vitaldb 1.0.0 directory")
    parser.add_argument("--horizon", type=float, default=300.0)
    parser.add_argument("--stride", type=float, default=60.0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--dev", action="store_true", help="read only a few cases")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dataset = VitalDBDataset(root=args.root, num_workers=args.num_workers, dev=args.dev)
    task = IntraoperativeHypotensionPrediction(horizon=args.horizon, stride=args.stride)
    samples = dataset.set_task(task)
    if len(samples) == 0:
        print("No samples. With --dev, try more cases: not every case has a MAP.")
        return

    labels = np.array([int(s["label"]) for s in samples])
    cases = {s["case_id"] for s in samples}
    patients = {s["patient_id"] for s in samples}
    print(f"{len(samples)} windows from {len(cases)} cases, {len(patients)} subjects")
    print(f"hypotension within {args.horizon:.0f}s: {labels.mean():.1%} of windows")
    print(f"signal shape: {tuple(samples[0]['signal'].shape)}")

    accuracy, auroc = current_map_baseline(samples)
    print(f"current-MAP baseline: best accuracy {accuracy:.3f}, AUROC {auroc:.3f}")
    print(f"always predicting 0:   accuracy {1 - labels.mean():.3f}")

    train, val, test = split_by_patient(samples, [0.8, 0.1, 0.1])
    print(f"split by subject: {len(train)} / {len(val)} / {len(test)} windows")


if __name__ == "__main__":
    main()
