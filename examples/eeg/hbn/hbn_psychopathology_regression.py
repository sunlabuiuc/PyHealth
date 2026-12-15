"""Regress a psychopathology factor from resting-state EEG on HBN-EEG.

Author: Axel Coiffard-Donaty
Paper: S. Y. Shirazi et al. "HBN-EEG: The FAIR implementation of the
    Healthy Brain Network (HBN) electroencephalography dataset". bioRxiv,
    2024. https://doi.org/10.1101/2024.10.03.615261
Description: ``HBNEEGDataset`` and ``HBNPsychopathologyRegression`` cut the
    resting-state recordings of the chosen releases into 2 second windows of
    129 channels at 100 Hz, each labelled with the participant's factor
    (the p-factor by default). For each seed, participants are split 60/20/20
    with ``PatientSplit``, so no participant is in two parts. ``EEGNet``
    (sampling rate 100 Hz) is trained with the mean squared error, the epoch
    with the lowest validation loss is kept, and the test set is scored at
    that epoch.

    Scores are reported per participant, from the mean of the predictions
    over their windows, and per window. Each line gives the root mean square
    error (RMSE), the RMSE divided by the standard deviation of the true
    values (nRMSE, the metric of the EEG Foundation Challenge 2025), the
    mean absolute error and Pearson's correlation. The constant predictor,
    the mean factor of the training participants, is scored on the same test
    participants: a model is useful only if it does better.

    This is a usage example, not a benchmark: a mini release has 20
    participants, so a test part holds 4 of them per release, and the
    spread over seeds says more than any single score.

Data: the mini releases of the EEG Foundation Challenge 2025 (CC-BY-SA 4.0),
    fetched from the public bucket with ``--download``; the resting state is
    about 285 MB per release.

Usage:
    python examples/eeg/hbn/hbn_psychopathology_regression.py \\
        --root /data/hbn --download --releases R1 R2 R3 R4 R5 --seeds 0 1 2
"""

from __future__ import annotations

import argparse

import numpy as np

from pyhealth.datasets import HBNEEGDataset, PatientSplit, get_dataloader
from pyhealth.models import EEGNet
from pyhealth.tasks import HBNPsychopathologyRegression
from pyhealth.trainer import Trainer

SPLIT_RATIOS = (0.6, 0.2, 0.2)  # train / validation / test, by participant
SAMPLING_RATE = 100  # Hz, the rate of the 100 Hz releases
WINDOW_SEC = 2.0
BATCH_SIZE = 64
LEARNING_RATE = 1e-3


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="Folder of release folders.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--releases", nargs="+", default=["R1"])
    parser.add_argument(
        "--target",
        default="p_factor",
        choices=("p_factor", "attention", "internalizing", "externalizing"),
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=60,
        help="Windows kept per recording (the first ones). Default: 60 (2 min).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default=None, help="Default: cuda if available.")
    return parser.parse_args()


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, nRMSE, MAE and Pearson's r.

    Args:
        y_true: True values.
        y_pred: Predictions.

    Returns:
        The four scores; ``r`` is NaN when the predictions are constant.
    """
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r = (
        float(np.corrcoef(y_true, y_pred)[0, 1])
        if np.std(y_pred) > 0 and np.std(y_true) > 0
        else float("nan")
    )
    return {
        "rmse": rmse,
        "nrmse": rmse / float(np.std(y_true)),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "r": r,
    }


def per_participant(patient_ids, values) -> dict[str, float]:
    """Average ``values`` over the windows of each participant."""
    grouped: dict[str, list[float]] = {}
    for pid, value in zip(patient_ids, values):
        grouped.setdefault(pid, []).append(float(value))
    return {pid: float(np.mean(v)) for pid, v in grouped.items()}


def main() -> None:
    """Train and score EEGNet and the constant predictor over the seeds."""
    import torch  # after pyhealth, as in the other EEG examples

    args = parse_args()
    dataset = HBNEEGDataset(
        root=args.root, download=args.download, releases=tuple(args.releases)
    )
    task = HBNPsychopathologyRegression(
        target=args.target,
        window_sec=WINDOW_SEC,
        max_windows_per_recording=args.max_windows,
    )
    rows = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        train, val, test = dataset.set_task(
            task, split=PatientSplit(ratios=SPLIT_RATIOS, seed=seed)
        )
        model = EEGNet(dataset=train, sampling_rate=SAMPLING_RATE)
        trainer = Trainer(model=model, device=args.device)
        trainer.train(
            train_dataloader=get_dataloader(
                train, batch_size=BATCH_SIZE, shuffle=True, seed=seed
            ),
            val_dataloader=get_dataloader(val, batch_size=BATCH_SIZE),
            epochs=args.epochs,
            optimizer_params={"lr": LEARNING_RATE},
            monitor="loss",
            monitor_criterion="min",
        )
        y_true, y_pred, _, pids = trainer.inference(
            get_dataloader(test, batch_size=BATCH_SIZE), return_patient_ids=True
        )
        y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
        truth = per_participant(pids, y_true)
        predicted = per_participant(pids, y_pred)
        order = sorted(truth)
        t = np.array([truth[p] for p in order])
        p = np.array([predicted[p] for p in order])

        train_truth = per_participant(
            [s["patient_id"] for s in train], [float(s["score"]) for s in train]
        )
        constant = float(np.mean(list(train_truth.values())))
        result = {
            "seed": seed,
            "n_train": len(train_truth),
            "n_test": len(order),
            "model": scores(t, p),
            "constant": scores(t, np.full_like(t, constant)),
            "model_windows": scores(y_true, y_pred),
        }
        print(f"seed {seed}: {result}")
        rows.append(result)

    print(f"\n{args.target}, releases {args.releases}, test participants:")
    for name in ("model", "constant", "model_windows"):
        for metric in ("rmse", "nrmse", "mae", "r"):
            values = np.array([row[name][metric] for row in rows])
            std = np.nanstd(values, ddof=1) if len(values) > 1 else 0.0
            print(f"  {name:14s} {metric:6s} {np.nanmean(values):7.3f} +- {std:.3f}")


if __name__ == "__main__":
    main()
