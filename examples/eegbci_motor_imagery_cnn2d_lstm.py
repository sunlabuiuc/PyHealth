"""
CNN2D-LSTM ablation example using the PyHealth EEGBCI dataset.

This example demonstrates the contributed CNN2DLSTM model and compares
one-layer and two-layer LSTM configurations while keeping all other
settings fixed.

The experiment uses a small public subset of the PhysioNet EEG Motor
Movement/Imagery dataset through PyHealth's EEGBCIDataset.

Purpose
-------
The selected paper uses a CNN2D + LSTM architecture for real-time EEG
classification. Our project ablation investigates whether reducing the
LSTM depth from two layers to one can reduce model complexity while
maintaining similar predictive performance.

This example is intentionally smaller than the full CHB-MIT reproduction
so that it can be run independently using a public PyHealth-supported
dataset.

Observed lightweight example results
------------------------------------
Using six EEGBCI subjects, three motor-imagery runs, and two
training epochs:

    2-layer LSTM:
        Accuracy: 0.4500
        Macro F1: 0.2994
        Parameters: 801,667

    1-layer LSTM:
        Accuracy: 0.4222
        Macro F1: 0.3118
        Parameters: 669,571

Reducing the LSTM depth from two layers to one reduced the
parameter count by 16.48%. In this short demonstration, the
one-layer model had slightly lower accuracy but slightly higher
macro F1, illustrating the tradeoff between model complexity
and predictive performance.

The full project reproduction uses CHB-MIT as the instructor-approved
substitute for TUSZ.
"""

import random

import numpy as np
import torch

from pyhealth.datasets import (
    EEGBCIDataset,
    PatientSplit,
    get_dataloader,
)
from pyhealth.models import CNN2DLSTM
from pyhealth.tasks.eegbci import EEGMotorImageryEEGBCI
from pyhealth.trainer import Trainer


SEED = 42
BATCH_SIZE = 32
EPOCHS = 2
HIDDEN_DIM = 128
DROPOUT = 0.1


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def train_and_evaluate(
    train_dataset,
    val_dataset,
    test_dataset,
    num_layers: int,
) -> dict:
    """Train and evaluate one CNN2DLSTM configuration."""

    train_loader = get_dataloader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = get_dataloader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = get_dataloader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = CNN2DLSTM(
        dataset=train_dataset,
        hidden_dim=HIDDEN_DIM,
        num_layers=num_layers,
        dropout=DROPOUT,
    )

    parameter_count = count_parameters(model)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    trainer = Trainer(
        model=model,
        metrics=[
            "accuracy",
            "f1_macro",
        ],
        device=device,
        enable_logging=False,
    )

    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=EPOCHS,
        monitor="f1_macro",
        monitor_criterion="max",
    )

    scores = trainer.evaluate(
        test_loader
    )

    return {
        "num_layers": num_layers,
        "parameters": parameter_count,
        "accuracy": scores["accuracy"],
        "f1_macro": scores["f1_macro"],
    }


def main() -> None:
    """Run the one-layer vs two-layer ablation."""

    set_seed(SEED)

    print("Loading EEGBCI dataset...")

    # Six subjects and three motor-imagery runs keep this
    # example reasonably small while retaining patient-level
    # train/validation/test separation.
    dataset = EEGBCIDataset(
        root="/tmp/pyhealth_eegbci",
        subjects=[1, 2, 3, 4, 5, 6],
        runs=[4, 8, 12],
        download=True,
    )

    task = EEGMotorImageryEEGBCI(
        window_size=2.0,
        resample_rate=200,
        bandpass_filter=(0.5, 45.0),
        channel_mode="compat16",
        normalization="95th_percentile",
        compute_stft=False,
    )

    # Patient-level split prevents EEG windows from the same
    # person appearing in both training and evaluation sets.
    train_dataset, val_dataset, test_dataset = dataset.set_task(
        task,
        split=PatientSplit(
            ratios=(0.67, 0.17, 0.16),
            seed=SEED,
        ),
    )

    print()
    print("Dataset sizes")
    print("-------------------------")
    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test:", len(test_dataset))

    print()
    print("Training 2-layer baseline...")
    baseline = train_and_evaluate(
        train_dataset,
        val_dataset,
        test_dataset,
        num_layers=2,
    )

    print()
    print("Training 1-layer ablation...")
    ablation = train_and_evaluate(
        train_dataset,
        val_dataset,
        test_dataset,
        num_layers=1,
    )

    reduction = (
        1
        - ablation["parameters"]
        / baseline["parameters"]
    ) * 100

    print()
    print("CNN2D-LSTM Ablation Results")
    print("=" * 60)

    print(
        f"{'Configuration':<18}"
        f"{'Parameters':>14}"
        f"{'Accuracy':>12}"
        f"{'F1 Macro':>12}"
    )

    print("-" * 60)

    print(
        f"{'2-layer LSTM':<18}"
        f"{baseline['parameters']:>14,}"
        f"{baseline['accuracy']:>12.4f}"
        f"{baseline['f1_macro']:>12.4f}"
    )

    print(
        f"{'1-layer LSTM':<18}"
        f"{ablation['parameters']:>14,}"
        f"{ablation['accuracy']:>12.4f}"
        f"{ablation['f1_macro']:>12.4f}"
    )

    print()
    print(
        "Parameter reduction:",
        f"{reduction:.2f}%",
    )

    print()
    print(
        "This lightweight experiment demonstrates the same "
        "LSTM-depth ablation used in the full reproduction."
    )


if __name__ == "__main__":
    main()
