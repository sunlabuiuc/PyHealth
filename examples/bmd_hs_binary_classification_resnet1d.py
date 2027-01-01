"""PCGClassifier for BMD-HS binary heart sound classification.

Paper:
    Nonaka et al. "Boosting Phonocardiogram Classification
    Performance with Function Generated Data."

    https://proceedings.mlr.press/v297/nonaka26a.html

Authors:
    Franko Hysaj (fhysaj2@illinois.edu)
    Tejaswi Sapkota (sapkota3@illinois.edu)
    Michael Moser (mjmoser2@illinois.edu)

Usage:
    python examples/bmd_hs_binary_classification_resnet1d.py --smoke

    python examples/bmd_hs_binary_classification_resnet1d.py \\
        --root /path/to/BMD-HS-Dataset --device cuda:0

The smoke example checks software integration only.
The real example evaluates validation data, not held-out test data.
The full research experiments use separately frozen patient split plans.
"""

import argparse
import json
import random

import numpy as np
import torch
from synpcg.classifier import PCGClassifier

from pyhealth.datasets import (
    BMDHSDataset,
    SubjectSplit,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.tasks import BMDHSBinaryClassification
from pyhealth.trainer import Trainer

METRICS = ["roc_auc", "pr_auc", "f1"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def smoke_datasets():
    """Create small artificial waveforms for a software demonstration."""
    generator = torch.Generator().manual_seed(0)
    datasets = []

    for partition in range(2):
        samples = []

        for index in range(8):
            label = index % 2
            signal = torch.randn(1, 128, generator=generator)

            samples.append(
                {
                    "patient_id": f"{partition}_{index}",
                    "signal": signal.tolist(),
                    "label": label,
                }
            )

        processors = {}

        if datasets:
            processors = {
                "input_processors": datasets[0].input_processors,
                "output_processors": datasets[0].output_processors,
            }

        datasets.append(
            create_sample_dataset(
                samples,
                {"signal": "tensor"},
                {"label": "binary"},
                **processors,
            )
        )

    return datasets


def real_datasets(root, split_plan, seed, cache_dir=None):
    """Load explicit patient partitions and fit processors on training."""
    with open(split_plan, encoding="utf-8") as file:
        plan = json.load(file)

    run = plan["runs"][seed]

    subjects = tuple(run[name] for name in ("train", "validation", "test"))

    groups = [set(map(str, group)) for group in subjects]

    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Patient overlap in supplied split plan")

    dataset = BMDHSDataset(
        root=root,
        cache_dir=cache_dir,
    )

    train, validation, test = dataset.set_task(
        BMDHSBinaryClassification(
            disease="AS",
            other_disease_policy="exclude",
        ),
        split=SubjectSplit(subjects=subjects),
    )

    for partition, expected in zip((train, validation, test), groups):
        actual = set(map(str, partition.patient_to_index))

        if actual != expected:
            raise ValueError("Patient assignments differ from plan")

    return train, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--root")

    parser.add_argument("--split-plan")
    parser.add_argument(
        "--cache-dir",
        help="Directory for processed dataset caches",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=5)

    args = parser.parse_args()

    if not 0 <= args.seed < 5:
        parser.error("--seed must be between 0 and 4")

    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error("Epochs, batch size and patience must be positive")

    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be positive and finite")

    seed_all(args.seed)

    if args.smoke:
        torch.set_num_threads(1)
        train, validation = smoke_datasets()

        model = PCGClassifier(
            train,
            layers=(1, 1),
            base_width=4,
        )

        epochs = 1
        batch_size = 4

    else:
        if not args.split_plan:
            parser.error("--root also requires --split-plan")

        train, validation = real_datasets(
            args.root, args.split_plan, args.seed, args.cache_dir
        )

        model = PCGClassifier(
            train,
            layers=(2, 2, 2, 2),
            base_width=64,
            normalize=True,
        )

        epochs = args.epochs
        batch_size = args.batch_size

    train_loader = get_dataloader(
        train,
        batch_size=batch_size,
        shuffle=True,
        seed=args.seed,
    )

    validation_loader = get_dataloader(
        validation,
        batch_size=batch_size,
        shuffle=False,
    )

    trainer = Trainer(
        model=model,
        device=args.device,
        metrics=METRICS,
        enable_logging=False,
    )

    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=validation_loader,
        epochs=epochs,
        optimizer_params={"lr": args.lr},
        monitor="roc_auc",
        patience=args.patience,
    )

    scores = trainer.evaluate(validation_loader)

    print("\n=== VALIDATION RESULTS ===")

    for metric in METRICS:
        print(f"{metric}: {scores[metric]:.6f}")

    if args.smoke:
        print("Smoke demonstration completed successfully.")


if __name__ == "__main__":
    main()
