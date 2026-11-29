"""Predict five-year mortality with the wearable-only GRU from MotionAge.

Run from an installed PyHealth checkout. See the accompanying Markdown for
synthetic data, local NHANES input, and the width and wear-coverage ablations.
This example predicts mortality risk, not biological age.

Reference: https://github.com/jackie-jiaqi-yin/MotionAge
"""

import argparse
import json
from collections.abc import Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import TypedDict, cast

import numpy.typing as npt
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from pyhealth.data import Event
from pyhealth.datasets import (
    NHANESDataset,
    SubjectSplit,
    get_dataloader,
    save_processors,
)
from pyhealth.models import MotionAgeRiskModel
from pyhealth.tasks import NHANES60MonthMortality
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

Fold = tuple[list[str], list[str], list[str]]
Scores = dict[str, int | float | None]
AblationComparison = dict[str, dict[str, Scores]]

_N_FOLDS = 5


class _SplitCounts(TypedDict):
    eligible_participants: int
    retained_participants: int
    retained_deaths: int
    windows: int


class _Args(argparse.Namespace):
    raw_dir: Path | None
    prepared_dir: Path | None
    synthetic: bool
    output_dir: Path
    device: str | None
    epochs: int
    batch_size: int
    seq_len: int | None
    workers: int
    seed: int
    folds: int
    ablate: bool

    @property
    def effective_seq_len(self) -> int:
        if self.seq_len is not None:
            return self.seq_len
        return 3 if self.synthetic else 1008


class ParticipantTrainer(Trainer):
    """Average window probabilities for participant-level validation and testing."""

    def predict_participants(self, loader: DataLoader) -> tuple[pd.DataFrame, float]:
        labels, probabilities, loss, ids = cast(
            tuple[npt.NDArray, npt.NDArray, float, list[str]],
            self.inference(loader, return_patient_ids=True),
        )
        return self.aggregate(ids, labels, probabilities), loss

    @staticmethod
    def aggregate(
        ids: Sequence[str], labels: npt.NDArray, probabilities: npt.NDArray
    ) -> pd.DataFrame:
        windows = pd.DataFrame(
            {
                "patient_id": ids,
                "mortality_60m": labels.reshape(-1),
                "probability": probabilities.reshape(-1),
            }
        )
        grouped = windows.groupby("patient_id")
        label_counts = cast(pd.Series, grouped["mortality_60m"].nunique())
        if label_counts.ne(1).any():
            raise ValueError("Inconsistent mortality labels across participant windows")

        return grouped.agg(
            mortality_60m=("mortality_60m", "first"),
            probability=("probability", "mean"),
            windows=("probability", "size"),
        )

    def evaluate(self, dataloader: DataLoader) -> dict[str, float]:
        participants, loss = self.predict_participants(dataloader)
        average_precision = average_precision_score(
            participants["mortality_60m"], participants["probability"]
        )
        return {
            "average_precision": float(average_precision),
            "loss": loss,
        }


class Experiment:
    def __init__(
        self,
        dataset: NHANESDataset,
        *,
        seq_len: int,
        seed: int,
        batch_size: int,
        device: str | None,
        epochs: int,
    ) -> None:
        self.dataset = dataset
        self.seq_len = seq_len
        self.seed = seed
        self.batch_size = batch_size
        self.device = device
        self.epochs = epochs

        labels: dict[str, int] = {}
        for patient in dataset.iter_patients():
            (event,) = cast(list[Event], patient.get_events("participants"))
            label = NHANES60MonthMortality.label(event)
            if label is not None:
                labels[patient.patient_id] = label
        self.labels = pd.Series(labels, dtype=int).sort_index()

    @staticmethod
    def splits(labels: pd.Series, seed: int) -> Iterator[Fold]:
        """Split participants before building or selecting any windows."""

        counts = labels.value_counts()
        if len(counts) != 2 or counts.min() < _N_FOLDS:
            raise ValueError(
                "Five-fold stratification needs at least five of each outcome"
            )

        splitter = StratifiedKFold(n_splits=_N_FOLDS, shuffle=True, random_state=seed)
        ids = [str(participant_id) for participant_id in labels.index]
        for train_val_idx, test_idx in splitter.split(ids, labels):
            train, validation = train_test_split(
                train_val_idx,
                test_size=0.25,
                stratify=labels.iloc[train_val_idx],
                random_state=seed,
            )
            yield (
                [ids[i] for i in train],
                [ids[i] for i in validation],
                [ids[i] for i in test_idx],
            )

    @staticmethod
    def score(predictions: pd.DataFrame) -> Scores:
        """Count participants, deaths, and windows, and score participant predictions.

        AUROC and average precision are reported only when both outcomes are present.
        """

        labels = predictions["mortality_60m"]
        scores: Scores = {
            "participants": len(labels),
            "deaths": int(labels.sum()),
            "windows": int(predictions["windows"].sum()),
            "auroc": None,
            "average_precision": None,
        }
        if labels.nunique() == 2:
            probability = predictions["probability"]
            scores["auroc"] = float(roc_auc_score(labels, probability))
            scores["average_precision"] = float(
                average_precision_score(labels, probability)
            )
        return scores

    @classmethod
    def compare(cls, predictions: dict[str, pd.DataFrame]) -> AblationComparison:
        """Score every variant on the exact same held-out participants."""

        cohorts = [frame.index for frame in predictions.values()]
        common = cohorts[0]
        for cohort in cohorts[1:]:
            common = common.intersection(cohort)

        return {
            name: {
                "retained": cls.score(frame),
                "shared": cls.score(frame.loc[common]),
            }
            for name, frame in predictions.items()
        }

    def run(
        self,
        fold_idx: int,
        participant_splits: Fold,
        output_dir: Path,
        *,
        width: int,
        coverage: float,
    ) -> pd.DataFrame:
        """Train one model variant on a fold and return predictions per test participant.

        Saves the checkpoint, fitted processors, split, predictions, and report to
        ``output_dir``.

        Raises:
            ``ValueError`` if any split lacks either outcome after wear filtering.
        """

        output_dir.mkdir(parents=True)

        task = NHANES60MonthMortality(
            seq_len=self.seq_len,
            window_coverage=coverage,
            normalize_intensity=True,
            pos_weight="balanced",
        )
        train, validation, test = self.dataset.set_task(
            task, split=SubjectSplit(participant_splits)
        )

        split_names = ("train", "validation", "test")
        counts_by_split: dict[str, _SplitCounts] = {}
        try:
            for name, ids, subset in zip(
                split_names, participant_splits, (train, validation, test)
            ):
                retained = list(subset.patient_to_index)
                deaths = int(self.labels.loc[retained].sum())
                counts_by_split[name] = {
                    "eligible_participants": len(ids),
                    "retained_participants": len(retained),
                    "retained_deaths": deaths,
                    "windows": len(subset),
                }
                if not 0 < deaths < len(retained):
                    raise ValueError(f"{name} needs both outcomes after wear filtering")

            seed = self.seed + fold_idx - 1
            set_seed(seed)

            model = MotionAgeRiskModel(train, hidden_size=width)
            trainer = ParticipantTrainer(
                model, device=self.device, enable_logging=False
            )
            train_loader = get_dataloader(
                train, batch_size=self.batch_size, shuffle=True, seed=seed
            )
            val_loader = get_dataloader(validation, batch_size=self.batch_size)
            test_loader = get_dataloader(test, batch_size=self.batch_size)
            trainer.train(
                train_loader,
                val_loader,
                epochs=self.epochs,
                optimizer_class=torch.optim.AdamW,
                optimizer_params={"lr": 1e-3},
                max_grad_norm=1.0,
                monitor="average_precision",
                patience=5,
            )
            predictions, _ = trainer.predict_participants(test_loader)
            trainer.save_ckpt(str(output_dir / "model.ckpt"))
            save_processors(train, str(output_dir / "processors"))
        finally:
            for subset in (train, validation, test):
                subset.close()

        predictions.to_csv(output_dir / "test_predictions.csv")
        splits = dict(zip(split_names, participant_splits, strict=True))
        (output_dir / "split.json").write_text(json.dumps(splits, indent=2) + "\n")

        report = {
            "fold": fold_idx,
            "seed": seed,
            "seq_len": task.seq_len,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "hidden_size": width,
            "window_coverage": coverage,
            "cohort": counts_by_split,
            "test_metrics": self.score(predictions),
        }
        (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return predictions

    @staticmethod
    def write_synthetic(root_dir: Path) -> None:
        """Fabricate activity and mortality files for a download-free smoke run."""

        cycle = root_dir / "2003-2004"
        cycle.mkdir(parents=True)
        (root_dir / "mortality").mkdir()

        participant_ids = range(100, 120)
        pd.DataFrame({"SEQN": participant_ids, "RIDAGEYR": 50, "RIAGENDR": 1}).to_csv(
            cycle / "DEMO_C.csv", index=False
        )

        mortality_rows: list[str] = []
        activity_rows: list[dict[str, int]] = []
        for participant_id in participant_ids:
            died = participant_id % 2 == 1
            follow_up_months = 30 if died else 100
            mortality_rows.append(
                f"{participant_id:06d}"
                + " " * 8
                + f"1{int(died)}"  # Eligible for linkage, then mortality status
                + " " * 26
                + f"{follow_up_months:3d}\n"
            )

            for minute in range(30):
                # Mark the last 10 minutes invalid for participants who survived
                invalid_reading = not died and minute >= 20
                activity_rows.append(
                    {
                        "SEQN": participant_id,
                        "PAXN": minute + 1,
                        "PAXDAY": 1,
                        "PAXHOUR": 0,
                        "PAXMINUT": minute,
                        "PAXINTEN": participant_id + minute,
                        "PAXSTAT": 2 if invalid_reading else 1,
                        "PAXCAL": 1,
                    }
                )

        mortality_path = (
            root_dir / "mortality" / "NHANES_2003_2004_MORT_2019_PUBLIC.dat"
        )
        mortality_path.write_text("".join(mortality_rows), encoding="ascii")
        pd.DataFrame(activity_rows).to_csv(cycle / "PAXRAW_C.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict five-year mortality from NHANES wearable activity data"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw-dir", type=Path, help="Directory with CDC survey files")
    group.add_argument(
        "--prepared-dir", type=Path, help="Directory with converted Parquet files"
    )
    group.add_argument(
        "--synthetic",
        action="store_true",
        help="Run with generated sample data without downloading",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for model checkpoints, predictions, and reports",
    )
    parser.add_argument(
        "--device", help="Torch device (default: CUDA if available, else CPU)"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--seq-len",
        type=int,
        help="Number of 5-minute intervals per activity window (default: 1008, or 3 with --synthetic)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of processes that prepare samples",
    )
    parser.add_argument("--seed", type=int, default=6742069)
    parser.add_argument(
        "--folds",
        type=int,
        choices=range(1, _N_FOLDS + 1),
        default=1,
        help="Number of test folds to run (default: 1)",
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="Compare two ablation changes: a smaller GRU and a stricter wear filtering",
    )

    args = parser.parse_args(namespace=_Args())
    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    if args.effective_seq_len < 1:
        parser.error("--seq-len must be a positive integer")
    if args.workers < 1:
        parser.error("--workers must be a positive integer")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True)

    if args.synthetic:
        raw = output_dir / "synthetic-raw"
        Experiment.write_synthetic(raw)
        root = NHANESDataset.prepare(
            raw, output_dir / "prepared", cycles=("2003-2004",)
        )
    elif args.raw_dir is not None:
        root = NHANESDataset.prepare(args.raw_dir, output_dir / "prepared")
    else:
        root = args.prepared_dir
        if root is None:
            parser.error("Specify one of --raw-dir, --prepared-dir, or --synthetic")

    dataset = NHANESDataset(
        root, cache_dir=output_dir / "cache", num_workers=args.workers
    )
    experiment = Experiment(
        dataset,
        seq_len=args.effective_seq_len,
        seed=args.seed,
        batch_size=args.batch_size,
        device=args.device,
        epochs=args.epochs,
    )

    variants = {"baseline": (64, 0.3)}
    if args.ablate:
        variants.update(narrow=(32, 0.3), strict_wear=(64, 0.5))

    fold_results: dict[str, AblationComparison] = {}
    splits = experiment.splits(experiment.labels, args.seed)
    for fold_idx, parts in enumerate(islice(splits, args.folds), start=1):
        predictions = {
            name: experiment.run(
                fold_idx,
                parts,
                output_dir / f"fold_{fold_idx}" / name,
                width=width,
                coverage=coverage,
            )
            for name, (width, coverage) in variants.items()
        }
        if args.ablate:
            fold_results[f"fold_{fold_idx}"] = experiment.compare(predictions)

    if args.ablate:
        comparison = json.dumps(fold_results, indent=2) + "\n"
        (output_dir / "ablation.json").write_text(comparison)
        print(comparison, end="")


if __name__ == "__main__":
    main()
