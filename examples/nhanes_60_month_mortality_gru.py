"""Estimate MotionAge from NHANES with a wear-aware GRU.

From an installed PyHealth checkout, run a download-free smoke test with:

    python examples/nhanes_60_month_mortality_gru.py --synthetic --device cpu --epochs 1 --output-dir ./motion-age-smoke

Use ``--raw-dir`` for local CDC source files or ``--prepared-dir`` for an
existing conversion. The default, ``--features wearable``, uses activity data
only. Use ``--features age`` to add age or ``--features routine`` to add age,
sex, income, BMI, waist circumference, and blood pressure. For routine mode,
provide the BMX and BPX files for each raw survey cycle or use data prepared
with ``NHANESDataset.prepare(..., include_exams=True)``. Add ``--ablate`` to
compare GRU widths and minimum wear coverage within the selected feature mode.

Paper: https://openreview.net/pdf?id=xGw1o9acWa
Reference code: https://github.com/jackie-jiaqi-yin/MotionAge
"""

import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import time
from itertools import islice
from pathlib import Path
from typing import Literal, TypedDict, cast

import numpy as np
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
from pyhealth.datasets.nhanes import (
    ALIVE_AT_FOLLOW_UP,
    DECEASED,
    FEMALE,
    INVALID_READING,
    MALE,
    VALID_READING,
    ActivityMinute,
)
from pyhealth.models import MotionAgeRiskModel
from pyhealth.tasks import NHANES60MonthMortality
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

FeatureMode = Literal["wearable", "age", "routine"]
Fold = tuple[list[str], list[str], list[str]]
Scores = dict[str, int | float | None]
AblationComparison = dict[str, dict[str, Scores]]

_N_FOLDS = 5
_NHANES_SEX_CODES = (MALE, FEMALE)
_RISK_EPSILON = 1e-4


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
    features: FeatureMode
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

        return cast(
            pd.DataFrame,
            grouped.agg(
                mortality_60m=("mortality_60m", "first"),
                probability=("probability", "mean"),
                windows=("probability", "size"),
            ),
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


class _AgeBin(TypedDict):
    age: int
    median_probability: float
    participants: int


@dataclass(frozen=True)
class _AgeFit:
    status: Literal["ok", "insufficient_age_bins", "nonpositive_slope"]
    bins: list[_AgeBin]
    intercept: float | None = None
    slope: float | None = None


@dataclass(frozen=True)
class MotionAgeMapping:
    """Fit the paper's risk-to-age mapping on training participants only."""

    fits: dict[int, _AgeFit]

    @staticmethod
    def _logit(probability: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        clipped = np.clip(probability, _RISK_EPSILON, 1 - _RISK_EPSILON)
        return np.log(clipped / (1 - clipped))

    @classmethod
    def fit(cls, training: pd.DataFrame) -> "MotionAgeMapping":
        """Fit count-weighted logit (median risk) against age bins within each sex."""

        if not training.index.is_unique:
            raise ValueError(
                "MotionAge mapping requires one row per training participant"
            )

        fits: dict[int, _AgeFit] = {}
        for sex in _NHANES_SEX_CODES:
            rows = training.loc[training["sex"].eq(sex), ["age", "probability"]]
            rows = rows.loc[np.isfinite(rows).all(axis=1)]
            by_age = rows.groupby(rows["age"].round())["probability"].agg(
                ["median", "size"]
            )
            bins: list[_AgeBin] = [
                {
                    "age": int(age),
                    "median_probability": float(risk),
                    "participants": int(n),
                }
                for age, risk, n in by_age.itertuples()
            ]
            if len(bins) < 2:
                fits[sex] = _AgeFit("insufficient_age_bins", bins)
                continue

            age = by_age.index.to_numpy(dtype=float)
            logits = cls._logit(by_age["median"].to_numpy(dtype=float))
            weights = by_age["size"].to_numpy(dtype=float)

            age_mean = np.average(age, weights=weights)
            logit_mean = np.average(logits, weights=weights)
            centered_age = age - age_mean

            slope = float(
                np.dot(weights * centered_age, logits - logit_mean)
                / np.dot(weights * centered_age, centered_age)
            )
            if slope <= 0:
                fits[sex] = _AgeFit("nonpositive_slope", bins, slope=slope)
                continue

            fits[sex] = _AgeFit("ok", bins, float(logit_mean - slope * age_mean), slope)
        return cls(fits)

    def transform(self, participants: pd.DataFrame) -> pd.DataFrame:
        """Add age estimates and flag participants without a usable training fit."""

        result = participants.assign(
            motion_age=np.nan, age_acceleration=np.nan, mapping_status="unknown_sex"
        )

        for sex, fit in self.fits.items():
            matches_sex = result["sex"].eq(sex)
            result.loc[matches_sex, "mapping_status"] = fit.status
            if fit.intercept is None or fit.slope is None:
                continue

            valid = matches_sex & np.isfinite(result["probability"])
            result.loc[matches_sex & ~valid, "mapping_status"] = "invalid_probability"
            risk = result.loc[valid, "probability"].to_numpy(dtype=float)
            result.loc[valid, "motion_age"] = (
                self._logit(risk) - fit.intercept
            ) / fit.slope

        result["age_acceleration"] = result["motion_age"] - result["age"]
        return result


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
        demographics: dict[str, tuple[int, int | None]] = {}
        for patient in dataset.iter_patients():
            (event,) = cast(list[Event], patient.get_events("participants"))
            label = NHANES60MonthMortality.label(event)
            if label is not None:
                labels[patient.patient_id] = label
                demographics[patient.patient_id] = (event.ridageyr, event.riagendr)
        self.labels = pd.Series(labels, dtype=int).sort_index()
        self.demographics = pd.DataFrame.from_dict(
            demographics, orient="index", columns=pd.Index(["age", "sex"])
        )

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
        features: FeatureMode,
        width: int,
        coverage: float,
    ) -> pd.DataFrame:
        """Train one model variant on a fold and return predictions per test participant.

        Saves the checkpoint, fitted processors, split, fitted risk-to-age mapping,
        train and test predictions, and report to ``output_dir``.

        Raises:
            ``ValueError`` if any split lacks either outcome after wear filtering.
        """

        output_dir.mkdir(parents=True)

        task = NHANES60MonthMortality(
            features=features,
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
        trainer = ParticipantTrainer(model, device=self.device, enable_logging=False)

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

        train_predictions, _ = trainer.predict_participants(
            get_dataloader(train, batch_size=self.batch_size)
        )
        train_predictions = train_predictions.join(
            self.demographics, validate="one_to_one"
        )
        mapping = MotionAgeMapping.fit(train_predictions)

        predictions, _ = trainer.predict_participants(test_loader)
        predictions = mapping.transform(
            predictions.join(self.demographics, validate="one_to_one")
        )

        trainer.save_ckpt(str(output_dir / "model.ckpt"))
        save_processors(train, str(output_dir / "processors"))

        mapping.transform(train_predictions).to_csv(
            output_dir / "train_predictions.csv"
        )
        predictions.to_csv(output_dir / "test_predictions.csv")
        (output_dir / "age_mapping.json").write_text(
            json.dumps(
                {sex: asdict(fit) for sex, fit in mapping.fits.items()}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
        splits = dict(zip(split_names, participant_splits, strict=True))
        (output_dir / "split.json").write_text(json.dumps(splits, indent=2) + "\n")

        report = {
            "fold": fold_idx,
            "features": features,
            "seed": seed,
            "seq_len": task.seq_len,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "hidden_size": width,
            "window_coverage": coverage,
            "cohort": counts_by_split,
            "test_metrics": self.score(predictions),
            "test_age_mapping_status": predictions["mapping_status"]
            .value_counts()
            .to_dict(),
        }
        (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return predictions

    @staticmethod
    def write_synthetic(root_dir: Path) -> None:
        """Write a small NHANES cohort for a download-free smoke run."""

        cycle_dir = root_dir / "2003-2004"
        cycle_dir.mkdir(parents=True)
        mortality_dir = root_dir / "mortality"
        mortality_dir.mkdir()

        # Establish both outcomes at the 60-month horizon
        death_month = 30
        survivor_follow_up_months = 100
        recording_minutes = 30
        survivor_valid_minutes = 20  # The final 10 minutes are invalid

        demographics_rows: list[dict[str, int]] = []
        body_measurement_rows: list[dict[str, int]] = []
        blood_pressure_rows: list[dict[str, int | None]] = []
        mortality_rows: list[str] = []
        activity_rows: list[dict[str, int]] = []

        for index, participant_id in enumerate(range(100, 120)):
            # Each group has a survivor and a death for each sex. Ages increase
            # one year per group, with older participants in the death cohor
            age_step, group_index = divmod(index, 4)
            sex = MALE if group_index < 2 else FEMALE
            died = group_index % 2 == 1
            starting_age = 65 if died else 35

            # Vary the remaining measurements deterministically by participant
            demographics_rows.append(
                {
                    "SEQN": participant_id,
                    "RIDAGEYR": starting_age + age_step,
                    "RIAGENDR": sex,
                    "INDHHINC": 1 + participant_id % 13,
                }
            )
            body_measurement_rows.append(
                {
                    "SEQN": participant_id,
                    "BMXBMI": 23 + participant_id % 7,
                    "BMXWAIST": 78 + participant_id % 13,
                }
            )
            # Two readings and two missing values for each pressure measure
            pressure_row: dict[str, int | None] = {"SEQN": participant_id}
            for prefix, baseline in (("BPXSY", 110), ("BPXDI", 70)):
                first_reading = baseline + participant_id % 12
                pressure_row.update(
                    {
                        f"{prefix}1": first_reading,
                        f"{prefix}2": first_reading + 2,
                        f"{prefix}3": None,
                        f"{prefix}4": None,
                    }
                )
            blood_pressure_rows.append(pressure_row)
            mortality_rows.append(
                NHANESDataset.mortality_row(
                    participant_id,
                    status=DECEASED if died else ALIVE_AT_FOLLOW_UP,
                    follow_up_months=death_month if died else survivor_follow_up_months,
                )
            )

            # Give the two outcomes distinct activity levels for the smoke run
            baseline_counts = 225 if died else 25
            for minute in range(recording_minutes):
                invalid = not died and minute >= survivor_valid_minutes
                activity_rows.append(
                    {
                        "SEQN": participant_id,
                        **ActivityMinute.row(
                            minute_number=minute + 1,
                            t=time(minute=minute),
                            counts=baseline_counts + participant_id % 10 + minute,
                            status=INVALID_READING if invalid else VALID_READING,
                        ),
                    }
                )

        pd.DataFrame(demographics_rows).to_csv(cycle_dir / "DEMO_C.csv", index=False)
        pd.DataFrame(body_measurement_rows).to_csv(cycle_dir / "BMX_C.csv", index=False)
        pd.DataFrame(blood_pressure_rows).to_csv(cycle_dir / "BPX_C.csv", index=False)
        pd.DataFrame(activity_rows).to_csv(cycle_dir / "PAXRAW_C.csv", index=False)
        mortality_path = mortality_dir / "NHANES_2003_2004_MORT_2019_PUBLIC.dat"
        mortality_path.write_text("".join(mortality_rows), encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict five-year mortality and estimate MotionAge from NHANES"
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
        "--features",
        choices=("wearable", "age", "routine"),
        default="wearable",
        help="Use activity alone (default), add age, or add routine health and demographic data",
    )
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

    include_exams = args.features == "routine"
    if include_exams and args.prepared_dir is not None:
        summary_path = args.prepared_dir.expanduser() / "preparation_summary.json"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(
                f"Cannot verify NHANES exam data in {summary_path}: {exc}. "
                "Use data prepared with include_exams=True."
            )
        if not isinstance(summary, dict) or summary.get("include_exams") is not True:
            parser.error(
                "--features routine requires data prepared with include_exams=True. "
                "Rebuild it or use --raw-dir with the BMX and BPX files."
            )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True)

    if args.synthetic:
        raw = output_dir / "synthetic-raw"
        Experiment.write_synthetic(raw)
        root = NHANESDataset.prepare(
            raw,
            output_dir / "prepared",
            cycles=("2003-2004",),
            include_exams=include_exams,
        )
    elif args.raw_dir is not None:
        root = NHANESDataset.prepare(
            args.raw_dir, output_dir / "prepared", include_exams=include_exams
        )
    else:
        root = args.prepared_dir
        if root is None:
            parser.error("Specify one of --raw-dir, --prepared-dir, or --synthetic")

    dataset = NHANESDataset(
        root=root, cache_dir=output_dir / "cache", num_workers=args.workers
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
                features=args.features,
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
