"""Compare a random and a temporal patient split for SEER survival prediction.

The paper evaluates on a random split of patients diagnosed in 2004-2009.
This ablation asks how well that estimates performance on patients diagnosed
later than the training patients. It trains the same one-hot PyHealth MLP
twice on the same cohort, the samples of SEERTemporalSurvivalPrediction:

- random: 80/10/10 patients, as in the paper.
- temporal: train and validate on 2004-2007, test on 2008-2009.

Validation ROC-AUC selects the checkpoint, and the test ROC-AUC, F1 and
accuracy of both splits are printed as JSON with their difference. The two
test sets hold different patients, so the difference combines the effect of
the later years with the smaller training set of the temporal split.

Run without arguments for a synthetic smoke run. For real data, supply
--data-dir and --cache-dir, both pointing to approved local storage. Results
on real SEER data are not included: they need a Case Listing in the format
of SEERDataset.

Contributors:
    Howard Liu (yl140).

Paper:
    Reproducible Survival Prediction with SEER Cancer Data.
    https://proceedings.mlr.press/v85/hegselmann18a.html
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyhealth.datasets import PatientSplit, SEERDataset, get_dataloader
from pyhealth.datasets.splitter import Split
from pyhealth.models import MLP
from pyhealth.tasks import SEERTemporalSurvivalPrediction
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

METRICS = ("roc_auc", "f1", "accuracy")


def write_synthetic_export(root: Path) -> None:
    """Generate example tumors with up to ten years of follow-up."""
    rng = np.random.default_rng(598)
    rows = []
    for patient in range(480):
        advanced = bool(rng.integers(2))
        months = int(rng.exponential(10 if advanced else 70))
        died = months < 120
        rows.append({
            "Patient ID": f"synthetic-{patient:04d}",
            "Record number recode": "01",
            "Year of diagnosis": 2004 + patient % 6,
            "Site recode ICD-O-3/WHO 2008": "Lung and Bronchus",
            "Primary Site": rng.choice(["341", "342", "349"]),
            "Sex": rng.choice(["Male", "Female"]),
            "Age recode with <1 year olds and 90+": rng.choice(["60-64", "70-74"]),
            "Histologic Type ICD-O-3": rng.choice(["8070", "8140"]),
            "Grade Recode (thru 2017)": rng.choice(["II", "III"]),
            "Derived AJCC Stage Group, 6th ed (2004-2015)": "IV" if advanced else "I",
            "Laterality": rng.choice(["Left", "Right"]),
            "Marital status at diagnosis": rng.choice(["Married", "Single"]),
            "CS tumor size (2004-2015)": (
                f"{rng.integers(45, 91) if advanced else rng.integers(8, 40):03d}"
            ),
            "CS extension (2004-2015)": "400" if advanced else "100",
            "CS lymph nodes (2004-2015)": "100" if advanced else "000",
            "CS mets at dx (2004-2015)": "10" if advanced else "00",
            "Survival months": min(months, 120),
            "SEER cause-specific death classification": (
                "Dead (attributable to this cancer dx)" if died
                else "Alive or dead of other cause"
            ),
        })
    with (root / "seer_export.txt").open("w", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_split(
    dataset: SEERDataset,
    task: SEERTemporalSurvivalPrediction,
    split: Split,
    args: argparse.Namespace,
) -> dict:
    """Train the MLP on one split and score it on that split's test part."""
    set_seed(args.seed)
    train, validation, test = dataset.set_task(task, split=split)
    try:
        model = MLP(dataset=train, embedding_dim=64, hidden_dim=64, n_layers=2)
        trainer = Trainer(model, metrics=list(METRICS), enable_logging=False)
        trainer.train(
            train_dataloader=get_dataloader(
                train, batch_size=args.batch_size, shuffle=True, seed=args.seed
            ),
            val_dataloader=get_dataloader(validation, batch_size=args.batch_size),
            epochs=args.epochs,
            optimizer_params={"lr": args.learning_rate},
            monitor="roc_auc",
        )
        scores = trainer.evaluate(get_dataloader(test, batch_size=args.batch_size))
        return {
            "tumors": {"train": len(train), "validation": len(validation),
                       "test": len(test)},
            "test": {metric: float(scores[metric]) for metric in METRICS},
        }
    finally:
        for part in (train, validation, test):
            part.close()


def run_experiment(data_dir: Path, cache_dir: Path, args: argparse.Namespace) -> dict:
    dataset = SEERDataset(data_dir, cache_dir=cache_dir)
    task = SEERTemporalSurvivalPrediction(args.horizon, encoding="one_hot")
    random = evaluate_split(
        dataset, task, PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed), args
    )
    temporal = evaluate_split(
        dataset, task, task.temporal_split(dataset, seed=args.seed), args
    )
    return {
        "horizon_months": args.horizon,
        "train_validation_years": task.train_years,
        "test_years": task.test_years,
        "random_split": random,
        "temporal_split": temporal,
        "random_minus_temporal": {
            metric: random["test"][metric] - temporal["test"][metric]
            for metric in METRICS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory with seer_export.txt")
    parser.add_argument("--cache-dir", type=Path, help="Approved local PyHealth cache")
    parser.add_argument("--horizon", type=int, default=12, help="Months survived")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.data_dir is None) != (args.cache_dir is None):
        parser.error("--data-dir and --cache-dir are used together")

    if args.data_dir is None:
        with TemporaryDirectory() as tmp:
            write_synthetic_export(Path(tmp))
            report = run_experiment(Path(tmp), Path(tmp) / "cache", args)
    else:
        report = run_experiment(args.data_dir, args.cache_dir, args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
