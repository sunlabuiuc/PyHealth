# Contributor: Howard Liu (NetID: yl140)
"""SEER fixed-horizon survival prediction with logistic regression and an MLP.

Paper: Hegselmann, Greulich, Varghese and Dugas. Reproducible Survival
Prediction with SEER Cancer Data. MLHC 2018.
https://proceedings.mlr.press/v85/hegselmann18a.html

Pipeline: ``SEERDataset`` -> ``SEERSurvivalPrediction`` (fitted on the
training patients) -> ``LogisticRegression`` / ``MLP`` -> test AUROC, F1 and
accuracy.

Experiments (``--experiments``), each changing one setting:

- ``encoding`` (replication): numeric against one-hot inputs, both models,
  random 80/10/10 split.
- ``split`` (new): a random split against a split by year of diagnosis
  (train and validate on 2004-2007, test on 2008-2009).
- ``features`` (new): all features, without the two administrative features
  (reporting source, diagnostic confirmation), without the staging and
  extent-of-disease features, and with those alone. Replaces the planned test
  without *State-county*, which the Research database lacks.
- ``label`` (new): the paper's cancer-specific label against an all-cause
  label that counts deaths from other causes as not surviving.

Differences from the paper: PyHealth's ``MLP`` runs one MLP per input key
and concatenates them; the grid has four settings, the paper's far more; the
data are the November 2025 submission, not November 2016, without registry
or county; and the export keeps all tumors, where the authors' session file
keeps first primaries only (sequence number 0 or 1).

Synthetic data (a few minutes on a laptop CPU; shows execution only)::

    python examples/seer_survival_prediction_mlp.py --synthetic \\
        --epochs 30 --lr 0.01

Real export (see ``SEERDataset``)::

    python examples/seer_survival_prediction_mlp.py --root /data/seer/lung \\
        --cache-dir /data/seer/cache --site "Lung and Bronchus" \\
        --horizons 12 60 --output /data/seer/results.json

With several values of ``--lr`` or ``--hidden-dim``, the best by validation
AUROC is used. Keep ``--root``, ``--cache-dir`` and trained weights in
storage approved under the SEER data use agreement; ``--output`` holds
aggregate scores only.

Results: SEER Research Data, 17 registries, November 2025 submission; lung
and bronchus, 2004-2009; 287,713 tumor records of 283,521 patients. Run with
``--horizons 12 60 --epochs 5 --seeds 0 1 2``; the encoding experiment adds
``--lr 0.001 0.003 --hidden-dim 64 128``. Scores are test AUROC, mean of
three seeds. Seeds change model initialization only, not the split; their
standard deviation is at most 0.001.

Encoding, random 80/10/10 split, paper's Table 3 in brackets::

    model  encoding   12 months        60 months
    LR     numeric    0.805 (0.821)    0.878 (0.893)
    LR     one-hot    0.835 (0.842)    0.902 (0.910)
    MLP    numeric    0.826 (0.835)    0.896 (0.903)
    MLP    one-hot    0.838 (0.845)    0.904 (0.908)

One-hot is better in all four settings, as in the paper. The grid changes no
score by more than 0.002. Scores are 0.004 to 0.016 below the paper's, whose
cohort differs: 229,011 cases, 43.9% and 16.0% surviving 1 and 5 years,
against 46.7% and 16.8% of the test records here.

Split, one-hot encoding, random split matched in size to the temporal one::

    model  split      12 months   60 months
    LR     random     0.833       0.908
    LR     temporal   0.838       0.904
    MLP    random     0.836       0.910
    MLP    temporal   0.838       0.904

The temporal split changes AUROC by less than 0.01, higher at 12 months and
lower at 60. Not tested for significance.

Features, MLP with one-hot encoding, temporal split::

    features             12 months   60 months
    all                  0.838       0.904
    no administrative    0.837       0.902
    no staging           0.725       0.801
    staging only         0.816       0.890

Administrative features add at most 0.002. Without staging AUROC falls by
0.10 to 0.11; staging alone comes within 0.023 of all features.

Label, MLP with one-hot encoding, temporal split::

    label                      12 months          60 months
    cancer-specific (paper)    0.838 (n=87,471)   0.904 (n=81,948)
    all-cause                  0.828 (n=94,470)   0.889 (n=94,318)

The all-cause label adds 8% and 15% more test records and lowers AUROC by
0.010 and 0.015.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pyhealth.datasets import PatientSplit, SEERDataset, SubjectSplit, get_dataloader
from pyhealth.metrics import binary_metrics_fn
from pyhealth.models import MLP, LogisticRegression
from pyhealth.tasks import SEERSurvivalPrediction
from pyhealth.tasks.seer_survival_prediction import SEER_DEFAULT_FEATURES
from pyhealth.trainer import Trainer

METRICS = ["roc_auc", "f1", "accuracy"]
TRAIN_YEARS, TEST_YEARS = (2004, 2007), (2008, 2009)
#: Features describing case registration, not patient or tumor.
ADMINISTRATIVE_FEATURES = ("type_of_reporting_source", "diagnostic_confirmation")
#: Prefixes of staging and extent-of-disease features.
STAGING_PREFIXES = ("derived_ajcc_", "summary_stage_", "cs_", "regional_nodes_")


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    """Feature configurations of the ``features`` experiment.

    Args:
        columns: Columns of the export, as in ``SEERDataset.columns``.

    Returns:
        Feature columns by configuration name.
    """
    present = [name for name in SEER_DEFAULT_FEATURES if name in columns]
    staging = [name for name in present if name.startswith(STAGING_PREFIXES)]
    return {
        "all": present,
        "no administrative": [
            name for name in present if name not in ADMINISTRATIVE_FEATURES
        ],
        "no staging": [name for name in present if name not in staging],
        "staging only": staging,
    }


def make_synthetic_export(root: Path, n_patients: int = 3000, seed: int = 0) -> Path:
    """Writes a synthetic case listing with SEER*Stat variable names.

    Survival depends on stage, age and tumor size, so the models have
    something to learn. No row describes a real patient.

    Args:
        root: Directory to write ``synthetic_case_listing.csv`` to.
        n_patients: Number of patients. About 3% get a second record.
        seed: Seed for the random generator.

    Returns:
        Path to the written export.
    """
    rng = np.random.default_rng(seed)
    patients = np.repeat(np.arange(n_patients), 1 + (rng.random(n_patients) < 0.03))
    n = len(patients)
    stage = rng.choice(4, size=n, p=[0.2, 0.1, 0.3, 0.4])
    age = rng.integers(40, 95, size=n)
    size = np.clip(rng.gamma(4, 8 + 4 * stage), 1, 988).astype(int)
    size_known = rng.random(n) > 0.15
    nodes = rng.integers(0, 30, size=n)
    nodes_known = rng.random(n) > 0.3
    positive = np.minimum(nodes, rng.poisson(1 + 2 * stage))

    # Later stage, older age, larger tumors shorten survival.
    # 85% of deaths are attributed to the cancer.
    rate = 0.004 * np.exp(0.9 * stage + 0.03 * (age - 65) + 0.004 * size)
    death = rng.exponential(1 / rate)
    lost = rng.exponential(1500, size=n)
    year = rng.integers(2004, 2010, size=n)
    cutoff = (2023 - year) * 12 + 11
    months = np.minimum(np.minimum(death, lost), cutoff).astype(int)
    died = death <= np.minimum(lost, cutoff)
    cancer = died & (rng.random(n) < 0.85)
    unknown = rng.random(n) < 0.01

    stage_groups = np.array(["IA", "IIB", "IIIA", "IV"])
    table = pd.DataFrame(
        {
            "Patient ID": [f"{p:08d}" for p in patients],
            "Year of diagnosis": year,
            "Age recode with single ages and 85+": [
                "85+ years" if a >= 85 else f"{a:02d} years" for a in age
            ],
            "Sex": rng.choice(["Male", "Female"], size=n),
            "Race recode (W, B, AI, API)": rng.choice(
                ["White", "Black", "Asian or Pacific Islander"], size=n
            ),
            "Marital status at diagnosis": rng.choice(
                ["Married (including common law)", "Single (never married)", "Widowed"],
                size=n,
            ),
            "Site recode ICD-O-3/WHO 2008": "Lung and Bronchus",
            "Type of Reporting Source": rng.choice(
                ["Hospital inpatient/outpatient or clinic", "Laboratory only"],
                size=n,
                p=[0.9, 0.1],
            ),
            "Diagnostic Confirmation": rng.choice(
                ["Positive histology", "Clinical diagnosis only"], size=n, p=[0.9, 0.1]
            ),
            "Primary Site": rng.choice(["340", "341", "343", "349"], size=n),
            "Histologic Type ICD-O-3": rng.choice(["8070", "8140", "8041"], size=n),
            "Grade Recode (thru 2017)": rng.choice(
                ["Well differentiated; Grade I", "Poorly differentiated; Grade III"],
                size=n,
            ),
            "Derived AJCC Stage Group, 6th ed (2004-2015)": stage_groups[stage],
            "Summary stage 2000 (1998-2017)": np.array(
                ["Localized", "Regional", "Regional", "Distant"]
            )[stage],
            "CS tumor size (2004-2015)": np.where(
                size_known, np.char.zfill(size.astype(str), 3), "999"
            ),
            "Regional nodes examined (1988+)": np.where(
                nodes_known, np.char.zfill(nodes.astype(str), 2), "99"
            ),
            "Regional nodes positive (1988+)": np.where(
                nodes_known, np.char.zfill(positive.astype(str), 2), "98"
            ),
            "Survival months": np.where(
                unknown, "Unknown", np.char.zfill(months.astype(str), 4)
            ),
            "SEER cause-specific death classification": np.where(
                cancer,
                "Dead (attributable to this cancer dx)",
                "Alive or dead of other cause",
            ),
            "Vital status recode (study cutoff used)": np.where(died, "Dead", "Alive"),
        }
    )
    path = root / "synthetic_case_listing.csv"
    table.to_csv(path, index=False)
    return path


def matched_random_split(split: SubjectSplit, seed: int) -> SubjectSplit:
    """A random split of the same patients, with parts of the same sizes."""
    patients = sorted(patient for part in split.subjects for patient in part)
    order = np.random.default_rng(seed).permutation(len(patients))
    cuts = np.cumsum([len(part) for part in split.subjects])[:-1]
    return SubjectSplit(
        subjects=tuple(
            tuple(patients[i] for i in part) for part in np.split(order, cuts)
        )
    )


def fit(parts, model_name: str, seed: int, lr: float, hidden_dim: int, args):
    """Trains one model and scores it on the validation and test patients.

    Args:
        parts: Training, validation and test sample datasets.
        model_name: ``"lr"`` or ``"mlp"``.
        seed: Seed for model initialization and batch order.
        lr: Learning rate.
        hidden_dim: Embedding and hidden size.
        args: Parsed command-line arguments (epochs, batch size).

    Returns:
        Validation AUROC, test metrics and test labels.
    """
    train, valid, test = parts
    torch.manual_seed(seed)
    if model_name == "lr":
        model = LogisticRegression(train, embedding_dim=hidden_dim)
    else:
        model = MLP(train, embedding_dim=hidden_dim, hidden_dim=hidden_dim)
    trainer = Trainer(model, metrics=METRICS, enable_logging=False)
    valid_loader = get_dataloader(valid, args.batch_size, shuffle=False)
    trainer.train(
        train_dataloader=get_dataloader(train, args.batch_size, shuffle=True),
        val_dataloader=valid_loader,
        epochs=args.epochs,
        optimizer_params={"lr": lr},
        monitor="roc_auc",
    )
    y_true, y_prob, _ = trainer.inference(valid_loader)
    valid_auc = binary_metrics_fn(y_true.ravel(), y_prob.ravel(), ["roc_auc"])
    y_true, y_prob, _ = trainer.inference(
        get_dataloader(test, args.batch_size, shuffle=False)
    )
    scores = binary_metrics_fn(y_true.ravel(), y_prob.ravel(), METRICS)
    return valid_auc["roc_auc"], scores, y_true


def evaluate(dataset, task, split, model_name: str, args) -> dict[str, float]:
    """Trains one model per seed and scores it on the test patients.

    With several values of ``--lr`` or ``--hidden-dim``, the combination with
    the highest validation AUROC on the first seed is used.

    Args:
        dataset: The ``SEERDataset``.
        task: The ``SEERSurvivalPrediction`` configuration.
        split: A patient-level split with training, validation and test parts.
        model_name: ``"lr"`` or ``"mlp"``.
        args: Parsed command-line arguments (epochs, batch size, seeds, ...).

    Returns:
        Test-set size and base rate, the chosen learning rate and hidden
        size, and each metric's mean and ``<metric>_sd`` over seeds.
    """
    parts = dataset.set_task(task, split=split)
    first, *others = args.seeds
    grid = {
        (lr, hidden_dim): fit(parts, model_name, first, lr, hidden_dim, args)
        for lr in args.lr
        for hidden_dim in args.hidden_dim
    }
    lr, hidden_dim = max(grid, key=lambda key: grid[key][0])
    _, score, y_true = grid[lr, hidden_dim]
    scores = [score] + [
        fit(parts, model_name, seed, lr, hidden_dim, args)[1] for seed in others
    ]
    result = {
        "n_train": len(parts[0]),
        "n_test": len(parts[2]),
        "test_base_rate": float(np.mean(y_true)),
        "lr": lr,
        "hidden_dim": hidden_dim,
    }
    for metric in METRICS:
        values = [score[metric] for score in scores]
        result[metric] = float(np.mean(values))
        result[f"{metric}_sd"] = float(np.std(values))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", help="folder holding the SEER*Stat export")
    parser.add_argument("--synthetic", action="store_true", help="use generated data")
    parser.add_argument("--cache-dir", help="PyHealth cache (patient-level data)")
    parser.add_argument("--site", help='for example "Lung and Bronchus"')
    parser.add_argument("--horizons", type=int, nargs="+", default=[12, 60])
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["encoding", "split", "label", "features"],
        choices=["encoding", "split", "label", "features"],
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, nargs="+", default=[64])
    parser.add_argument("--lr", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", help="write aggregate scores to this JSON file")
    args = parser.parse_args()
    if args.synthetic == bool(args.root):
        parser.error("pass either --root or --synthetic")

    with tempfile.TemporaryDirectory() as tmp:
        if args.synthetic:
            root = Path(tmp) / "data"
            root.mkdir()
            make_synthetic_export(root)
            cache_dir = args.cache_dir or str(Path(tmp) / "cache")
        else:
            root, cache_dir = Path(args.root), args.cache_dir
        dataset = SEERDataset(root=str(root), cache_dir=cache_dir)
        codes = dataset.category_codes()
        features = feature_sets(dataset.columns)
        temporal = dataset.temporal_split(TRAIN_YEARS, TEST_YEARS, seed=0)
        splits = {
            "random 80/10/10": PatientSplit(ratios=(0.8, 0.1, 0.1), seed=0),
            "random, matched": matched_random_split(temporal, seed=0),
            "temporal": temporal,
        }

        def task(horizon: int, **kwargs) -> SEERSurvivalPrediction:
            years = (TRAIN_YEARS[0], TEST_YEARS[1])
            return SEERSurvivalPrediction(
                horizon_months=horizon,
                site=args.site,
                diagnosis_years=years,
                category_codes=codes if kwargs.get("encoding") == "numeric" else None,
                **kwargs,
            )

        rows = []
        for horizon in args.horizons:
            configs = []
            if "encoding" in args.experiments:
                configs += [
                    ("encoding", model, {"encoding": encoding}, "random 80/10/10")
                    for encoding in ("numeric", "onehot")
                    for model in ("lr", "mlp")
                ]
            if "split" in args.experiments:
                configs += [
                    ("split", model, {}, name)
                    for name in ("random, matched", "temporal")
                    for model in ("lr", "mlp")
                ]
            if "label" in args.experiments:
                configs += [
                    ("label", "mlp", {"competing_risk": rule}, "temporal")
                    for rule in ("drop", "negative")
                ]
            if "features" in args.experiments:
                configs += [
                    ("features", "mlp", {"feature_columns": features[name]}, "temporal")
                    for name in features
                ]
            for experiment, model, options, split_name in configs:
                result = evaluate(
                    dataset, task(horizon, **options), splits[split_name], model, args
                )
                columns = options.get("feature_columns", features["all"])
                rows.append(
                    {
                        "experiment": experiment,
                        "horizon": horizon,
                        "model": model,
                        "encoding": options.get("encoding", "onehot"),
                        "label": options.get("competing_risk", "drop"),
                        "split": split_name,
                        "features": next(
                            name for name in features if features[name] == columns
                        ),
                        **result,
                    }
                )

    table = pd.DataFrame(rows)
    with pd.option_context(
        "display.width", 200, "display.float_format", "{:.3f}".format
    ):
        print(table.drop(columns=["f1_sd", "accuracy_sd"]).to_string(index=False))
    if args.synthetic:
        print("\nSynthetic data: these numbers only show that the pipeline runs.")
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"Wrote aggregate scores to {args.output}")


if __name__ == "__main__":
    main()
