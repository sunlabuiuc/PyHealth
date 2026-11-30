"""MotionAge end to end: wearable activity -> mortality risk -> biological age.

Paper: Song, Yin, et al., "MotionAge: A Deep Learning Framework for Biological
Age Prediction from Wearable Activity." https://openreview.net/pdf?id=xGw1o9acWa
Authors' code: https://github.com/jackie-jiaqi-yin/MotionAge (MIT License).

Steps:

1. Data: synthetic NHANES 2003-2004 files (default; no download needed), or
   the real NHANES files under ``--root``.
2. ``NHANESDataset`` -> ``NHANESMortalityPrediction`` (5-year mortality,
   3.5-day windows), split by participant; preprocessing is fitted on train
   only. By default one 60/20/20 split, like the authors'
   ``test_size=0.2, val_size=0.25``. With ``--n-folds k > 1``, participant-level
   k-fold cross-validation as in the paper (Sec. 3.2) and the authors' code:
   test folds stratified on the 5-year label, and a stratified 25% of the
   other folds as validation. The tables then show the mean and standard
   deviation across folds.
3. ``MotionAge`` trained with PyHealth's ``Trainer``. The best epoch is chosen
   by window-level validation AUPRC; the authors select on participant-level
   AUPRC, which ``Trainer`` cannot monitor.
4. Per-participant risk: the mean of the participant's window probabilities.
5. ``MotionAgeMapping`` fitted on training participants (their predictions are
   in-sample, as in the authors' code) turns risk into MotionAge; age
   acceleration is MotionAge minus age.
6. Evaluation on test participants (optionally only those aged ``--min-age``
   or older):

   * C-index C(M, X) of the raw predictor X = age, MotionAge or acceleration
     against the 5-year label M. The paper (Sec. 3.2, Table 1) does not
     mention time-to-event; we read M as the binary label, so C(M, X) equals
     the AUROC of raw X.
   * AUROC of logistic regressions fitted on training participants, for
     [age, sex], [MotionAge, sex] and [acceleration, age, sex], as in the
     authors' ``evaluation/secondary.py``, plus a covariates-only ablation
     (no activity): [age, sex, BMI, waist, systolic and diastolic blood
     pressure, income], read from the dataset events. BMI, waist and blood
     pressure get the training median for missing values plus a missing flag
     and are standardized on training participants; income is one-hot coded
     (code 0 = missing, as in the task).
   * Extra, not in the paper: Harrell's C on the full linked follow-up
     (``permth_int``, months from interview, the variable the task's 5-year
     label uses; event = ``mortstat``). Skip with ``--no-harrell``.

Ablations: ``--no-wear-aware`` (non-wear counts as zero activity),
``--seq-len 288`` (1-day windows), ``--hidden-dim 32``, and ``--covariate-set``
for the model variants. ``--patience N`` stops training after N epochs without
a better validation AUPRC (the authors use 10); by default every epoch runs.
The authors train with AdamW, weight decay 3e-4 and gradient clipping at 1.0:
``--optimizer adamw --weight-decay 3e-4 --max-grad-norm 1.0``. The defaults
(Adam, no weight decay, no clipping) keep earlier runs reproducible. Not
reproduced: the authors' ReduceLROnPlateau schedule (halve the learning rate
after 5 epochs without a better validation AUPRC), which ``Trainer`` lacks.

The defaults (1000 synthetic participants, 7 days, 10 epochs, batch size 32,
one split) run in about 2 minutes on a laptop CPU; each extra fold adds about
as much again. The authors train with batch size 128 for up to 80 epochs; on
1000 synthetic participants that gives too few steps to learn in a few
minutes, so use ``--batch-size 128 --epochs 80 --patience 10`` on real data.
Synthetic data only checks that the pipeline works; its numbers say nothing
about the paper's results.

Results on real NHANES 2003-2006: mean ± SD over 5 folds, test participants
aged 40+ (about 1,000 per fold, about 103 deaths within 5 years). Every run used
``--covariate-set clinical --min-age 40 --batch-size 128 --lr 1e-3 --epochs 80
--patience 10 --n-folds 5``; all folds stopped early, after 11-29 epochs.

================  ==========  ==========  ==========  ==========  ==========  =====
                        Adam       AdamW     No wear       1-day   Hidden 32  Paper
================  ==========  ==========  ==========  ==========  ==========  =====
C: age            0.794±.016  0.794±.016  0.794±.016  0.795±.011  0.794±.016  0.795
C: MotionAge      0.835±.017  0.834±.017  0.837±.015  0.828±.027  0.832±.010  0.848
C: accel          0.743±.037  0.742±.031  0.746±.028  0.713±.053  0.743±.023  0.740
AUROC: age        0.804±.016  0.804±.016  0.804±.016  0.804±.009  0.804±.016  0.803
AUROC: MotionAge  0.842±.019  0.841±.019  0.843±.017  0.834±.025  0.841±.011  0.852
AUROC: accel      0.839±.020  0.839±.021  0.841±.018  0.832±.024  0.840±.011  0.850
AUROC: covars     0.819±.013  0.819±.013  0.819±.013  0.816±.017  0.819±.013      -
================  ==========  ==========  ==========  ==========  ==========  =====

Columns: Adam = defaults; AdamW = the authors' optimizer settings (``--optimizer
adamw --weight-decay 3e-4 --max-grad-norm 1.0``); No wear = ``--no-wear-aware``;
1-day = ``--seq-len 288``; Hidden 32 = ``--hidden-dim 32`` (the three ablations
use Adam). Rows: C = C-index C(M, X) of the raw predictor; AUROC = logistic
regression on [age, sex], [MotionAge, sex], [acceleration, age, sex], or the
clinical covariates only (no activity). Paper: Song, Yin, et al., Table 1.

Notes:

* The cohort matches the paper: 8,979 participants and 555 deaths within 5
  years (by ``permth_int``). 8,519 of them have at least one window with 30%
  wear, so only they get predictions; the authors' code drops the same people.
* The 1-day run keeps more participants (shorter windows pass the wear filter
  more often), so its folds hold a slightly different set of people.
* Differences from the authors' training: PyHealth's ``Trainer`` has no
  learning-rate scheduler (they halve the rate after 5 epochs without a better
  validation AUPRC); the best epoch is chosen by window-level, not
  participant-level, validation AUPRC; and the seed is 0, not 42.

Usage:
    python examples/nhanes_mortality_prediction_motionage.py
    python examples/nhanes_mortality_prediction_motionage.py \\
        --root /path/to/nhanes --min-age 40 --n-folds 5 --out results.json

``--root`` is the folder holding the raw NHANES files or ``nhanes-prepared/``.
"""

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

# The synthetic data generator is examples/nhanes_synthetic.py. Put the
# repository root on the path so it imports however this script is started.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.nhanes_synthetic import generate_synthetic_nhanes
from pyhealth.datasets import PatientSplit, Split, get_dataloader
from pyhealth.datasets.nhanes import NHANESDataset
from pyhealth.metrics.motionage import (
    age_acceleration,
    aggregate_window_predictions,
    evaluate_feature_sets,
    label_concordance,
    participant_fields,
)
from pyhealth.metrics.survival import concordance_index
from pyhealth.models.motionage import MotionAge, MotionAgeMapping
from pyhealth.tasks.nhanes_mortality_prediction import NHANESMortalityPrediction
from pyhealth.trainer import Trainer

SPLIT_NAMES = ("train", "val", "test")
# Raw predictors for the C-index, by display name.
PREDICTORS = {
    "age": "age",
    "motionage": "motion_age",
    "acceleration": "age_acceleration",
}
# Logistic-regression feature sets for the AUROC table (paper / authors).
FEATURE_SETS = {
    "age": ["age", "sex"],
    "motionage": ["motion_age", "sex"],
    "acceleration": ["age_acceleration", "age", "sex"],
}
OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
# Covariates-only ablation: raw values from the dataset events.
NUMERIC_COVARIATES = ["bmi", "waist", "sbp", "dbp"]
INCOME_CODES = range(14)  # 0 = missing, 1-13 = NHANES INDHHINC codes.


def follow_up(dataset: NHANESDataset) -> pd.DataFrame:
    """Linked-mortality status and months of follow-up from the interview."""
    events = dataset.global_event_df.select(
        ["patient_id", "nhanes/mortstat", "nhanes/permth_int"]
    ).collect()
    table = events.to_pandas()
    table.columns = ["patient_id", "mortstat", "permth_int"]
    table["patient_id"] = table["patient_id"].astype(str)
    return table


def clinical_covariates(dataset: NHANESDataset) -> pd.DataFrame:
    """Raw BMI, waist, blood pressure and income per participant."""
    columns = [*NUMERIC_COVARIATES, "income"]
    events = dataset.global_event_df.select(
        ["patient_id", *(f"nhanes/{c}" for c in columns)]
    ).collect()
    table = events.to_pandas()
    table.columns = ["patient_id", *columns]
    table["patient_id"] = table["patient_id"].astype(str)
    return table


def covariate_design(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Adds covariates-only model columns, fitted on the training rows.

    Returns:
        The training and test tables with the new columns, and the columns of
        the covariates-only feature set (age and sex included).
    """
    train, test = train.copy(), test.copy()
    columns = ["age", "sex"]
    for name in NUMERIC_COVARIATES:
        median = train[name].median()
        filled = train[name].fillna(median)
        mean, std = filled.mean(), filled.std(ddof=0) or 1.0
        for frame in (train, test):
            frame[f"{name}_missing"] = frame[name].isna().astype(float)
            frame[f"{name}_z"] = (frame[name].fillna(median) - mean) / std
        columns += [f"{name}_z", f"{name}_missing"]
    for frame in (train, test):
        income = frame["income"]
        valid = income.notna() & income.isin([float(c) for c in INCOME_CODES[1:]])
        code = income.where(valid, 0).astype(int)
        for c in INCOME_CODES:
            frame[f"income_{c}"] = (code == c).astype(float)
    # Codes no training participant has carry no information; leave them out.
    columns += [f"income_{c}" for c in INCOME_CODES if train[f"income_{c}"].any()]
    return train, test, columns


def five_year_labels(
    task: NHANESMortalityPrediction, follow: pd.DataFrame
) -> dict[str, int]:
    """Each participant's label by the task's own rule (``permth_int``).

    Calls the task's private ``_label`` on purpose, so the folds are
    stratified on exactly the label the task assigns. Participants whose
    label is unknown are left out; the task gives them no samples, so they
    never reach a split.
    """
    labels = {}
    for row in follow.itertuples(index=False):
        event = SimpleNamespace(mortstat=row.mortstat, permth_int=row.permth_int)
        label = task._label(event)  # The task's rule, so the folds agree with it.
        if label is not None:
            labels[row.patient_id] = label
    return labels


@dataclass(frozen=True)
class PatientKFold(Split):
    """Fold ``fold`` of a stratified participant-level k-fold split.

    Test participants are fold ``fold`` of ``StratifiedKFold(n_folds,
    shuffle=True, random_state=seed)`` on the label; a stratified
    ``val_ratio`` of the remaining participants (``random_state=seed + fold``)
    is the validation part, the rest training. This follows the authors'
    ``data/partitioning.py``. Parts are ``(train, val, test)``.

    Args:
        n_folds: Number of folds, at least 2.
        fold: Which fold is the test part, ``0 .. n_folds - 1``.
        labels: Maps each participant ID to its binary label.
        val_ratio: Fraction of the non-test participants used for validation.
        seed: Seed for both shuffles.
    """

    n_folds: int
    fold: int
    labels: Mapping[str, int]
    val_ratio: float = 0.25
    seed: int = 0

    def __post_init__(self):
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be at least 2, got {self.n_folds}")
        if not 0 <= self.fold < self.n_folds:
            raise ValueError(f"fold must be in [0, {self.n_folds}), got {self.fold}")
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError(f"val_ratio must be in (0, 1), got {self.val_ratio}")

    def to_dict(self) -> dict:
        """Describes the split; the label hash keeps cache keys distinct."""
        digest = hashlib.sha1(
            json.dumps(sorted(self.labels.items())).encode()
        ).hexdigest()
        return {
            "kind": "patient_kfold",
            "n_folds": self.n_folds,
            "fold": self.fold,
            "val_ratio": self.val_ratio,
            "seed": self.seed,
            "labels_sha1": digest,
        }

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Returns the sample indices of the train, val and test parts."""
        patients = sorted(patient_to_index, key=str)
        missing = [p for p in patients if str(p) not in self.labels]
        if missing:
            raise KeyError(f"No label for participants {missing[:5]}")
        y = np.array([self.labels[str(p)] for p in patients])
        folds = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        development, test = list(folds.split(np.zeros(len(y)), y))[self.fold]
        train, val = train_test_split(
            development,
            test_size=self.val_ratio,
            stratify=y[development],
            random_state=self.seed + self.fold,
        )

        def indices(part: np.ndarray) -> np.ndarray:
            out = np.fromiter(
                chain.from_iterable(patient_to_index[patients[i]] for i in part),
                dtype=np.int64,
            )
            out.sort()
            return out

        return [indices(train), indices(val), indices(test)]


def summarize_folds(
    folds: list[dict[str, pd.DataFrame]],
) -> dict[str, pd.DataFrame]:
    """Stacks each fold's tables and adds the mean and SD across folds.

    Returns:
        ``<name>_folds`` (every fold's rows, with a ``fold`` column) and
        ``<name>`` (mean and SD per row key) for each result table, plus the
        stacked ``participants``.
    """
    keys = {
        "cohort": [],
        "mapping": ["sex"],
        "concordance": ["predictor"],
        "auroc": ["feature_set"],
        "harrell": ["predictor"],
    }
    out = {}
    for name, by in keys.items():
        stacked = pd.concat(
            [tables[name].assign(fold=i) for i, tables in enumerate(folds)],
            ignore_index=True,
        )
        out[f"{name}_folds"] = stacked
        if stacked.empty:
            out[name] = stacked
            continue
        numeric = [
            c
            for c in stacked.select_dtypes("number").columns
            if c not in (*by, "fold", "min_age")
        ]
        if by:
            summary = stacked.groupby(by, sort=False)[numeric].agg(["mean", "std"])
            summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
            summary = summary.reset_index()
        else:  # cohort: one row per fold, no key.
            stats = stacked[numeric].agg(["mean", "std"])
            summary = pd.DataFrame(
                [{f"{c}_{s}": stats.loc[s, c] for c in numeric for s in stats.index}]
            )
            summary.insert(0, "min_age", stacked["min_age"].iloc[0])
        out[name] = summary
    out["participants"] = pd.concat(
        [t["participants"].assign(fold=i) for i, t in enumerate(folds)],
        ignore_index=True,
    )
    return out


def predict_participants(trainer: Trainer, samples, batch_size: int) -> pd.DataFrame:
    """One row per participant: mean window risk, label, age and sex."""
    loader = get_dataloader(samples, batch_size=batch_size, shuffle=False)
    y_true, y_prob, _, patient_ids = trainer.inference(loader, return_patient_ids=True)
    risk = aggregate_window_predictions(patient_ids, y_prob, y_true)
    return risk.merge(participant_fields(samples), on="patient_id", validate="1:1")


def run_split(
    dataset: NHANESDataset,
    task: NHANESMortalityPrediction,
    split: Split,
    args: argparse.Namespace,
    follow: pd.DataFrame | None = None,
    covariates: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Trains, calibrates and evaluates MotionAge on one train/val/test split.

    Returns:
        Tables ``cohort``, ``mapping``, ``concordance``, ``auroc``, ``harrell``
        (empty without ``follow``) and ``participants``. With ``covariates``
        (from :func:`clinical_covariates`), ``auroc`` has a ``covariates`` row.
    """
    parts = dataset.set_task(task, split=split)
    torch.manual_seed(args.seed)
    model = MotionAge(
        parts[0],
        hidden_dim=args.hidden_dim,
        category_sizes=task.category_sizes,
        fusion=args.fusion,
    )
    trainer = Trainer(model=model, metrics=["pr_auc", "roc_auc"], enable_logging=False)
    trainer.train(
        get_dataloader(parts[0], batch_size=args.batch_size, shuffle=True),
        get_dataloader(parts[1], batch_size=args.batch_size, shuffle=False),
        epochs=args.epochs,
        optimizer_class=OPTIMIZERS[args.optimizer],
        optimizer_params={"lr": args.lr},
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        monitor="pr_auc",
        patience=args.patience,
    )

    participants = pd.concat(
        [
            predict_participants(trainer, part, args.batch_size).assign(split=name)
            for name, part in zip(SPLIT_NAMES, parts)
        ],
        ignore_index=True,
    )
    train_rows = participants["split"] == "train"
    mapping = MotionAgeMapping(min_participants=args.min_participants).fit(
        participants.loc[train_rows, "risk"],
        participants.loc[train_rows, "age"],
        participants.loc[train_rows, "sex"],
    )
    participants["motion_age"] = mapping.transform(
        participants["risk"], participants["sex"]
    )
    participants["age_acceleration"] = age_acceleration(
        participants["motion_age"], participants["age"]
    )

    # The age filter applies to the evaluation tables only, not to training
    # or to fitting the mapping.
    in_cohort = (
        participants["age"] >= args.min_age
        if args.min_age is not None
        else pd.Series(True, index=participants.index)
    )
    train = participants[train_rows & in_cohort]
    test = participants[(participants["split"] == "test") & in_cohort]

    cohort = pd.DataFrame(
        [
            {
                "min_age": args.min_age,
                "n_train": len(train),
                "train_deaths": int(train["label"].sum()),
                "n_test": len(test),
                "test_deaths": int(test["label"].sum()),
            }
        ]
    )
    concordance = pd.DataFrame(
        [
            {"predictor": name, "c_index": label_concordance(test["label"], test[col])}
            for name, col in PREDICTORS.items()
        ]
    )
    feature_sets = dict(FEATURE_SETS)
    fit, held_out = train, test
    if covariates is not None:
        fit, held_out = (
            frame.merge(covariates, on="patient_id", how="left", validate="1:1")
            for frame in (train, test)
        )
        fit, held_out, feature_sets["covariates"] = covariate_design(fit, held_out)
    auroc = evaluate_feature_sets(fit, held_out, feature_sets, baseline="age")
    mapping_table = pd.DataFrame(
        [
            {"sex": sex, "alpha": alpha, "beta": beta}
            for sex, (alpha, beta) in sorted(mapping.params.items())
        ]
    )
    harrell = pd.DataFrame()
    if follow is not None:
        timed = test.merge(follow, on="patient_id", validate="1:1")
        rows = []
        for name, col in PREDICTORS.items():
            keep = timed[col].notna() & timed["permth_int"].notna()
            rows.append(
                {
                    "predictor": name,
                    "harrell_c": concordance_index(
                        timed.loc[keep, "permth_int"],
                        timed.loc[keep, "mortstat"],
                        timed.loc[keep, col],
                    ),
                    "deaths_any_time": int(timed.loc[keep, "mortstat"].sum()),
                }
            )
        harrell = pd.DataFrame(rows)
    return {
        "cohort": cohort,
        "mapping": mapping_table,
        "concordance": concordance,
        "auroc": auroc,
        "harrell": harrell,
        "participants": participants,
    }


def report(tables: dict[str, pd.DataFrame], n_folds: int = 1) -> None:
    """Prints the result tables (fold means and SDs when ``n_folds > 1``)."""
    # to_dict keeps each column's dtype; a row Series would upcast to float.
    cohort = tables["cohort"].to_dict("records")[0]
    filt = "none" if pd.isna(cohort["min_age"]) else f"age >= {cohort['min_age']:g}"
    print(f"\nEvaluation filter: {filt}")
    if n_folds == 1:
        print(
            f"Test participants: {cohort['n_test']} ({cohort['test_deaths']} "
            f"deaths within 5 years); training participants for the logistic "
            f"fits: {cohort['n_train']} ({cohort['train_deaths']} deaths)"
        )
    else:
        print(f"{n_folds}-fold cross-validation; mean and SD across folds.")
        columns = ["fold", "n_train", "train_deaths", "n_test", "test_deaths"]
        print("Participants per fold after the filter:")
        print(tables["cohort_folds"][columns].to_string(index=False))
    sections = [
        ("MotionAge mapping, logit(risk) = alpha + beta * age", "mapping"),
        ("C-index C(M, X), raw predictor vs 5-year label (test)", "concordance"),
        ("AUROC, logistic regression fitted on train (test)", "auroc"),
        ("Extra: Harrell's C on full follow-up, permth_int (test)", "harrell"),
    ]
    with pd.option_context("display.float_format", "{:.3f}".format):
        for title, key in sections:
            if not tables[key].empty:
                # The feature lists are long; they stay in the --out tables.
                shown = tables[key].drop(columns=["features"], errors="ignore")
                print(f"\n{title}\n{shown.to_string(index=False)}")
    if "features" in tables["auroc"]:
        covariates = tables["auroc"].set_index("feature_set")["features"]
        if "covariates" in covariates:
            print(f"Covariates-only features: {covariates['covariates']}")


def format_run_time(seconds: float) -> str:
    """Formats a duration as minutes and whole seconds.

    Rounds to whole seconds first, so 59.6 s carries into the next minute.

    Examples:
        >>> format_run_time(6359.6)
        '106 min 0 s'
        >>> format_run_time(59.4)
        '0 min 59 s'
        >>> format_run_time(59.5)
        '1 min 0 s'
    """
    minutes, secs = divmod(math.floor(seconds + 0.5), 60)
    return f"{minutes} min {secs} s"


def save(tables: dict[str, pd.DataFrame], out: str) -> None:
    """Writes the tables to one ``.json`` file, or to CSVs in a directory."""
    path = Path(out)
    if path.suffix.lower() == ".json":
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            key: json.loads(table.to_json(orient="records"))
            for key, table in tables.items()
        }
        path.write_text(json.dumps(payload, indent=2))
    else:
        path.mkdir(parents=True, exist_ok=True)
        for key, table in tables.items():
            table.to_csv(path / f"{key}.csv", index=False)
    print(f"\nSaved results to {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    data = parser.add_argument_group("data")
    data.add_argument(
        "--root",
        help="Folder with the NHANES files; default: generate synthetic data",
    )
    data.add_argument("--n-participants", type=int, default=1000)
    data.add_argument("--n-days", type=int, default=7)
    data.add_argument("--cache-dir", help="PyHealth cache; default: a temp dir")
    model = parser.add_argument_group("model and training")
    model.add_argument(
        "--covariate-set",
        default="clinical",
        choices=["clinical", "age_sex", "none"],
        help="clinical = MotionAge-FRC, age_sex = -FA, none = wearable only (-F)",
    )
    model.add_argument("--fusion", default="late", choices=["late", "residual"])
    model.add_argument(
        "--seq-len",
        type=int,
        default=1008,
        help="Window length in 5-minute epochs (1008 = 3.5 days, 288 = 1 day)",
    )
    model.add_argument(
        "--no-wear-aware",
        action="store_true",
        help="Treat non-wear epochs as zero activity (wear-mask ablation)",
    )
    model.add_argument("--hidden-dim", type=int, default=64, help="GRU hidden size")
    model.add_argument("--epochs", type=int, default=10)
    model.add_argument("--batch-size", type=int, default=32)
    model.add_argument("--lr", type=float, default=1e-3)
    model.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Stop after this many epochs without a better val AUPRC",
    )
    model.add_argument(
        "--optimizer",
        default="adam",
        choices=sorted(OPTIMIZERS),
        help="adam (default) or adamw (the authors' choice)",
    )
    model.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Weight decay; PyHealth's Trainer exempts biases (authors: 3e-4)",
    )
    model.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help="Clip the gradient norm to this value (authors: 1.0)",
    )
    model.add_argument("--seed", type=int, default=0)
    evaluation = parser.add_argument_group("calibration and evaluation")
    evaluation.add_argument(
        "--min-participants",
        type=int,
        default=100,
        help="Minimum training participants per sex to fit the mapping",
    )
    evaluation.add_argument(
        "--min-age",
        type=float,
        default=None,
        help="Evaluate only participants at least this old (paper: 40)",
    )
    evaluation.add_argument(
        "--no-harrell", action="store_true", help="Skip the Harrell's C table"
    )
    evaluation.add_argument(
        "--n-folds",
        type=int,
        default=1,
        help="1 = one 60/20/20 split; k > 1 = stratified k-fold CV",
    )
    evaluation.add_argument("--out", help="Save tables: a .json file or a directory")
    args = parser.parse_args(argv)
    if args.n_folds < 1:
        parser.error("--n-folds must be at least 1")
    return args


def main(argv: list[str] | None = None) -> dict[str, pd.DataFrame]:
    args = parse_args(argv)
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        root = args.root
        if root is None:
            root = str(Path(tmp) / "synthetic")
            generate_synthetic_nhanes(
                root,
                n_participants=args.n_participants,
                n_days=args.n_days,
                seed=args.seed,
            )
            print(f"Generated {args.n_participants} synthetic participants")
        dataset = NHANESDataset(
            root=root, cache_dir=args.cache_dir or str(Path(tmp) / "cache")
        )
        task = NHANESMortalityPrediction(
            seq_len=args.seq_len,
            covariate_set=None if args.covariate_set == "none" else args.covariate_set,
            wear_aware=not args.no_wear_aware,
        )
        follow = None if args.no_harrell else follow_up(dataset)
        covariates = clinical_covariates(dataset)
        if args.n_folds == 1:
            tables = run_split(
                dataset,
                task,
                PatientSplit(ratios=(0.6, 0.2, 0.2), seed=args.seed),
                args,
                follow,
                covariates,
            )
        else:
            labels = five_year_labels(
                task, follow if follow is not None else follow_up(dataset)
            )
            folds = []
            for fold in range(args.n_folds):
                print(f"\n=== Fold {fold + 1} of {args.n_folds} ===")
                split = PatientKFold(args.n_folds, fold, labels, seed=args.seed)
                folds.append(run_split(dataset, task, split, args, follow, covariates))
            tables = summarize_folds(folds)
    report(tables, args.n_folds)
    if args.out:
        save(tables, args.out)
    print(f"\nTotal run time: {format_run_time(time.time() - start)}")
    return tables


if __name__ == "__main__":
    main()
