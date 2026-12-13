"""Mortality prediction from NHANES accelerometer data with PyHealth's RNN.

Contributors:
    Srihas Rao (NetID: srao57)
    Deepak Salian (NetID: dsali5)
    Arjit Bose (NetID: arjit2)

Paper (reproduced):
    Song, Yin, et al. "MotionAge: A Deep Learning Framework for Biological
    Age Prediction from Wearable Activity." MLHC 2026.
    https://openreview.net/pdf?id=xGw1o9acWa

Pipeline:

1. ``NHANESAccelDataset`` turns NHANES 2003-2006 minute counts into 5-minute
   epochs with mean counts per worn minute and the fraction of minutes
   worn (Choi et al. 2011 non-wear rule).
2. ``NHANESAccelMortalityPrediction`` cuts each participant's recording into
   windows, keeps windows with enough worn epochs and labels them with
   5-year all-cause mortality.
3. PyHealth's ``RNN`` is trained on the windows. Samples are split by
   participant with ``PatientSplit``, so normalization is fitted on the
   training participants only. Each test participant's prediction is the
   mean of their window probabilities.

Ablations (each run is repeated for every seed):

* Wear mask: the task's worn flag channel on (``use_wear_mask=True``) or
  off. Without it, a removed device looks like a participant sitting still.
* Wear coverage: the smallest worn fraction of a window, 0.1, 0.3 or 0.5.
  A higher minimum drops more windows and participants but keeps cleaner
  ones.
* Time of day: the task's minute-of-day (sine and cosine) and weekend
  channels on (``time_features=True``) or off. Without them, the model
  sees the activity sequence but not when in the day or week it happened.
* Age and sex: with ``--demographics``, age and sex go in as a second input
  next to the activity windows. Every run also reports how well age alone
  ranks the same test participants, as a reference.

Data:

With no ``--root``, the script writes a synthetic cohort in the NHANES file
layout to a temporary folder and uses it. In that cohort, fitter
participants move more and die less often, and some participants take the
device off for long stretches. Results on it only show that the pipeline
runs; they say nothing about real NHANES. For real data, put DEMO_C/D,
BMX_C/D, PAXRAW_C/D and the 2019 linked mortality files in one folder and
pass it as ``--root``; preparing the 2 GB of PAXRAW files takes a while the
first time and is cached under the folder.

Usage:
    python examples/nhanes_accel_mortality_rnn.py
    python examples/nhanes_accel_mortality_rnn.py --seeds 0 1 2
    python examples/nhanes_accel_mortality_rnn.py --root /data/nhanes \\
        --seq-len 1008 --epochs 6 --batch-size 64 --min-age 40 --seeds 0 1 2
    python examples/nhanes_accel_mortality_rnn.py --root /data/nhanes --demographics \\
        --seq-len 1008 --epochs 6 --batch-size 64 --min-age 40 --seeds 0 1 2

The tables below predate seeding the initial RNN weights.

Results from one run on the synthetic cohort (``--seeds 0 1 2``, 300
participants, one-day windows, 6 epochs, about 8 minutes on CPU), as
participant-level test scores, mean (SD) over seeds:

=======================================  ===============  ===============
Setting                                  ROC-AUC          PR-AUC
=======================================  ===============  ===============
Wear mask, coverage 0.3                  0.627 (0.077)    0.234 (0.021)
No wear mask, coverage 0.3               0.623 (0.034)    0.266 (0.019)
Wear mask, coverage 0.1                  0.649 (0.043)    0.243 (0.015)
Wear mask, coverage 0.5                  0.618 (0.051)    0.225 (0.024)
Wear mask, coverage 0.3, no time of day  0.634 (0.066)    0.251 (0.025)
=======================================  ===============  ===============

The differences are within one SD, which is expected with about 57 test
participants per seed; the run checks the pipeline, not the method.

Results on real NHANES 2003-2006 (``--root``, ``--seq-len 1008`` for 3.5-day
windows, ``--min-age 40``, ``--epochs 6 --batch-size 64``, ``--seeds 0 1 2``,
60-month follow-up). About 4,860 participants are 40 or older with enough
wear at coverage 0.3; each seed tests on 972 of them (794 at coverage 0.5,
1,009 at 0.1). Participant-level test scores, mean (SD) over seeds:

=======================================  ===============  ===============
Setting                                  ROC-AUC          PR-AUC
=======================================  ===============  ===============
Wear mask, coverage 0.3                  0.705 (0.027)    0.236 (0.051)
No wear mask, coverage 0.3               0.659 (0.049)    0.165 (0.027)
Wear mask, coverage 0.1                  0.731 (0.029)    0.257 (0.012)
Wear mask, coverage 0.5                  0.708 (0.019)    0.166 (0.034)
Wear mask, coverage 0.3, no time of day  0.708 (0.083)    0.240 (0.081)
Wear mask, coverage 0.3, age and sex     0.827 (0.019)    0.389 (0.037)
Age alone (reference), coverage 0.3      0.816 (0.022)
=======================================  ===============  ===============

Removing the wear mask lowered ROC-AUC in every seed (mean drop 0.046).
The time-of-day channels made no clear difference. Activity alone ranks
deaths less well than age alone, and adding age and sex lifts the model
just above the age-alone reference.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

# Put the repository root on the path so this script runs from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyhealth.datasets import (
    NHANESAccelDataset,
    PatientSplit,
    get_dataloader,
)
from pyhealth.models import RNN
from pyhealth.tasks import NHANESAccelMortalityPrediction
from pyhealth.trainer import Trainer

MINUTES_PER_DAY = 1440

ABLATIONS = [
    # (name, task options)
    ("wear mask, coverage 0.3", {"use_wear_mask": True, "min_coverage": 0.3}),
    ("no wear mask, coverage 0.3", {"use_wear_mask": False, "min_coverage": 0.3}),
    ("wear mask, coverage 0.1", {"use_wear_mask": True, "min_coverage": 0.1}),
    ("wear mask, coverage 0.5", {"use_wear_mask": True, "min_coverage": 0.5}),
    (
        "wear mask, coverage 0.3, no time of day",
        {"use_wear_mask": True, "min_coverage": 0.3, "time_features": False},
    ),
]


# ---------------------------------------------------------------------------
# Synthetic cohort in the NHANES file layout
# ---------------------------------------------------------------------------


def _participant_minutes(
    rng: np.random.Generator, fitness: float, removes_device: bool, days: int
) -> np.ndarray:
    """Minute counts for one synthetic participant, starting at midnight."""
    minute = np.arange(days * MINUTES_PER_DAY) % MINUTES_PER_DAY
    awake = (minute >= 7 * 60) & (minute < 22 * 60)
    level = np.exp(5.5 + 0.6 * fitness)  # Mean count per awake minute.
    counts = np.where(
        awake,
        rng.gamma(2.0, level / 2.0, minute.size),
        rng.poisson(3.0, minute.size) * (rng.random(minute.size) < 0.05),
    )
    # Short still spells while awake: zero counts but still worn.
    for start in rng.integers(0, minute.size, size=days * 8):
        counts[start : start + rng.integers(5, 40)] = 0.0
    # Device taken off: every night, and for some people during the day too.
    for day in range(days):
        midnight = day * MINUTES_PER_DAY
        if rng.random() < 0.7:
            off = midnight + rng.integers(22 * 60, 24 * 60)
            counts[off : off + rng.integers(7 * 60, 9 * 60)] = 0.0
        if removes_device:
            off = midnight + rng.integers(8 * 60, 16 * 60)
            counts[off : off + rng.integers(2 * 60, 6 * 60)] = 0.0
    return np.clip(np.round(counts), 0, 32767)


def write_synthetic_cohort(
    root: Path, n_per_cycle: int = 150, days: int = 4, seed: int = 0
) -> None:
    """Writes a synthetic cohort as NHANES CSV files and mortality files.

    Fitness drives both activity and the chance of dying within 5 years, so
    the activity signal carries information about the label. Participants
    who take the device off during the day are fitter on average, so
    reading non-wear as inactivity points the wrong way.
    """
    rng = np.random.default_rng(seed)
    for suffix, years in (("c", "2003_2004"), ("d", "2005_2006")):
        base = 30000 if suffix == "c" else 40000
        seqn = base + np.arange(n_per_cycle)
        age = rng.integers(40, 86, n_per_cycle)
        sex = rng.integers(1, 3, n_per_cycle)
        fitness = rng.normal(0.0, 1.0, n_per_cycle) - 0.03 * (age - 60)
        removes = rng.random(n_per_cycle) < 1 / (1 + np.exp(-(fitness - 0.3)))

        pd.DataFrame({"SEQN": seqn, "RIDAGEYR": age, "RIAGENDR": sex}).to_csv(
            root / f"DEMO_{suffix.upper()}.csv", index=False
        )
        bmi = np.round(rng.normal(28.0, 5.0, n_per_cycle), 1)
        pd.DataFrame({"SEQN": seqn, "BMXBMI": bmi}).to_csv(
            root / f"BMX_{suffix.upper()}.csv", index=False
        )

        frames = []
        for i in range(n_per_cycle):
            counts = _participant_minutes(rng, fitness[i], removes[i], days)
            clock = np.arange(counts.size)
            frames.append(
                pd.DataFrame(
                    {
                        "SEQN": seqn[i],
                        "PAXSTAT": 1,
                        "PAXCAL": 1,
                        "PAXDAY": clock // MINUTES_PER_DAY % 7 + 1,
                        "PAXN": clock + 1,
                        "PAXHOUR": clock % MINUTES_PER_DAY // 60,
                        "PAXMINUT": clock % 60,
                        "PAXINTEN": counts.astype(int),
                    }
                )
            )
        pd.concat(frames, ignore_index=True).to_csv(
            root / f"PAXRAW_{suffix.upper()}.csv", index=False
        )

        risk = 1 / (1 + np.exp(-(-2.2 + 0.07 * (age - 65) - 1.0 * fitness)))
        lines = []
        for i in range(n_per_cycle):
            if rng.random() < risk[i]:
                status, months = 1, int(rng.integers(1, 60))
            else:
                status, months = 0, int(rng.integers(50, 180))  # Some censored.
            months_text = f"{months:>3}"
            line = f"{seqn[i]:<14}1{status}".ljust(42) + months_text + months_text
            lines.append(line)
        (root / f"NHANES_{years}_MORT_2019_PUBLIC.dat").write_text(
            "\n".join(lines) + "\n"
        )


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def participant_scores(
    patient_ids: list[str], y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[float, float, int]:
    """Averages window probabilities per participant and scores them.

    Returns:
        ROC-AUC, PR-AUC and the number of participants. Both scores are NaN
        when the test participants all share one label.
    """
    frame = pd.DataFrame(
        {
            "pid": patient_ids,
            "y": np.asarray(y_true).ravel(),
            "p": np.asarray(y_prob).ravel(),
        }
    )
    person = frame.groupby("pid").agg(y=("y", "first"), p=("p", "mean"))
    if person["y"].nunique() < 2:
        return float("nan"), float("nan"), len(person)
    return (
        roc_auc_score(person["y"], person["p"]),
        average_precision_score(person["y"], person["p"]),
        len(person),
    )


def _age(dataset: NHANESAccelDataset, patient_id: str) -> float:
    """A participant's age at the interview, NaN if missing."""
    events = dataset.get_patient(patient_id).get_events("demographics")
    try:
        return float(events[0].attr_dict["age"])
    except (IndexError, KeyError, TypeError, ValueError):
        return float("nan")


def run_once(
    dataset: NHANESAccelDataset,
    task_options: dict,
    args: argparse.Namespace,
    seed: int,
) -> dict:
    """Builds the samples, trains the RNN and scores the test participants."""
    task = NHANESAccelMortalityPrediction(
        seq_len=args.seq_len,
        followup_months=60,
        min_age=args.min_age,
        include_demographics=args.demographics,
        **task_options,
    )
    train, val, test = dataset.set_task(
        task, split=PatientSplit(ratios=(0.6, 0.2, 0.2), seed=seed)
    )
    torch.manual_seed(seed)
    model = RNN(
        dataset=train, embedding_dim=args.hidden_dim, hidden_dim=args.hidden_dim
    )
    trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc"], enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(
            train, args.batch_size, shuffle=True, seed=seed
        ),
        val_dataloader=get_dataloader(val, args.batch_size),
        epochs=args.epochs,
        monitor="roc_auc",
        optimizer_params={"lr": args.lr},
    )
    y_true, y_prob, _, patient_ids = trainer.inference(
        get_dataloader(test, args.batch_size), return_patient_ids=True
    )
    roc, pr, n_people = participant_scores(patient_ids, y_true, y_prob)
    # Reference: how well age alone ranks the same test participants.
    ages = [_age(dataset, pid) for pid in patient_ids]
    age_roc, _, _ = participant_scores(patient_ids, y_true, np.asarray(ages))
    n_train_people = len({train[i]["patient_id"] for i in range(len(train))})
    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "age_only_roc_auc": age_roc,
        "windows": len(train) + len(val) + len(test),
        "train_participants": n_train_people,
        "test_participants": n_people,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", help="Folder with the raw NHANES files.")
    parser.add_argument("--n-per-cycle", type=int, default=150)
    parser.add_argument("--days", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=288)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--min-age",
        type=float,
        default=None,
        help="Keep only participants at least this old (the merged PR used 40).",
    )
    parser.add_argument(
        "--demographics",
        action="store_true",
        help="Add age and sex as a second model input.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    args = parse_args(argv)
    workdir = tempfile.TemporaryDirectory()
    if args.root:
        root = Path(args.root)
    else:
        root = Path(workdir.name) / "raw"
        root.mkdir()
        write_synthetic_cohort(root, args.n_per_cycle, args.days)
        print(f"Wrote a synthetic cohort to {root}")
    dataset = NHANESAccelDataset(
        root=str(root), cache_dir=str(Path(workdir.name) / "cache")
    )

    rows = []
    for name, options in ABLATIONS:
        for seed in args.seeds:
            result = run_once(dataset, options, args, seed)
            rows.append({"setting": name, "seed": seed, **result})
            print(f"{name}, seed {seed}: {result}")
    results = pd.DataFrame(rows)
    summary = results.groupby("setting", sort=False).agg(
        roc_auc=("roc_auc", "mean"),
        roc_auc_sd=("roc_auc", "std"),
        pr_auc=("pr_auc", "mean"),
        pr_auc_sd=("pr_auc", "std"),
        age_only_roc_auc=("age_only_roc_auc", "mean"),
        age_only_roc_auc_sd=("age_only_roc_auc", "std"),
        windows=("windows", "mean"),
        train_participants=("train_participants", "mean"),
    )
    print("\nParticipant-level test scores (mean and SD over seeds):")
    print(summary.round(3).to_string())
    workdir.cleanup()
    return summary


if __name__ == "__main__":
    main()
