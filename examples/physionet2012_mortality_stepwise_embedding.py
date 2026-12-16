"""PhysioNet 2012 in-hospital mortality: step-wise embedding ablation.

Authors: Dheer Toprani, Jun Ou (Georgia Tech, CSE 6250 project).

Paper: Kuznetsova et al., "On the Importance of Step-wise Embeddings for
Heterogeneous Clinical Time-Series", ML4H 2023,
https://proceedings.mlr.press/v225/kuznetsova23a.html

The paper changes only the encoder of a single time step and keeps the rest of
the model fixed. This script runs that ablation with
:class:`~pyhealth.tasks.StepWiseMortality` and
:class:`~pyhealth.models.StepWiseTransformer` on PhysioNet 2012 Set A: predict
in-hospital death from the first 48 hours of each ICU stay.

Arms (the step encoder is the only thing that changes):

* ``backbone``: identity over the concatenated values and mask (width 72).
* ``raw``: one linear layer over the values and mask.
* ``direct``: a feature tokenizer and FT-Transformer per hour.
* ``grouped``: one FT-Transformer per organ group
  (:data:`~pyhealth.tasks.ORGAN_GROUPS`), merged by attention.
* ``grouped_shared``: ``grouped`` with one Transformer shared by all groups,
  a capacity control between ``direct`` and ``grouped``.

Setup:

1. load :class:`~pyhealth.datasets.PhysioNet2012Dataset` and keep the labeled
   Set A stays with at least one usable observation in the first 48 hours
   (Sets B and C are held out, even when the root also holds them),
2. split them 70/15/15 by patient, stratified on the label,
3. fit the normalization on the training patients only
   (:func:`~pyhealth.tasks.physionet2012_normalization`),
4. build samples with :class:`~pyhealth.tasks.StepWiseMortality`,
5. forward fill missing hours per batch (the mask still marks them missing),
6. train each arm with the ``Trainer`` (best epoch by validation AUPRC) and
   report test AUPRC and AUROC.

Every arm shares one recipe: 30 epochs, patience 5, batch 32, lr 1e-3,
embedding 32, 2 heads, ``ftt_layers=1``, ``num_layers=1``, dropout 0.1.

Results (real Set A, split seed 0: 2,797 / 600 / 600 stays, 83 test deaths;
test AUPRC and AUROC, mean +/- SD over training seeds 1111, 2222 and 3333).
They come from our original runs of this recipe; reruns of this script land
within the seed spread but not bit for bit (seed 1111: raw 0.392 vs 0.390,
backbone 0.387 vs 0.397)::

    arm             params   AUPRC            AUROC
    backbone        67,409   0.381 +/- 0.014  0.787 +/- 0.004
    raw             16,945   0.400 +/- 0.010  0.813 +/- 0.010
    direct          30,801   0.408 +/- 0.008  0.817 +/- 0.003
    grouped_shared  44,017   0.443 +/- 0.028  0.819 +/- 0.010
    grouped        132,945   0.429 +/- 0.015  0.820 +/- 0.005

Findings: on 600 test stays, the arms are within the patient-sampling noise
(paired bootstrap 95% intervals about +/- 0.10 AUPRC wide), so Set A alone
does not separate them. In a separate analysis of the same checkpoints on the
challenge's held-out Sets B and C (7,990 stays, never trained on; not run by
this script), ``direct`` beat ``raw`` by +0.033 AUPRC (paired bootstrap 95% CI
+0.019 to +0.046) and ``grouped`` trailed ``direct`` by 0.036 (-0.052 to
-0.020). The paper reports a grouping gain on HiRID but not clearly on
MIMIC-III; its cohorts and organ map differ from ours, so absolute numbers do
not compare.

Usage::

    # no data needed: a small random cohort in a temp dir, 2 epochs per arm
    python examples/physionet2012_mortality_stepwise_embedding.py --synthetic

    # real Set A, one run per training seed (downloaded to --root on first
    # use; open access, about 50 MB)
    for seed in 1111 2222 3333; do
        python examples/physionet2012_mortality_stepwise_embedding.py \
            --root data/physionet2012 --download --seed "$seed"
    done

The synthetic mode only checks that the pipeline runs; its scores mean nothing.
"""

from __future__ import annotations

import argparse
import random
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from pyhealth.datasets import PhysioNet2012Dataset, get_dataloader
from pyhealth.models import StepWiseTransformer
from pyhealth.tasks import (
    StepWiseMortality,
    group_indices,
    physionet2012_normalization,
)
from pyhealth.tasks.physionet2012_inhospital_mortality import (
    LAB_VARIABLES,
    MORTALITY_VARIABLES,
)
from pyhealth.trainer import Trainer

ARMS = {
    "backbone": {"mode": "backbone", "embedding_dim": 2 * len(MORTALITY_VARIABLES)},
    "raw": {"mode": "raw"},
    "direct": {"mode": "direct"},
    "grouped": {"mode": "grouped"},
    "grouped_shared": {"mode": "grouped", "share_group_encoder": True},
}
"""Arm name -> :class:`StepWiseTransformer` options that differ from the recipe."""


# ---------------------------------------------------------------- synthetic data
def write_synthetic_root(root: Path, n_stays: int = 120, seed: int = 0) -> None:
    """Write ``n_stays`` random records in the raw PhysioNet 2012 layout (set-a).

    The chance of dying grows with a hidden severity that also raises the
    measured values, so there is a weak signal to learn. Smoke test only.
    """
    rng = np.random.default_rng(seed)
    folder = root / "set-a"
    folder.mkdir(parents=True)
    outcomes = ["RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death"]
    for i in range(n_stays):
        record_id = 100000 + i
        severity = rng.normal()
        died = int(rng.random() < 1 / (1 + np.exp(-(severity - 0.8))))
        lines = [
            "Time,Parameter,Value",
            f"00:00,RecordID,{record_id}",
            f"00:00,Age,{int(rng.integers(20, 90))}",
            f"00:00,Gender,{int(rng.integers(0, 2))}",
            f"00:00,Height,{float(rng.normal(170, 10)):.0f}",
            f"00:00,ICUType,{int(rng.integers(1, 5))}",
            "00:00,Weight,80",
        ]
        for variable in MORTALITY_VARIABLES:
            n_obs = int(rng.integers(3, 9)) if variable in LAB_VARIABLES else 20
            for minute in sorted(rng.integers(0, 48 * 60, n_obs)):
                value = 50 + 10 * severity + rng.normal(scale=5)
                lines.append(
                    f"{minute // 60:02d}:{minute % 60:02d},{variable},{value:.2f}"
                )
        (folder / f"{record_id}.txt").write_text("\n".join(lines) + "\n")
        outcomes.append(f"{record_id},10,3,5,-1,{died}")
    (root / "Outcomes-a.txt").write_text("\n".join(outcomes) + "\n")


# ------------------------------------------------------------------------ data
def split_patients(dataset: PhysioNet2012Dataset, seed: int) -> dict[str, list[str]]:
    """Stratified 70/15/15 split of the Set A stays the task keeps.

    A stay is kept when it is in Set A, its label is 0 or 1 and it has a
    finite, non-negative observation of one of the 36 series in the first 48
    hours, which is what :class:`StepWiseMortality` requires. On Set A this
    drops 3 of 4,000 stays.
    """
    events = dataset.global_event_df
    labels = (
        events.filter(pl.col("event_type") == "patients", pl.col("patients/set") == "a")
        .select(
            "patient_id",
            pl.col("patients/in_hospital_death").cast(pl.Float64).alias("label"),
        )
        .filter(pl.col("label").is_in([0.0, 1.0]))
    )
    usable = (
        events.filter(pl.col("event_type") == "events")
        .filter(
            pl.col("events/parameter").is_in(list(MORTALITY_VARIABLES)),
            pl.col("events/value").cast(pl.Float64).is_finite(),
            pl.col("events/value").cast(pl.Float64) >= 0,
            pl.col("events/minutes").cast(pl.Int64).is_between(0, 48 * 60 - 1),
        )
        .select("patient_id")
        .unique()
    )
    df = labels.join(usable, on="patient_id").collect().sort("patient_id")
    ids = df["patient_id"].to_list()
    y = df["label"].cast(pl.Int64).to_list()
    train, rest, _, y_rest = train_test_split(
        ids, y, test_size=0.3, stratify=y, random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def forward_fill(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Carry the last observed value of each series into later empty hours.

    Works on ``[batch, hour, feature]`` tensors. Hours before the first
    observation keep their input value (0, the training median after
    normalization).
    """
    seen = mask > 0
    steps = torch.arange(values.shape[1], device=values.device).view(1, -1, 1)
    latest = torch.gather(values, 1, torch.cummax((steps + 1) * seen, dim=1).indices)
    return torch.where(seen.cummax(dim=1).values, latest, values)


class FilledLoader:
    """A dataloader view that forward fills ``measurements`` in every batch."""

    def __init__(self, loader: DataLoader) -> None:
        self.loader = loader
        self.batch_size = loader.batch_size  # logged by Trainer.train

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for batch in self.loader:
            yield {
                **batch,
                "measurements": forward_fill(batch["measurements"], batch["observed"]),
            }


# ------------------------------------------------------------------- one arm
def run_arm(parts: dict, name: str, args: argparse.Namespace) -> dict:
    """Train one arm on the training split and score it on the test split."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    loaders = {
        k: FilledLoader(
            get_dataloader(
                v,
                batch_size=args.batch_size,
                shuffle=k == "train",
                seed=args.seed if k == "train" else None,
            )
        )
        for k, v in parts.items()
    }
    options = {"embedding_dim": args.embedding_dim, **ARMS[name]}
    if options["mode"] == "grouped":
        options["groups"] = group_indices()
    model = StepWiseTransformer(
        parts["train"], heads=2, ftt_layers=1, num_layers=1, dropout=0.1, **options
    )
    trainer = Trainer(
        model, metrics=["pr_auc", "roc_auc"], device=args.device, enable_logging=False
    )
    trainer.train(
        train_dataloader=loaders["train"],
        val_dataloader=loaders["val"],
        epochs=args.epochs,
        monitor="pr_auc",
        patience=args.patience,
        optimizer_params={"lr": args.lr},
    )
    scores = trainer.evaluate(loaders["test"])
    return {
        "arm": name,
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "auprc": scores["pr_auc"],
        "auroc": scores["roc_auc"],
    }


def run(args: argparse.Namespace, root: str, cache_dir: str | None) -> list[dict]:
    """Build the cohort once, then train and score every requested arm."""
    dataset = PhysioNet2012Dataset(
        root=root,
        cache_dir=cache_dir,
        download=args.download and not args.synthetic,
        sets=("a",),
    )
    split = split_patients(dataset, args.split_seed)
    center, scale = physionet2012_normalization(dataset, patient_ids=split["train"])
    samples = dataset.set_task(StepWiseMortality(center=center, scale=scale))
    parts = {
        k: samples.subset([i for p in ids for i in samples.patient_to_index.get(p, [])])
        for k, ids in split.items()
    }
    print("stays " + " / ".join(f"{k} {len(v)}" for k, v in parts.items()))
    rows = []
    for name in args.arms:
        row = run_arm(parts, name, args)
        print(
            f"{row['arm']:<15} params {row['params']:>7,} "
            f"AUPRC {row['auprc']:.4f} AUROC {row['auroc']:.4f}",
            flush=True,
        )
        rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default="data/physionet2012")
    p.add_argument("--download", action="store_true", help="fetch the data if absent")
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="use a small random cohort instead of the real data (2 epochs)",
    )
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--seed", type=int, default=1111, help="training seed")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--embedding-dim", type=int, default=32)
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.synthetic:
        run(args, args.root, args.cache_dir)
        return
    args.epochs = min(args.epochs, 2)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        write_synthetic_root(Path(tmp) / "raw")
        run(args, str(Path(tmp) / "raw"), str(Path(tmp) / "cache"))


if __name__ == "__main__":  # required: the dataset uses multiprocessing on Windows
    main()
