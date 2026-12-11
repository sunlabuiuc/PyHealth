"""JointSeqImage on PhysioNet 2019 early sepsis prediction.

Benchmarks :class:`~pyhealth.models.JointSeqImage` (Chen et al., AAAI 2025) on
:class:`~pyhealth.datasets.PhysioNet2019Dataset` via
:class:`~pyhealth.tasks.PhysioNet2019Sepsis`.

Supports both random patient-level 8:1:1 splitting (matching the Raindrop /
ViTST / JointSeqImage P19 protocol) and cross-hospital generalization
(Hospital A train/val -> Hospital B test, or vice versa), as well as Layer 2
missingness comparison (``--missing-mode raw`` vs ``vital_ffill``).

Also reports a **length-only lower-bound baseline** (predicting sepsis from
pre-onset sequence length alone) so gains from physiological measurements are
separated from the truncation-length shortcut induced by pre-onset censoring.

Usage::

    # Quick laptop smoke test (random split, tiny random Swin, 1 epoch):
    python examples/joint_seq_image_physionet2019_sepsis.py \\
        --root data/physionet2019 --tiny

    # Cross-hospital generalization (train/val Hospital A -> test Hospital B):
    python examples/joint_seq_image_physionet2019_sepsis.py \\
        --root data/physionet2019 --split-mode hospital --train-hospital A

    # Compare Layer 2 missingness strategy (vital-only short-window ffill):
    python examples/joint_seq_image_physionet2019_sepsis.py \\
        --root data/physionet2019 --missing-mode vital_ffill --clean-clinical-units

Cohort & Reference Results
--------------------------
On the full 40,336-stay PhysioNet 2019 release (``clean_clinical_units=True``,
``outlier_sd=5.0``, z-score stats fitted strictly on pre-onset training hours):

- **Default ``max_stay_hours=60`` (Raindrop P19 parity)**: 38,739 eligible
  stays (1,561 septic, 4.03%; Hospital A: 19,540 / 5.12%; Hospital B:
  19,199 / 2.92%). Excludes admission-positive stays, 2 non-septic stays with
  no dynamic observations, and 65 septic stays whose only pre-onset hour is
  all-``NaN``. Pre-onset median length is 20 h (septic) vs 38 h (non-septic).
- **``max_stay_hours=None`` (all stays, last 60 h)**: 39,843 stays (2,441
  septic, 6.13%). Median length is 39 h for both septic and non-septic stays,
  removing the truncation-length shortcut (length-only AUROC drops from 0.689
  to 0.438 on Hospital B).

Reference test metrics (seed 1, Apple Silicon MPS):

1. Compact ``JointSeqImage`` ablation (separate laptop benchmark using a
   random-init 64 x 64 Swin ``embed_dim=32``, ``depths=[2, 2]``,
   ``num_heads=[2, 4]``, ``hidden_dim=64``, 2 GRU layers, ``batch_size=64``,
   ``lr=2e-4``, ``swin_lr=1e-4``, ``max_upsample=4``, ``--single-pass``,
   4 epochs on a 6,000 train / 1,500 val / 3,891 test subsample, ~2.8 min/run;
   the script defaults below run full-cohort ``SWIN_BASE_IN22K`` at 384 x 384)::

       protocol               length-only AUROC   test AUROC   test AUPRC
       random 8:1:1 (raw)     0.7062              0.8084       0.2380
       random 8:1:1 (ffill)   0.7062              0.8045       0.2348
       hospital A->B (raw)    0.7321              0.7741       0.1951

   To run the full pretrained ``Swin-Base-IN22k`` model on a GPU::

       python examples/joint_seq_image_physionet2019_sepsis.py \\
           --root data/physionet2019 --split-mode random --missing-mode raw \\
           --clean-clinical-units --image-size 384 --epochs 5 \\
           --batch-size 32 --max-upsample 4 --lr 1e-4 --swin-lr 2e-5 \\
           --single-pass --seed 1

2. Full-cohort Layer 2 missingness ablation (all 38,739 / 39,843 stays;
   ``HistGradientBoostingClassifier`` on per-stay summaries without length,
   and 2-layer PyTorch GRU on MPS, test AUROC / AUPRC)::

       protocol (test stays)       naive zero-fill   raw + mask/dt   vital_ffill + mask/dt
       random cap60  (3,891) GBDT  0.8939 / 0.4321   0.9090 / 0.6219 0.9101 / 0.6270
       random cap60  (3,891) GRU   0.8789 / 0.4733   0.9066 / 0.5686 0.9104 / 0.5549
       hosp A->B 60h (19,199) GBDT 0.7436 / 0.1183   0.8151 / 0.3766 0.8206 / 0.3781
       hosp A->B all (19,748) GBDT 0.7279 / 0.1227   0.8814 / 0.4817 0.8818 / 0.5029
       hosp A->B all (19,748) GRU  0.8152 / 0.3199   0.8392 / 0.4620 0.8461 / 0.4487
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from pyhealth.datasets import PhysioNet2019Dataset, get_dataloader
from pyhealth.metrics.binary import binary_metrics_fn
from pyhealth.models import JointSeqImage
from pyhealth.models.joint_seq_image import SWIN_BASE_IN22K
from pyhealth.tasks import (
    PhysioNet2019Sepsis,
    physionet2019_sepsis_statistics,
    summarize_physionet2019_cohort,
)

TINY_SWIN = {
    "embed_dim": 16,
    "depths": [1, 1],
    "num_heads": [1, 2],
    "window_size": 4,
}


def random_patient_split(
    patient_ids: list[str], seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Deterministic 8:1:1 patient-level train / val / test split."""
    ordered = sorted(str(pid) for pid in patient_ids)
    perm = np.random.default_rng(seed).permutation(len(ordered))
    n_train = int(len(ordered) * 0.8)
    n_val = int(len(ordered) * 0.1)
    train_ids = [ordered[i] for i in perm[:n_train]]
    val_ids = [ordered[i] for i in perm[n_train : n_train + n_val]]
    test_ids = [ordered[i] for i in perm[n_train + n_val :]]
    return train_ids, val_ids, test_ids


def hospital_patient_split(
    dataset: PhysioNet2019Dataset,
    train_hospital: str,
    val_ratio: float,
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    """Split train_hospital IDs into train/val and hold out the other site.

    Computing the patient-ID split before :func:`physionet2019_sepsis_statistics`
    ensures neither validation nor held-out hospital stays inform scaling.
    """
    target = train_hospital.upper()
    rows = (
        dataset.global_event_df.filter(pl.col("event_type") == "patients")
        .select(
            pl.col("patient_id"),
            pl.col("patients/hospital").alias("hospital"),
        )
        .collect()
    )
    train_pool = sorted(
        rows.filter(pl.col("hospital") == target)["patient_id"].to_list()
    )
    test_ids = sorted(
        rows.filter(pl.col("hospital") != target)["patient_id"].to_list()
    )
    if not train_pool or not test_ids:
        raise ValueError(
            "Cross-hospital split requires samples from both Hospital A and B."
        )
    perm = np.random.default_rng(seed).permutation(len(train_pool))
    n_val = round(len(train_pool) * val_ratio)
    if val_ratio > 0 and n_val == 0 and len(train_pool) > 1:
        n_val = 1
    if n_val >= len(train_pool):
        n_val = len(train_pool) - 1
    val_ids = [train_pool[i] for i in perm[:n_val]]
    train_ids = [train_pool[i] for i in perm[n_val:]]
    return train_ids, val_ids, test_ids


def subset_by_patient_ids(samples, patient_ids: list[str]):
    """Self-contained SampleDataset view for a list of patient IDs."""
    index = samples.patient_to_index
    chosen = [
        i for pid in sorted(set(patient_ids)) if pid in index for i in index[pid]
    ]
    return samples.subset(chosen)


def length_only_baseline(samples) -> dict[str, float]:
    """Lower-bound baseline predicting sepsis strictly from shorter ``seq_length``.

    Under pre-onset truncation, septic stays tend to be shorter than non-septic
    stays. Reporting this baseline shows how much AUROC / AUPRC comes from
    sequence length alone before any clinical features are modeled.
    """
    lengths = np.array(
        [int(samples[i]["seq_length"]) for i in range(len(samples))],
        dtype=np.float64,
    )
    y_true = np.array(
        [int(samples[i]["sepsis"].item()) for i in range(len(samples))],
        dtype=np.float64,
    )
    if len(np.unique(y_true)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    # Shorter sequence -> higher sepsis score, rescaled to [0, 1].
    max_len = max(float(lengths.max()), 1.0)
    y_prob = 1.0 - (lengths / max_len)
    scores = binary_metrics_fn(y_true, y_prob, metrics=["roc_auc", "pr_auc"])
    return {k: float(v) for k, v in scores.items()}


def to_tensors(samples) -> dict[str, torch.Tensor]:
    """Materialize a SampleDataset split into stacked tensors."""
    batch = next(iter(get_dataloader(samples, batch_size=len(samples))))
    return {k: batch[k] for k in ("x", "x_time", "sepsis")}


def batches(data: dict[str, torch.Tensor], order: torch.Tensor, size: int):
    for start in range(0, len(order), size):
        index = order[start : start + size]
        yield {k: v[index] for k, v in data.items()}


@torch.no_grad()
def evaluate(
    model: JointSeqImage, data: dict[str, torch.Tensor], size: int
) -> dict[str, float]:
    model.eval()
    probs = [
        model(**batch)["y_prob"].cpu()
        for batch in batches(data, torch.arange(len(data["sepsis"])), size)
    ]
    y_prob = torch.cat(probs).view(-1).numpy()
    y_true = data["sepsis"].view(-1).numpy()
    if len(np.unique(y_true)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    scores = binary_metrics_fn(y_true, y_prob, metrics=["roc_auc", "pr_auc"])
    return {k: float(v) for k, v in scores.items()}


def upsampled_order(
    labels: torch.Tensor,
    generator: torch.Generator,
    max_upsample: int = 4,
) -> torch.Tensor:
    """Every negative once and positives repeated (capped by ``max_upsample``)."""
    labels = labels.view(-1)
    pos = torch.nonzero(labels == 1).view(-1)
    neg = torch.nonzero(labels == 0).view(-1)
    repeats = max(len(neg) // max(len(pos), 1), 1)
    if max_upsample > 0:
        repeats = min(repeats, max_upsample)
    order = torch.cat([neg, pos.repeat(repeats)])
    return order[torch.randperm(len(order), generator=generator)]


def _cap_split(samples, limit: int, seed: int):
    if len(samples) <= limit:
        return samples
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(samples), size=limit, replace=False).tolist())
    return samples.subset(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="PhysioNet 2019 folder.")
    parser.add_argument("--cache-dir", default=None, help="PyHealth cache dir.")
    parser.add_argument(
        "--output", default="joint_seq_image_p19", help="Results folder."
    )
    parser.add_argument(
        "--split-mode",
        choices=("random", "hospital"),
        default="random",
        help="random (8:1:1) or hospital (cross-site A<->B).",
    )
    parser.add_argument(
        "--train-hospital",
        choices=("A", "B"),
        default="A",
        help="Training/val hospital when --split-mode hospital.",
    )
    parser.add_argument(
        "--missing-mode",
        choices=("raw", "vital_ffill"),
        default="raw",
        help="Layer 2 missingness strategy.",
    )
    parser.add_argument("--vital-ffill-window", type=int, default=4)
    parser.add_argument(
        "--max-stay-hours",
        type=int,
        default=60,
        help="Raindrop <60h cohort cap (set <=0 to keep all stays).",
    )
    parser.add_argument(
        "--clean-clinical-units",
        action="store_true",
        help="Harmonize Temp (F->C), FiO2 (%->frac), and impossible vitals.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--image-type", default="line")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--image-model", default=SWIN_BASE_IN22K)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-upsample",
        type=int,
        default=4,
        help="Cap positive-class repeat factor (0 for full 1:1 upsampling).",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--swin-lr", type=float, default=2e-5)
    parser.add_argument("--single-pass", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Fast smoke test with a tiny random Swin and 1 epoch.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    max_stay_hours = args.max_stay_hours if args.max_stay_hours > 0 else None

    # dev=True loads only the first 1,000 patients (Hospital A in full P19),
    # so hospital split loads both sites and caps splits under --tiny instead.
    use_dev = args.tiny and args.split_mode == "random"
    dataset = PhysioNet2019Dataset(
        root=args.root,
        download=True,
        cache_dir=args.cache_dir,
        dev=use_dev,
    )

    if args.split_mode == "random":
        train_ids, val_ids, test_ids = random_patient_split(
            list(dataset.unique_patient_ids), args.seed
        )
    else:
        train_ids, val_ids, test_ids = hospital_patient_split(
            dataset, args.train_hospital, val_ratio=0.1, seed=args.seed
        )

    mean, std = physionet2019_sepsis_statistics(
        dataset,
        patient_ids=train_ids,
        max_stay_hours=max_stay_hours,
        clean_clinical_units=args.clean_clinical_units,
    )
    task = PhysioNet2019Sepsis(
        mean=mean,
        std=std,
        max_stay_hours=max_stay_hours,
        outlier_sd=5.0,
        missing_mode=args.missing_mode,
        vital_ffill_window=args.vital_ffill_window,
        clean_clinical_units=args.clean_clinical_units,
    )
    samples = dataset.set_task(task)
    cohort = summarize_physionet2019_cohort(samples)
    print("cohort", json.dumps(cohort))

    train_ds = subset_by_patient_ids(samples, train_ids)
    val_ds = subset_by_patient_ids(samples, val_ids)
    test_ds = subset_by_patient_ids(samples, test_ids)
    if args.tiny and args.split_mode == "hospital":
        train_ds = _cap_split(train_ds, 400, args.seed)
        val_ds = _cap_split(val_ds, 100, args.seed + 1)
        test_ds = _cap_split(test_ds, 400, args.seed + 2)

    baseline_scores = length_only_baseline(test_ds)
    print("length_only_baseline (test)", json.dumps(baseline_scores))

    train, val, test = (
        to_tensors(part) for part in (train_ds, val_ds, test_ds)
    )
    print(
        f"train / val / test stays: {len(train['sepsis'])} / "
        f"{len(val['sepsis'])} / {len(test['sepsis'])}"
    )

    model = JointSeqImage(
        samples,
        image_type=args.image_type,
        image_size=64 if args.tiny else args.image_size,
        image_model=None if args.tiny else args.image_model,
        swin_config=TINY_SWIN if args.tiny else None,
        time_range=(0.0, float(task.max_length)),
    ).to(device)
    swin = [
        p for n, p in model.named_parameters() if n.startswith("image_encoder.")
    ]
    rest = [
        p
        for n, p in model.named_parameters()
        if not n.startswith(("image_encoder.", "discriminator."))
    ]
    optimizer = torch.optim.AdamW(
        [{"params": swin, "lr": args.swin_lr}, {"params": rest, "lr": args.lr}]
    )
    d_optimizer = torch.optim.AdamW(model.discriminator.parameters(), lr=args.lr)
    g_optimizer = (
        None
        if args.single_pass
        else torch.optim.AdamW(model.generator_parameters(), lr=args.lr)
    )

    generator = torch.Generator().manual_seed(args.seed)
    epochs = 1 if args.tiny else args.epochs
    best, history = None, []
    tag = f"{args.split_mode}_{args.missing_mode}_seed{args.seed}"
    checkpoint = output / f"{tag}.pt"

    for epoch in range(epochs):
        start = time.time()
        order = upsampled_order(train["sepsis"], generator, args.max_upsample)
        losses = []
        for step, batch in enumerate(batches(train, order, args.batch_size)):
            losses.append(
                model.train_step(batch, optimizer, d_optimizer, g_optimizer)
            )
            if step % 50 == 0:
                print(
                    f"epoch {epoch} step {step}/{len(order) // args.batch_size} "
                    f"{losses[-1]}",
                    flush=True,
                )
        model.update_clusters()
        val_scores = evaluate(model, val, 2 * args.batch_size)
        record = {
            "epoch": epoch,
            "minutes": (time.time() - start) / 60,
            "loss": {
                k: float(np.mean([entry[k] for entry in losses]))
                for k in losses[0]
            },
            "val": val_scores,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        val_auc = val_scores["roc_auc"]
        best_auc = float("-inf") if best is None else best["val"]["roc_auc"]
        if best is None or (
            np.isfinite(val_auc)
            and (not np.isfinite(best_auc) or val_auc > best_auc)
        ):
            best = record
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    test_scores = evaluate(model, test, 2 * args.batch_size)
    result = {
        "split_mode": args.split_mode,
        "missing_mode": args.missing_mode,
        "seed": args.seed,
        "cohort": cohort,
        "length_only_baseline": baseline_scores,
        "best_epoch": best["epoch"],
        "val": best["val"],
        "test": test_scores,
        "history": history,
        "args": vars(args),
    }
    (output / f"{tag}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print("test", json.dumps(test_scores))


if __name__ == "__main__":
    main()
