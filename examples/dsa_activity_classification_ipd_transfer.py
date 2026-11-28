"""DSA activity classification with IPD adaptive transfer: reproduction + ablations.

Contributors: Yang Li (yangl32)
Paper: Zhang et al., "Daily Physical Activity Monitoring: Adaptive Learning
    from Multi-source Motion Sensor Data", CHIL 2024 (PMLR 248:39-54).
    https://proceedings.mlr.press/v248/zhang24a.html

Pipeline: ``DSADataset`` -> ``DSAActivityClassification`` (target sensor plus
paired source sensors) -> ``IPDTransfer`` (IPD estimation, ordered source
pre-training) -> fine-tuning with ``Trainer`` -> accuracy on unseen subjects.

Experimental setup
------------------
- Data: UCI DSA, 19 activities x 8 subjects x 60 five-second segments.
  Target sensor ``left_arm`` (a wrist-worn device at home); the other four
  units are the lab-only sources.
- Split by subject, re-drawn for every seed: 5 training subjects, 1
  validation subject (model selection), 2 test subjects never seen in
  pre-training or fine-tuning. Test accuracy is the paper's RCC.
- Model: ``IPDTransfer`` with the ResNet backbone, Adam. Source pre-training
  ``--source-epochs`` per sensor at ``eta_0 = 5e-4``; target fine-tuning
  ``--target-epochs`` at 1e-3, keeping the best validation epoch.
- IPD: DTW on min-max scaled channels, 1,000 bootstrap samples, computed on
  ``--max-pairs`` random training pairs.

Experiments (``--experiments``)
-------------------------------
``reproduce``
    No Transfer vs. IPD transfer (paper Table 1, one backbone).
``lr_decay`` (new)
    Eq. 5 can be read as decaying the rate by ``1 - lambda`` after *every*
    epoch (``per_epoch``, which leaves ~1e-7 of the rate after 50 epochs) or
    once per source (``per_domain``). The paper does not compare the two.
``order`` (new)
    Decreasing IPD (paper: most similar source last) vs. *increasing* IPD
    (most similar source first). The paper only compares against random.
``modalities`` (new, task configuration)
    Which channels the target and sources keep: accelerometer only (what
    most consumer wearables expose), accelerometer + gyroscope, or all nine.
    Run for both No Transfer and IPD transfer, to see whether transfer helps
    more when the target has fewer channels.

Findings (3 seeds, real DSA, ``--source-epochs 15 --target-epochs 40``)
-----------------------------------------------------------------------
Test accuracy on the 2 unseen subjects, mean +- std over seeds 0, 1, 2::

    experiment   configuration                    accuracy
    reproduce    No Transfer                      0.639 +- 0.063
    reproduce    IPD transfer                     0.669 +- 0.087
    lr_decay     per_domain                       0.669 +- 0.087
    lr_decay     per_epoch (Eq. 5 literal)        0.702 +- 0.004
    order        decreasing IPD (paper)           0.669 +- 0.087
    order        increasing IPD                   0.624 +- 0.048
    modalities   acc       / No Transfer          0.376 +- 0.046
    modalities   acc       / IPD transfer         0.473 +- 0.066
    modalities   acc+gyro  / No Transfer          0.512 +- 0.024
    modalities   acc+gyro  / IPD transfer         0.534 +- 0.036
    modalities   all       / No Transfer          0.639 +- 0.063
    modalities   all       / IPD transfer         0.669 +- 0.087

1. IPD transfer beats No Transfer by 3.0 points (2 of 3 seeds). The paper's
   ~95% is not reached: splitting by subject is much harder than the paper's
   numbers suggest.
2. The literal per-epoch decay is the most accurate and by far the most
   stable setting here (std 0.4 points), although in a 50-epoch LSTM pilot it
   stalled training. Which reading is better depends on the epochs per source.
3. Visiting the most similar source *first* costs 4.4 points, supporting the
   paper's "most similar last" order beyond its random-order comparison.
4. Transfer helps most when the target has fewer channels: +9.7 points with
   the accelerometer only, +2.2 with acc + gyro, +3.0 with all nine. Lab
   sensors are most useful for the cheapest wearables.

Run with ``--synthetic`` for a 1-minute smoke test that needs no download
(numbers on synthetic data are not meaningful).

Usage::

    python examples/dsa_activity_classification_ipd_transfer.py --synthetic
    python examples/dsa_activity_classification_ipd_transfer.py \\
        --root /path/to/dsa --download --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import DSADataset, SubjectSplit, get_dataloader
from pyhealth.models import IPDTransfer
from pyhealth.tasks import DSAActivityClassification
from pyhealth.trainer import Trainer

SUBJECTS = [f"p{i}" for i in range(1, 9)]
MODALITY_SETS = {
    "acc": ["acc"],
    "acc+gyro": ["acc", "gyro"],
    "all": ["acc", "gyro", "mag"],
}


def make_synthetic_dsa(root: Path, n_subjects: int = 4, n_activities: int = 3,
                       n_segments: int = 6, seed: int = 0) -> None:
    """Writes a tiny DSA-shaped folder: class-specific sinusoids per sensor.

    Args:
        root: Output folder (receives ``data/aNN/pN/sNN.txt``).
        n_subjects: Number of subjects.
        n_activities: Number of activities (labels).
        n_segments: Segments per subject and activity.
        seed: Random seed.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(125) / 25.0
    sensor_noise = [0.3, 0.5, 0.2, 0.8, 1.0]  # left_arm (index 2) is cleanest
    for a in range(1, n_activities + 1):
        for p in range(1, n_subjects + 1):
            folder = root / "data" / f"a{a:02d}" / f"p{p}"
            folder.mkdir(parents=True, exist_ok=True)
            for s in range(1, n_segments + 1):
                phase = rng.uniform(0, 2 * np.pi)
                base = np.sin(2 * np.pi * a * 0.5 * t + phase)
                cols = []
                for noise in sensor_noise:
                    for c in range(9):
                        cols.append(base * (1 + 0.1 * c)
                                    + rng.normal(scale=noise, size=t.shape))
                np.savetxt(folder / f"s{s:02d}.txt", np.stack(cols, 1),
                           delimiter=",", fmt="%.4f")


def run_one(base: DSADataset, seed: int, modalities: list[str], transfer: bool,
            args: argparse.Namespace, lr_decay: str = "per_domain",
            order: str = "ipd") -> dict:
    """Trains and evaluates one configuration for one seed.

    Args:
        base: The loaded DSA dataset.
        seed: Seed for the subject split, initialisation and training.
        modalities: Channels kept for every sensor.
        transfer: Whether to pre-train on the source sensors.
        args: Command-line options (epochs, device, ...).
        lr_decay: ``"per_domain"`` or ``"per_epoch"``.
        order: ``"ipd"`` or ``"reverse"``.

    Returns:
        Test accuracy, IPD report and timing.
    """
    rng = np.random.default_rng(seed)
    subjects = [s for s in SUBJECTS if s in set(base.unique_patient_ids)]
    perm = list(rng.permutation(subjects))
    n_test = 2 if len(perm) >= 6 else 1
    test, val, train = perm[:n_test], perm[n_test:n_test + 1], perm[n_test + 1:]
    task = DSAActivityClassification(
        target_sensor=args.target, source_sensors="others", modalities=modalities
    )
    train_ds, val_ds, test_ds = base.set_task(
        task, split=SubjectSplit((train, val, test)), num_workers=args.num_workers
    )
    torch.manual_seed(seed)
    model = IPDTransfer(train_ds, backbone=args.backbone).to(args.device)
    t0 = time.time()
    report = None
    if transfer:
        report = model.pretrain_on_sources(
            train_ds,
            epochs=args.source_epochs,
            metric=args.metric,
            lr_decay=lr_decay,
            order=order,
            max_pairs=args.max_pairs,
            source_names=task.source_sensors,
            seed=seed,
        )
    trainer = Trainer(model=model, metrics=["accuracy"], device=args.device,
                      enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(train_ds, 64, shuffle=True, seed=seed),
        val_dataloader=get_dataloader(val_ds, 256),
        epochs=args.target_epochs,
        optimizer_params={"lr": 1e-3},
        monitor="accuracy",
    )
    acc = trainer.evaluate(get_dataloader(test_ds, 256))["accuracy"]
    return {"accuracy": float(acc), "ipd": report, "seconds": time.time() - t0,
            "test_subjects": test}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="./dsa", help="DSA folder")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--synthetic", action="store_true",
                        help="use a tiny generated dataset (smoke test)")
    parser.add_argument("--experiments", nargs="+",
                        default=["reproduce", "lr_decay", "order", "modalities"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--target", default="left_arm")
    parser.add_argument("--backbone", default="resnet")
    parser.add_argument("--metric", default="dtw")
    parser.add_argument("--max-pairs", type=int, default=1000)
    parser.add_argument("--source-epochs", type=int, default=15)
    parser.add_argument("--target-epochs", type=int, default=40)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--out", default="dsa_ipd_results")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.synthetic:
        args.root = tempfile.mkdtemp(prefix="dsa_synth_")
        make_synthetic_dsa(Path(args.root))
        args.source_epochs, args.target_epochs = 2, 3
        args.metric, args.max_pairs, args.seeds = "euclidean", 200, args.seeds[:1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = DSADataset(root=args.root, download=args.download,
                      cache_dir=str(out / "cache"))

    # (experiment, configuration name, modalities, transfer, lr_decay, order)
    configs = []
    if "reproduce" in args.experiments:
        configs += [("reproduce", "No Transfer", "all", False, None, None),
                    ("reproduce", "IPD transfer", "all", True, "per_domain", "ipd")]
    if "lr_decay" in args.experiments:
        configs += [("lr_decay", "per_domain", "all", True, "per_domain", "ipd"),
                    ("lr_decay", "per_epoch (Eq. 5 literal)", "all", True,
                     "per_epoch", "ipd")]
    if "order" in args.experiments:
        configs += [("order", "decreasing IPD (paper)", "all", True,
                     "per_domain", "ipd"),
                    ("order", "increasing IPD", "all", True, "per_domain",
                     "reverse")]
    if "modalities" in args.experiments:
        for name in MODALITY_SETS:
            configs += [("modalities", f"{name} / No Transfer", name, False,
                         None, None),
                        ("modalities", f"{name} / IPD transfer", name, True,
                         "per_domain", "ipd")]

    cache: dict = {}
    rows = []
    for exp, name, mods, transfer, decay, order in configs:
        key = (mods, transfer, decay, order)
        if key not in cache:
            cache[key] = [
                run_one(base, seed, MODALITY_SETS[mods], transfer, args,
                        decay or "per_domain", order or "ipd")
                for seed in args.seeds
            ]
        accs = [r["accuracy"] for r in cache[key]]
        rows.append({"experiment": exp, "config": name, "accuracies": accs,
                     "mean": float(np.mean(accs)), "std": float(np.std(accs)),
                     "runs": cache[key]})
        print(f"[{exp}] {name}: {np.mean(accs):.4f} +- {np.std(accs):.4f}")

    lines = ["| experiment | configuration | test accuracy (mean +- std) |",
             "|---|---|---|"]
    lines += [f"| {r['experiment']} | {r['config']} | "
              f"{r['mean']:.4f} +- {r['std']:.4f} |" for r in rows]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
