"""Diffmv vs no imputation for ICU length of stay on eICU.

Each ICU stay has diagnoses, physical exams and drugs, and many stays lack
one or two of them. Both arms train the same predictor (one transformer per
view, view re-weighting); "no imputation" leaves a missing view as a zero
embedding, and Diffmv first fits its diffusion model on the training stays
that have every view and fills the missing views in with it.

Patients are split 6:2:2 as in the paper, and the vocabularies are fitted on
the training patients only. The training settings are the paper's: Adam,
learning rate 1e-3, weight decay 5e-4, batch size 32, 50 epochs. The epoch
with the best validation Cohen's kappa is kept; on the demo the validation
loss is lowest after a few epochs, when the models still predict mostly the
commonest class.

It runs on the open eICU demo (about 2,500 stays, no credentials;
https://physionet.org/content/eicu-crd-demo/2.0.1/), which is about a
hundredth of the full eICU the paper uses, so the numbers check that the
method runs end to end; they do not reproduce the paper::

    python examples/diffmv_eicu.py --root /path/to/eicu-crd-demo/2.0.1

Usage:
    python examples/diffmv_eicu.py --root /path/to/eicu
"""

import argparse
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import PatientSplit, eICUDataset, get_dataloader
from pyhealth.models import Diffmv
from pyhealth.tasks import DiffmvLengthOfStayEICU
from pyhealth.trainer import Trainer

METRICS = ["accuracy", "f1_macro", "cohen_kappa", "roc_auc_weighted_ovr"]


def missing_views(samples) -> dict[str, int]:
    """How many stays (last visits) lack each view."""
    counts = defaultdict(int)
    for i in range(len(samples)):
        sample = samples[i]
        for key in DiffmvLengthOfStayEICU.input_schema:
            counts[key] += int(not sample[key][-1].any())
    return dict(counts)


def run(train, val, test, impute: bool, args, seed: int, output: str) -> dict:
    torch.manual_seed(seed)
    model = Diffmv(train)
    if impute:
        losses = model.fit_diffusion(
            train, epochs=args.diffusion_epochs, batch_size=16, seed=seed
        )
        print(f"  diffusion loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    trainer = Trainer(
        model=model,
        metrics=METRICS,
        device=args.device,
        output_path=output,
        exp_name=f"{'diffmv' if impute else 'no_imputation'}_{seed}",
    )
    trainer.train(
        train_dataloader=get_dataloader(train, 32, shuffle=True, seed=seed),
        val_dataloader=get_dataloader(val, 32),
        epochs=args.epochs,
        optimizer_params={"lr": 1e-3},
        weight_decay=5e-4,
        monitor="cohen_kappa",
        monitor_criterion="max",
        load_best_model_at_last=True,
    )
    scores = trainer.evaluate(get_dataloader(test, 32))
    weights = ", ".join(f"{w:.2f}" for w in model.view_weights.tolist())
    print(f"  view weights {weights}")
    return {metric: float(scores[metric]) for metric in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="eICU CSV folder.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--diffusion-epochs", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        dataset = eICUDataset(
            root=args.root,
            tables=["diagnosis", "physicalexam", "medication"],
            cache_dir=Path(tmp) / "cache",
            num_workers=1,
        )
        scores = defaultdict(list)
        for seed in range(args.seeds):
            train, val, test = dataset.set_task(
                DiffmvLengthOfStayEICU(),
                split=PatientSplit(ratios=(0.6, 0.2, 0.2), seed=seed),
                num_workers=1,
            )
            print(
                f"seed {seed}: {len(train)}/{len(val)}/{len(test)} stays; "
                f"training stays missing each view: {missing_views(train)}"
            )
            for name, impute in (("no imputation", False), ("Diffmv", True)):
                print(f" {name}")
                result = run(train, val, test, impute, args, seed, tmp)
                print("  test " + ", ".join(f"{k} {v:.3f}" for k, v in result.items()))
                scores[name].append(result)
        for name, results in scores.items():
            summary = ", ".join(
                f"{metric} {np.mean([r[metric] for r in results]):.3f}"
                f" +/- {np.std([r[metric] for r in results]):.3f}"
                for metric in METRICS
            )
            print(f"{name}: {summary}")


if __name__ == "__main__":
    main()
