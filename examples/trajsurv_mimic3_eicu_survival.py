"""TrajSurv on MIMIC-III and eICU: in-hospital survival, the paper's setting.

Contributor: Kavish Shah (GitHub: thekavishshah)
Paper: Zeng et al., "TrajSurv: Learning Continuous Latent Trajectories from
Electronic Health Records for Trustworthy Survival Prediction", MLHC 2025
(https://arxiv.org/abs/2508.00657), code https://github.com/zengsihang/TrajSurv.

Trains TrajSurv (and SurvivalMDN on a flat summary, for comparison) on the
first 36 hours after hospital admission, for one or both datasets:

    python examples/trajsurv_mimic3_eicu_survival.py \
        --mimic3-root /path/to/mimiciii/1.4 --eicu-root /path/to/eicu-crd/2.0

The defaults are the paper's: a 70/10/20 split, AdamW with learning rate 3e-4,
batch size 64, a 64-dimensional latent state, a 3-layer vector field, and up
to 100 epochs with early stopping on the validation C-index (patience 5).

Both datasets have open demos (about 100 and 2,500 ICU stays) that run on a
CPU; they show that the pipeline works, not how well the model does. The demo
folders need only these files:

    https://physionet.org/content/mimiciii-demo/1.4/
        PATIENTS, ADMISSIONS, ICUSTAYS, LABEVENTS, D_LABITEMS, CHARTEVENTS
    https://physionet.org/content/eicu-crd-demo/2.0.1/
        patient, lab, vitalPeriodic

Differences from the paper: no SOFA alignment (contrastive) loss, because the
tasks have no SOFA series, so this is closer to the paper's ablation without
it; a natural cubic spline and fixed-step RK4 instead of torchcde; the split
is by patient, not by admission; the horizons are quartiles of the training
durations, not of all durations; the C-index is Harrell's, not the IPCW one.

Paper's test results (Table 1), mean and standard deviation:

    MIMIC-III  C-index 0.803 (0.011)  Brier 0.056 (0.002)  AUC 0.790 (0.013)
    eICU       C-index 0.823 (0.006)  Brier 0.044 (0.001)  AUC 0.803 (0.006)
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from pyhealth.datasets import (
    MIMIC3Dataset,
    PatientSplit,
    eICUDataset,
    get_dataloader,
)
from pyhealth.metrics import survival_metrics_fn
from pyhealth.models import SurvivalMDN, TrajSurv
from pyhealth.tasks import InHospitalSurvivalEICU, InHospitalSurvivalMIMIC3


def load(name: str, root: str, args: argparse.Namespace):
    """The train, validation and test samples of one dataset."""
    options = {
        "time_origin": args.time_origin,
        "min_observed_features": None if args.all_hours else 20,
    }
    if name == "mimic3":
        dataset = MIMIC3Dataset(
            root=root, tables=["labevents", "chartevents"], cache_dir=args.cache_dir
        )
        task = InHospitalSurvivalMIMIC3(**options)
    else:
        dataset = eICUDataset(
            root=root, tables=["lab", "vitalperiodic"], cache_dir=args.cache_dir
        )
        task = InHospitalSurvivalEICU(**options)
    # The split also decides which patients the processors are fitted on.
    parts = dataset.set_task(task, split=PatientSplit(args.split, seed=args.seed))
    for part_name, part in zip(("train", "val", "test"), parts):
        samples = [part[i] for i in range(len(part))]
        deaths = int(sum(float(s["event"]) for s in samples))
        hours = np.mean([len(s["dynamic"][0]) for s in samples]) if samples else 0
        print(
            f"  {part_name}: {len(samples)} hospital stays, {deaths} deaths, "
            f"{hours:.1f} records per stay"
        )
    return parts


@torch.no_grad()
def predict(model, loader):
    """Durations, events, risks and survival curves over a loader."""
    model.eval()
    risk, curves, labels = [], [], []
    for batch in loader:
        out = model(**batch)
        curve = out["y_prob"].cpu()
        if "risk" in out:
            risk.append(out["risk"].cpu())
        else:  # SurvivalMDN: minus the restricted mean survival time
            risk.append(-torch.trapezoid(curve, model.time_grid.cpu(), dim=1))
        curves.append(curve)
        labels.append(out["y_true"].cpu())
    labels = torch.cat(labels).numpy()
    return labels[:, 0], labels[:, 1], torch.cat(risk).numpy(), torch.cat(curves).numpy()


def c_index(model, loader) -> float:
    duration, event, risk, _ = predict(model, loader)
    return survival_metrics_fn(duration, event, risk)["c_index"]


def train(model, train_loader, val_loader, args, lr: float):
    """AdamW, early stopping on the validation C-index; keeps the best epoch."""
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, waited, epoch = -math.inf, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            if len(batch["duration"]) < 2:
                continue  # a Cox loss needs a comparison, BatchNorm two rows
            optimizer.zero_grad()
            model(**batch)["loss"].backward()
            optimizer.step()
        score = c_index(model, val_loader)
        if score > best:  # False for NaN: no comparable pair in validation
            best, waited = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if best_state is not None and waited >= args.patience:
            break
    if best_state is None:
        print("  no validation C-index (too few deaths): keeping the last epoch")
    else:
        model.load_state_dict(best_state)
    return epoch


def run(name: str, root: str, args: argparse.Namespace) -> dict[str, dict[str, float]]:
    """Trains and tests both models on one dataset."""
    print(f"{name}: {root}")
    parts = load(name, root, args)
    loaders = [
        get_dataloader(part, batch_size=args.batch_size, shuffle=i == 0)
        for i, part in enumerate(parts)
    ]
    durations = np.array([float(parts[0][i]["duration"]) for i in range(len(parts[0]))])
    horizons = np.quantile(durations, [0.25, 0.5, 0.75]).round(3).tolist()
    grid = torch.linspace(0.05, max(60.0, horizons[-1]), 240)

    results = {}
    for model_name in ("TrajSurv", "SurvivalMDN"):
        torch.manual_seed(args.seed)
        if model_name == "TrajSurv":
            model = TrajSurv(
                parts[0],
                static_key="static",
                hidden_dim=args.hidden_dim,
                vector_field_layers=3,
                time_grid=grid,
            )
            lr = args.lr
        else:
            model = SurvivalMDN(
                parts[0], feature_key="summary", hidden_dim=32, time_grid=grid
            )
            lr = 1e-3
        epochs = train(model, loaders[0], loaders[1], args, lr)
        if model_name == "TrajSurv":
            model.fit_baseline_hazard(loaders[0])
        duration, event, risk, curves = predict(model, loaders[2])
        scores = survival_metrics_fn(
            duration, event, risk, curves, time_grid=grid.numpy(), times=horizons
        )
        # The paper averages the Brier score and AUC over the three horizons.
        results[model_name] = {
            "c_index": scores["c_index"],
            "brier": float(np.mean([scores[f"brier@{t:g}"] for t in horizons])),
            "auc": float(np.mean([scores[f"auc@{t:g}"] for t in horizons])),
        }
        values = "  ".join(f"{k} {v:.3f}" for k, v in results[model_name].items())
        print(f"  {model_name} ({epochs} epochs): {values}")
    return results


def main(argv: list[str] | None = None) -> dict[str, dict[str, dict[str, float]]]:
    """Runs the datasets given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mimic3-root", help="folder with the MIMIC-III tables")
    parser.add_argument("--eicu-root", help="folder with the eICU tables")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--split", type=float, nargs=3, default=[0.7, 0.1, 0.2])
    parser.add_argument(
        "--time-origin", choices=["hospital", "icu"], default="hospital",
        help="'icu' is the setting of examples/trajsurv_mimic4_survival.ipynb",
    )
    parser.add_argument(
        "--all-hours", action="store_true",
        help="keep hours with 20 or fewer observed variables",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    roots = {"mimic3": args.mimic3_root, "eicu": args.eicu_root}
    if not any(roots.values()):
        parser.error("give --mimic3-root, --eicu-root or both")
    return {name: run(name, root, args) for name, root in roots.items() if root}


if __name__ == "__main__":
    main()
