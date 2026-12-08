"""Paired M=1/5/10 GRAFT ablation on existing PyHealth SUPPORT2.

python examples/support2_survival_graft.py --synthetic --epochs 2
python examples/support2_survival_graft.py --root ../data/support2 --output ../artifacts/graft.json

Optional example dependencies: lifelines. No data download occurs in this script.
The existing survival_mdn_data helper loads Support2Dataset and encodes 27
features. This differs from the GRAFT paper's pycox encoding and CV protocol;
this experiment is a controlled PyHealth adaptation, not an exact replication.
Preprocessing and KM use training subjects only. One fixed stratified split is
shared across M/seeds, with independent streams for minibatch order, network
noise and imputation. A training-score-only CoxPH calibrator provides IPCW IBS.
See graft_ablation.md for measured results and deviations.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from survival_mdn_data import FEATURES, read_support2

from pyhealth.models import GRAFT
from pyhealth.models.graft import LocalKMImputer


def load_arrays(root: Path | None):
    """Return unscaled arrays and stable patient identifiers."""
    if root is not None:
        frame = read_support2(root / "support2.csv")
        return (
            frame[FEATURES].to_numpy(np.float32),
            frame.duration_years_soden.to_numpy() * 365.25,
            frame.event.to_numpy(),
            frame.patient_id.to_numpy(),
        )
    rng = np.random.default_rng(42)
    x = rng.normal(size=(240, 8)).astype(np.float32)
    actual = np.exp(4 + 0.6 * x[:, 0] - 0.4 * x[:, 1] + rng.normal(0, 0.5, len(x)))
    censor = rng.exponential(150, len(x)) + 1
    return (
        x,
        np.minimum(actual, censor),
        (actual <= censor).astype(int),
        np.arange(len(x)),
    )


def survival_metrics(train_t, train_e, train_score, test_t, test_e, test_score, grid):
    """Fit training-only Cox calibration and evaluate train-KM IPCW IBS."""
    frame = pd.DataFrame({"score": train_score, "duration": train_t, "event": train_e})
    calibrator = CoxPHFitter(penalizer=0.01).fit(frame, "duration", "event")
    survival = (
        calibrator.predict_survival_function(
            pd.DataFrame({"score": test_score}), times=grid
        )
        .to_numpy()
        .T
    )
    censor_km = KaplanMeierFitter().fit(train_t, 1 - train_e)
    g_grid = censor_km.predict(grid).to_numpy()
    g_event = censor_km.predict(np.nextafter(test_t, -np.inf)).to_numpy()
    if (g_grid <= 0.01).any() or (
        (g_event <= 0) & (test_e == 1) & (test_t <= grid[-1])
    ).any():
        raise ValueError("Insufficient training censoring support for IBS grid")
    observed = (test_t[:, None] <= grid) & (test_e[:, None] == 1)
    alive = test_t[:, None] > grid
    brier = (
        observed * survival**2 / np.maximum(g_event[:, None], 1e-12)
        + alive * (1 - survival) ** 2 / g_grid
    ).mean(0)
    return float(np.trapezoid(brier, grid) / (grid[-1] - grid[0]))


def run(args):
    """Train paired arms and write measured per-run metrics and provenance."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, times, events, ids = load_arrays(None if args.synthetic else args.root)
    indices = np.arange(len(x))
    if args.max_samples and args.max_samples < len(x):
        indices, _ = train_test_split(
            indices, train_size=args.max_samples, stratify=events, random_state=42
        )
        x, times, events, ids = (
            x[indices],
            times[indices],
            events[indices],
            ids[indices],
        )
    train, test = train_test_split(
        np.arange(len(x)), test_size=0.2, stratify=events, random_state=42
    )
    train, valid = train_test_split(
        train, test_size=0.25, stratify=events[train], random_state=42
    )
    scaler = StandardScaler().fit(x[train])
    x = scaler.transform(x).astype(np.float32)
    tensor = torch.from_numpy(x)
    start = time.perf_counter()
    imputer = LocalKMImputer().fit(x[train], times[train], events[train])
    imputer_seconds = time.perf_counter() - start
    grid = np.linspace(*np.quantile(times[train], [0.1, 0.8]), 50)
    rows = []
    for seed in args.seeds:
        for m in args.imputations:
            torch.manual_seed(seed)
            model = GRAFT(None, x.shape[1], num_imputations=m)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=0.001, weight_decay=0.0001
            )
            order_rng = np.random.default_rng(seed + 10000)
            imputation_rng = np.random.default_rng(seed + 20000)
            best, best_state, stale, best_epoch = -np.inf, None, 0, 0
            losses = []
            start = time.perf_counter()
            for epoch in range(args.epochs):
                model.train()
                order = order_rng.permutation(len(train))
                epoch_losses = []
                for offset in range(0, len(order), 64):
                    batch = order[offset : offset + 64]
                    if len(batch) < 2:
                        continue
                    optimizer.zero_grad()
                    target = imputer.sample(batch, m, imputation_rng)
                    out = model(tensor[train[batch]], imputed_log_times=target)
                    out["loss"].backward()
                    optimizer.step()
                    epoch_losses.append(out["loss"].item())
                losses.append(float(np.mean(epoch_losses)))
                model.eval()
                with torch.no_grad():
                    scores = model(tensor[valid])["score"].numpy()
                c = concordance_index(times[valid], scores, events[valid])
                if c > best + 1e-6:
                    best, stale, best_epoch = c, 0, epoch + 1
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    stale += 1
                if stale >= args.patience:
                    break
            seconds = time.perf_counter() - start
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                scores = model(tensor)["score"].numpy()
            ibs = survival_metrics(
                times[train],
                events[train],
                scores[train],
                times[test],
                events[test],
                scores[test],
                grid,
            )
            row = {
                "seed": seed,
                "M": m,
                "epochs": epoch + 1,
                "best_epoch": best_epoch,
                "validation_c_index": best,
                "c_index": float(
                    concordance_index(times[test], scores[test], events[test])
                ),
                "ibs": ibs,
                "train_seconds": seconds,
                "seconds_per_epoch": seconds / (epoch + 1),
                "training_loss": losses,
            }
            rows.append(row)
            print(
                json.dumps({k: v for k, v in row.items() if k != "training_loss"}),
                flush=True,
            )
    summary = []
    for m in args.imputations:
        arm = [r for r in rows if r["M"] == m]
        item = {"M": m}
        for key in ["c_index", "ibs", "train_seconds", "seconds_per_epoch"]:
            a = np.array([r[key] for r in arm])
            item[key] = {
                "mean": float(a.mean()),
                "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
            }
        summary.append(item)
    result = {
        "source": "synthetic" if args.synthetic else "PyHealth Support2Dataset",
        "samples": len(x),
        "features": x.shape[1],
        "splits": {
            k: ids[v].tolist()
            for k, v in [("train", train), ("validation", valid), ("test", test)]
        },
        "split_seed": 42,
        "training_seeds": args.seeds,
        "settings": vars(args).copy(),
        "fallback_fraction": imputer.fallback_fraction,
        "imputer_seconds": imputer_seconds,
        "ibs_grid": grid.tolist(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "data_sha256": None
        if args.synthetic
        else hashlib.sha256((args.root / "support2.csv").read_bytes()).hexdigest(),
        "runs": rows,
        "summary": summary,
    }
    result["settings"] = {
        k: str(v) if isinstance(v, Path) else v for k, v in result["settings"].items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("graft_runs/results.json"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--imputations", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    if (
        min(args.epochs, args.patience, *args.imputations) < 1
        or len(set(args.seeds)) != len(args.seeds)
        or args.max_samples < 0
    ):
        parser.error("Use positive counts, distinct seeds and non-negative max-samples")
    run(args)
