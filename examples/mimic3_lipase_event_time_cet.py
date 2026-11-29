"""Compare 6-hour and 24-hour histories at the same admission+24h landmark.

Author: Yuechi Xu (yuechix2).
Paper: Neural Conditional Event Time Models, Engelhard et al. (2020).
https://proceedings.mlr.press/v126/engelhard20a.html

Use the real MIMIC3Dataset, LabEventTimeMIMIC3 task and upstream CET model:

    python examples/mimic3_lipase_event_time_cet.py \
        --root /path/to/mimiciii-demo-1.4 --epochs 40 \
        --output clinical_lipase_ablation.json

The open demo is available at https://physionet.org/content/mimiciii-demo/1.4/.
Its PATIENTS, ADMISSIONS, ICUSTAYS, LABEVENTS and D_LABITEMS CSV tables are
required. The example accepts the same official table schema for local
MIMIC-III inputs, but only the open demo is exercised here. It never downloads
protected data.

Only feature history changes between arms. The landmark, cohort, labels,
patient folds, initialization seeds and optimization settings stay fixed.
Feature scaling is fitted on training patients only. Duration is converted
from hours to days for the model; observed-event timing MAE is in hours.

The reported censored loss is CET's reference Monte Carlo objective, not
an exact marginal mixture likelihood. An unobserved event is right-censored,
not a known negative eventual outcome; no eventual-occurrence AUC is reported.
The small, selected demo is a pipeline check, not clinical validation or a
reproduction of the paper's full multi-event MIMIC experiment.

Observed demo run (seed 7, 3 folds, 40 epochs, hidden width 32, 64 samples):
82 eligible patients, 105 admissions and 19 observed outcomes. Weighted outer
test metrics were 0.9935 MC loss / 88.62-hour observed-event MAE for 6 hours,
and 1.1267 / 60.77 hours for 24 hours. Thus longer history helped the timing
metric in aggregate but not the censored objective. All selected checkpoints
were at epoch 40, so this short example does not establish convergence.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import MIMIC3Dataset, create_sample_dataset
from pyhealth.models import CET
from pyhealth.tasks import LabEventTimeMIMIC3


def array_field(sample: dict, key: str) -> np.ndarray:
    """Read a dense tensor field, including processor tuple outputs."""
    value = sample[key]
    if isinstance(value, tuple):
        value = value[0]
    return np.asarray(value, dtype=np.float32)


def load_cohorts(root: Path, cache: Path) -> tuple[np.ndarray, dict]:
    """Build the two task datasets and verify identical admissions and labels."""
    dataset = MIMIC3Dataset(
        root=str(root),
        tables=["labevents"],
        cache_dir=cache,
        num_workers=1,
    )
    arms = {}
    for hours in (6, 24):
        samples = dataset.set_task(
            LabEventTimeMIMIC3(lookback_hours=hours),
            num_workers=1,
        )
        records = {}
        for sample in samples:
            key = (str(sample["patient_id"]), str(sample["hadm_id"]))
            if key in records:
                raise ValueError(f"Duplicate admission: {key}")
            records[key] = sample
        arms[hours] = records
    keys = sorted(arms[24])
    if not keys or set(keys) != set(arms[6]):
        raise ValueError("Both histories must produce the same nonempty cohort")
    cohorts = {}
    for hours, records in arms.items():
        cohorts[hours] = {
            name: np.stack([array_field(records[key], field) for key in keys])
            for name, field in (("x", "features"), ("t", "duration"), ("s", "event"))
        }
    for label in ("t", "s"):
        if not np.array_equal(cohorts[6][label], cohorts[24][label]):
            raise ValueError(f"The history ablation changed {label} labels")
    patient_ids = np.asarray([key[0] for key in keys])
    return patient_ids, cohorts


def patient_folds(patient_ids: np.ndarray, folds: int, seed: int):
    """Yield disjoint patient splits; every patient is tested in one outer fold."""
    patients = np.unique(patient_ids)
    if folds < 2 or len(patients) < max(4, folds):
        raise ValueError("Use at least four patients and two or more folds")
    shuffled = np.random.default_rng(seed).permutation(patients)
    for fold, test_patients in enumerate(np.array_split(shuffled, folds)):
        remaining = shuffled[~np.isin(shuffled, test_patients)]
        remaining = np.random.default_rng(seed + fold + 1).permutation(remaining)
        n_valid = max(1, len(remaining) // 4)
        parts = (remaining[n_valid:], remaining[:n_valid], test_patients)
        yield fold, tuple(np.flatnonzero(np.isin(patient_ids, part)) for part in parts)


def prepare_parts(cohort: dict, indices: tuple) -> tuple[list, dict]:
    """Fit scaling on the training part and keep a fixed physical time unit."""
    x, t, s = (cohort[key] for key in ("x", "t", "s"))
    train = x[indices[0]]
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1
    parts = [((x[ids] - mean) / scale, t[ids] / 24.0, s[ids]) for ids in indices]
    return parts, {"mean": mean.tolist(), "scale": scale.tolist()}


def training_dataset(part: tuple, patient_ids: np.ndarray):
    """Give CET the standard PyHealth dense-input and censored-output schema."""
    x, t, s = part
    return create_sample_dataset(
        samples=[
            {
                "patient_id": str(patient_id),
                "features": a.tolist(),
                "duration": b.tolist(),
                "event": c.tolist(),
            }
            for patient_id, a, b, c in zip(patient_ids, x, t, s)
        ],
        input_schema={"features": "tensor"},
        output_schema={"duration": "tensor", "event": "tensor"},
        dataset_name="mimic3_lipase_landmark",
        in_memory=True,
    )


def tensors(part: tuple, device: torch.device) -> tuple:
    """Create model tensors for one patient-disjoint split."""
    return tuple(torch.as_tensor(a, dtype=torch.float32, device=device) for a in part)


@torch.no_grad()
def evaluate(model: CET, part: tuple, seed: int, repeats: int) -> dict:
    """Average fixed-seed MC loss and MAE on observed held-out events only."""
    model.eval()
    x, t, s = tensors(part, model.device)
    observed_count = int(s.sum().item())
    scores, errors = [], []
    devices = [model.device.index or 0] if model.device.type == "cuda" else []
    for repeat in range(repeats):
        loss_sum, error_sum = 0.0, 0.0
        # Evaluation must not consume the RNG stream used for later training.
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed + repeat)
            for start in range(0, len(x), 256):
                a, b, c = (v[start : start + 256] for v in (x, t, s))
                output = model(features=a, duration=b, event=c)
                loss_sum += output["loss"].item() * len(a)
                absolute_hours = (output["time_pred"] - b).abs() * 24.0
                error_sum += absolute_hours[c.bool()].sum().item()
        scores.append(loss_sum / len(x))
        if observed_count:
            errors.append(error_sum / observed_count)
    return {
        "censored_mc_nll": float(np.mean(scores)),
        "observed_event_mae_hours": float(np.mean(errors)) if errors else None,
        "admissions": len(x),
        "observed_events": observed_count,
    }


def fit_arm(
    parts: list, fold: int, args: argparse.Namespace, train_patient_ids: np.ndarray
) -> dict:
    """Train one history arm with matched initialization and minibatch order."""
    seed = args.seed + 1000 * fold
    torch.manual_seed(seed)
    model = CET(
        training_dataset(parts[0], train_patient_ids),
        hidden_dim=args.hidden_dim,
        dropout=0.2,
        n_samples=args.n_samples,
        temperature=0.3,
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    x, t, s = tensors(parts[0], model.device)
    rng = np.random.default_rng(seed + 1)
    best_loss, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0, len(x), args.batch_size):
            ids = torch.as_tensor(
                order[start : start + args.batch_size], device=model.device
            )
            optimizer.zero_grad(set_to_none=True)
            loss = model(features=x[ids], duration=t[ids], event=s[ids])["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite CET training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
        valid = evaluate(model, parts[1], seed + 100, args.eval_repeats)
        if valid["censored_mc_nll"] < best_loss:
            best_loss = valid["censored_mc_nll"]
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())
    if best_weights is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_weights)
    return {
        "best_epoch": best_epoch,
        "valid_censored_mc_nll": best_loss,
        "test": evaluate(model, parts[2], seed + 200, args.eval_repeats),
    }


def run(args: argparse.Namespace) -> dict:
    """Run the matched feature-history ablation and aggregate outer test folds."""
    torch.set_num_threads(1)
    cache = args.cache_dir or args.output.parent / "clinical_cache"
    patient_ids, cohorts = load_cohorts(args.root, cache)
    splits = list(patient_folds(patient_ids, args.folds, args.seed))
    rows = []
    for fold, indices in splits:
        patient_counts = [len(np.unique(patient_ids[ids])) for ids in indices]
        for hours in (6, 24):
            parts, scaler = prepare_parts(cohorts[hours], indices)
            row = {
                "fold": fold,
                "lookback_hours": hours,
                "patient_counts_train_valid_test": patient_counts,
                "admission_counts_train_valid_test": [len(ids) for ids in indices],
                "observed_events_train_valid_test": [
                    int(cohorts[hours]["s"][ids].sum()) for ids in indices
                ],
                "train_only_scaler": scaler,
                **fit_arm(parts, fold, args, patient_ids[indices[0]]),
            }
            rows.append(row)
            print(
                f"fold={fold} history={hours}h best_epoch={row['best_epoch']} "
                f"test_nll={row['test']['censored_mc_nll']:.4f}"
            )
    summary = {}
    for hours in (6, 24):
        tests = [row["test"] for row in rows if row["lookback_hours"] == hours]
        total = sum(part["admissions"] for part in tests)
        observed = sum(part["observed_events"] for part in tests)
        absolute_error = sum(
            (part["observed_event_mae_hours"] or 0.0) * part["observed_events"]
            for part in tests
        )
        summary[str(hours)] = {
            "test_censored_mc_nll": sum(
                part["censored_mc_nll"] * part["admissions"] for part in tests
            )
            / total,
            "test_observed_event_mae_hours": absolute_error / observed
            if observed
            else None,
            "test_admissions": total,
            "test_observed_events": observed,
        }
    return {
        "source": args.source_label,
        "root": str(args.root),
        "target_itemid": "50956",
        "target": "first post-landmark lipase measurement",
        "landmark_hours": 24,
        "patients": len(np.unique(patient_ids)),
        "admissions": len(patient_ids),
        "observed_events": int(cohorts[24]["s"].sum()),
        "seed": args.seed,
        "folds": args.folds,
        "epochs": args.epochs,
        "hidden_dim": args.hidden_dim,
        "n_samples": args.n_samples,
        "eval_repeats": args.eval_repeats,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "temperature": 0.3,
        "dropout": 0.2,
        "feature_names": list(LabEventTimeMIMIC3.feature_names),
        "feature_interval": "[landmark-lookback_hours, landmark)",
        "model_duration_unit": "days",
        "timing_metric_unit": "hours",
        "scaling": (
            "per-feature mean/std fitted separately on each arm's training patients"
        ),
        "metric_note": (
            "CET reference censored MC objective; MAE only on observed events"
        ),
        "limitations": (
            "Small selected demo; no eventual-occurrence ground truth "
            "or clinical validation; not the paper's full multi-event "
            "reproduction."
        ),
        "summary": summary,
        "fold_results": rows,
    }


def main() -> None:
    """Accept a local official-format MIMIC-III demo and write actual results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("clinical_lipase_ablation.json")
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--source-label", default="local_mimic3")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--eval-repeats", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
