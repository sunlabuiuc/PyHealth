"""Ablation: divergent only against combined paradigm, CNN Transformer.

Recreates the seizure onset zone (SOZ) localization of Norris et al. (2024) on
the CCEP ECoG dataset (OpenNeuro ds004080) and compares what the model sees:

- ``divergent``: for a stimulated electrode, the responses that stimulating
  it evokes in the other electrodes;
- ``combined``: those responses plus the responses of the same electrode to
  the stimulation of the other electrodes (convergent).

Both paradigms use the same stimulated electrodes, so the arms are compared
on identical samples, labels and folds. ``convergent`` can be added with
``--paradigms``, but it has fewer electrodes (an electrode needs a valid
response as a recording site), so its folds are not comparable one to one.

Protocol (Norris et al., Section 4 and Appendices A-D)
    * Repeated k-fold cross validation by patient (5 repeats of 5 folds):
      3 folds train, 1 validation, 1 test.
    * The signal is standardised with the mean and standard deviation of the
      training patients only.
    * AdamW, learning rate 1.5e-4, binary cross-entropy weighted by the ratio
      of negatives to positives of the training folds, 10 epochs. The paper
      halts after ten epochs; ``--select-epoch best-val`` instead keeps the
      epoch with the best validation AUROC.
    * Metrics are computed per patient and then averaged over patients, folds
      and repeats: AUROC, and specificity, sensitivity and Youden's index at a
      patient-specific threshold (``median(x) + n * MAD(x)`` of the patient's
      scores, with ``n`` the median over the validation patients of the value
      that maximises Youden's index).
    * The paired difference between paradigms is tested with the corrected
      resampled t-test of Nadeau and Bengio (1999), one-sided.

Choices the paper leaves open: one scalar mean and standard deviation for the
whole signal, the AdamW weight decay (default), and what the paper's +- is
taken over (here: folds and repeats).

Outputs
    ``--output``: one row of metrics per paradigm, repeat and fold.
    ``<output stem>_predictions.csv``: every validation and test prediction,
    so any other metric can be computed afterwards.

Usage:
    # quick smoke test on 10 patients
    python ccep_ecog_soz_localization_cnn_transformer.py \
        --root /path/to/ds004080 --cache-dir /path/to/spes_cache \
        --limit-patients 10 --repeats 1 --epochs 2

    # one repeat of 5 folds, on an Apple GPU
    python ccep_ecog_soz_localization_cnn_transformer.py \
        --root /path/to/ds004080 --cache-dir /path/to/spes_cache \
        --device mps --repeats 1

``--cache-dir`` is the folder with the ``<subject>_<session>_spes_avg_<variant>.npz``
files; without it the task builds them from the raw recordings. ``--resume``
continues an interrupted run from its ``--output`` file.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score, roc_curve

from pyhealth.datasets import CCEPECoGDataset, get_dataloader
from pyhealth.models import SPESCNNTransformer
from pyhealth.tasks import SPESSOZLocalization


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", required=True, help="BIDS root of ds004080")
    ap.add_argument("--cache-dir", default=None, help="folder of the trial averages")
    ap.add_argument(
        "--paradigms",
        nargs="+",
        default=["divergent", "combined"],
        choices=["divergent", "convergent", "combined"],
    )
    ap.add_argument("--filter-variant", default="paper", choices=["paper", "nolp"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--start-repeat",
        type=int,
        default=0,
        help="first repeat to run (earlier repeats are left alone)",
    )
    ap.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help="stop each repeat after this many folds (timing / pilot runs)",
    )
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument(
        "--select-epoch",
        default="last",
        choices=["last", "best-val"],
        help="last = halt after the final epoch (paper); "
        "best-val = keep the epoch with the best validation AUROC",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-patients", type=int, default=None, help="smoke test")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="keep the rows already in --output and skip those folds",
    )
    ap.add_argument("--output", default="ccep_ablation_results.csv")
    return ap.parse_args()


# ---------------------------------------------------------------- data helpers


def signal_moments(samples, batch_size: int = 64):
    """One pass over a sample dataset.

    Returns:
        ``moments``: array ``(samples, 3)`` of the sum, the sum of squares and
        the number of the values of the real (unmasked) tokens of each sample;
        ``labels``: array ``(samples,)``. Both follow the order of the dataset.
    """
    n = len(samples)
    moments = np.zeros((n, 3))
    labels = np.zeros(n, dtype=int)
    pos = 0
    for batch in get_dataloader(samples, batch_size=batch_size, shuffle=False):
        signal = batch["signal"].double()
        valid = batch["channel_mask"] > 0.5
        for b in range(signal.shape[0]):
            values = signal[b][valid[b]]
            moments[pos] = (values.sum(), (values**2).sum(), values.numel())
            labels[pos] = int(batch["label"][b].item())
            pos += 1
    assert pos == n, f"read {pos} samples, expected {n}"
    return moments, labels


def patient_of_sample(samples) -> np.ndarray:
    """Array with the patient id of every sample, in dataset order."""
    owner = np.empty(len(samples), dtype=object)
    for patient, indices in samples.patient_to_index.items():
        owner[list(indices)] = patient
    return owner


def electrode_of_sample(samples) -> np.ndarray:
    """Electrode name of every sample, or ``None`` where it is not stored."""
    names = np.empty(len(samples), dtype=object)
    try:
        for i in range(len(samples)):
            names[i] = samples[i].get("electrode")
    except Exception:  # the field is only a convenience for later comparisons
        names[:] = None
    return names


def standardise(batch: dict, mean: float, std: float) -> dict:
    """Standardises the signal with training statistics; padding stays 0."""
    mask = batch["channel_mask"].float()
    signal = (batch["signal"].float() - mean) / std
    return dict(batch, signal=signal * mask.unsqueeze(-1), channel_mask=mask)


@torch.no_grad()
def predict(model, samples, indices, batch_size, mean, std):
    """Probabilities for ``indices`` (kept in the given order)."""
    model.eval()
    loader = get_dataloader(samples.subset(indices), batch_size, shuffle=False)
    y_true, y_prob = [], []
    for batch in loader:
        out = model(**standardise(batch, mean, std))
        y_true.append(out["y_true"].cpu().numpy().reshape(-1))
        y_prob.append(out["y_prob"].cpu().numpy().reshape(-1))
    return np.concatenate(y_true).astype(int), np.concatenate(y_prob)


# --------------------------------------------------------------------- metrics


def _patients(y, owner):
    """Yields ``(mask)`` of every patient that has both classes."""
    for patient in np.unique(owner):
        mask = owner == patient
        if 0 < y[mask].sum() < mask.sum():
            yield mask


def patient_auroc(y, p, owner) -> float:
    """Mean over patients (with both classes) of the AUROC."""
    values = [roc_auc_score(y[m], p[m]) for m in _patients(y, owner)]
    return float(np.mean(values)) if values else float("nan")


def _mad(x) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def fit_threshold_offset(y, p, owner) -> float:
    """Median over validation patients of ``n`` in ``thresh = median + n * MAD``.

    ``thresh`` is the score that maximises Youden's index for that patient.
    """
    offsets = []
    for m in _patients(y, owner):
        fpr, tpr, thresholds = roc_curve(y[m], p[m])
        j = tpr - fpr
        j[~np.isfinite(thresholds)] = -np.inf
        best = thresholds[int(np.argmax(j))]
        spread = _mad(p[m])
        if np.isfinite(best) and spread > 0:
            offsets.append((best - np.median(p[m])) / spread)
    return float(np.median(offsets)) if offsets else float("nan")


def threshold_metrics(y, p, owner, offset: float) -> dict:
    """Mean over patients of specificity, sensitivity and Youden's index."""
    spec, sens = [], []
    for m in _patients(y, owner):
        x, t = p[m], y[m]
        pred = x >= np.median(x) + offset * _mad(x)
        sens.append(pred[t == 1].mean())
        spec.append((~pred[t == 0]).mean())
    if not sens or not np.isfinite(offset):
        return {"specificity": np.nan, "sensitivity": np.nan, "youden": np.nan}
    return {
        "specificity": float(np.mean(spec)),
        "sensitivity": float(np.mean(sens)),
        "youden": float(np.mean(np.array(spec) + np.array(sens) - 1)),
    }


def corrected_t_test(diff, test_over_train: float):
    """One-sided corrected resampled t-test (Nadeau and Bengio, 2003).

    Args:
        diff: per-run differences (first arm minus second arm).
        test_over_train: ratio of the test to the training size of a run.
    Returns ``(t, p)`` for the hypothesis that the mean difference is > 0.
    """
    diff = np.asarray(diff, dtype=float)
    runs = len(diff)
    var = diff.var(ddof=1)
    if runs < 2 or var <= 0:
        return float("nan"), float("nan")
    t = diff.mean() / np.sqrt((1.0 / runs + test_over_train) * var)
    return float(t), float(student_t.sf(t, df=runs - 1))


# -------------------------------------------------------------------- training


def run_fold(
    samples,
    owner,
    electrode,
    moments,
    labels,
    train_idx,
    val_idx,
    test_idx,
    args,
    device,
    seed,
):
    """Trains on the train indices and evaluates on validation and test."""
    s = moments[train_idx].sum(axis=0)
    mean = s[0] / s[2]
    std = float(np.sqrt(max(s[1] / s[2] - mean**2, 1e-12)))
    pos = int(labels[train_idx].sum())
    pos_weight = (len(train_idx) - pos) / max(pos, 1)

    torch.manual_seed(seed)
    model = SPESCNNTransformer(samples, pos_weight=pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train = samples.subset(train_idx)

    best = {"auc": -np.inf, "epoch": -1, "state": None}
    for epoch in range(args.epochs):
        model.train()
        loader = get_dataloader(train, args.batch_size, shuffle=True, seed=seed + epoch)
        for batch in loader:
            optimizer.zero_grad()
            loss = model(**standardise(batch, mean, std))["loss"]
            loss.backward()
            optimizer.step()
        if args.select_epoch == "best-val":
            y_val, p_val = predict(model, samples, val_idx, args.batch_size, mean, std)
            auc = patient_auroc(y_val, p_val, owner[val_idx])
            if best["state"] is None or (np.isfinite(auc) and auc > best["auc"]):
                best = {
                    "auc": auc,
                    "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict()),
                }
    if args.select_epoch == "best-val":
        model.load_state_dict(best["state"])
        epoch_used = best["epoch"] + 1
    else:
        epoch_used = args.epochs

    y_val, p_val = predict(model, samples, val_idx, args.batch_size, mean, std)
    y_test, p_test = predict(model, samples, test_idx, args.batch_size, mean, std)
    owner_val, owner_test = owner[val_idx], owner[test_idx]
    offset = fit_threshold_offset(y_val, p_val, owner_val)

    row = {
        "epoch_used": epoch_used,
        "val_auroc": patient_auroc(y_val, p_val, owner_val),
        "test_auroc": patient_auroc(y_test, p_test, owner_test),
        "test_auroc_pooled": (
            float(roc_auc_score(y_test, p_test))
            if 0 < y_test.sum() < len(y_test)
            else float("nan")
        ),
        "threshold_offset": offset,
        **threshold_metrics(y_test, p_test, owner_test, offset),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "n_test_pos": int(y_test.sum()),
        "n_test_patients_scored": int(sum(1 for _ in _patients(y_test, owner_test))),
    }
    predictions = pd.concat(
        [
            pd.DataFrame(
                {
                    "split": "val",
                    "index": val_idx,
                    "patient_id": owner_val,
                    "electrode": electrode[val_idx],
                    "y_true": y_val,
                    "y_prob": p_val,
                }
            ),
            pd.DataFrame(
                {
                    "split": "test",
                    "index": test_idx,
                    "patient_id": owner_test,
                    "electrode": electrode[test_idx],
                    "y_true": y_test,
                    "y_prob": p_test,
                }
            ),
        ],
        ignore_index=True,
    )
    return row, predictions


# --------------------------------------------------------------------- summary


def summarise(df: pd.DataFrame) -> None:
    metrics = ["test_auroc", "specificity", "sensitivity", "youden"]
    print(
        "\n== test metrics, per patient then averaged over folds and repeats "
        "(mean +- SD over folds) =="
    )
    print(f"{'paradigm':<11}" + "".join(f"{m:>20}" for m in metrics) + "   folds")
    for paradigm, g in df.groupby("paradigm"):
        cells = "".join(f"{g[m].mean():>12.3f} +- {g[m].std():<5.3f}" for m in metrics)
        print(f"{paradigm:<11}{cells}   {len(g)}")
    pairs = [
        ("combined", "divergent"),
        ("convergent", "divergent"),
        ("combined", "convergent"),
    ]
    for first, second in pairs:
        if not {first, second} <= set(df.paradigm):
            continue
        wide = df.pivot_table(
            index=["repeat", "fold"], columns="paradigm", values="test_auroc"
        )
        diff = (wide[first] - wide[second]).dropna()
        sizes = df[df.paradigm == first].set_index(["repeat", "fold"])
        ratio = float((sizes.n_test / sizes.n_train).mean())
        t, p = corrected_t_test(diff.values, ratio)
        print(
            f"\n{first} - {second} AUROC: mean {diff.mean():+.3f} +- "
            f"{diff.std():.3f} ({int((diff > 0).sum())} of {len(diff)} runs "
            f"favour {first})"
        )
        print(
            f"corrected resampled t-test (one-sided, {first} > {second}): "
            f"t = {t:.2f}, p = {p:.3f}  [{len(diff)} runs; folds share "
            f"patients across repeats, so read this as a rough guide]"
        )


def indices_of(samples, patients) -> np.ndarray:
    """Sorted dataset indices of every sample of ``patients``."""
    index = samples.patient_to_index
    return np.array(sorted(i for p in patients for i in index.get(p, [])))


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    print(f"device: {device}")

    base = CCEPECoGDataset(root=args.root)
    data = {}
    for paradigm in args.paradigms:
        task = SPESSOZLocalization(
            paradigm=paradigm,
            filter_variant=args.filter_variant,
            cache_dir=args.cache_dir,
        )
        samples = base.set_task(task)
        moments, labels = signal_moments(samples)
        electrode = electrode_of_sample(samples)
        data[paradigm] = (
            samples,
            patient_of_sample(samples),
            electrode,
            moments,
            labels,
        )
        print(
            f"{paradigm}: {len(samples)} samples, {int(labels.sum())} in the SOZ, "
            f"{len(samples.patient_to_index)} patients"
        )

    # The folds are made on the patients that every arm has, so arms line up.
    patients = sorted(
        set.intersection(*(set(d[0].patient_to_index) for d in data.values()))
    )
    if args.limit_patients:
        patients = patients[: args.limit_patients]
    if len(patients) < args.folds:
        raise SystemExit(f"{len(patients)} patients are too few for {args.folds} folds")
    print(f"{len(patients)} patients in the folds\n")

    output = Path(args.output)
    pred_path = output.with_name(output.stem + "_predictions.csv")
    rows, preds = [], []
    if args.resume and output.exists():
        rows = pd.read_csv(output).to_dict("records")
        if pred_path.exists():
            preds = [pd.read_csv(pred_path)]
        print(f"resuming: {len(rows)} results already in {output}")
    done = {(r["paradigm"], int(r["repeat"]), int(r["fold"])) for r in rows}

    for repeat in range(args.start_repeat, args.repeats):
        order = np.random.default_rng(args.seed + repeat).permutation(len(patients))
        groups = np.array_split(order, args.folds)
        for k in range(args.max_folds or args.folds):
            test_p = [patients[i] for i in groups[k]]
            val_p = [patients[i] for i in groups[(k + 1) % args.folds]]
            train_p = [
                patients[i]
                for j, g in enumerate(groups)
                if j not in (k, (k + 1) % args.folds)
                for i in g
            ]
            for paradigm, (samples, owner, electrode, moments, labels) in data.items():
                if (paradigm, repeat, k) in done:
                    continue
                t0 = time.time()
                row, pred = run_fold(
                    samples,
                    owner,
                    electrode,
                    moments,
                    labels,
                    indices_of(samples, train_p),
                    indices_of(samples, val_p),
                    indices_of(samples, test_p),
                    args,
                    device,
                    seed=args.seed + 1000 * repeat + k,
                )
                key = dict(paradigm=paradigm, repeat=repeat, fold=k)
                rows.append({**key, **row})
                preds.append(pred.assign(**key))
                pd.concat(preds, ignore_index=True).to_csv(pred_path, index=False)
                pd.DataFrame(rows).to_csv(output, index=False)
                print(
                    f"repeat {repeat} fold {k} {paradigm:<10} "
                    f"test AUROC {row['test_auroc']:.3f} "
                    f"(val {row['val_auroc']:.3f}, youden {row['youden']:.3f}, "
                    f"{row['n_test_pos']}/{row['n_test']} positive, "
                    f"{time.time() - t0:.0f}s)"
                )

    summarise(pd.DataFrame(rows))
    print(f"\nper-fold metrics: {output}\npredictions: {pred_path}")


if __name__ == "__main__":
    main()
