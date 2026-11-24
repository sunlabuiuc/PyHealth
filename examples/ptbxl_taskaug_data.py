"""Prepare the public PTB-XL v1.0.3 cohort for the TaskAug MI example.

Contributor: Yixuan Wang (yixuan41).
Paper: Data Augmentation for Electrocardiograms (Raghu et al., CHIL 2022).
https://proceedings.mlr.press/v174/raghu22a.html

Uses the PyHealth PTB-XL waveform and SCP superclass readers. Subsample
metadata before loading waveforms so the full recording archive need not fit
in memory. Install the optional ``pyhealth[ptbxl]`` extra to read WFDB files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from joblib import Memory

from pyhealth.datasets.ptbxl import load_ptbxl_record
from pyhealth.tasks.ptbxl import (
    aggregate_diagnostic_superclasses,
    load_diagnostic_class_map,
)

LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


@dataclass
class ECGSplit:
    """Tensors aligned by row, with ECG and patient IDs for auditing."""

    signals: torch.Tensor
    labels: torch.Tensor
    ecg_ids: torch.Tensor
    patient_ids: torch.Tensor


@dataclass
class PTBXLMISplits:
    """Three splits and the per-lead mean and standard deviation in millivolts."""

    train: ECGSplit
    val: ECGSplit
    test: ECGSplit
    mean: torch.Tensor
    std: torch.Tensor
    lead_names: tuple[str, ...]
    metadata: dict[str, Any]


def _stratify(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Draw ECGs without replacement in proportion to the binary MI label."""
    if not 2 <= n <= len(pool):
        raise ValueError(f"Requested {n} records from a pool of {len(pool)}")
    positives = pool.index[pool["mi"] == 1].to_numpy()
    negatives = pool.index[pool["mi"] == 0].to_numpy()
    if not len(positives) or not len(negatives):
        raise ValueError("Both MI classes are required in each split pool")
    # Keep both classes and keep the sample count exact for small pools.
    lower = max(1, n - len(negatives))
    upper = min(n - 1, len(positives))
    n_pos = int(np.clip(round(n * len(positives) / len(pool)), lower, upper))
    ids = np.concatenate(
        [rng.choice(positives, n_pos, False), rng.choice(negatives, n - n_pos, False)]
    )
    return pool.loc[np.sort(ids)]


def _read_signals(root: Path, paths: tuple[str, ...]) -> np.ndarray:
    """Read calibrated WFDB measurements and verify leads used for ablation."""
    import wfdb

    expected = tuple(lead.upper() for lead in LEAD_NAMES)
    signals = np.empty((len(paths), 12, 1000), dtype=np.float32)
    for i, relative_path in enumerate(paths):
        path = root / relative_path
        header = wfdb.rdheader(str(path))
        leads = tuple(lead.upper() for lead in header.sig_name)
        if header.fs != 100 or leads != expected or set(header.units) != {"mV"}:
            raise ValueError(f"Expected 12 standard leads at 100 Hz in mV: {path}")
        signal = load_ptbxl_record(path)
        if signal.shape != (12, 1000) or not np.isfinite(signal).all():
            raise ValueError(f"Expected a finite 12 x 1000 waveform: {path}")
        signals[i] = signal
    return signals


def load_ptbxl_mi(
    root: str | Path,
    seed: int = 42,
    n_train: int = 800,
    n_val: int = 200,
    cache_dir: str | Path | None = None,
    normalize: bool = True,
) -> PTBXLMISplits:
    """Load label-stratified development ECGs and every official test ECG.

    Args:
        root: Directory containing the v1.0.3 CSVs and ``records100/``.
        seed: Random subset seed. The full fold-10 test set is fixed.
        n_train: Number of ECGs sampled from folds 1–8.
        n_val: Number of ECGs sampled from fold 9.
        cache_dir: Optional private local joblib cache for decoded raw waveform
            blocks from the immutable release. Clear it after changing raw files.
        normalize: Standardize each lead using the selected training ECGs. Set
            to False for the calibrated waveform in mV.

    Returns:
        ECGs in [record, lead, time] order, binary labels, per-record IDs,
        12-element normalization vectors and a serializable split manifest.
    """
    root = Path(root).expanduser().resolve()
    fields = ["ecg_id", "patient_id", "strat_fold", "scp_codes", "filename_lr"]
    records = pd.read_csv(root / "ptbxl_database.csv", usecols=fields)
    if records[fields].isna().any().any() or records["ecg_id"].duplicated().any():
        raise ValueError("PTB-XL metadata contains missing fields or duplicate ECG IDs")
    if not records["strat_fold"].isin(range(1, 11)).all():
        raise ValueError("Expected official strat_fold values between 1 and 10")
    if not records.groupby("patient_id")["strat_fold"].nunique().eq(1).all():
        raise ValueError("A patient has records in more than one official fold")
    records = records.set_index("ecg_id").sort_index()
    class_map = load_diagnostic_class_map(root / "scp_statements.csv")
    if "MI" not in class_map.values():
        raise ValueError("The SCP statement table does not define diagnostic class MI")
    # Code presence determines the task label even if its confidence is zero
    # (unknown). Records with no diagnostic superclass stay in the negative class.
    records["mi"] = [
        int("MI" in aggregate_diagnostic_superclasses(codes, class_map))
        for codes in records["scp_codes"]
    ]
    train_rng, val_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    ]
    folds = records["strat_fold"]
    frames = {
        "train": _stratify(records[folds <= 8], n_train, train_rng),
        "val": _stratify(records[folds == 9], n_val, val_rng),
        "test": records[folds == 10],
    }
    if frames["test"]["mi"].nunique() != 2:
        raise ValueError("The official test fold must contain both MI classes")

    read = _read_signals
    if cache_dir is not None:
        read = Memory(cache_dir, verbose=0).cache(_read_signals)
    splits: dict[str, ECGSplit] = {}
    manifest: dict[str, Any] = {}
    for name, frame in frames.items():
        paths = tuple(frame["filename_lr"].tolist())
        ecg_ids = frame.index.to_numpy(dtype=np.int64)
        patient_ids = frame["patient_id"].to_numpy(dtype=np.int64)
        splits[name] = ECGSplit(
            torch.from_numpy(read(root, paths)),
            torch.from_numpy(frame["mi"].to_numpy(dtype=np.float32)),
            torch.from_numpy(ecg_ids),
            torch.from_numpy(patient_ids),
        )
        manifest[name] = {
            "records": len(frame),
            "patients": int(frame["patient_id"].nunique()),
            "positives": int(frame["mi"].sum()),
            "ecg_ids": ecg_ids.tolist(),
            "patient_ids": patient_ids.tolist(),
        }

    train_signals = splits["train"].signals
    std, mean = torch.std_mean(train_signals, dim=(0, 2), correction=0)
    if not torch.all(std > 0):
        raise ValueError("A training lead has zero standard deviation")
    if normalize:
        for split in splits.values():
            split.signals.sub_(mean[:, None]).div_(std[:, None])
    metadata = {
        "dataset": "PTB-XL 1.0.3",
        "seed": seed,
        "folds": {"train": list(range(1, 9)), "val": [9], "test": [10]},
        "lead_names": list(LEAD_NAMES),
        "sampling_rate_hz": 100,
        "normalized": normalize,
        "training_mean_mv": mean.tolist(),
        "training_std_mv": std.tolist(),
        "splits": manifest,
    }
    return PTBXLMISplits(
        splits["train"], splits["val"], splits["test"], mean, std, LEAD_NAMES, metadata
    )
