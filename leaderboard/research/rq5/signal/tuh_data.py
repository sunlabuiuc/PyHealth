"""One private signal array per run, indexed by patient and by annotation row."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import PatientSplit
from pyhealth.tasks.tuh_referential_tasks import (
    EEGAbnormalTUABReferential as Abnormal,
    EEGEventsTUEVReferential as Events,
    missing_referential_channels,
)


# Retained training rows, eval rows, training IDs, eval IDs, skipped files.
RELEASE = {False: (372138, 36945, 2075, 253, 3), True: (83932, 28305, 290, 80, 1)}


def recording(path, events, params):
    """Return microvolt windows and labels, or None for an incomplete montage."""
    if events:
        signals, times, annotations, raw = Events.readEDF(str(path), **params)
        if missing_referential_channels(raw.ch_names):
            return None
        annotations = np.atleast_2d(annotations)
        windows, _, _ = Events.BuildEvents(
            Events.convert_signals(signals, raw), times, annotations
        )
        return windows, annotations[:, 3].astype(int) - 1

    try:
        signals, channels = Abnormal.read_and_process_edf(str(path), **params)
    except ValueError as exc:
        if "23-channel" not in str(exc):
            raise
        return None
    signals = Abnormal.convert_to_bipolar(signals, channels)
    n = signals.shape[1] // 2000
    windows = signals[:, :n * 2000].reshape(23, n, 2000).transpose(1, 0, 2)
    return windows, np.full(n, int(path.parent.parent.name == "abnormal"))


def partitions(meta, seeds):
    groups = defaultdict(list)
    patients = meta["patient_id"]
    for i in np.flatnonzero(meta["split"] == "train"):
        groups[patients[i]].append(i)
    test = np.flatnonzero(meta["split"] == "eval")
    if set(groups).intersection(patients[test]):
        raise ValueError("Patient ID in both official partitions")
    splits = {}
    for seed in seeds:
        train, val = PatientSplit(ratios=(0.8, 0.2), seed=seed).split_indices(groups)
        if set(patients[train]).intersection(patients[val]):
            raise ValueError("Patient leakage")
        splits[seed] = tuple(torch.as_tensor(x, dtype=torch.long) for x in (train, val, test))
    return splits


def prepare(root: Path, work: Path, spec, events):
    """Read the official edf/ directory without creating dataset metadata there."""
    expected = RELEASE[events]
    rows = sum(expected[:2])
    width = 1000 if events else 2000
    pattern = "*/*.edf" if events else "*/01_tcp_ar/*.edf"
    dest = work / "signal.npy"
    signals = np.lib.format.open_memmap(dest, "w+", np.float32, (rows, 23, width))
    records, skipped = [], []
    for part in ("train", "eval"):
        for path in sorted((root / part).glob(pattern)):
            item = recording(path, events, spec["controls"]["task"]["params"])
            if item is None:
                skipped.append(str(path.relative_to(root)))
                continue
            x, labels = item
            if x.shape != (len(labels), 23, width) or not np.isfinite(x).all():
                raise ValueError("Invalid recording")
            start = len(records)
            signals[start:start + len(x)] = x
            patient = path.parent.name if events else path.stem.split("_")[0]
            records.extend((patient, f"{path.stem}:{i}", y, part) for i, y in enumerate(labels))
    signals.flush()
    del signals
    (work / "excluded.txt").write_text("\n".join(skipped))
    if len(records) != rows or len(skipped) != expected[4]:
        raise ValueError("Unexpected release, montage exclusions or window count")
    keys = ("patient_id", "window_id", "label", "split")
    meta = dict(zip(keys, map(np.asarray, zip(*records))))
    np.savez(work / "meta.npz", **meta)
    splits = partitions(meta, spec["controls"]["seeds"])
    for seed, (train, val, test) in splits.items():
        for idx in (train, val, test):
            if set(meta["label"][idx.numpy()]) != set(range(6 if events else 2)):
                raise ValueError("Missing class")
        np.savez(work / f"split{seed}.npz", train=train, val=val, test=test)
    people = meta["patient_id"]
    if (len(train) + len(val), len(test), len(set(people[meta["split"] == "train"])),
            len(set(people[test.numpy()]))) != expected[:4]:
        raise ValueError("Unexpected patient or row counts")
    return torch.from_numpy(np.load(dest)), meta, splits
