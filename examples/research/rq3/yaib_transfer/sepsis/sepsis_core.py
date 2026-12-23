"""Native cohort extraction and aggregate scoring for the paired benchmark."""

import gc
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyhealth
import torch
from pyhealth.benchmarks.yaib_sepsis_transfer import TASKS, SepsisPartitions
from pyhealth.data import Patient
from pyhealth.datasets import MIMIC4EHRDataset, eICUDataset
from pyhealth.metrics.binary import binary_metrics_fn
from scipy.special import expit

tree = Path(pyhealth.__file__).resolve().parent
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

DATA = {
    "mimic4": (
        MIMIC4EHRDataset,
        "RQ3_MIMIC",
        "transfers labevents chartevents outputevents inputevents procedureevents microbiologyevents",
    ),
    "eicu": (
        eICUDataset,
        "RQ3_EICU",
        "lab vitalperiodic vitalaperiodic intakeoutput respiratorycharting nursecharting infusiondrug medication respiratorycare",
    ),
}


audit = {}


def load(domain, tmp):
    cls, folder, tables = DATA[domain]
    task = TASKS[domain]()
    folder_path = Path(os.environ[folder])
    assert folder_path.is_absolute()
    if domain == "eicu":
        stage = tmp / "input"
        stage.mkdir()
        # PyHealth expects an upper-case D. Only alias the ten required tables.
        for table in (
            "patient",
            "lab",
            "vitalPeriodic",
            "vitalAperiodic",
            "intakeOutput",
            "respiratoryCharting",
            "nurseCharting",
            "infusiondrug",
            "medication",
            "respiratoryCare",
        ):
            name = table + ".csv.gz"
            alias = name.replace("infusiondrug", "infusionDrug")
            (stage / alias).symlink_to(folder_path / name)
        folder_path = stage
    db = cls(
        root=str(folder_path),
        tables=tables.split(),
        cache_dir=str(tmp / domain),
        num_workers=1,
    )
    raw = db.load_data()
    if domain == "eicu":
        task._PREVALENCE_BATCH_SIZE = 256
    events = task.pre_filter(raw)
    ids = events.select("patient_id").unique().collect().to_series().sort()
    assert ids.null_count() == 0
    counts = {"after_hospital_filter": 0, "after_base": 0, "early_onsets": 0}
    if domain == "eicu":
        # Observe the native calls after pre_filter without changing their returns.
        original = task._onsets

        def observe(patient, stays):
            result = original(patient, stays)
            counts["after_base"] += stays.height
            counts["early_onsets"] += sum(
                int(v is not None and v < task.MIN_ONSET_HOURS) for v in result.values()
            )
            return result

        task._onsets = observe
    rows = []
    batch = 96 if domain == "eicu" else 16
    for start in range(0, len(ids), batch):
        block = events.filter(
            pl.col("patient_id").is_in(ids[start : start + batch].to_list())
        ).collect(engine="streaming")
        for frame in block.partition_by("patient_id"):
            person = Patient(frame["patient_id"][0], frame)
            if domain == "eicu":
                counts["after_hospital_filter"] += task._stays(person).height
            rows.extend(task(person))
        del block
    if domain == "eicu":
        assert counts["after_base"] - counts["early_onsets"] == len(rows)
        audit.update(counts)
    return rows


def scores(y, p):
    assert len(y) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    pos = int(y.sum())
    neg = len(y) - pos
    names = ["ECE", "brier"]
    reasons = {}
    if pos and neg:
        names += ["roc_auc"]
    else:
        reasons["roc_auc"] = "only one observed class"
    if pos:
        names += ["pr_auc"]
    else:
        reasons["pr_auc"] = "no positives for recall"
    native = binary_metrics_fn(y, p, metrics=names)
    bins = np.searchsorted(np.arange(1, 20) / 20, p, side="left")
    ref = {
        "ECE": abs(np.bincount(bins, weights=p - y)).sum() / len(y),
        "brier": np.mean((p - y) ** 2),
    }
    _, index = np.unique(-p, return_inverse=True)
    tp = np.bincount(index, weights=y)
    fp = np.bincount(index, weights=1 - y)
    if pos:
        ref["pr_auc"] = np.dot(tp, tp.cumsum() / (tp + fp).cumsum()) / pos
        if neg:
            ref["roc_auc"] = np.dot(tp, neg - fp.cumsum() + fp / 2) / (pos * neg)
    assert set(native) == set(ref)
    for k, expected in ref.items():
        assert np.isclose(native[k], expected, atol=1e-10, rtol=0)
    return {
        "metrics": {
            **{k: float(v) for k, v in native.items()},
            **dict.fromkeys(reasons),
        },
        "undefined": reasons,
    }


def design(b):
    # Causal forward-filled dynamic variables, current and running prefix mean.
    valid = b["valid"]
    x = b["dynamic"].double().clamp(-5, 5)
    x[~valid] = float("nan")
    means = x.cumsum(1) / torch.arange(1, x.shape[1] + 1)[None, :, None]
    z = torch.cat((x, means), dim=-1)[valid].numpy()
    assert np.isfinite(z).all()
    return np.column_stack((z, np.ones(len(z))))


def unpack(view, part, lookup):
    keys = view.keys(part)
    pieces = []
    truth = []
    pads = 0
    offset = 0
    for b in view.batches(part, batch_size=32):
        mask = b["valid"]
        subset = keys[offset : offset + len(mask)]
        offset += len(mask)
        expected = [
            (*k, h) for k in subset for h in range(len(lookup[k]["dynamic"]["time"]))
        ]
        assert b["keys"] == expected
        assert mask.sum(1).tolist() == [
            len(lookup[k]["dynamic"]["time"]) for k in subset
        ]
        y = b["labels"][mask].numpy().reshape(-1).astype(int)
        assert np.array_equal(
            y, [lookup[(d, i, s)]["sepsis"]["values"][h][0] for d, i, s, h in expected]
        )
        truth.append(y)
        pieces.append(design(b))
        pads += int((~mask).sum())
    x, y = np.vstack(pieces), np.concatenate(truth)
    assert offset == len(keys)
    return (
        x,
        y,
        {
            "patients": len({k[1] for k in keys}),
            "stays": len(keys),
            "valid_hours": len(y),
            "positive_hours": int(y.sum()),
            "excluded_pads": pads,
        },
    )


def prefix(view, lookup):
    # Compare independently repacked raw prefixes after source fit.
    from copy import deepcopy

    tr = view._transfer
    for key in view.keys("target_test")[:5]:
        raw = lookup[key]
        short = deepcopy(raw)
        n = max(7, len(raw["dynamic"]["time"]) // 2)
        for field in ("dynamic", "sepsis"):
            for name in ("time", "values"):
                short[field][name] = short[field][name][:n]
        a = design(tr.batch(key[0], [raw]))
        b = design(tr.batch(key[0], [short]))
        assert np.allclose(a[:n], b, rtol=0, atol=1e-10)


def fit(x, y):
    w = np.zeros(x.shape[1])
    w[-1] = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
    for _ in range(100):
        g = x.T @ (expit(x @ w) - y) / len(y)
        g[:-1] += 0.01 * w[:-1]
        w -= 0.05 * g
    assert np.isfinite(w).all()
    w.flags.writeable = False
    return w


def evaluate(data, lookup, source, seed, collector=None):
    view = SepsisPartitions(**data, source=source, seed=seed)
    parts = ["train", "validation", "source_test", "target_test"]
    patients = [{k[:2] for k in view.keys(p)} for p in parts]
    assert sum(map(len, patients)) == len(set.union(*patients))
    assert sorted(k for p in parts for k in view.keys(p)) == sorted(lookup)
    x, y, train = unpack(view, "train", lookup)
    w = fit(x, y)
    prefix(view, lookup)
    item = {
        "source": source,
        "target": view.keys("target_test")[0][0],
        "seed": seed,
        "train": train,
    }
    for part in parts[1:]:
        x, y, stats = unpack(view, part, lookup)
        probability = expit(x @ w)
        item[part] = dict(**stats, **scores(y, probability))
        if collector is not None and part in ("source_test", "target_test"):
            collector.add(
                source, seed, part, view.keys(part), lookup, y, probability, item[part]
            )
    return item


def main(mode, tmp, collector=None):
    for y in ([0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 0]):
        scores(np.array(y), np.array([0.0, 0.05, 0.05, 1.0]))
    data = {}
    for d in DATA:
        data[d] = load(d, tmp)
        gc.collect()
    lookup = {
        (d, str(r["patient_id"]), str(r["stay_id"])): r for d in data for r in data[d]
    }
    assert len(lookup) == sum(map(len, data.values()))
    if collector is not None:
        collector.register(data)
    runs = [
        evaluate(data, lookup, d, s, collector) for d in DATA for s in (42, 1337, 2024)
    ]
    for name, module in list(sys.modules.items()):
        if name == "pyhealth" or name.startswith("pyhealth."):
            path = getattr(module, "__file__", None)
            if path:
                assert Path(path).resolve().is_relative_to(tree)
    result = {
        "head": "dfa5e53c6728bce0570c1979353c87c94869f61d",
        "mode": mode,
        "pyhealth": pyhealth.__version__,
        "scope": f"Retrospective {mode} valid hours. Distinct native outcomes.",
        "model": "Prefix logistic, 100 full gradient steps, lr 0.05, L2 0.01, no selection",
        "metrics": "Native roc_auc, average precision pr_auc, ECE 20 equal width, Brier. All defined values recomputed independently.",
        "eicu_flow": audit,
        "pairs": runs,
    }
    return result
