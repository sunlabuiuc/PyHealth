"""Aggregate-only offline transfer on launcher-provided inputs."""

import csv
import gzip
import hashlib
import math
import pickle
from itertools import combinations
from types import SimpleNamespace as Box

import numpy as np
import polars as pl
import torch
from pyhealth.benchmarks.yaib_kidney_transfer import KidneyTransfer, design, experiment
from pyhealth.data import Patient
from pyhealth.datasets import MIMIC4EHRDataset
from pyhealth.tasks import YAIBKidneyFunctionEICU, YAIBKidneyFunctionMIMIC4
from pyhealth.tasks import yaib_eicu as ya

SEEDS = (42, 1337, 2024)
CREA = YAIBKidneyFunctionMIMIC4.DYNAMIC_FEATURES.index("crea")
AGE = YAIBKidneyFunctionMIMIC4.STATIC_FEATURES.index("age")
PARTS = ("train", "validation", "source_test", "target_test")

FILES = (
    "patient.csv.gz",
    "lab.csv.gz",
    "vitalPeriodic.csv.gz",
    "vitalAperiodic.csv.gz",
    "intakeOutput.csv.gz",
    "respiratoryCharting.csv.gz",
    "nurseCharting.csv.gz",
)
# The native loader executes the configured joins. Retain just the columns needed.
KEEP = {
    "patients": "gender anchor_age anchor_year",
    "admissions": "hadm_id",
    "icustays": "hadm_id stay_id outtime",
    "labevents": "hadm_id itemid valuenum valueuom",
    "chartevents": "hadm_id stay_id itemid valuenum valueuom",
    "outputevents": "hadm_id stay_id itemid value valueuom",
}


def require(ok):
    if not ok:
        raise ValueError("inconsistent audit input")


def load(folder, cache, task):
    db = MIMIC4EHRDataset(
        root=str(folder),
        tables=["labevents", "chartevents", "outputevents"],
        cache_dir=str(cache),
        num_workers=1,
    )
    cols = ["patient_id", "event_type", "timestamp", "_source_row"]
    cols += [f"{t}/{name}" for t, fields in KEEP.items() for name in fields.split()]
    events = task.pre_filter(db.load_data()).select(cols).collect()
    require(events["patient_id"].null_count() == 0)
    require(set(events["event_type"].unique()) == set(KEEP))
    return events


class Slice:
    def __init__(self, pid, blocks, index):
        self.patient_id = pid
        self.blocks = blocks
        self.index = index

    def get_events(self, event_type, return_df=False):
        frame = self.blocks[event_type]
        start, length = self.index[event_type].get(self.patient_id, (0, 0))
        frame = frame.slice(start, length)
        if return_df:
            return frame
        assert event_type == "patient"
        return [
            Box(
                event_type=event_type,
                attr_dict={k.split("/")[1]: v for k, v in rec.items()},
            )
            for rec in frame.iter_rows(named=True)
        ]


def read(path, name, wanted):
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        cols = {k.lower(): k for k in next(csv.reader(f))}
    raw = pl.read_csv(
        path, columns=[cols[c] for c in sorted(wanted)], infer_schema=False
    )
    return raw.rename({k: name + "/" + k.lower() for k in raw.columns})


def partition(directory):
    stay = "patientunitstayid"
    name = "patient"
    wanted = {
        "uniquepid",
        "patientunitstayid",
        "unitdischargeoffset",
        "hospitalid",
        "unitdischargestatus",
        "age",
        "gender",
        "admissionheight",
        "admissionweight",
    }
    table = read(directory / "patient.csv.gz", name, wanted)
    owners = table.select(
        pl.col("patient/" + stay).alias("sid"), pl.col("patient/uniquepid").alias("pid")
    )
    assert owners["sid"].n_unique() == owners.height and not owners["pid"].null_count()
    blocks, index = {}, {}
    for fname in FILES:
        name = fname.split(".")[0].lower()
        if name == "patient":
            frame = table.with_columns(pl.col("patient/uniquepid").alias("pid"))
        else:
            wanted = {stay, ya._TABLE_OFFSETS[name]}
            if name == "lab":
                wanted.update(("labname", "labresult", "labmeasurenameinterface"))
            else:
                for _, _, items in ya._DYNAMIC_FEATURES.values():
                    for item in items:
                        if item.table == name:
                            wanted.update(
                                k for k in (item.value_column, item.selector) if k
                            )
            raw = read(directory / fname, name, wanted)
            frame = raw.join(
                owners,
                left_on=name + "/" + stay,
                right_on="sid",
                how="inner",
                maintain_order="left",
            )
            assert frame.height == raw.height
            del raw
        frame = frame.sort("pid", maintain_order=True)
        sizes = frame.group_by("pid", maintain_order=True).len()
        index[name] = {}
        start = 0
        for pid, size in sizes.iter_rows():
            index[name][pid] = (start, size)
            start += size
        assert start == frame.height
        blocks[name] = frame.drop("pid")
    assert set(blocks) == {"patient", *ya._TABLE_OFFSETS}
    for pid in index["patient"]:
        yield Slice(pid, blocks, index)


def cohort(mimic, eicu, cache):
    task = YAIBKidneyFunctionMIMIC4()
    frame = load(mimic, cache, task)
    m = [
        row
        for part in frame.partition_by("patient_id")
        for row in task(Patient(part["patient_id"][0], part))
    ]
    del frame
    task = YAIBKidneyFunctionEICU()
    e = [r for person in partition(eicu) for r in task(person)]
    return {"mimic4": m, "eicu": e}


def state(view):
    # Only in-memory comparison. No fitted state or hashes leave the process.
    return hashlib.sha256(
        pickle.dumps((view.labels.processor, view.proc), protocol=5)
    ).digest()


def audit(view, source, seed):
    patients = sorted({p for d, p, _ in view.rows if d == source})
    n = len(patients)
    order = np.random.Generator(np.random.PCG64(seed)).permutation(n)
    cuts = [0, 8 * n // 10, 9 * n // 10, n]
    groups = [{(d, p) for d, p, _ in view.order[part]} for part in PARTS]
    require(all(a.isdisjoint(b) for a, b in combinations(groups, 2)))
    for i, group in enumerate(groups[:3]):
        require(group == {(source, patients[j]) for j in order[cuts[i] : cuts[i + 1]]})
    require(set(view.order["target_test"]) == {k for k in view.rows if k[0] != source})
    train = [view.rows[k] for k in view.order["train"]]
    for field, col in (("dynamic", CREA), ("static", AGE)):
        observations = np.concatenate(
            [np.asarray(row[field]["values"])[:, col] for row in train]
        )
        stats = view.proc[field]._normalizers[0].statistics._stats
        require(bool(stats))
        for item in stats.values():
            require(
                np.allclose(
                    [item["mean"].ravel()[col], item["std"].ravel()[col]],
                    [np.nanmean(observations), np.nanstd(observations)],
                    equal_nan=True,
                    rtol=1e-5,
                    atol=1e-6,
                )
            )
    raw = [float(r["creatinine"]) for r in train]
    low, high = min(raw), max(raw)
    scale = high - low or 1.0
    proc = view.labels.processor
    require(
        proc.normalization == "minmax" and proc.center == low and proc.scale == scale
    )
    for part in PARTS:
        truth = np.asarray(
            [view.rows[k]["creatinine"] for k in view.order[part]], dtype=float
        )
        observed = view.labels.scaled[part].numpy().ravel()
        expected = ((truth - low) / scale).astype(np.float32)
        require(np.array_equal(observed, expected))
        require(np.all(observed[truth < low] < 0))
        if high > low:
            require(np.all(observed[truth > high] > 1))
    # Boundary checks in physical units, even if all real labels are in range.
    require(
        proc.process(low - scale).item() == -1
        and proc.process(low + 2 * scale).item() == 2
    )
    return low, scale


def assess(data, source, seed, observe=None):
    target = next(d for d in data if d != source)
    row = {"source": source, "target": target, "seed": seed}

    def unavailable(reason):
        for part in PARTS[2:]:
            row[part] = {"mae": None, "rmse": None, "reason": reason}
        return row

    if not data[target] or len({str(r["patient_id"]) for r in data[source]}) < 6:
        return unavailable("empty target or insufficient source patients")
    view = KidneyTransfer(**data, source=source, seed=seed)
    low, scale = audit(view, source, seed)
    if view.labels.constant:
        return unavailable("constant source training labels")
    x, y = design(view, "train")
    stamp = state(view)
    trace = []
    loss_calls = 0

    def collect(layer, args, out):
        nonlocal loss_calls
        if isinstance(layer, torch.nn.MSELoss):
            require(torch.equal(args[1], y))
            loss_calls += 1
        if isinstance(layer, torch.nn.Linear):
            if layer.training:
                require(torch.equal(args[0], x))
            else:
                require(not any(p.requires_grad for p in layer.parameters()))
                require(state(view) == stamp)
                trace.append(
                    (
                        layer,
                        torch.cat([p.detach().flatten() for p in layer.parameters()]),
                        args[0].clone(),
                        out.clone(),
                    )
                )

    handle = torch.nn.modules.module.register_module_forward_hook(collect)
    try:
        report, params = experiment(view)
    finally:
        handle.remove()
    require(loss_calls == 82)  # initial, 80 gradient steps, final
    require(len(trace) == 3 and state(view) == stamp)
    require(
        all(layer is trace[0][0] and torch.equal(w, params) for layer, w, _, _ in trace)
    )
    require(
        torch.isfinite(params).all()
        and report["train_mse_scaled"][1] < report["train_mse_scaled"][0]
    )
    for part, (_, _, seen, out) in zip(PARTS[2:], trace[1:], strict=True):
        features, _ = design(view, part)
        require(torch.equal(seen, features))
        pred = torch.nn.functional.linear(
            features, params[:2].reshape(1, 2), params[2:]
        )
        require(torch.equal(pred, out))
        if observe is not None:
            observe(
                source,
                seed,
                part,
                [(d, pid) for d, pid, _ in view.order[part]],
                *view.labels.mg_dl(part, out),
            )
        truth = np.asarray(
            [view.rows[k]["creatinine"] for k in view.order[part]], dtype=float
        )
        restored = pred.numpy().ravel().astype(float) * scale + low
        errors = restored - truth
        manual = (
            np.linalg.norm(errors, ord=1) / len(errors),
            np.linalg.norm(errors) / math.sqrt(len(errors)),
        )
        row[part] = {}
        for metric, value in zip(("mae", "rmse"), manual, strict=True):
            actual = report[part][metric]
            require(math.isfinite(actual) and abs(value - actual) < 2e-6)
            row[part][metric] = actual
    require(state(view) == stamp)
    row["checks"] = {
        "source_scale": True,
        "unchanged_fit": True,
        "unclipped_truth": True,
        "inverse_metrics": True,
    }
    outside = bool(
        (
            (view.labels.scaled["target_test"] < 0)
            | (view.labels.scaled["target_test"] > 1)
        ).any()
    )
    return {**row, "_extrapolation": outside}


def run(mimic, eicu, cache, mode, observe=None):
    torch.use_deterministic_algorithms(True)
    data = cohort(mimic, eicu, cache)
    require(
        all(
            "mortality" not in r and "creatinine" in r
            for rows in data.values()
            for r in rows
        )
    )
    runs = [assess(data, source, seed, observe) for source in data for seed in SEEDS]
    flags = [r.pop("_extrapolation", False) for r in runs]
    return {
        "scope": ("public demos only" if mode == "demo" else "full data")
        + ", retrospective native kidney function",
        "unit": "mg/dL",
        "source_patient_split": [0.8, 0.1, 0.1],
        "tuning": False,
        "target_outside_source_range_observed_any_run": any(flags),
        "runs": runs,
    }
