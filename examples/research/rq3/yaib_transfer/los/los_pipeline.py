# Zhaojie Chai (ZhaojieC)
"""Retrospective YAIB LOS transfer. Return aggregate diagnostics only."""

import csv
import gc
import gzip
import math
import pickle
from functools import partial
from hashlib import sha256

import numpy as np
import polars as pl
import torch
from pyhealth.benchmarks.yaib_los_transfer import YAIBLengthOfStayTransfer
from pyhealth.data import Patient
from pyhealth.datasets import MIMIC4EHRDataset
from pyhealth.tasks import YAIBLengthOfStayEICU, YAIBLengthOfStayMIMIC4, yaib_eicu
from torch import nn
from torch.nn.utils.rnn import pad_sequence

DOMAINS = ("mimic4", "eicu")
SEEDS = (42, 1337, 2024)
BATCH = 32
STEPS = 6
LR = 0.04
EFILES = (
    "lab",
    "vitalPeriodic",
    "vitalAperiodic",
    "intakeOutput",
    "respiratoryCharting",
    "nurseCharting",
)


def mimic_rows(root, cache):
    task = YAIBLengthOfStayMIMIC4()
    db = MIMIC4EHRDataset(
        root=str(root),
        cache_dir=str(cache),
        num_workers=1,
        tables=["transfers", "labevents", "chartevents", "outputevents"],
    )
    fields = {
        "patients": "gender anchor_age anchor_year",
        "admissions": "hadm_id",
        "icustays": "hadm_id stay_id outtime",
        "transfers": "hadm_id eventtype careunit",
        "labevents": "hadm_id itemid valuenum valueuom",
        "chartevents": "hadm_id stay_id itemid valuenum valueuom",
        "outputevents": "hadm_id stay_id itemid value valueuom",
    }
    cols = ["patient_id", "event_type", "timestamp", "_source_row"]
    cols += [f"{k}/{v}" for k, spec in fields.items() for v in spec.split()]
    events = task.pre_filter(db.load_data()).select(cols).collect()
    assert not events["patient_id"].null_count()
    assert set(events["event_type"].unique()) == set(fields)
    for frame in events.partition_by("patient_id"):
        yield from task(Patient(frame["patient_id"][0], frame))


def projection(root, name, columns):
    path = root / f"{name}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
        header = {s.lower(): s for s in next(csv.reader(stream))}
    table = pl.read_csv(
        path, columns=[header[c] for c in sorted(columns)], infer_schema=False
    )
    return table.rename({k: f"{name.lower()}/{k.lower()}" for k in table.columns})


class Slice:
    """Only the table access used by the native eICU LOS task."""

    def __init__(self, pid, blocks, index):
        self.patient_id = pid
        self.blocks, self.index = blocks, index

    def get_events(self, event_type, return_df=False):
        assert return_df
        return self.blocks[event_type].slice(
            *self.index[event_type].get(self.patient_id, (0, 0))
        )


def eicu_rows(root):
    task = YAIBLengthOfStayEICU()
    assert not task._PREVALENCE_TABLES
    sid = "patientunitstayid"
    patient = projection(
        root,
        "patient",
        {
            sid,
            "uniquepid",
            "unitdischargeoffset",
            "unitdischargestatus",
            "hospitalid",
            "age",
            "gender",
            "admissionheight",
            "admissionweight",
        },
    )
    owners = patient.select(
        pl.col("patient/" + sid).alias("sid"), pl.col("patient/uniquepid").alias("pid")
    )
    assert owners["sid"].n_unique() == owners.height
    assert not owners["sid"].null_count() and not owners["pid"].null_count()
    blocks, index = {}, {}
    for file in ("patient", *EFILES):
        name = file.lower()
        if name == "patient":
            frame = patient.with_columns(pl.col("patient/uniquepid").alias("pid"))
        else:
            columns = {sid, yaib_eicu._TABLE_OFFSETS[name]}
            if name == "lab":
                columns.update(("labname", "labresult", "labmeasurenameinterface"))
            else:
                for _, _, items in yaib_eicu._DYNAMIC_FEATURES.values():
                    for item in items:
                        if item.table == name:
                            columns.update(
                                v for v in (item.value_column, item.selector) if v
                            )
            raw = projection(root, file, columns)
            frame = raw.join(
                owners,
                left_on=f"{name}/{sid}",
                right_on="sid",
                how="inner",
                maintain_order="left",
            )
            assert frame.height == raw.height
            del raw
        frame = frame.sort("pid", maintain_order=True)
        index[name] = {}
        start = 0
        for pid, n in frame.group_by("pid", maintain_order=True).len().iter_rows():
            index[name][pid] = (start, n)
            start += n
        assert start == frame.height
        blocks[name] = frame.drop("pid")
    assert set(blocks) == {"patient", *yaib_eicu._TABLE_OFFSETS}
    for pid in index["patient"]:
        yield from task(Slice(pid, blocks, index))


def key(domain, row):
    return domain, str(row["patient_id"]), str(row["stay_id"])


def partitions(rows, source, seed):
    """Replicate PatientSplit's sorted-patient permutation and cumulative cuts."""
    subjects = sorted({k[1] for k in rows if k[0] == source})
    n = len(subjects)
    idx = np.random.default_rng(seed).permutation(n)
    groups = np.split(idx, [8 * n // 10, 9 * n // 10])
    expected = {}
    for part, indices in zip(
        ("train", "validation", "source_test"), groups, strict=True
    ):
        ids = {subjects[i] for i in indices}
        expected[part] = {k for k in rows if k[0] == source and k[1] in ids}
    expected["target_test"] = {k for k in rows if k[0] != source}
    assert set.union(*expected.values()) == set(rows)
    assert sum(map(len, expected.values())) == len(rows)
    return expected


def transfer(pools, source, seed, expected):
    v = YAIBLengthOfStayTransfer(*pools, source=source, seed=seed)
    for part, keys in expected.items():
        assert set(v.keys(part)) == keys
    return v


def state(view):
    # In-memory comparison only. Never persist or deserialize an object.
    return sha256(pickle.dumps((view.features, view.label), protocol=5)).digest()


def values(view, batch):
    """Split by feature offsets. Never read a label, a label mask or any statics."""
    schema = view.features["dynamic"].batch_schema()
    fields = dict(zip(schema, batch.features["dynamic"], strict=True))
    x = fields[0, "values"][:, :3].contiguous()
    assert x.dtype == torch.float32 and x.isfinite().all()
    return x.split(fields[0, "offsets"].diff().tolist())


def prefix(x):
    """Current and prefix-mean vectors, vectorized per stay."""
    running = x.double().cumsum(0) / torch.arange(1, len(x) + 1)[:, None]
    return torch.cat((x, running.float()), dim=1)


def output(model, series):
    # Each independent linear operation sees six values only. No batch statistics.
    return [model(prefix(x)).flatten() for x in series]


def packed(batch, outputs):
    padded = pad_sequence(outputs, batch_first=True, padding_value=math.nan)
    _, valid = batch.dense()
    flat = batch.pack(padded, valid)
    assert torch.equal(flat.flatten(), torch.cat(outputs))
    assert torch.equal(flat, batch.pack(padded.masked_fill(~valid, 1e9), valid))
    return padded, valid, flat


def fit(view):
    """Fixed full-batch optimization. The only partition opened here is train."""
    data = list(view.batches("train", batch_size=BATCH))
    assert tuple(k for b in data for k in b.keys) == view.keys("train")
    inputs = [values(view, b) for b in data]
    count = sum(len(x) for group in inputs for x in group)
    model = nn.Linear(6, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    trace = []
    for _ in range(STEPS):
        model.zero_grad(set_to_none=True)
        for b, seq in zip(data, inputs, strict=True):
            padded, valid, flat = packed(b, output(model, seq))
            padded.retain_grad()
            assert flat.dtype == b.labels[0].dtype == torch.float32
            loss = view.label.loss(flat, b.labels) * (len(flat) / count)
            assert loss.isfinite()
            loss.backward()
            assert torch.count_nonzero(padded.grad[~valid]) == 0
            gradient = 2 * (flat.detach().flatten() - b.labels[0].flatten()) / count
            torch.testing.assert_close(
                padded.grad[valid], gradient, atol=1e-8, rtol=1e-5
            )
        with torch.no_grad():
            for p in model.parameters():
                assert p.grad.isfinite().all()
                p.add_(p.grad, alpha=-LR)
            trace.append(torch.cat([p.flatten() for p in model.parameters()]).clone())
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()
    assert torch.isfinite(torch.stack(trace)).all() and trace[-1].abs().sum() > 0
    return model, torch.stack(trace)


def stats(rows, train):
    selected = [rows[k] for k in sorted(train)]
    x = np.concatenate([r["dynamic"]["values"][:, :3] for r in selected]).astype(float)
    y = np.concatenate([r["los"]["values"] for r in selected]).ravel()
    mu = np.nanmean(x, 0)
    sd = np.nanstd(x, 0)
    return (float(y.min()), float(y.max()), np.nan_to_num(mu), np.where(sd > 0, sd, 1))


def alternate(rows, source, seed, expected, reference, trace):
    """Replace every nontrain stay with an unrelated grid. No new model selection."""

    def changed(k, row):
        if k in expected["train"]:
            return row
        time = np.arange(7)
        return {
            "patient_id": k[1],
            "stay_id": k[2],
            "dynamic": {"time": time, "values": np.full((7, 48), 5000.0)},
            "static": {"values": np.full((1, 4), -77.0)},
            "los": {"time": time.copy(), "values": (6 - time)[:, None]},
        }

    pools = [[changed(k, r) for k, r in rows.items() if k[0] == d] for d in DOMAINS]
    control = transfer(pools, source, seed, expected)
    assert state(control) == reference
    _, other = fit(control)
    assert torch.equal(trace, other)


def raw_design(row, mu, sd):
    """Independently forward fill and standardize three raw channels."""
    raw = row["dynamic"]["values"][:, :3]
    n = len(raw)
    valid = np.isfinite(raw)
    where = np.maximum.accumulate(np.where(valid, np.arange(n)[:, None], -1), axis=0)
    filled = np.vstack([raw, mu])[where, np.arange(3)]
    return (filled - mu) / sd


def summaries(arrays):
    mae = [float(np.mean(abs(a))) for a in arrays]
    mse = [float(np.mean(a**2)) for a in arrays]
    pooled = np.concatenate(arrays)
    return {
        "hour_mae": float(np.mean(abs(pooled))),
        "hour_rmse": float(np.sqrt(np.mean(pooled**2))),
        "stay_mae": float(np.mean(mae)),
        "stay_rmse": math.sqrt(float(np.mean(mse))),
    }


@torch.no_grad()
def evaluate(view, rows, part, model, stats_train, *, record=None):
    lo, hi, mu, sd = stats_train
    scale = hi - lo or 1.0
    assert view.label.base.center == lo and view.label.base.scale == scale
    coeff = model.weight[0].double().numpy()
    bias = float(model.bias.item())
    keyed, manual, rebuilt = [], {}, []
    n_pad = outside = zeros = total = 0
    for b in view.batches(part, batch_size=BATCH):
        series = values(view, b)
        pred = output(model, series)
        padded, valid, _ = packed(b, pred)
        n_pad += int((~valid).sum())
        pairs = b.keyed(padded, valid)
        assert pairs == [
            ((*k, h), v)
            for k, z in zip(b.keys, pred, strict=True)
            for h, v in enumerate(z.tolist())
        ]
        keyed.extend(pairs)
        for k, x, yhat in zip(b.keys, series, pred, strict=True):
            # Keep the prefix fixed while changing or deleting its suffix.
            cut = len(x) // 2
            altered = x.clone()
            altered[cut:] = -123.0
            assert torch.equal(output(model, [altered])[0][:cut], yhat[:cut])
            torch.testing.assert_close(
                output(model, [x[:cut]])[0], yhat[:cut], atol=1e-6, rtol=1e-6
            )
            raw = rows[k]
            truth = np.asarray(raw["los"]["values"], dtype=float).ravel()
            design = raw_design(raw, mu, sd)
            np.testing.assert_allclose(design, x.numpy(), rtol=3e-5, atol=3e-5)
            mean = design.cumsum(0) / np.arange(1, len(x) + 1)[:, None]
            own = (design @ coeff[:3] + mean @ coeff[3:] + bias) * scale + lo
            prediction = yhat.double().numpy() * scale + lo
            assert len(truth) == len(prediction)
            rebuilt.append(own - truth)
            manual[k] = truth, prediction
            outside += int(np.count_nonzero((truth < lo) | (truth > hi)))
            zeros += int(np.count_nonzero(truth == 0))
            total += len(truth)
    assert total == len(keyed) and len(manual) == len(view.keys(part))
    restored = view.restore(part, reversed(keyed), batch_size=19)
    assert set(restored) == set(manual)
    sums, squares = [], []
    for k, (truth, pred) in manual.items():
        y, p = restored[k]
        np.testing.assert_allclose(y, truth, atol=2e-5, rtol=0)
        np.testing.assert_allclose(p, pred, atol=1e-10, rtol=0)
        sums.append(math.fsum(abs(pred - truth)))
        squares.append(math.fsum((pred - truth) ** 2))
    labels, preds = zip(*restored.values(), strict=True)
    scores = view.label.metrics_fn(labels, preds, metrics=["mae", "mse"])
    result = summaries([p - y for y, p in restored.values()])
    assert math.isclose(scores["mae"], result["hour_mae"], abs_tol=1e-8)
    assert math.isclose(math.sqrt(scores["mse"]), result["hour_rmse"], abs_tol=1e-8)
    sizes = [len(y) for y, _ in manual.values()]
    assert sum(sizes) == total
    independent = {
        "hour_mae": math.fsum(sums) / total,
        "hour_rmse": math.sqrt(math.fsum(squares) / total),
        "stay_mae": math.fsum(a / n for a, n in zip(sums, sizes, strict=True))
        / len(sizes),
        "stay_rmse": math.sqrt(
            math.fsum(a / n for a, n in zip(squares, sizes, strict=True)) / len(sizes)
        ),
    }
    recheck = summaries(rebuilt)
    direct = max(abs(result[k] - independent[k]) for k in result)
    recomputed = max(abs(result[k] - recheck[k]) for k in result)
    assert direct <= 2e-5 and recomputed <= 1e-3
    if record is not None:
        record(restored, result, total)
    return {
        "metrics_hours": result,
        "valid_hours": total,
        "valid_zeros": zeros,
        "excluded_padding": n_pad,
        "outside_source_training_range": outside,
        "max_metric_delta_raw_hours": direct,
        "max_metric_delta_numpy_hours": recomputed,
        "absolute_error_sum": math.fsum(sums),
        "squared_error_sum": math.fsum(squares),
        "stay_mae_sum": math.fsum(a / n for a, n in zip(sums, sizes, strict=True)),
        "stay_mse_sum": math.fsum(a / n for a, n in zip(squares, sizes, strict=True)),
        "undefined_reason": None,
    }


def run(mimic_root, eicu_root, cache, *, intervals=None):
    for task in (YAIBLengthOfStayMIMIC4, YAIBLengthOfStayEICU):
        assert list(task.DYNAMIC_FEATURES[:3]) == ["alb", "alp", "alt"]
    mimic = list(mimic_rows(mimic_root, cache))
    gc.collect()
    eicu = list(eicu_rows(eicu_root))
    gc.collect()
    pools = (mimic, eicu)
    rows = {key(d, r): r for d, data in zip(DOMAINS, pools, strict=True) for r in data}
    assert len(rows) == len(mimic) + len(eicu)
    if intervals is not None:
        intervals.prepare(rows, DOMAINS, SEEDS)
    runs = []
    for source, target in (DOMAINS, DOMAINS[::-1]):
        for seed in SEEDS:
            expected = partitions(rows, source, seed)
            counts = {
                p: {"patients": len({k[1] for k in keys}), "stays": len(keys)}
                for p, keys in expected.items()
            }
            result = {
                "source": source,
                "target": target,
                "seed": seed,
                "counts": counts,
            }
            runs.append(result)
            if not all(expected.values()):
                for p in ("source_test", "target_test"):
                    result[p] = {
                        "metrics_hours": None,
                        "undefined_reason": "Empty split blocks transfer.",
                    }
                continue
            view = transfer(pools, source, seed, expected)
            reference = state(view)
            stats_train = stats(rows, expected["train"])
            model, trace = fit(view)
            alternate(rows, source, seed, expected, reference, trace)
            for part in ("source_test", "target_test"):
                assert state(view) == reference
                record = None
                if intervals is not None:
                    record = partial(
                        intervals.capture, source, seed, part, expected[part]
                    )
                result[part] = evaluate(
                    view, rows, part, model, stats_train, record=record
                )
                assert state(view) == reference
                assert torch.equal(
                    torch.cat([p.flatten() for p in model.parameters()]), trace[-1]
                )
            result["checks"] = {
                "patient_partition": True,
                "nontrain_replacement_same_fit": True,
                "frozen_across_domains": True,
                "future_perturbation_and_truncation": True,
                "mask_zero_gradient_and_padding_invariance": True,
                "independent_inversion_and_numpy": True,
            }
            del view
    return {
        "task": "YAIBLengthOfStayTransfer",
        "timing": "Retrospective bins through h, availability time unverified",
        "labels": "min(168, floor(stay hours) - h), no clipping to the source range",
        "model": {
            "features": ["alb", "alp", "alt"],
            "design": "current plus prefix mean",
            "selection": "fixed",
        },
        "weighting": "Pooled hours or equal stays. Square root follows MSE averaging.",
        "runs": runs,
    }
