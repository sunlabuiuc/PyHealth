# Zhaojie Chai (ZhaojieC)
"""Aggregate-only offline regression for the public MIMIC-IV demo 2.2."""

import csv
import gzip
import hashlib
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from time import process_time

import numpy as np
import polars as pl
import torch
from transformers import BertConfig, BertModel

from pyhealth.benchmarks import LabelEfficiencySplit
from pyhealth.benchmarks.frozen_reuse import FrozenReuse
from pyhealth.benchmarks.label_efficiency import (
    LABEL_EFFICIENCY_FRACTIONS,
    LABEL_EFFICIENCY_SEEDS,
)
from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.clmbr import CLMBR, CLMBRConfig
from pyhealth.models.ehr_fm import HFEHRFoundationModel
from pyhealth.tasks import BenchmarkEHRShot, EHRFoundationModelTask

BATCH = 16
SIZE = 512
STATE = b"first-stay-max-time-strict-48h-item-mod512-v1"
TASK = "guo_icu"


def cohort(folder):
    manifest = dict(
        line.split()[::-1]
        for line in folder.with_suffix(".txt").read_text().splitlines()
        if line.strip()
    )

    def rows(table):
        name = f"hosp/{table}.csv.gz"
        path = folder / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name]
        with gzip.open(path, "rt") as stream:
            yield from csv.DictReader(stream)

    ids = sorted(r["subject_id"] for r in rows("patients"))
    assert len(ids) == len(set(ids))
    dt = datetime.fromisoformat
    first = {}
    db = sqlite3.connect(":memory:")
    db.executescript("""
    pragma temp_store=memory;
    create table stays(p text,h integer,a text,d text);
    create table labs(p text,h integer,c text,s text,k integer,r integer);
    """)
    for r in rows("admissions"):
        p, h, a, d = [r[k] for k in ("subject_id", "hadm_id", "admittime", "dischtime")]
        db.execute("insert into stays values(?,?,?,?)", (p, h, a, d))
        stay = (dt(a), int(h), dt(d))
        first[p] = min(stay, first.get(p, stay))
    assert set(first) == set(ids)
    stops = {p: min(a + timedelta(hours=48), d) for p, (a, h, d) in first.items()}
    events = defaultdict(list)
    for r in rows("labevents"):
        p, h, c, s, k, key = [
            r[t]
            for t in (
                "subject_id",
                "hadm_id",
                "charttime",
                "storetime",
                "itemid",
                "labevent_id",
            )
        ]
        db.execute("insert into labs values(?,?,?,?,?,?)", (p, h, c, s, k, key))
        a, adm, _ = first[p]
        if not (h and int(h) == adm and c and s):
            continue
        t, u = dt(c), dt(s)
        if a <= min(t, u) and max(t, u) < stops[p]:
            events[p].append((max(t, u), int(key), int(k)))
    # Independent raw-string SQL join and time predicates before projection.
    truth = db.execute("""
    with ranked as (
    select *,row_number() over(partition by p order by a,h) n from stays)
    select p,h,a,min(d,datetime(a,'+2 days')),max(c,s),r,k
    from ranked left join labs using(p,h)
    where n=1 and c>=a and s>=a and c<d and s<d
    and c<datetime(a,'+2 days') and s<datetime(a,'+2 days')
    order by p,max(c,s),r
    """)
    expected = []
    windows = []
    for p in ids:
        a, h, _ = first[p]
        assert a <= stops[p]
        windows.append((p, p + "/first", stops[p]))
        events[p].sort()
        expected.extend(
            (p, h, a, stops[p], stamp, key, item) for stamp, key, item in events[p]
        )
    assert [
        (p, h, dt(a), dt(d), dt(t), key, k) for p, h, a, d, t, key, k in truth
    ] == expected
    assert len({row[-2] for row in expected}) == len(expected)
    db.close()
    return windows, dict(events), len(expected)


def native(window, records):
    p, key, end = window
    x = [(t, f"lab/{k % SIZE}", None, None) for t, _, k in records]
    assert all(t < end for t, _, _, _ in x)
    n = len(x)
    frame = pl.DataFrame(
        {
            "patient_id": [p] * (n + 2),
            "event_type": ["ehrshot"] * n + ["splits", TASK],
            "timestamp": [r[0] for r in x] + [None, end],
            "ehrshot/code": [r[1] for r in x] + [None, None],
            "ehrshot/value": [None] * (n + 2),
            "ehrshot/unit": [None] * (n + 2),
            "splits/split": [None] * n + ["train", None],
            f"{TASK}/value": [None] * (n + 1) + ["0"],
        },
        schema_overrides={"timestamp": pl.Datetime("us"), "ehrshot/code": pl.String},
    )
    task = EHRFoundationModelTask(BenchmarkEHRShot(TASK))
    (sample,) = task(Patient(p, frame))
    assert sample["events"] == x and sample["split"] == "train"
    return {
        "patient_id": p,
        "window_id": key,
        "cutoff": end,
        "events": sample["events"],
        "birth_datetime": sample["birth_datetime"],
    }


def model_for(kind):
    if not isinstance(kind, str) or kind not in ("CLMBR", "HFEHR_BERT"):
        raise ValueError("Expected CLMBR or HFEHR_BERT")
    schema = create_sample_dataset(
        [{"patient_id": str(i), "events": [], "label": i} for i in range(2)],
        input_schema={"events": "raw"},
        output_schema={"label": "binary"},
    )
    args = {"mode": "frozen", "memoize": False, "max_length": 128}
    codes = [f"lab/{i}" for i in range(SIZE)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(193)
        if kind == "CLMBR":
            cfg = CLMBRConfig(
                vocab_size=SIZE,
                hidden_size=8,
                intermediate_size=16,
                n_heads=2,
                n_layers=1,
            )
            vocab = [{"type": "code", "code_string": c} for c in codes]
            return CLMBR(
                schema,
                random_init=True,
                config=cfg,
                dictionary={"vocab": vocab},
                **args,
            ).eval()
        cfg = BertConfig(
            vocab_size=SIZE + 8,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=128,
        )
        tok = {"tokens": [{"type": "code", "code": c} for c in codes]}
        return HFEHRFoundationModel(
            schema, backbone=BertModel(cfg), tokenizer=tok, **args
        ).eval()


def panels(windows):
    assert LABEL_EFFICIENCY_SEEDS == (42, 1337, 2024)
    assert LABEL_EFFICIENCY_FRACTIONS == (0.01, 0.05, 0.10, 0.25, 1.0)
    n = len(windows)
    mapping = {p: [i] for i, (p, _, _) in enumerate(windows)}
    for seed in LABEL_EFFICIENCY_SEEDS:
        order = list(
            map(int, np.random.Generator(np.random.PCG64(seed)).permutation(n))
        )
        cut = 4 * n // 5
        assert sorted(order) == list(range(n))
        for frac in LABEL_EFFICIENCY_FRACTIONS:
            split = LabelEfficiencySplit(seed=seed, fraction=frac)
            parts = split.split_indices(mapping)
            wanted = sorted(order[: max(1, round(frac * cut))])
            assert [a.tolist() for a in parts] == [
                wanted,
                sorted(order[cut : 9 * n // 10]),
                sorted(order[9 * n // 10 :]),
            ]
            yield split, wanted


@torch.no_grad()
def measure(kind, windows, events):
    m = model_for(kind)
    seen = set()
    reads = []
    calls = []
    modes = ["direct", "shared"]
    stats = {
        name: {"cpu_s": 0.0, "encoder_rows": 0, "reads": 0, "batches": 0}
        for name in modes
    }
    worst = 0.0
    all_train = set()
    per_seed_total = 0
    cases = 0

    def count(module, args, kwargs):
        calls.append(len(args[0] if args else kwargs["input_ids"]))

    def fetch(i):
        if i not in allowed:
            raise PermissionError
        reads.append(i)
        return samples[i]

    def bank():
        return FrozenReuse(m, windows, fetch, lambda: STATE)

    shared = bank()
    hook = m.encoder.register_forward_pre_hook(count, with_kwargs=True)
    for split, ids in panels(windows):
        cases += 1
        allowed = set(ids)
        if split.fraction == 0.01:
            seen = set()

        assert seen <= allowed
        samples = {i: native(windows[i], events[windows[i][0]]) for i in ids}
        assert set(samples) == allowed
        for i in set(range(len(windows))) - allowed:
            try:
                fetch(i)
            except PermissionError:
                continue
            raise AssertionError
        chunks = [tuple(ids[j : j + BATCH]) for j in range(0, len(ids), BATCH)]
        # Untimed independent key schedule including within-batch collisions.
        keys = {
            i: m._cache_key(m.tokenize(row["events"], row["birth_datetime"]))
            for i, row in samples.items()
        }
        for name in modes:
            reads.clear()
            calls.clear()
            begin = process_time()
            if name == "direct":
                out = []
                mapping = {p: [i] for i, (p, _, _) in enumerate(windows)}
                direct_ids = split.split_indices(mapping)[0].tolist()
                for start in range(0, len(direct_ids), BATCH):
                    chunk = tuple(direct_ids[start : start + BATCH])
                    rows = [fetch(i) for i in chunk]
                    out.append(
                        (
                            chunk,
                            m.encode(
                                [
                                    m.tokenize(r["events"], r["birth_datetime"])
                                    for r in rows
                                ]
                            ),
                        )
                    )
            else:
                assert set(shared._bank) == all_train
                view = shared
                out = list(view.training_batches(split, batch_size=BATCH))
            stat = stats[name]
            stat["cpu_s"] += process_time() - begin
            stat["encoder_rows"] += sum(calls)
            stat["batches"] += len(out)
            stat["reads"] += len(reads)
            assert reads == ids and [a for a, _ in out] == chunks
            if name == "direct":
                assert calls == list(map(len, chunks))
                baseline = out
            else:
                prior = all_train
                sizes = [
                    len(
                        {keys[i] for i in chunk}
                        - {keys[i] for i in chunk if i in prior}
                    )
                    for chunk in chunks
                ]
                assert calls == [n for n in sizes if n]
                assert set(view._bank) == (allowed | all_train)
                for (_, z), (_, ref) in zip(out, baseline, strict=True):
                    assert torch.isfinite(z).all() and not z.requires_grad
                    torch.testing.assert_close(z, ref, rtol=1e-5, atol=1e-6)
                    worst = max(worst, (z - ref).abs().max().item())
            assert not m._memo
        per_seed_total += len(allowed - seen)
        seen = allowed
        all_train.update(allowed)
    hook.remove()
    assert cases == 15 and per_seed_total == 3 * (4 * len(windows) // 5)
    assert (
        stats["shared"]["encoder_rows"]
        <= len(all_train)
        < stats["direct"]["encoder_rows"]
    )
    return {
        "cells": cases,
        "distinct_training_windows": len(all_train),
        "distinct_seed_windows": per_seed_total,
        "max_abs": worst,
        "passes": stats,
    }


def run(folder):
    if not __debug__ or torch.get_num_threads() != 1:
        raise RuntimeError("Requires assertions and one CPU thread")
    windows, events, n = cohort(folder)
    result = {
        "patients": len(windows),
        "labs": n,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "polars": pl.__version__,
    }
    for kind in ("CLMBR", "HFEHR_BERT"):
        trials = [measure(kind, windows, events) for _ in range(3)]
        times = {}
        for mode in trials[0]["passes"]:
            times[mode] = [t["passes"][mode].pop("cpu_s") for t in trials]
        assert trials[0] == trials[1] == trials[2]
        result[kind] = trials[0]
        for mode, values in times.items():
            result[kind]["passes"][mode]["cpu_s_trials"] = values
            result[kind]["passes"][mode]["cpu_s_median"] = sorted(values)[1]
    return result


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    try:
        print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
    except Exception:  # noqa: BLE001 - do not expose records
        sys.exit("Aggregate cache check failed.")
