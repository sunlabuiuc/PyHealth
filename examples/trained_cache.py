# Zhaojie Chai (ZhaojieC)
"""Synthetic next-event fitting and frozen reuse on the public demo only.

Run as a module from the repository root. No clinical labels, saved
weights, patient-level exports, network calls or official checkpoints.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from time import process_time

import polars as pl
import torch
from torch import nn
from transformers import BertConfig, BertModel

from examples import demo_cross_seed_cache as demo
from pyhealth.benchmarks.frozen_reuse import FrozenReuse, _pin
from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.clmbr import CLMBR, CLMBRConfig
from pyhealth.models.ehr_fm import HFEHRFoundationModel
from pyhealth.tasks import BenchmarkEHRShot, EHRFoundationModelTask

TASK = demo.TASK
SIZE = 10000
BASE = 50000
STEPS = 64
STATE = b"fixed-lab-contiguous-50000-59999-v1"
KINDS = ("CLMBR", "HFEHR_BERT")


def code(k):
    if not BASE <= k < BASE + SIZE:
        raise ValueError("Outside fixed domain")
    return f"lab/{k}"


# Adapted from the public-demo prototype. Replace the modulo projection and
# expose only the native event history to the encoder.
def native(window, records):
    p, key, end = window
    x = [(t, code(k), None, None) for t, _, k in records]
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


def model_for(kind, mode):
    if not isinstance(kind, str) or kind not in ("CLMBR", "HFEHR_BERT"):
        raise ValueError("Expected CLMBR or HFEHR_BERT")
    schema = create_sample_dataset(
        [{"patient_id": f"schema-{i}", "events": [], "label": i} for i in range(2)],
        input_schema={"events": "raw"},
        output_schema={"label": "binary"},
    )
    args = {"mode": mode, "memoize": False, "max_length": 128}
    codes = [code(BASE + i) for i in range(SIZE)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(195)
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


def generated(seed):
    """The fifth synthetic event supplies the target, never a model input."""
    g = torch.Generator().manual_seed(seed)
    start = datetime(2000, 1, 1)
    for _ in range(256):
        group = int(torch.randint(2, (), generator=g))
        offsets = torch.randperm(32, generator=g)[:5].tolist()
        sequence = [
            (start + timedelta(hours=i), code(BASE + group * 32 + j), None, None)
            for i, j in enumerate(offsets)
        ]
        prefix = sequence[:-1]
        target = int(sequence[-1][1].split("/")[-1]) >= BASE + 32
        assert prefix[-1][0] < sequence[-1][0]
        yield prefix, int(target)


def fit(kind):
    """No path, target records, split metadata or downstream labels accepted."""
    m = model_for(kind, "finetune")
    torch.manual_seed(195)
    head = nn.Linear(m.embedding_dim, 2)
    train = list(generated(195))
    X = [m.tokenize(x, x[0][0]) for x, _ in train]
    Y = torch.tensor([y for _, y in train])
    assert Y.unique().numel() == 2
    before = [p.detach().clone() for p in m.encoder.parameters()]
    opt = torch.optim.Adam([*m.encoder.parameters(), *head.parameters()], lr=0.005)
    loss = nn.CrossEntropyLoss()

    @torch.no_grad()
    def assess():
        m.eval()
        z = m.encode(X)
        return loss(head(z), Y).item(), z

    start, z0 = assess()
    m.train()
    clock = process_time()
    for step in range(STEPS):
        a = (step * 32) % len(X)
        opt.zero_grad(set_to_none=True)
        v = loss(head(m.encode(X[a : a + 32])), Y[a : a + 32])
        assert torch.isfinite(v)
        v.backward()
        opt.step()
    seconds = process_time() - clock
    end, z1 = assess()
    delta = (
        sum(
            (p.detach() - q).square().sum().item()
            for p, q in zip(m.encoder.parameters(), before, strict=True)
        )
        ** 0.5
    )
    change = (z0 - z1).abs().max().item()
    assert delta > 0 and change > 0 and end < start
    frozen = model_for(kind, "frozen")
    frozen.encoder.load_state_dict(m.encoder.state_dict(), strict=True)
    frozen.requires_grad_(False).eval()
    head.requires_grad_(False).eval()
    head.zero_grad(set_to_none=True)
    tokens = [frozen.tokenizer.event_to_id(code(BASE + i)) for i in range(SIZE)]
    assert None not in tokens and len(set(tokens)) == SIZE
    with torch.no_grad():
        z = frozen.encode([frozen.tokenize(x, x[0][0]) for x, _ in train])
        torch.testing.assert_close(z, z1, rtol=0, atol=0)
    return (
        frozen,
        head,
        {
            "steps": STEPS,
            "fit_cpu_s": seconds,
            "loss_before": start,
            "loss_after": end,
            "encoder_delta_l2": delta,
            "synthetic_embedding_change": change,
        },
    )


def synthetic_checks(m):
    from pyhealth.benchmarks import LabelEfficiencySplit

    assert list(generated(195)) == list(generated(195))
    assert m.tokenizer.event_to_id(code(BASE)) != m.tokenizer.event_to_id(
        code(BASE + 512)
    )
    try:
        code(BASE + SIZE)
    except ValueError:
        pass
    else:
        raise AssertionError
    t = datetime(2000, 1, 1)
    windows = [(f"sim{i}", f"window{i}", t) for i in range(10)]
    rows = [native(w, [(t - timedelta(hours=1), 0, BASE)]) for w in windows]
    split = LabelEfficiencySplit(seed=42)
    bank = FrozenReuse(m, windows, rows.__getitem__, lambda: STATE)
    ids, _ = next(bank.training_batches(split))
    rows[ids[0]] = native(windows[ids[0]], [(t - timedelta(hours=1), 0, BASE + 512)])
    try:
        list(bank.training_batches(split))
    except ValueError as exc:
        assert "Changed input" in str(exc)
    else:
        raise AssertionError


@torch.no_grad()
def measure(m, head, windows, events):
    stamp = _pin(m)
    head_before = [p.clone() for p in head.parameters()]
    reads = []
    calls = []
    seen = set()
    modes = ("direct", "shared", "replay")
    stats = {
        n: {"cpu_s": 0.0, "encoder_rows": 0, "reads": 0, "batches": 0} for n in modes
    }
    errors = {n: {"vector": 0.0, "probability": 0.0} for n in modes[1:]}

    def fetch(i):
        if i not in allowed:
            raise PermissionError
        reads.append(i)
        return samples[i]

    def count(module, args, kwargs):
        calls.append(len(args[0] if args else kwargs["input_ids"]))

    mapping = {p: [i] for i, (p, _, _) in enumerate(windows)}
    bank = FrozenReuse(m, windows, fetch, lambda: STATE)
    hook = m.encoder.register_forward_pre_hook(count, with_kwargs=True)
    batch = demo.BATCH
    cases = 0
    for split, ids in demo.panels(windows):
        cases += 1
        allowed = set(ids)
        samples = {i: native(windows[i], events[windows[i][0]]) for i in ids}
        assert set(samples) == allowed and set(bank._bank) == seen
        for i in set(range(len(windows))) - allowed:
            try:
                fetch(i)
            except PermissionError:
                continue
            raise AssertionError
        chunks = [tuple(ids[j : j + batch]) for j in range(0, len(ids), batch)]
        keys = {
            i: m._cache_key(m.tokenize(r["events"], r["birth_datetime"]))
            for i, r in samples.items()
        }
        initial, initial_p = [], []
        for mode in modes:
            reads.clear()
            calls.clear()
            tick = process_time()
            if mode == "direct":
                out = []
                indices = split.split_indices(mapping)[0].tolist()
                for start in range(0, len(indices), batch):
                    chunk = tuple(indices[start : start + batch])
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
                out = list(bank.training_batches(split, batch_size=batch))
            predictions = [head(z).softmax(-1) for _, z in out]
            stat = stats[mode]
            stat["cpu_s"] += process_time() - tick
            stat["encoder_rows"] += sum(calls)
            stat["reads"] += len(reads)
            stat["batches"] += len(out)
            assert reads == ids and [a for a, _ in out] == chunks and not m._memo
            if mode == "direct":
                assert calls == list(map(len, chunks))
                reference = out
                reference_p = predictions
                continue
            sizes = [
                len({keys[i] for i in chunk} - {keys[i] for i in chunk if i in seen})
                for chunk in chunks
            ]
            assert calls == [v for v in sizes if v]
            if mode == "replay":
                assert not calls
                for (_, first), (_, again), a, b in zip(
                    initial, out, initial_p, predictions, strict=True
                ):
                    assert torch.equal(first, again) and torch.equal(a, b)
            else:
                initial, initial_p = out, predictions
            seen.update(allowed)
            assert set(bank._bank) == seen
            for (_, z), (_, ref), p, q in zip(
                out, reference, predictions, reference_p, strict=True
            ):
                for name, a, b in (("vector", z, ref), ("probability", p, q)):
                    assert torch.isfinite(a).all() and not a.requires_grad
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                    errors[mode][name] = max(
                        errors[mode][name], (a - b).abs().max().item()
                    )
                assert torch.equal(p.argmax(1), q.argmax(1))
    hook.remove()
    assert cases == 15 and _pin(m) == stamp
    assert all(
        torch.equal(a, b) for a, b in zip(head.parameters(), head_before, strict=True)
    )
    assert (
        stats["shared"]["encoder_rows"] <= len(seen) < stats["direct"]["encoder_rows"]
    )
    return {
        "cells": cases,
        "exact_replay": True,
        "same_argmax": True,
        "distinct_windows": len(seen),
        "passes": stats,
        "max_abs": errors,
    }


def run(folder):
    if not __debug__ or torch.get_num_threads() != 1:
        raise RuntimeError("Single CPU with assertions required")
    torch.use_deterministic_algorithms(True)
    models = {kind: fit(kind) for kind in KINDS}
    for m, _, _ in models.values():
        synthetic_checks(m)
    if folder is None:
        return {k: v[2] for k, v in models.items()}
    windows, events, n = demo.cohort(folder)
    assert all(p.isdecimal() for p, _, _ in windows)
    assert all(
        BASE <= k < BASE + SIZE for stream in events.values() for _, _, k in stream
    )
    result = {"patients": len(windows), "labs": n, "torch": str(torch.__version__)}
    for kind, (m, head, training) in models.items():
        trials = [measure(m, head, windows, events) for _ in range(3)]
        times = {}
        for mode in trials[0]["passes"]:
            times[mode] = [t["passes"][mode].pop("cpu_s") for t in trials]
        assert trials[0] == trials[1] == trials[2]
        result[kind] = {"synthetic": training, "benchmark": trials[0], "cpu_s": times}
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    try:
        folder = None if sys.argv[1] == "--synthetic" else Path(sys.argv[1])
        print(json.dumps(run(folder), allow_nan=False, indent=2))
    except Exception:  # noqa: BLE001 - never print record contents
        sys.exit("Aggregate check failed")
