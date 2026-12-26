# Zhaojie Chai (ZhaojieC)
"""Check frozen reuse on two public MIMIC-IV Demo 2.2 lab views.

Run with a local demo directory and its checksum file. Only aggregate JSON goes
to stdout. The encoders consume local item IDs without numeric values.
"""

import argparse
import hashlib
import json
import logging
import math
import os
import traceback
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from time import process_time

import torch

from examples import demo_lab_coverage as lab
from examples import los_lab_window as los
from examples import trained_cache as control
from examples import validate_lab_mapping as guard
from pyhealth.benchmarks import LabelEfficiencySplit
from pyhealth.benchmarks.frozen_reuse import FrozenReuse, _pin
from pyhealth.models.ehr_fm import HF_EHR_SPECIAL_TOKENS

SEEDS, FRACTIONS, RATIOS = lab.SEEDS, lab.FRACTIONS, lab.RATIOS
BATCH = 16
ROUTES = ("direct", "cold", "shared", "replay")
TOL = {"atol": 1e-6, "rtol": 1e-5}


def _source(paths, icu: bool) -> dict:
    """Resolve a native cutoff only if its source stay is unambiguous."""
    lookup = defaultdict(list)
    seen = set()
    for row in lab.read(paths["icustays" if icu else "admissions"]):
        pid, aid = row["subject_id"], row["hadm_id"]
        sid = row["stay_id"] if icu else None
        start = lab.stamp(row["intime" if icu else "admittime"])
        stop = lab.stamp(row["outtime" if icu else "dischtime"])
        key = (pid, aid, sid)
        if not (pid and aid and (not icu or sid) and start) or key in seen:
            raise ValueError("Invalid source identity")
        seen.add(key)
        end = start + (los.HORIZON if icu else lab.SPAN)
        lookup[pid, end].append((aid, sid, start, stop))
    return lookup


def _index(name: str, rows, lookup, labs, rules) -> tuple[list, dict]:
    """Rebuild each window from its admission. Never join on row order."""
    checked = {}
    for row in rows:
        pid, end = row["pid"], row["end"]
        matches = lookup.get((pid, end), [])
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous window")
        aid, sid, start, stop = matches[0]
        uid = json.dumps([name, pid, aid, sid, end.isoformat()], separators=(",", ":"))
        if not stop or stop <= end or uid in checked:
            raise ValueError("Invalid or repeated window")
        raw = labs[pid, aid]
        if rules is not None:
            events = [
                (s, "lab/" + c, float(v), u)
                for t, s, c, v, u in raw
                if start <= t <= s < end and los.accepted(v, u, rules[c])
            ]
        else:
            first = {}
            for t, s, c, v, u in raw:
                if start <= t <= end and start <= s <= end:
                    first.setdefault((t, c), (t, "lab/" + c, v, u))
            events = [e for e in first.values() if e[2] and math.isfinite(float(e[2]))]
        if not events or sorted(events, key=lambda e: e[0]) != row["events"]:
            raise ValueError("Lab timeline mismatch")
        checked[uid] = {"pid": pid, "end": end, "events": tuple(row["events"])}
    manifest = [(checked[k]["pid"], k, checked[k]["end"]) for k in sorted(checked)]
    return manifest, checked


def _windows(paths, icu: bool):
    """Join native task outputs to ordered lab windows in the verified files."""
    view = los if icu else lab
    rows, _ = view.extract(paths)
    rules = None
    if icu:
        rules = {
            str(r["itemid"]): r
            for r in los.TASK()._DYNAMIC_ITEMS.iter_rows(named=True)
            if r["table"] == "labevents"
        }
    items = rules if icu else lab.TASK.LABITEMS
    catalog = {r["itemid"] for r in lab.read(paths["d_labitems"])}
    labs = defaultdict(list)
    for r in lab.read(paths["labevents"]):
        c = r["itemid"]
        if (
            c in items
            and c in catalog
            and r["hadm_id"]
            and r["charttime"]
            and r["storetime"]
        ):
            labs[r["subject_id"], r["hadm_id"]].append(
                (
                    lab.stamp(r["charttime"]),
                    lab.stamp(r["storetime"]),
                    c,
                    r["valuenum"],
                    r["valueuom"] or None,
                )
            )
    name = view.TASK.__name__
    return name, *_index(name, rows, _source(paths, icu), labs, rules)


def _panels(manifest):
    """Use the native patient split and its independent permutation check."""
    rows = [{"pid": p} for p, _, _ in manifest]
    for seed in SEEDS:
        full, valid, test = lab.aligned(rows, seed, 1.0)
        previous = set()
        for fraction in FRACTIONS:
            train, v, t = lab.aligned(rows, seed, fraction)
            assert (v, t) == (valid, test) and previous < set(train) <= set(full)
            patients = {manifest[i][0] for i in train}
            assert train == tuple(
                i for i, (p, _, _) in enumerate(manifest) if p in patients
            )
            previous = set(train)
            split = LabelEfficiencySplit(ratios=RATIOS, seed=seed, fraction=fraction)
            yield split, train, v + t
        assert previous == set(full)


def _expected_code(value: str) -> int:
    """Return the zero-based item index for one canonical local code."""
    if not isinstance(value, str) or not value.startswith("lab/"):
        raise ValueError("Unexpected source")
    digits = value[4:]
    if len(digits) != 5 or not digits.isascii() or not digits.isdigit():
        raise ValueError("Noncanonical local identifier")
    number = int(digits)
    if value != control.code(number):
        raise ValueError("Local ID mismatch")
    return number - control.BASE


def _check_id(token, index: int, offset: int) -> None:
    """Reject a tokenizer output inconsistent with the local code and offset."""
    if (
        type(token) is not int
        or token != offset + index
        or not offset <= token < control.SIZE + offset
    ):
        raise ValueError("Not the fixed item-only mapping")


def _rejected(fn, kind=ValueError) -> bool:
    """Require the control callable to fail with the expected exception."""
    try:
        fn()
    except kind:
        return True
    raise AssertionError("Negative control failed")


def _mapping_tests(kind: str, m) -> dict:
    """Check fixed vocabulary coverage and rejection of malformed inputs."""
    offset = 0 if kind == "CLMBR" else len(HF_EHR_SPECIAL_TOKENS)
    assert m.tokenizer.event_to_id("lab/60000", None) is None
    bad_codes = [
        "",
        None,
        "other/50001",
        "lab/050001",
        "lab/5000a",
        "lab/49999",
        "lab/60000",
        "lab/50001 ",
    ]
    assert all(_rejected(lambda c=c: _expected_code(c)) for c in bad_codes)
    bad_ids = [None, False, -1, offset - 1, offset + 1, offset + control.SIZE, 0.0]
    assert all(_rejected(lambda v=v: _check_id(v, 0, offset)) for v in bad_ids)
    for i in range(control.SIZE):
        token = m.tokenizer.event_to_id(control.code(control.BASE + i), None)
        _check_id(token, i, offset)
    state, lookup, special = guard.local(
        "CLMBR" if offset == 0 else "HFEHR", None, None
    )
    assert state == "unavailable_no_file" and lookup is None and not special
    return {
        "malformed_codes_blocked": len(bad_codes),
        "invalid_token_cases_blocked": len(bad_ids),
        "full_domain_checked": control.SIZE,
        "official_artifacts": state,
        "official_coverage": None,
    }


@torch.no_grad()
def _learned_rows(k, model):
    """Compare with the exact seed-195 initial backbone without fitting public data."""
    original = control.model_for(k, "finetune")
    attr = "embed.weight" if k == "CLMBR" else "embeddings.word_embeddings.weight"
    initial = dict(original.encoder.named_parameters())
    fitted = dict(model.encoder.named_parameters())
    assert set(initial) == set(fitted)
    changed = (
        torch.any(fitted[attr] != initial[attr], dim=1).nonzero().flatten().tolist()
    )
    train_ids = {
        model.tokenizer.event_to_id(c, None)
        for prefix, _ in control.generated(195)
        for t, c, v, u in prefix
    }
    assert set(changed) == train_ids and len(train_ids) == 64
    other_change = (
        sum(
            (initial[key] - fitted[key]).square().sum().item()
            for key in initial
            if key != attr
        )
        ** 0.5
    )
    assert other_change > 0
    return {
        "item_embedding_rows_changed": len(changed),
        "all_changed_rows_match_synthetic_inputs": True,
        "non_item_parameter_delta_l2": other_change,
    }


def _projection(kind, m, events):
    """Fixed item codes only. No numeric values, task labels or official mapping."""
    offset = 0 if kind == "CLMBR" else len(HF_EHR_SPECIAL_TOKENS)
    output = []
    for t, c, _, _ in events:
        local = _expected_code(c)
        _check_id(m.tokenizer.event_to_id(c, None), local, offset)
        output.append((t, c, None, None))
    return output


def _reference_trace(m, kind, samples):
    """Independent check on ID sequence after same-day deduplication and truncation."""
    offset = 0 if kind == "CLMBR" else len(HF_EHR_SPECIAL_TOKENS)
    keys = {}
    for i, row in samples.items():
        expected = []
        seen = set()
        for t, c, v, u in row["events"]:
            token = _expected_code(c) + offset
            assert v is None and u is None
            if not offset and (t.date(), token) in seen:
                continue
            expected.append(token)
            seen.add((t.date(), token))
        timeline = m.tokenize(row["events"], None)
        assert (
            timeline.n_unknown == 0 and timeline.ids == expected[-128:] and timeline.ids
        )
        keys[i] = m._cache_key(timeline)
    return keys


@torch.no_grad()
def _measure(kind: str, m, head, name: str, manifest, source) -> dict:
    """Check each authorized batch against an uncached encoder call."""
    pin = _pin(m)
    head_weights = [t.clone() for t in head.parameters()]
    version = hashlib.sha256(
        control.STATE
        + lab.MANIFEST.encode()
        + name.encode()
        + kind.encode()
        + Path(__file__).read_bytes()
        + b"".join(Path(module.__file__).read_bytes() for module in (lab, los, control))
    ).digest()
    stats = {route: Counter() for route in ROUTES}
    errors = {
        route: {"vector": 0.0, "probe": 0.0} for route in ROUTES if route != "direct"
    }
    allowed = set()
    seen = set()
    order = []
    cache_reads = []
    calls = []
    synthetic_items = {
        c for prefix, _ in control.generated(195) for _, c, _, _ in prefix
    }
    selected_items = set()
    assert len(synthetic_items) == 64

    def fetch(i):
        if i not in allowed:
            raise PermissionError
        pid, uid, end = manifest[i]
        row = source[uid]
        assert row["pid"] == pid and row["end"] == end
        order.append(i)
        return {
            "patient_id": pid,
            "window_id": uid,
            "cutoff": end,
            "events": _projection(kind, m, row["events"]),
        }

    class GuardedBank(dict):
        def get(self, i):
            if i not in allowed:
                raise PermissionError
            cache_reads.append(i)
            return super().get(i)

        def __getitem__(self, i):
            if i not in allowed:
                raise PermissionError
            return super().__getitem__(i)

    def bank():
        result = FrozenReuse(m, manifest, fetch, lambda: version)
        result._bank = GuardedBank()
        return result

    def count(module, args, kwargs):
        x = args[0] if args else kwargs["input_ids"]
        assert x.device.type == "cpu"
        calls.append(x.shape[0])

    shared = bank()
    hook = m.encoder.register_forward_pre_hook(count, with_kwargs=True)
    switches = 0
    panel_count = 0
    try:
        for split, ids, holdout in _panels(manifest):
            panel_count += 1
            allowed = set(ids)
            assert not (allowed & set(holdout)) and set(shared._bank) == seen
            if split.fraction == FRACTIONS[0] and seen:
                assert seen & set(holdout)
                switches += 1
            for i in set(range(len(manifest))) - allowed:
                assert _rejected(lambda i=i: fetch(i), PermissionError)
                assert _rejected(lambda i=i: shared._bank.get(i), PermissionError)
            chunks = [ids[j : j + BATCH] for j in range(0, len(ids), BATCH)]
            cold = bank()
            for route in ROUTES:
                order.clear()
                cache_reads.clear()
                calls.clear()
                now = process_time()
                if route == "direct":
                    samples = {i: fetch(i) for i in ids}
                    out = [
                        (
                            chunk,
                            m.encode(
                                [m.tokenize(samples[i]["events"], None) for i in chunk]
                            ),
                        )
                        for chunk in chunks
                    ]
                else:
                    view = cold if route == "cold" else shared
                    out = list(view.training_batches(split, batch_size=BATCH))
                probs = [head(x).softmax(-1) for _, x in out]
                elapsed = process_time() - now
                assert tuple(order) == ids and [chunk for chunk, x in out] == chunks
                assert tuple(cache_reads) == (() if route == "direct" else ids)
                assert not m._memo and all(
                    torch.isfinite(x).all() and not x.requires_grad for _, x in out
                )
                stats[route].update(
                    reads=len(order),
                    encoder_rows=sum(calls),
                    forward_calls=len(calls),
                    batches=len(out),
                    cpu_s=elapsed,
                )
                if route == "direct":
                    assert calls == list(map(len, chunks))
                    keys = _reference_trace(m, kind, samples)
                    selected_items.update(
                        c
                        for sample in samples.values()
                        for _, c, _, _ in sample["events"]
                    )
                    reference = out
                    baseline_probs = probs
                    continue
                before = set() if route == "cold" else seen
                sizes = [
                    len(
                        {keys[i] for i in chunk}
                        - {keys[i] for i in chunk if i in before}
                    )
                    for chunk in chunks
                ]
                assert (
                    calls == [n for n in sizes if n]
                    and set(view._bank) == before | allowed
                )
                if route == "shared":
                    first, first_probs = out, probs
                    seen.update(allowed)
                if route == "replay":
                    assert not calls
                for k, ((_, x), (_, y), p, q) in enumerate(
                    zip(out, reference, probs, baseline_probs, strict=True)
                ):
                    for label, a, b in (("vector", x, y), ("probe", p, q)):
                        torch.testing.assert_close(a, b, **TOL)
                        errors[route][label] = max(
                            errors[route][label], float((a - b).abs().max())
                        )
                    assert torch.equal(p.argmax(1), q.argmax(1))
                    if route == "replay":
                        assert torch.equal(x, first[k][1]) and torch.equal(
                            p, first_probs[k]
                        )
        assert panel_count == 15 and switches == 2
        assert not selected_items.intersection(synthetic_items)
        assert all(stats[k]["reads"] == stats["direct"]["encoder_rows"] for k in ROUTES)
        assert (
            stats["shared"]["encoder_rows"]
            <= len(seen)
            < stats["direct"]["encoder_rows"]
        )
        assert _pin(m) == pin and all(
            torch.equal(a, b)
            for a, b in zip(head_weights, head.parameters(), strict=True)
        )
        version += b"/changed"
        order.clear()
        cache_reads.clear()
        try:
            next(shared.training_batches(split, batch_size=BATCH))
        except ValueError as exc:
            assert "Changed preprocessing" in str(exc)
        else:
            raise AssertionError
        assert not order and not cache_reads
    finally:
        hook.remove()
    return {
        "cells": panel_count,
        "unique_training_windows": lab.redact(len(seen)),
        "modes": stats,
        "max_abs": errors,
        "cross_seed_holdout_guards": switches,
        "exact_replay": True,
        "scope_change_blocked": True,
        "selected_item_overlap_with_synthetic": lab.redact(
            len(selected_items & synthetic_items)
        ),
        "same_probe_class": True,
        "training_only": True,
        "ordered_timeline_checks": True,
    }


def _verify(name: str, record: dict) -> None:
    """Check only deterministic counts. Timing and numeric errors are measured."""
    if name == lab.TASK.__name__:
        population = (98, 214, 5381)
        direct, shared = (713, 54), (213, 35)
    elif name == los.TASK.__name__:
        population = (88, 117, 7377)
        direct, shared = (416, 33), (117, 24)
    else:
        raise ValueError("Unknown task")
    assert tuple(record[k] for k in ("people", "windows", "events")) == population
    assert set(record["models"]) == set(control.KINDS)
    for result in record["models"].values():
        assert result["unique_training_windows"] == shared[0]
        for key, expected in zip(ROUTES, (direct, direct, shared, (0, 0)), strict=True):
            stat = result["modes"][key]
            assert (stat["reads"], stat["batches"]) == direct
            assert (stat["encoder_rows"], stat["forward_calls"]) == expected


def _run(root: Path, manifest_file: Path) -> dict:
    """Fit synthetic controls and return aggregate checks on local demo files."""
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    assert SEEDS == (42, 1337, 2024) and FRACTIONS == (0.01, 0.05, 0.10, 0.25, 1.0)
    assert RATIOS == (0.8, 0.1, 0.1)
    assert control.KINDS == ("CLMBR", "HFEHR_BERT") and control.STEPS == 64
    models = {}
    training = {}
    for k in control.KINDS:
        m, head, stats = control.fit(k)
        stats.pop("fit_cpu_s")
        control.synthetic_checks(m)
        assert not m.training and not m.memoize and not m._memo and not head.training
        assert m.device.type == "cpu" and not torch.cuda.is_initialized()
        assert not any(
            p.requires_grad for p in [*head.parameters(), *m.encoder.parameters()]
        )
        training[k] = {
            "synthetic": stats,
            "mapping": _mapping_tests(k, m),
            "learned_rows": _learned_rows(k, m),
        }
        models[k] = (m, head)

    # Open public data only after fitting and freezing both independent controls.
    license_hash = "bcdfcd4f31c790e30fb645dc36414907172405897adff329ad379eed85d12017"
    assert lab.digest(root / "LICENSE.txt") == license_hash
    paths = los.files(root, manifest_file)
    assert len(paths) == 7
    tasks = {}
    for icu in (False, True):
        name, manifest, source = _windows(paths, icu)
        record = {
            "people": len({p for p, _, _ in manifest}),
            "windows": len(manifest),
            "events": sum(len(r["events"]) for r in source.values()),
            "models": {
                k: _measure(k, m, head, name, manifest, source)
                for k, (m, head) in models.items()
            },
        }
        _verify(name, record)
        tasks[name] = record
    return {
        "tasks": tasks,
        "synthetic_training": training,
        "protocol": {
            "seeds": SEEDS,
            "fractions": FRACTIONS,
            "ratios": RATIOS,
            "batch_size": BATCH,
            "tolerance": TOL,
        },
        "clinical_performance": None,
        "official_weight_validation": None,
        "official_mapping_coverage": None,
        "source_manifest": lab.MANIFEST,
        "verified_input_files": len(paths),
    }


def _main() -> None:
    """Print aggregate JSON on success and sanitized diagnostics on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path, help="Local mimic-iv-demo directory")
    parser.add_argument("manifest", type=Path, help="Original demo checksum file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    logging.disable(logging.CRITICAL)
    try:
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            data = _run(args.demo, args.manifest)
            assert not torch.cuda.is_initialized() and torch.get_num_threads() == 1
        print(json.dumps(data, allow_nan=False, sort_keys=True, indent=2))
    except Exception as exc:  # noqa: BLE001 - suppress record payloads
        # Never echo records or exception payloads from a failed input.
        lines = [
            f.lineno
            for f in traceback.extract_tb(exc.__traceback__)
            if f.filename == __file__
        ]
        raise SystemExit(
            f"Check demo files and replay invariants (example lines {lines})"
        ) from None


if __name__ == "__main__":
    _main()
