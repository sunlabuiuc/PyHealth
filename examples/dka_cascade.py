"""Synthetic BTY-118 routing audit. Zhaojie Chai (@ZhaojieC).

From draft cfbd7883 run python -m examples.dka_cascade --smoke.
Omit --smoke for all three splits. No clinical labels or patient data.
"""

import argparse
import inspect
import json
from fractions import Fraction
from pathlib import Path
from random import Random

import torch

from pyhealth.benchmarks.dka_screening import (
    DKAWindowScores,
    evaluate_dka_screening,
    join_dka_scores,
)
from pyhealth.datasets import PatientSplit, create_sample_dataset
from pyhealth.models.logistic_regression import LogisticRegression
from pyhealth.models.mlp import MLP


def _freeze(rows):
    """Independent validation-only enumeration for the 90% / 80% policy."""
    positives = sum(r.label for r in rows)
    if not positives:
        return None
    gate = max(
        t
        for t in {r.screen for r in rows}
        if 10 * sum(r.label for r in rows if r.screen >= t) >= 9 * positives
    )

    def select(pool):
        options = []
        for t in {r.confirm for r in pool}:
            calls = [r.label for r in pool if r.confirm >= t]
            hits = sum(calls)
            if 5 * hits >= 4 * positives:
                options.append((Fraction(hits, len(calls)), hits, t))
        return max(options)[2]

    return gate, select([r for r in rows if r.screen >= gate]), select(rows)


def _route(keys, screen, confirm, cut):
    """Return only actual conditional scores. Skipped windows have no score."""
    gate, threshold, _ = cut
    result = {}
    for k in keys:
        if k in result:
            raise ValueError("Duplicate window")
        s = screen(k)
        c = confirm(k) if s >= gate else None
        result[k] = (s, c, c is not None and c >= threshold)
    return result


def _fit(train, width, cls):
    samples = [
        {"patient_id": k[0], "record_id": k[1], "x": x[:width], "y": y}
        for k, x, y in train
    ]
    ds = create_sample_dataset(
        samples, {"x": ("tensor", {"normalization": "zscore"})}, {"y": "binary"}
    )
    # The in-memory builder sees only training patients. Check its fitted scale.
    raw = torch.tensor([x[:width] for _, x, _ in train], dtype=torch.float64)
    model = cls(ds, embedding_dim=4, **({"hidden_dim": 8} if cls is MLP else {}))
    x = torch.stack([ds[i]["x"] for i in range(len(train))])
    y = torch.stack([ds[i]["y"] for i in range(len(train))])
    torch.testing.assert_close(
        x, ((raw - raw.mean(0)) / raw.std(0, unbiased=False)).float()
    )
    for _ in range(12):
        model.zero_grad()
        model(x=x, y=y)["loss"].backward()
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-0.1)
    model.eval()

    def features(values):
        return ds.input_processors["x"].process(values[:width]).unsqueeze(0)

    return model, features


def _split(seed):
    rnd = Random(118)
    rows = []
    index = {}
    for i in range(20):
        person = f"p{i:02}"
        index[person] = []
        for j in (1, 2):
            x = [rnd.uniform(-1, 1) for _ in range(3)]
            index[person].append(len(rows))
            rows.append(((person, "a", j, 1), x, int(x[0] + x[1] - x[2] > 0)))
    ids = PatientSplit((0.6, 0.2, 0.2), seed=seed).split_indices(index)
    assert sorted(int(i) for part in ids for i in part) == list(range(len(rows)))
    groups = [[rows[i] for i in part] for part in ids]
    assert sum(len({k[0] for k, _, _ in g}) for g in groups) == len(index)
    return groups


def _join(rows, small, big):
    roster = [(k, y) for k, _, y in rows]
    return join_dka_scores(roster, [list(small.items())], [list(big.items())])


def _validation_record(seed, rows, cut):
    return {
        "schema": "synthetic-dka-validation-v1",
        "seed": seed,
        "partition": "validation",
        "patients": sorted({r.patient for r in rows}),
        "policy": {
            "min_screen_sensitivity": 0.9,
            "min_staged_recall": 0.8,
            "comparison": ">=",
            "screen": "highest feasible cutoff",
            "confirm": "maximize precision, hits, cutoff in that order",
            "recall_denominator": "all validation positives",
            "confirm_pools": ["screen referrals", "all validation windows"],
        },
        "cutoffs": {
            "screen": cut[0],
            "conditional": cut[1],
            "independent": cut[2],
        },
        "windows": [
            {
                "key": list(r[:4]),
                "label": r.label,
                "screen": r.screen,
                "full_reference": r.confirm,
            }
            for r in rows
        ],
    }


def _verify_validation(records, seeds):
    """Rebuild only the synthetic roster and policy. Never call either model."""
    if not isinstance(records, list) or len(records) != len(seeds):
        raise ValueError("Incomplete validation capture")
    for seed, record in zip(seeds, records, strict=True):
        _, val, _ = _split(seed)
        if not isinstance(record, dict) or not isinstance(record.get("windows"), list):
            raise TypeError("Expected validation windows")
        windows = record["windows"]
        fields = {"key", "label", "screen", "full_reference"}
        if any(not isinstance(w, dict) or set(w) != fields for w in windows):
            raise ValueError("Unexpected validation row fields")
        paired = join_dka_scores(
            [(k, y) for k, _, y in val],
            [[(tuple(w["key"]), w["screen"]) for w in windows]],
            [[(tuple(w["key"]), w["full_reference"]) for w in windows]],
        )
        cut = _freeze(paired)
        if cut is None:
            raise ValueError("No frozen policy")
        expected = _validation_record(seed, paired, cut)
        # Exact canonical writer format also rejects extra test fields and bool labels.
        if json.dumps(expected, sort_keys=True) != json.dumps(record, sort_keys=True):
            raise ValueError("Validation identity, labels or policy mismatch")


def _unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("Duplicate JSON field")
    return data


def _execute(seeds, output=None, verify=None):
    if verify is not None:
        records = json.loads(
            verify.read_text(encoding="utf-8"), object_pairs_hook=_unique
        )
        _verify_validation(records, seeds)
        print("Synthetic validation capture verified")
        return
    if output is not None and output.exists():
        raise FileExistsError(output)
    captured = [] if output is not None else None
    reports = [_run(seed, capture=captured) for seed in seeds]
    text = json.dumps(reports, allow_nan=False)
    if output is not None:
        _verify_validation(captured, seeds)
        payload = json.dumps(captured, allow_nan=False)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(text)


def _run(seed, *, capture=None):
    train, val, test = _split(seed)
    if len({y for _, _, y in train}) < 2:
        return {"seed": seed, "status": "single-class training", "metrics": None}
    torch.manual_seed(118)
    models = [_fit(train, 1, LogisticRegression), _fit(train, 3, MLP)]
    calls = {}

    def predict(arm, phase, k, values):
        model, transform = models[arm]
        log = calls.setdefault(phase, [])

        def record(_model, _args, _out):
            log.append(k)

        handle = model.register_forward_hook(record)
        try:
            with torch.no_grad():
                return model(x=transform(values))["y_prob"].item()
        finally:
            handle.remove()

    validation = _join(
        val,
        {k: predict(0, "val_small", k, x) for k, x, _ in val},
        {k: predict(1, "val_large", k, x) for k, x, _ in reversed(val)},
    )
    cut = _freeze(validation)
    if cut is None:
        return {"seed": seed, "status": "no validation positives", "metrics": None}
    if capture is not None:
        capture.append(_validation_record(seed, validation, cut))
    gate, conditional, independent = cut
    features = {k: x for k, x, _ in test}

    def predictor(arm, phase):
        calls[phase] = []
        return lambda k: predict(arm, phase, k, features[k])

    # Run first, without access to either full-cohort confirmation stream.
    online = _route(
        reversed(features), predictor(0, "gate"), predictor(1, "referred"), cut
    )
    alone = predictor(1, "independent")
    standalone = {k: alone(k) for k in features}
    screen = predictor(0, "screen")
    small = {k: screen(k) for k in features}
    full = predictor(1, "full_reference")
    paired = _join(test, small, {k: full(k) for k in reversed(features)})
    report = evaluate_dka_screening(
        validation,
        paired,
        min_screen_sensitivity=0.9,
        min_staged_recall=0.8,
        independent_confirm=True,
    )
    assert cut == tuple(
        report[k]
        for k in ("screen_cutoff", "confirm_cutoff", "independent_confirm_cutoff")
    )
    trace = []
    for r in paired:
        k = r[:4]
        s, c, decision = online[k]
        sent = r.screen >= gate
        assert s == r.screen and standalone[k] == r.confirm
        assert c == (r.confirm if sent else None)
        assert decision == (sent and r.confirm >= conditional)
        trace.append(
            {
                "key": k,
                "label": r.label,
                "screen": s,
                "conditional_score": c,
                "full_score": r.confirm,
                "sent": sent,
                "positive": decision,
                "independent_positive": standalone[k] >= independent,
            }
        )
    assert calls["referred"] == [k for k in reversed(features) if small[k] >= gate]
    assert len(calls["referred"]) == report["test_referrals"]
    for name in ("gate", "screen", "full_reference", "independent"):
        assert sorted(calls[name]) == sorted(features)
    return {
        "seed": seed,
        "status": "ok",
        "patients": [sorted({k[0] for k, _, _ in part}) for part in (train, val, test)],
        "calls": {name: len(v) for name, v in calls.items()},
        "referred_keys": calls["referred"],
        "metrics": report,
        "trace": trace,
    }


def _edge_cases():
    # Exact synthetic scores exercise extremes without refitting or tuning seeds.
    row = DKAWindowScores
    val = [row("v", "a", 1, 1, 1, 0.5, 0.6)]
    cut = _freeze(val)
    assert cut == (0.5, 0.6, 0.6)
    assert _freeze([val[0]._replace(label=0)]) is None
    for score, label, expected in [(0.4, 1, 0), (0.5, 0, 2)]:
        test = [row("t", "b", i, 1, label, score, 0.6) for i in (1, 2)]
        keys = [r[:4] for r in test]
        seen = []

        def confirm(k, seen=seen):
            seen.append(k)
            return 0.6

        online = _route(reversed(keys), lambda _, score=score: score, confirm, cut)
        assert seen == keys[::-1][:expected]
        report = evaluate_dka_screening(
            val,
            test,
            min_screen_sensitivity=0.9,
            min_staged_recall=0.8,
            independent_confirm=True,
        )
        assert report["test_referrals"] == expected
        assert all(online[k][2] == bool(expected) for k in keys)
        stats = report["staged"]
        if expected:
            assert stats["recall"] is None and stats["fp"] == 2
        else:
            assert stats["precision"] is None and stats["fn"] == 2
    try:
        _route(keys + keys, lambda _: 0.4, confirm, cut)
    except ValueError as exc:
        assert "Duplicate" in str(exc)
    else:
        raise AssertionError("Duplicate key accepted")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run only split 1337")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validation-out", type=Path, help="New synthetic validation file"
    )
    mode.add_argument("--verify-validation", type=Path, help="Verify without training")
    args = parser.parse_args()
    seeds = (1337,) if args.smoke else (42, 1337, 2024)
    import_root = Path(__file__).resolve().parents[1] / "pyhealth"
    for symbol in (
        PatientSplit,
        create_sample_dataset,
        LogisticRegression,
        MLP,
        join_dka_scores,
        evaluate_dka_screening,
    ):
        origin = Path(inspect.getfile(inspect.getmodule(symbol))).resolve()
        if not origin.is_relative_to(import_root):
            raise SystemExit(
                f"Unexpected PyHealth import {origin}. Run from the draft root."
            )
    if args.verify_validation is not None:
        _execute(seeds, verify=args.verify_validation)
        raise SystemExit(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _edge_cases()
    _execute(seeds, output=args.validation_out)
