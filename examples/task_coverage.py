# Zhaojie Chai (ZhaojieC)
"""Offline coverage of one supplied, partitioned synthetic FM task view."""

import argparse
import json
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

import pyhealth
from pyhealth.benchmarks.label_efficiency import subsample_training_patients
from pyhealth.benchmarks.vocabulary import task_vocabulary_coverage
from pyhealth.models.clmbr import CLMBRTokenizer
from pyhealth.models.ehr_fm import HF_EHR_SPECIAL_TOKENS, HFEHRTokenizer, as_value

PARTS = ("train", "validation", "test")


def fixture_config():
    """Generate fictitious data only in memory."""
    people = [f"sentinel-{i}" for i in range(6)]
    dx, lab = [f"example/{i}" for i in range(2)]

    return {
        "units": {lab: "u"},
        "split": dict(zip(PARTS, [people[:4], people[4:5], people[5:]], strict=True)),
        "clmbr": {
            "vocab": [
                {"type": "code", "code_string": dx},
                {"type": "numeric", "code_string": lab, "val_start": 0, "val_end": 2},
            ]
        },
        "hf": {
            "tokens": [
                {"type": "code", "code": dx},
                {
                    "type": "numerical_range",
                    "code": lab,
                    "tokenization": {"range_start": 0, "range_end": 2, "unit": "u"},
                },
            ]
        },
    }


def demo():
    config = fixture_config()
    people = [p for part in PARTS for p in config["split"][part]]
    dx, lab, unknown = [f"example/{i}" for i in range(3)]

    def row(i, t, *items):
        return {
            "patient": people[i],
            "cutoff": t,
            "events": [
                [t, code, value, "u" if code == lab else None] for code, value in items
            ],
        }

    return {
        **config,
        "windows": [
            row(0, 1, (dx, None), (dx, None)),
            row(0, 2, (lab, "1"), (lab, "2")),
            row(1, 1, (unknown, None)),
            row(2, 1, (lab, "3")),
            row(3, 1, (dx, None)),
            row(4, 1),
            row(5, 1, (lab, "2")),
        ],
    }


def require(condition):
    if not condition:
        raise ValueError("invalid task view")


def partition(data):
    require(
        set(data) - {"units"} == {"split", "windows", "clmbr", "hf"}
        and set(data["split"]) == set(PARTS)
    )
    owner = {}
    for part in PARTS:
        members = data["split"][part]
        require(type(members) is list and members)
        for pid in members:
            require(
                type(pid) is str and pid and pid.strip() == pid and pid not in owner
            )
            owner[pid] = part
    groups = {name: [] for name in PARTS}
    seen = set()
    for w in data["windows"]:
        require(set(w) == {"patient", "cutoff", "events"})
        pid, end = w["patient"], w["cutoff"]
        require(pid in owner and type(end) is int and (pid, end) not in seen)
        seen.add((pid, end))
        previous = None
        require(type(w["events"]) is list)
        for event in w["events"]:
            require(type(event) is list and len(event) == 4)
            t, c, v, u = event
            require(type(t) is int and t <= end and (previous is None or previous <= t))
            require(type(c) is str and c and c.strip() == c)
            require((v is None or type(v) is str) and (u is None or type(u) is str))
            previous = t
        groups[owner[pid]].append(w)
    require({p for p, _ in seen} == set(owner))
    return groups


def select(rows, fraction, seed):
    # Supply only the two operations used by the native patient sampler.
    index = defaultdict(list)
    for i, w in enumerate(rows):
        index[w["patient"]].append(i)
    view = SimpleNamespace(
        patient_to_index=index, subset=lambda ids: [rows[i] for i in ids]
    )
    return subsample_training_patients(view, fraction, seed)


def unit_audit(data, rows, tok, special, stats):
    """Keep raw counts. Only credit exact units under a supplied shared contract."""
    expected = data.get("units", {})
    require(isinstance(expected, dict))
    declared = defaultdict(set)
    hf = data["hf"]
    for item in hf["tokens"] if isinstance(hf, dict) else hf:
        if item["type"] == "numerical_range":
            declared[item["code"]].add(item["tokenization"]["unit"])
    for item in data["clmbr"].get("vocab", []):
        if item["type"] == "numeric" and "unit" in item:
            declared[item["code_string"]].add(item["unit"])

    observed = defaultdict(set)
    failures = {
        "no_contract": 0,
        "conflicting_dictionary": 0,
        "missing": 0,
        "mismatch": 0,
    }
    blocked = 0
    for row in rows:
        for _, code, value, unit in row["events"]:
            if (
                unit is None
                and code not in declared
                and code not in expected
                and not isinstance(as_value(value), float)
            ):
                continue
            target = expected.get(code)
            if unit and unit.strip():
                observed[code].add(unit)
            if (
                not isinstance(target, str)
                or not target.strip()
                or target != target.strip()
                or target.lower() in {"none", "null", "unknown"}
            ):
                reason = "no_contract"
            elif declared.get(code, set()) - {target}:
                reason = "conflicting_dictionary"
            elif not unit or not unit.strip():
                reason = "missing"
            elif target != unit:
                reason = "mismatch"
            else:
                continue
            failures[reason] += 1
            index = tok.event_to_id(code, value)
            blocked += int(index is not None and index not in special)

    n = stats["events"]
    confirmed = stats["mapped_events"] - blocked
    unresolved = failures["no_contract"] + failures["conflicting_dictionary"]
    return {
        "mixed_unit_codes": sum(len(units) > 1 for units in observed.values()),
        "failed_events": failures,
        "blocked_raw_hits": blocked,
        "confirmed_hits": confirmed,
        "comparable_event_coverage": confirmed / n if n and not unresolved else None,
        "status": "empty" if not n else "unavailable" if unresolved else "assessed",
    }


def report(data, seed, fraction):
    groups = partition(data)
    groups["train"] = select(groups["train"], fraction, seed)
    hf = HFEHRTokenizer(data["hf"])
    lookups = {"HFEHR": (hf, range(len(HF_EHR_SPECIAL_TOKENS)))}
    if not data["clmbr"].get("is_hierarchical"):
        lookups["CLMBR"] = (CLMBRTokenizer(data["clmbr"]), ())
    result = {}
    for part, rows in groups.items():
        counts = {
            "patients": len({w["patient"] for w in rows}),
            "assigned_patients": len(data["split"][part]),
            "windows": len(rows),
        }
        by_patient = defaultdict(list)
        for w in rows:
            if w["events"]:
                by_patient[w["patient"]].append(w)
        counts["patients_with_events"] = len(by_patient)
        counts["text_only"] = {"status": "unavailable", "reason": "no event lookup"}
        if "CLMBR" not in lookups:
            counts["CLMBR"] = {
                "status": "unavailable",
                "reason": "hierarchical dictionary",
            }
        for name, (tok, special) in lookups.items():
            stats = task_vocabulary_coverage(
                rows, tok, cutoff_key="cutoff", special_ids=special
            )
            # A separate reduction. Never add these counts to the event denominator.
            matched = sum(
                task_vocabulary_coverage(
                    history, tok, cutoff_key="cutoff", special_ids=special
                )["mapped_events"]
                > 0
                for history in by_patient.values()
            )
            counts[name] = {
                "status": "available",
                "patients_with_hit": matched,
                "patient_coverage": matched / len(by_patient) if by_patient else None,
                **stats,
                "unit_audit": unit_audit(data, rows, tok, special, stats),
            }
        result[part] = counts
    return {
        "pyhealth": pyhealth.__version__,
        "numpy": np.__version__,
        "view": "single FM task, inclusive cutoff, before dedup and truncation",
        "split": "fixed partition, subsample_training_patients on train only",
        "mapping": "supplied fixed CLMBRTokenizer and HFEHRTokenizer dictionaries",
        "seed": seed,
        "fraction": fraction,
        "partitions": result,
    }


def unique(pairs):
    require(len(dict(pairs)) == len(pairs))
    return dict(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    try:
        data = demo() if args.demo else json.load(sys.stdin, object_pairs_hook=unique)
        output = report(data, args.seed, args.fraction)
        output["source"] = (
            "generated demo v1" if args.demo else "caller synthetic stdin"
        )
        print(json.dumps(output, sort_keys=True, allow_nan=False))
    except Exception:  # noqa: BLE001 - never echo input in library errors
        parser.exit(2, "Invalid synthetic task or dictionary. No report emitted.\n")


if __name__ == "__main__":
    main()
