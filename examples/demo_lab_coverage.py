# Zhaojie Chai (ZhaojieC)
"""Offline public demo only. No case exports or outcome analysis."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import polars as pl

from examples.validate_lab_mapping import local, preflight
from pyhealth.benchmarks.label_efficiency import LABEL_EFFICIENCY_FRACTIONS as FRACTIONS
from pyhealth.benchmarks.label_efficiency import LABEL_EFFICIENCY_SEEDS as SEEDS
from pyhealth.benchmarks.label_efficiency import LabelEfficiencySplit
from pyhealth.benchmarks.vocabulary import task_vocabulary_coverage
from pyhealth.data import Patient
from pyhealth.datasets.splitter import PatientSplit
from pyhealth.tasks import (
    EHRFoundationModelTask,
    EventSource,
    InHospitalMortalityMIMIC4,
)

MANIFEST = "19dfd55fac45035ba8e9f4c7e59180ee5184e877504f098e517a434d2646366a"
TASK = InHospitalMortalityMIMIC4
SPAN = timedelta(hours=48)
FMT = "%Y-%m-%d %H:%M:%S"
SOURCE = {
    "labevents": EventSource(
        "itemid", value="valuenum", unit="valueuom", vocabulary="lab"
    )
}


def check(ok):
    if not ok:
        raise ValueError("audit invariant failed")


def redact(n):
    return n if n == 0 or n >= 11 else "suppressed"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(root, manifest):
    check(digest(manifest) == MANIFEST)
    sums = {
        row[1].lstrip("*"): row[0]
        for row in map(str.split, manifest.read_text().splitlines())
        if row
    }
    paths = {}
    for name in ("patients", "admissions", "d_labitems", "labevents"):
        relative = f"hosp/{name}.csv.gz"
        path = root / relative
        check(not path.is_symlink() and digest(path) == sums[relative])
        paths[name] = path
    return paths


def read(path):
    with gzip.open(path, "rt", newline="") as src:
        yield from csv.DictReader(src)


def stamp(x):
    return datetime.strptime(x, FMT) if x else None


def person(pid, age, adm, labs):
    # Native task requires an outcome field. Never read the actual outcome.
    n = len(adm)
    m = len(labs)
    frame = pl.DataFrame(
        {
            "patient_id": [pid] * (1 + n + m),
            "event_type": ["patients"] + ["admissions"] * n + ["labevents"] * m,
            "timestamp": [None] + [a[1] for a in adm] + [r[1] for r in labs],
            "patients/anchor_age": [age] + [None] * (n + m),
            "admissions/hadm_id": [None] + [a[0] for a in adm] + [None] * m,
            "admissions/dischtime": [None] + [a[2] for a in adm] + [None] * m,
            "admissions/hospital_expire_flag": [None] + ["0"] * n + [None] * m,
            **{
                "labevents/" + k: [None] * (1 + n) + [r[j] for r in labs]
                for k, j in (
                    ("hadm_id", 0),
                    ("storetime", 2),
                    ("itemid", 3),
                    ("valuenum", 4),
                    ("valueuom", 5),
                )
            },
        },
        schema_overrides={
            "timestamp": pl.Datetime("us"),
            **{
                "labevents/" + k: pl.String
                for k in ("hadm_id", "itemid", "storetime", "valuenum", "valueuom")
            },
        },
    )
    return Patient(pid, frame)


def cutoff(p, sample, index):
    (a,) = p.get_events("admissions")
    check(index == 0 and a.hadm_id == sample["admission_id"])
    return a.timestamp + SPAN


def pivot(sample):
    times, values = sample["labs"]
    return {
        (t, c): float(v)
        for t, row in zip(times, values, strict=True)
        for c, v in zip(TASK.LABITEMS, row, strict=True)
        if v is not None and math.isfinite(float(v))
    }


def eligible(labs, adm, strict):
    key, start, _ = adm
    end = start + SPAN
    return [
        r
        for r in labs
        if start <= r[1] <= end
        and r[2]
        and stamp(r[2]) <= end
        and (not strict or (r[0] == key and stamp(r[2]) >= start))
    ]


def first(rows):
    unique = {}
    for r in rows:
        unique.setdefault((r[1], r[3]), r)
    return {k: r for k, r in unique.items() if r[4] and math.isfinite(float(r[4]))}


def values(rows):
    return {k: float(r[4]) for k, r in rows.items()}


def extract(paths):
    ages = {r["subject_id"]: r["anchor_age"] for r in read(paths["patients"])}
    catalog = {r["itemid"] for r in read(paths["d_labitems"])}
    admissions = defaultdict(list)
    labs = defaultdict(list)
    for r in read(paths["admissions"]):
        admissions[r["subject_id"]].append(
            (r["hadm_id"], stamp(r["admittime"]), r["dischtime"])
        )
    for r in read(paths["labevents"]):
        if r["itemid"] in TASK.LABITEMS and r["itemid"] in catalog and r["charttime"]:
            labs[r["subject_id"]].append(
                (
                    r["hadm_id"],
                    stamp(r["charttime"]),
                    r["storetime"] or None,
                    r["itemid"],
                    r["valuenum"] or None,
                    r["valueuom"] or None,
                )
            )
    check(set(admissions) <= set(ages))
    counts = Counter(
        admissions=sum(map(len, admissions.values())),
        baseline_mismatches=0,
        strict_mismatches=0,
        execution_failures=0,
        changed_windows=0,
        lost_windows=0,
        empty_numeric=0,
    )
    native = TASK()
    fm = EHRFoundationModelTask(
        native, event_sources=SOURCE, prediction_time=cutoff, keep_inputs=True
    )
    windows = []
    for pid, adm in admissions.items():
        age = ages[pid]
        rows = sorted(labs[pid], key=lambda r: r[1])
        raw = native(person(pid, age, adm, rows))
        baseline = {s["admission_id"]: pivot(s) for s in raw}
        check(len(baseline) == len(raw))
        counts["original_windows"] += len(raw)
        counts["original_finite_cells"] += sum(map(len, baseline.values()))
        for a in adm:
            key, start, stop = a
            if int(age) < 18 or stamp(stop) - start <= SPAN:
                check(key not in baseline)
                continue
            counts["age_duration_eligible"] += 1
            before = eligible(rows, a, False)
            check(bool(before) == (key in baseline))
            if not before:
                continue
            check(values(first(before)) == baseline[key])
            strict = eligible(rows, a, True)
            if not strict:
                counts["lost_windows"] += 1
                continue
            (s,) = fm(person(pid, age, [a], strict))
            end = start + SPAN
            check(s["admission_id"] == key and s["patient_id"] == pid)
            expected = pivot(s)
            counts["strict_native_windows"] += 1
            counts["changed_windows"] += int(expected != baseline[key])
            canonical = first(strict)
            check(expected == values(canonical))
            check(len(strict) == len(s["events"]))
            observed = {}
            for event, r in zip(s["events"], strict, strict=True):
                t, code, value, unit = event
                check(
                    start <= t <= end
                    and code == "lab/" + r[3]
                    and t == r[1]
                    and r[0] == key
                )
                check(unit == r[5] and value == r[4])
                observed.setdefault((t, code[4:]), event)
            events = [observed[k] for k in observed if k in canonical]
            check({(t, c[4:]): float(v) for t, c, v, u in events} == expected)
            if not events:
                counts["empty_numeric"] += 1
                continue
            windows.append({"pid": pid, "events": events, "end": end})
    counts["strict_patients"] = len({w["pid"] for w in windows})
    counts["strict_windows"] = len(windows)
    counts["strict_events"] = sum(len(w["events"]) for w in windows)
    counts["strict_distinct_codes"] = len({e[1] for w in windows for e in w["events"]})
    check(
        counts["strict_windows"] + counts["empty_numeric"] + counts["lost_windows"]
        == counts["original_windows"]
    )
    # Complementary suppression: never release both sides of small differences.
    for field in ("original_windows", "age_duration_eligible", "lost_windows"):
        counts.pop(field)
    return windows, {k: redact(v) for k, v in counts.items()}


class Support:
    """Optimistic training-item support only. No value bins or pretrained weights."""

    def __init__(self, train):
        self.items = {e[1] for w in train for e in w["events"]}

    def __len__(self):
        return 1

    def event_to_id(self, code, value=None):
        return 0 if code in self.items else None


def index_of(rows):
    index = defaultdict(list)
    for i, row in enumerate(rows):
        index[row["pid"]].append(i)
    return index


def score(rows, model, special):
    preflight(rows)
    projected = []
    patients = set()
    codes = set()
    events = 0
    for row in rows:
        view = []
        for t, c, v, u in row["events"]:
            value = (v, u)
            view.append((t, c, value, u))
            token = model.event_to_id(c, value)
            if token is not None and token not in special:
                patients.add(row["pid"])
                codes.add(c)
                events += 1
        projected.append({"events": view, "cutoff": row["end"]})
    result = task_vocabulary_coverage(
        projected, model, cutoff_key="cutoff", special_ids=special
    )
    check(
        events == result["mapped_events"]
        and len(codes) == result["mapped_distinct_codes"]
    )
    return np.array(
        [
            [events, result["events"]],
            [len(codes), result["distinct_codes"]],
            [len(patients), len(index_of(rows))],
        ],
        dtype=np.int64,
    )


RATIOS = (0.8, 0.1, 0.1)
METRICS = ("events", "distinct_codes", "patients_with_hit")


def aligned(rows, seed, fraction):
    """Use the native split, independently verify every returned window."""
    idx = index_of(rows)
    actual = LabelEfficiencySplit(
        ratios=RATIOS, seed=seed, fraction=fraction
    ).split_indices(idx)
    full = PatientSplit(ratios=RATIOS, seed=seed).split_indices(idx)
    keys = sorted(idx, key=str)
    permutation = np.random.default_rng(seed).permutation(len(keys))
    n = len(keys)
    left, right = 8 * n // 10, 9 * n // 10
    keep = max(1, min(left, round(left * fraction)))
    expected = (permutation[:keep], permutation[left:right], permutation[right:])
    for part, selected in zip(actual, expected, strict=True):
        check(list(part) == sorted(i for p in selected for i in idx[keys[p]]))
    check(all(np.array_equal(actual[i], full[i]) for i in (1, 2)))
    check(set(actual[0]) <= set(full[0]))
    groups = tuple(tuple(map(int, part)) for part in actual)
    memberships = [{rows[i]["pid"] for i in part} for part in groups]
    check(all(memberships) and len(memberships[0]) == keep)
    check(sum(map(len, memberships)) == len(set.union(*memberships)))
    check(fraction != 1 or len(set.union(*memberships)) == len(idx))
    return groups


def fit(rows, selected):
    return Support([rows[i] for i in selected])


def score_checked(batch, model, reserved, items=None):
    pair = score(batch, model, reserved)
    obs = [(w["pid"], e[1]) for w in batch for e in w["events"]]

    def count(pairs):
        return [len(pairs), len({c for _, c in pairs}), len({p for p, _ in pairs})]

    check(pair[:, 1].tolist() == count(obs))
    check(np.all(pair[:, 1] > 0) and np.all(pair[:, 0] <= pair[:, 1]))
    if items is not None:
        check(pair[:, 0].tolist() == count([(p, c) for p, c in obs if c in items]))
    return pair


def panel(rows, external=None, reserved=()):
    # Export only cross-seed summaries.
    table = defaultdict(list)
    unions = defaultdict(set)
    for seed in SEEDS:
        previous = set()
        previous_items = set()
        holdouts = None
        for fraction in FRACTIONS:
            train, valid, test = aligned(rows, seed, fraction)
            check(previous <= set(train))
            previous = set(train)
            if holdouts is not None:
                check((valid, test) == holdouts)
            holdouts = valid, test
            approved = None
            if external is None:
                model = fit(rows, train)
                approved = {event[1] for i in train for event in rows[i]["events"]}
                check(previous_items <= approved and model.items == approved)
                previous_items = approved
                # Replace every excluded record including unused training patients.
                changed = [
                    w
                    if i in previous
                    else {"events": [(None, "unseen-probe", None, None)]}
                    for i, w in enumerate(rows)
                ]
                check(
                    "unseen-probe" not in approved
                    and fit(changed, train).items == approved
                )
            else:
                model = external
            for split, indices in (("validation", valid), ("test", test)):
                batch = [rows[i] for i in indices]
                unions[split].update(w["pid"] for w in batch)
                pair = score_checked(batch, model, reserved, approved)
                table[split, fraction].append(pair)
    out = []
    for (split, fraction), pairs in table.items():
        check(len(pairs) == len(SEEDS))
        record = {"partition": split, "fraction": fraction}
        for j, metric in enumerate(METRICS):
            opportunities = sum(int(a[j, 1]) for a in pairs)
            if opportunities < 11 or len(unions[split]) < 11:
                record[metric] = {"status": "suppressed"}
                continue
            rates = [int(a[j, 0]) / int(a[j, 1]) for a in pairs]
            avg = mean(rates)
            sd = pstdev(rates)
            check(
                math.isclose(
                    sd,
                    math.sqrt(sum((v - avg) ** 2 for v in rates) / len(rates)),
                    abs_tol=1e-14,
                )
            )
            record[metric] = {
                "pooled_opportunities": opportunities,
                "seed_mean": round(avg, 5),
                "population_sd": round(sd, 5),
            }
        out.append(record)
    return out


def evaluate(rows, counts, files=None):
    files = files or {}
    result = {
        "dataset": "PhysioNet MIMIC-IV demo 2.2",
        "task": TASK.task_name,
        "source": "verified local public demo",
        "boundary": counts,
        "design": "native LabelEfficiencySplit 80/10/10, training prefix only",
        "seeds": SEEDS,
        "training_item_support_only": panel(rows),
    }
    for kind in ("CLMBR", "HFEHR"):
        status, model, reserved = local(kind, *files.get(kind, (None, None)))
        result[kind] = {"status": status}
        if model is not None:
            result[kind]["local_lookup"] = panel(rows, model, reserved)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    for key in ("clmbr", "hfehr"):
        parser.add_argument("--" + key, type=Path)
        parser.add_argument("--" + key + "-contract", type=Path)
    args = parser.parse_args()
    files = {
        k: (getattr(args, k.lower()), getattr(args, k.lower() + "_contract"))
        for k in ("CLMBR", "HFEHR")
    }
    try:
        report = evaluate(*extract(verified(args.root, args.manifest)), files)
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    except Exception:  # noqa: BLE001 - suppress potentially sensitive exceptions
        sys.exit("Aggregate audit failed. No report.")


if __name__ == "__main__":
    main()
