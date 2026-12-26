# Zhaojie Chai (ZhaojieC)
"""Offline MIMIC-IV demo ICU LOS vocabulary audit. No predictions or case exports."""

import json
import logging
import math
import os
import re
import sys
import traceback
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from itertools import pairwise
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import polars as pl

from examples import demo_lab_coverage as base
from pyhealth.data import Patient
from pyhealth.tasks import YAIBLengthOfStayMIMIC4

HORIZON = timedelta(hours=24)
TASK = YAIBLengthOfStayMIMIC4
check = base.check


def files(root, manifest):
    paths = base.verified(root, manifest)
    hashes = {
        n.lstrip("*"): h
        for h, n in (
            line.split() for line in manifest.read_text().splitlines() if line.strip()
        )
    }
    for name in ("icustays", "chartevents", "outputevents"):
        name_in_manifest = f"icu/{name}.csv.gz"
        path = root / name_in_manifest
        check(not path.is_symlink() and base.digest(path) == hashes[name_in_manifest])
        paths[name] = path
    return paths


def frames(paths, task):
    """Build native Patient frames with the task's chart, lab and output items."""
    items = pl.concat([task._DYNAMIC_ITEMS, task._STATIC_ITEMS])
    tables = []
    for name, fields, clock in (
        ("patients", ["anchor_age", "gender"], None),
        ("icustays", ["stay_id", "hadm_id", "outtime"], "intime"),
        (
            "chartevents",
            ["stay_id", "hadm_id", "itemid", "valuenum", "valueuom"],
            "charttime",
        ),
        (
            "outputevents",
            ["stay_id", "hadm_id", "itemid", "value", "valueuom"],
            "charttime",
        ),
        (
            "labevents",
            ["hadm_id", "itemid", "valuenum", "valueuom", "storetime"],
            "charttime",
        ),
    ):
        df = pl.read_csv(
            paths[name],
            columns=["subject_id", *fields] + ([clock] if clock else []),
            infer_schema=False,
        )
        if "itemid" in fields:
            codes = (
                items.filter(pl.col("table") == name)["itemid"]
                .cast(pl.String)
                .to_list()
            )
            df = df.filter(pl.col("itemid").is_in(codes))
        stamp = (
            pl.col(clock).str.strptime(pl.Datetime("ms"), base.FMT)
            if clock
            else pl.lit(None, dtype=pl.Datetime("ms"))
        )
        tables.append(
            df.select(
                "subject_id",
                pl.lit(name).alias("event_type"),
                stamp.alias("timestamp"),
                *[pl.col(k).alias(name + "/" + k) for k in fields],
            )
        )
    all_events = pl.concat(tables, how="diagonal")
    return all_events.partition_by("subject_id", as_dict=True)


def in_window(admission, start, chart, stored, actual):
    """Require admission linkage and availability strictly before the landmark."""
    return bool(
        admission
        and admission == actual
        and chart is not None
        and stored is not None
        and start <= chart <= stored < start + HORIZON
    )


def accepted(value, unit, rule):
    """Apply the native unit-aware bounds but retain the source lab item and unit."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    if rule["unit_regex"] and re.search(rule["unit_regex"], unit or ""):
        v = v * rule["scale"] + rule["offset"]
    return (
        math.isfinite(v)
        and (rule["lower"] is None or v >= rule["lower"])
        and (rule["upper"] is None or v <= rule["upper"])
    )


def landmark(age, duration, hours):
    """Reconstruct cohort eligibility using distances between observed bins."""
    if duration <= HORIZON or 0 <= age < 18 or 0 < len(hours) < 4:
        return False
    last = min(duration // timedelta(hours=1), 168)
    marks = [-1, *sorted(h for h in hours if 0 <= h <= last), last + 1]
    return all(b - a - 1 <= 12 for a, b in pairwise(marks))


def extract(paths):
    task = TASK()
    rules = task._DYNAMIC_ITEMS.filter(pl.col("table") == "labevents")
    lookup = {str(r["itemid"]): r for r in rules.iter_rows(named=True)}
    check(len(lookup) == rules.height)
    catalog = {r["itemid"] for r in base.read(paths["d_labitems"])}
    lab = defaultdict(list)
    for r in base.read(paths["labevents"]):
        code = r["itemid"]
        if code in lookup and r["hadm_id"]:
            check(code in catalog)
            if accepted(r["valuenum"], r["valueuom"], lookup[code]):
                lab[r["subject_id"]].append(
                    (
                        r["hadm_id"],
                        base.stamp(r["charttime"]),
                        base.stamp(r["storetime"]),
                        code,
                        float(r["valuenum"]),
                        r["valueuom"] or None,
                    )
                )
    stays = defaultdict(dict)
    for r in base.read(paths["icustays"]):
        stay = int(r["stay_id"])
        patient = stays[r["subject_id"]]
        check(stay not in patient)
        patient[stay] = (
            r["hadm_id"],
            base.stamp(r["intime"]),
            base.stamp(r["outtime"]),
        )
    windows = []
    eligible = set()
    expected = set()
    ages = {
        r["subject_id"]: float(r["anchor_age"] or "nan")
        for r in base.read(paths["patients"])
    }
    for (pid,), frame in frames(paths, task).items():
        if not stays[pid]:
            continue
        patient = Patient(pid, frame.drop("subject_id"))
        samples = task(patient)
        native_stays = task._stays(patient)
        hours = defaultdict(set)
        all_obs = task._measurements(patient, native_stays, task._DYNAMIC_ITEMS)
        for sid, hour in all_obs.select("stay_id", "hour").iter_rows():
            hours[sid].add(hour)
        for sid, (_, enter, leave) in stays[pid].items():
            if enter and leave and landmark(ages[pid], leave - enter, hours[sid]):
                expected.add((pid, sid))
        # Independent event census via the native assignment and conversion path.
        chart = pl.col("timestamp")
        store = pl.col("labevents/storetime").str.strptime(pl.Datetime("ms"), base.FMT)
        strict_frame = frame.filter(
            (pl.col("event_type") == "labevents") & (chart <= store)
        ).with_columns(store.alias("available"))
        for sample in samples:
            stay = sample["stay_id"]
            admission, start, stop = stays[pid][stay]
            end = start + HORIZON
            if stop <= end:
                continue
            check(sample["patient_id"] == pid and sample["dynamic"]["time"][24] == 24)
            check(
                sample["los"]["values"][24]
                == [min(168, (stop - start) // timedelta(hours=1) - 24)]
            )
            check((pid, stay) not in eligible)
            eligible.add((pid, stay))
            # Prevent assigning a lab twice at overlaps or at adjacent stay boundaries.
            check(
                all(
                    other == stay or a != admission or out < start or begin >= end
                    for other, (a, begin, out) in stays[pid].items()
                )
            )
            events = []
            hourly = Counter()
            for actual, t, s, c, v, u in lab[pid]:
                if in_window(admission, start, t, s, actual):
                    events.append((s, "lab/" + c, v, u))
                    hourly[
                        (int((t - start).total_seconds() // 3600), lookup[c]["feature"])
                    ] += 1
            selected = strict_frame.filter(
                (chart >= start) & (pl.col("available") < end)
            )
            counted = task._measurements(
                Patient(pid, selected.drop("subject_id")), native_stays, rules
            )
            observed = Counter(
                counted.filter(pl.col("stay_id") == stay)
                .select("hour", "feature")
                .iter_rows()
            )
            check(observed == hourly)
            if events:
                windows.append(
                    {
                        "pid": pid,
                        "events": sorted(events, key=lambda x: x[0]),
                        "end": end,
                    }
                )
    check(eligible == expected and bool(windows))
    return windows, base.redact(len(eligible))


def audit(rows):
    """Compare all three native denominators with a separate patient-level census."""
    panel = base.panel(rows)
    by_person = defaultdict(Counter)
    for w in rows:
        by_person[w["pid"]].update(e[1] for e in w["events"])
    keys = sorted(by_person)
    n = len(keys)
    check(len(panel) == 10)
    for entry in panel:
        fraction = entry["fraction"]
        rates = defaultdict(list)
        unique = set()
        for seed in base.SEEDS:
            order = keys.copy()
            np.random.default_rng(seed).shuffle(order)
            left, right = 8 * n // 10, 9 * n // 10
            train = order[: max(1, round(left * fraction))]
            held = (
                order[left:right]
                if entry["partition"] == "validation"
                else order[right:]
            )
            check(set(train).isdisjoint(held))
            unique.update(held)
            known = set().union(*(by_person[p] for p in train))
            seen = sum((by_person[p] for p in held), Counter())
            counts = [
                (sum(seen[c] for c in known), sum(seen.values())),
                (len(known.intersection(seen)), len(seen)),
                (sum(bool(known.intersection(by_person[p])) for p in held), len(held)),
            ]
            for name, pair in zip(base.METRICS, counts, strict=True):
                rates[name].append(pair)
        for name, counts in rates.items():
            total = sum(d for _, d in counts)
            if total < 11 or len(unique) < 11:
                check(entry[name] == {"status": "suppressed"})
            else:
                values = [a / d for a, d in counts]
                check(
                    entry[name]
                    == {
                        "pooled_opportunities": total,
                        "seed_mean": round(mean(values), 5),
                        "population_sd": round(pstdev(values), 5),
                    }
                )
    return panel


def main():
    root, manifest = map(Path, sys.argv[1:])
    rows, landmarks = extract(files(root, manifest))
    return {
        "task": TASK.task_name,
        "domain": "public MIMIC-IV demo 2.2",
        "manifest_sha256": base.MANIFEST,
        "landmarks": landmarks,
        "nonempty_windows": base.redact(len(rows)),
        "eligible_people": base.redact(len(base.index_of(rows))),
        "event_opportunities": base.redact(sum(len(r["events"]) for r in rows)),
        "seeds": base.SEEDS,
        "training_item_support_only": audit(rows),
        "CLMBR": "N/A",
        "HFEHR": "N/A",
    }


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        with (
            open(os.devnull, "w") as sink,
            redirect_stderr(sink),
            redirect_stdout(sink),
        ):
            result = main()
        print(json.dumps(result, allow_nan=False))
    except Exception as exc:  # noqa: BLE001 - suppress all case details
        print(
            "STOP",
            type(exc).__name__,
            [
                (Path(t.filename).name, t.lineno)
                for t in traceback.extract_tb(exc.__traceback__)
            ],
        )
        raise SystemExit(1) from None
