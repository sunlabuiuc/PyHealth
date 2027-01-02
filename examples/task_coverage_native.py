# Zhaojie Chai (ZhaojieC)
"""Run the native EHRSHOT FM view on synthetic events only."""

import argparse
import json
from datetime import datetime, timedelta
from statistics import mean, pstdev, stdev

import polars as pl

from examples.task_coverage import PARTS, fixture_config, partition, report, require
from pyhealth.data import Patient
from pyhealth.tasks import BenchmarkEHRShot, EHRFoundationModelTask

ORIGIN = datetime(2020, 1, 1)
TASK = "guo_icu"
MODELS = ("CLMBR", "HFEHR", "text_only")


def fixtures():
    """Create native Patient tables. Do not pass the hand-built windows to report."""
    config = fixture_config()
    dx, lab, unknown = [f"example/{i}" for i in range(3)]
    streams = [
        [
            (1, dx, None, None),
            (1, dx, None, None),
            (2, lab, "1", "u"),
            (2, lab, "2", None),
        ],
        [(1, unknown, None, None)],
        [(1, lab, "3", "u")],
        [(1, dx, None, None)],
        [],
        [(1, lab, "2", "u")],
    ]
    patients = []
    members = [(p, k) for k in PARTS for p in config["split"][k]]
    for i, ((pid, part), stream) in enumerate(zip(members, streams, strict=True)):
        # Deliberately unsorted, with one future event per patient.
        rows = [("ehrshot", 3, "future-only", None, None, None, None)]
        rows.extend(("ehrshot", t, c, v, u, None, None) for t, c, v, u in stream)
        rows.append(("splits", None, None, None, None, part, None))
        for end in [1, 2] if i == 0 else [1]:
            rows.append((TASK, end, None, None, None, None, "0"))
        frame = pl.DataFrame(
            {
                "patient_id": [pid] * len(rows),
                "event_type": [r[0] for r in rows],
                "timestamp": [
                    ORIGIN + timedelta(days=r[1]) if r[1] is not None else None
                    for r in rows
                ],
                "ehrshot/code": [r[2] for r in rows],
                "ehrshot/value": [r[3] for r in rows],
                "ehrshot/unit": [r[4] for r in rows],
                "splits/split": [r[5] for r in rows],
                f"{TASK}/value": [r[6] for r in rows],
            },
            schema_overrides={"timestamp": pl.Datetime("ms")},
        )
        patients.append(Patient(pid, frame))
    return patients, config


def tick(t):
    require(isinstance(t, datetime) and t.tzinfo is None)
    return (t - ORIGIN) // timedelta(microseconds=1)


def task_view(patients, config):
    """Adapt native samples with EHRSHOT's ordered, inclusive prediction times."""
    task = EHRFoundationModelTask(BenchmarkEHRShot(TASK))
    windows = []
    seen = set()
    for patient in patients:
        pid = patient.patient_id
        require(pid not in seen and set(patient.data_source["patient_id"]) == {pid})
        seen.add(pid)
        splits = patient.get_events("splits")
        require(len(splits) == 1 and splits[0].split in PARTS)
        part = splits[0].split
        require(pid in config["split"][part])
        ends = [tick(e.timestamp) for e in patient.get_events(TASK)]
        require(ends and len(set(ends)) == len(ends))
        for sample, end in zip(task(patient), ends, strict=True):
            require(sample["split"] == part)
            events = [[tick(t), c, v, u] for t, c, v, u in sample["events"]]
            windows.append({"patient": pid, "cutoff": end, "events": events})
    data = {**config, "windows": windows}
    partition(data)
    return task.task_name, data


def moments(values):
    """Equal seed weights. Do not silently reduce an incomplete panel."""
    n = sum(x is not None for x in values)
    complete = n == len(values)
    return {
        "defined": n,
        "mean": mean(values) if complete and n else None,
        "std": pstdev(values) if complete and n else None,
        "sample_sd": stdev(values) if complete and n > 1 else None,
    }


def sweep(patients, config, seeds, fractions):
    require(
        seeds
        and fractions
        and len(set(seeds)) == len(seeds)
        and len(set(fractions)) == len(fractions)
    )
    task, data = task_view(patients, config)
    runs = [report(data, s, f) for f in fractions for s in seeds]
    summary = []
    for f in fractions:
        for part in PARTS:
            for model in MODELS:
                cells = [
                    r["partitions"][part][model] for r in runs if r["fraction"] == f
                ]
                rates = {
                    key: moments([c.get(key) for c in cells])
                    for key in (
                        "event_coverage",
                        "distinct_coverage",
                        "patient_coverage",
                    )
                }
                rates["comparable_event_coverage"] = moments(
                    [
                        c.get("unit_audit", {}).get("comparable_event_coverage")
                        for c in cells
                    ]
                )
                summary.append(
                    {
                        "fraction": f,
                        "partition": part,
                        "tokenizer": model,
                        "seeds": len(cells),
                        "available": sum(c["status"] == "available" for c in cells),
                        "rates": rates,
                    }
                )
    return {
        "task": task,
        "source": "synthetic native Patient tables v1",
        "cutoff": "inclusive task timestamp, one window per prediction",
        "runs": runs,
        "across_seeds": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.5, 1.0])
    args = parser.parse_args()
    result = sweep(*fixtures(), args.seeds, args.fractions)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
