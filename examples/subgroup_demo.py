# Zhaojie Chai (ZhaojieC)
"""Run synthetic binary endpoints with no training, credentials or downloads.

From the patched checkout run python -m examples.subgroup_demo --output NEW_DIR.
Only synthetic aggregate files are written. Nothing is registered on a board.
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from pyhealth.benchmarks.base import Result
from pyhealth.benchmarks.subgroup_events import subgroup_row
from pyhealth.benchmarks.subgroup_result import with_sex_auroc_gap
from pyhealth.benchmarks.subgroups import subgroup_scores
from pyhealth.data import Patient

TASKS = (
    "YAIBMortalityMIMIC3",
    "YAIBMortalityMIMIC4",
    "YAIBMortalityEICU",
    "ReadmissionPredictionOMOP",
)
START = datetime(2020, 6, 1)
DAY = timedelta(days=1)
# Fixture choices only. Real runs require approved mappings and support rules.
POLICY = {"groups": ("F", "M"), "min_patients_per_class": 2, "max_unknown": 0.2}
THRESHOLDS = {7: 0.3, 42: 0.8}
KEY = ("patient_id", "stay_id", "as_of")


class SyntheticPatient:
    """Build a real PyHealth Patient using namespaced columns and toy rows."""

    def __init__(self, pid: str) -> None:
        self.patient_id = pid
        self.events: list[dict] = []

    def add(self, table: str, timestamp: datetime | None = None, **fields) -> None:
        """Append an event using the column names consumed by Event.from_dict."""
        row = {"event_type": table, "timestamp": timestamp}
        row.update({f"{table}/{key}": value for key, value in fields.items()})
        self.events.append(row)

    def build(self) -> Patient:
        """Materialize the patient after the complete record has been built."""
        frame = pl.from_dicts(self.events, schema_overrides={"timestamp": pl.Datetime})
        return Patient(self.patient_id, frame)


def fixture(task, i):
    """Return an unlabeled sidecar, its visibility mask and an independent key."""
    pid, sid = f"synthetic-person-{i}", 100 + i
    patient = SyntheticPatient(pid)
    sample = {"patient_id": pid, "stay_id": sid}
    sex = "F" if i < 4 else "M"
    categories = {}
    cutoff = START + DAY
    if task == "ReadmissionPredictionOMOP":
        sample["visit_id"] = sample.pop("stay_id")
        patient.add(
            "visit_occurrence",
            START,
            visit_occurrence_id=sid,
            visit_end_datetime=str(cutoff),
        )
        patient.add(
            "person",
            year_of_birth=1980,
            month_of_birth=6,
            day_of_birth=1,
            gender_concept_id=11 if sex == "F" else 12,
            race_concept_id=13,
            ethnicity_concept_id=14,
        )
        for name, code, group in [
            ("gender", 11, "F"),
            ("gender", 12, "M"),
            ("race", 13, "R"),
            ("ethnicity", 14, "E"),
        ]:
            categories["person", name + "_concept_id", str(code)] = group
    elif task == "YAIBMortalityEICU":
        cutoff = DAY
        patient.add(
            "patient",
            patientunitstayid=sid,
            age="> 89",
            ethnicity="E",
            gender="Female" if sex == "F" else "Male",
        )
        categories = {
            ("patient", "gender", "Male"): "M",
            ("patient", "gender", "Female"): "F",
            ("patient", "ethnicity", "E"): "E",
        }
    else:
        iii = task == "YAIBMortalityMIMIC3"
        id_field = "icustay_id" if iii else "stay_id"
        patient.add("icustays", START, hadm_id=sid + 1, **{id_field: sid})
        attr, code = ("ethnicity", "E") if iii else ("race", "R")
        patient.add("admissions", START, hadm_id=sid + 1, **{attr: code})
        birth = (
            {"dob": "1720-01-01"} if iii else {"anchor_age": 64, "anchor_year": 2019}
        )
        patient.add("patients", gender=sex, **birth)
        categories = {("patients", "gender", g): g for g in ("F", "M")}
        categories["admissions", attr, code] = code

    def available(event, field):
        # Two missing sex attributes, one late and one without a timestamp.
        if field in ("gender", "gender_concept_id"):
            if i == 8:
                return cutoff + timedelta(seconds=1)
            if i == 9:
                return None
        return cutoff

    row, mask = subgroup_row(
        patient.build(), sample, task, available=available, categories=categories
    )
    stamp = "hour-24" if cutoff == DAY else "2020-06-02T00:00:00.000000"
    return row, mask, {"patient_id": pid, "stay_id": str(sid), "as_of": stamp}


def masked(rows, predictions):
    """Align the complete key sets before dropping masked targets on both sides."""

    def index(records):
        found = {}
        for record in records:
            key = tuple(record[k] for k in KEY)
            if (
                any(not isinstance(k, str) or not k or k.strip() != k for k in key)
                or key in found
            ):
                raise ValueError("Invalid or duplicate endpoint key")
            found[key] = record
        return found

    left, right = index(rows), index(predictions)
    if left.keys() != right.keys():
        raise ValueError("Unmatched endpoint keys")
    if any(type(r["observed"]) is not bool for r in left.values()):
        raise ValueError("Expected a Boolean target mask")
    keys = [key for key, row in left.items() if row["observed"]]
    return [left[k] for k in keys], [right[k] for k in keys]


def example(task):
    if task not in TASKS:
        raise ValueError("Unsupported task")
    rows, keys, support = [], [], Counter()
    labels = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, None)
    for i, label in enumerate(labels):
        row, mask, key = fixture(task, i)
        observed = label is not None
        if observed:
            support.update({f: int(ok) for f, ok in mask.items()})
        rows.append(dict(row, label=label, observed=observed))
        keys.append(key)
    # Fixed scores in input order. No outcome or subgroup is read by a model.
    probs = {
        7: (0, 1, 0, 1, 0.5, 0.5, 0.5, 0.5, 0.1, 0.9, None),
        42: (1, 0, 1, 0, 0, 1, 0, 1, 0.1, 0.9, None),
    }
    seeds, runs = {}, []
    for seed, threshold in THRESHOLDS.items():
        preds = [dict(k, prob=p) for k, p in zip(keys, probs[seed], strict=True)]
        samples, aligned = masked(rows, reversed(preds))
        report = subgroup_scores(samples, aligned, threshold=threshold)
        seeds[str(seed)] = {"metrics": {}, "synthetic_subgroups": report}
        runs.append((seed, samples, aligned, threshold))
    base = Result(
        "success",
        {},
        {
            "synthetic": True,
            "seeds": seeds,
            "observed": dict(support),
            "eligible": len(samples),
            "masked": len(rows) - len(samples),
            "policy": POLICY,
        },
    )
    result = with_sex_auroc_gap(base, runs, **POLICY)
    return {
        "version": "synthetic-only-" + task,
        "metrics": result.metrics,
        "metadata": result.metadata,
    }


def write_demo(output):
    """Require a new directory. Never create the benchmark's result.json."""
    output.mkdir(exist_ok=False)
    for task in TASKS:
        with (output / f"{task}.synthetic.json").open("x", encoding="utf8") as f:
            json.dump(example(task), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_demo(parser.parse_args().output)
