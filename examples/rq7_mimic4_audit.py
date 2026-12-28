# Contributor: KrysT4L75
"""Count labels on a small local MIMIC-IV extract, such as the public demo.

Use an approved cache directory. Only aggregate counts are printed. With
no reviewed procedures file the intubation audit treats intent as unknown.
"""

import argparse
from collections import Counter
from pathlib import Path

import polars as pl
import yaml

from pyhealth import datasets
from pyhealth.data import Patient
from pyhealth.tasks import (
    InHospitalCardiacArrestMIMIC4,
    UnplannedIntubationMIMIC4,
    WindowedDKAPredictionMIMIC4,
)


def load_extract(root, cache, reviewed_procedures=None, notes=None):
    """Add availability timestamps and optionally load a local review column."""
    path = Path(datasets.__file__).parent / "configs" / "mimic4_ehr.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    chart = config["tables"]["chartevents"]["attributes"]
    if "storetime" not in chart:
        chart.append("storetime")
    if reviewed_procedures:
        table = config["tables"]["procedureevents"]
        table["file_path"] = reviewed_procedures
        table["attributes"].append("intent")
    cache.mkdir(parents=True, exist_ok=True)
    config_path = cache / "rq7_ehr.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return datasets.MIMIC4Dataset(
        ehr_root=root,
        ehr_config_path=str(config_path),
        ehr_tables=["diagnoses_icd", "labevents", "chartevents", "procedureevents"],
        note_root=notes,
        note_tables=["radiology"] if notes else [],
        cache_dir=str(cache),
    )


def audit(dataset):
    """Report raw endpoint coverage and the eligible cohort by label."""
    if len(dataset.unique_patient_ids) > 100:
        raise ValueError("Use a small extract of at most 100 patients for this audit")
    frame = dataset.global_event_df.collect()
    print("Patients", len(dataset.unique_patient_ids))
    if "procedureevents/intent" not in frame.columns:
        print("No adjudication supplied. Intubation positives cannot be determined.")
        frame = frame.with_columns(
            pl.lit(None, dtype=pl.String).alias("procedureevents/intent")
        )
    tasks = [
        WindowedDKAPredictionMIMIC4(),
        InHospitalCardiacArrestMIMIC4(),
        UnplannedIntubationMIMIC4(),
    ]
    labels = {task.task_name: Counter() for task in tasks}
    procedures = Counter()
    for rows in frame.partition_by("patient_id"):
        patient = Patient(rows["patient_id"][0], rows)
        procedures.update(
            str(p.itemid)
            for p in patient.get_events(event_type="procedureevents")
            if p.statusdescription == "FinishedRunning"
        )
        for task in tasks:
            labels[task.task_name].update(s["label"] for s in task(patient))
    for task in tasks[1:]:
        print(f"Finished procedures {task.item} = {procedures[task.item]}")
    for name, counts in labels.items():
        print(f"{name} eligible = {counts.total()}, positive = {counts[1]}")


def check_dka(dataset):
    """Run one training batch. The demo is too small for a performance estimate."""
    import torch

    from pyhealth.models import RNN_V2

    parts = dataset.set_task(
        WindowedDKAPredictionMIMIC4(),
        split=datasets.PatientSplit((0.7, 0.15, 0.15), seed=42),
    )
    batch = next(iter(datasets.get_dataloader(parts[0], batch_size=8)))
    model = RNN_V2(
        dataset=parts[0],
        embedding_dim={"dynamic": [{"values": 8}]},
        hidden_dim=4,
        mask="concat",
    )
    loss = model(**batch)["loss"]
    if not torch.isfinite(loss):
        raise ValueError("Non-finite DKA training loss")
    loss.backward()
    print("DKA forward and backward passed. Split sizes", [len(p) for p in parts])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", required=True, help="Directory containing hosp/ and icu/"
    )
    parser.add_argument(
        "--cache", type=Path, required=True, help="Private local cache directory"
    )
    parser.add_argument(
        "--notes", help="Optional directory containing note/radiology.csv.gz"
    )
    parser.add_argument(
        "--reviewed-procedures", help="Procedure file with intent, relative to root"
    )
    parser.add_argument(
        "--check-dka", action="store_true", help="Check a DKA training batch"
    )
    args = parser.parse_args()
    data = load_extract(args.root, args.cache, args.reviewed_procedures, args.notes)
    audit(data)
    if args.check_dka:
        check_dka(data)
