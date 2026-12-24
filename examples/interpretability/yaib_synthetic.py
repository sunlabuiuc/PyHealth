# Author: Vlad Voropaev
"""Offline YAIB fixture: generated events, native tasks and train-only processors."""

from datetime import datetime, timedelta

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.datasets.sample_dataset import SampleBuilder
from pyhealth.datasets.splitter import PatientSplit
from pyhealth.processors import StageNetTensorProcessor
from pyhealth.tasks import YAIBKidneyFunctionMIMIC4, YAIBMortalityMIMIC4

TASKS = {"mortality": YAIBMortalityMIMIC4, "creatinine": YAIBKidneyFunctionMIMIC4}
FEATURES = ("dynamic", "static")
DEFAULT_SPLIT = (0.7, 0.1, 0.2)


class HourlyTensor(StageNetTensorProcessor):
    """Preserve the full grid through zero ablations and interpolation."""

    def fit(self, samples, field):
        super().fit(samples, field)
        self.static = field == "static"

    def schema(self):
        return ("value", "time", "mask")

    def dim(self):
        return (1 if self.static else 2, 1, 1)

    def spatial(self):
        return (False,) if self.static else (True, False)

    def process(self, value):
        time, x = super().process(value)
        if self.static:
            x = x.squeeze(0)
        return x, time, torch.ones_like(time, dtype=torch.bool)

    def process_temporal(self, value):
        return dict(zip(self.schema(), self.process(value), strict=True))

    def collate(self, items):
        return tuple(torch.stack(t) for t in zip(*items, strict=True))


def synthetic_patient(index: int, future_shift: float = 0.0) -> Patient:
    """Generate a 60-hour stay. Only the post-observation labs depend on the shift."""
    patient_id = f"synthetic-{index}"
    start = datetime(2020, 1, 1)
    rows = []

    def event(table, hour, **fields):
        time = None if hour is None else start + timedelta(hours=hour)
        row = {"event_type": table, "timestamp": time, "patient_id": patient_id}
        for key, value in fields.items():
            row[f"{table}/{key}"] = None if value is None else str(value)
        rows.append(row)

    risk = index % 2
    end = start + timedelta(hours=60)
    ward = "Medical Intensive Care Unit (MICU)"
    event(
        "patients",
        None,
        anchor_age=35 + 2 * index,
        gender="F" if index % 3 == 0 else "M",
    )
    event(
        "admissions",
        -1,
        hadm_id=1,
        hospital_expire_flag=risk,
        deathtime=end if risk else None,
        dischtime=end,
    )
    event("transfers", 0, hadm_id=1, eventtype="admit", careunit=ward)
    event("transfers", 60, hadm_id=1, eventtype="discharge", careunit=None)
    event("icustays", 0, stay_id=index + 1, hadm_id=1, first_careunit=ward, outtime=end)
    for hour in range(60):
        hr = 65 + 15 * risk + (hour + index) % 9
        event(
            "chartevents",
            hour,
            stay_id=index + 1,
            hadm_id=1,
            itemid=220045,
            value=hr,
            valuenum=hr,
            valueuom="bpm",
        )
    for hour in (6, 18, 24, 25, 36, 48):
        value = 0.6 + index / 20 + hour / 100 + (future_shift if hour > 24 else 0)
        event(
            "labevents", hour, hadm_id=1, itemid=50912, valuenum=value, valueuom="mg/dL"
        )
    frame = pl.from_dicts(rows, infer_schema_length=None).with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms")),
        pl.col("admissions/deathtime").cast(pl.String),
    )
    return Patient(patient_id=patient_id, data_source=frame)


def prepare(
    samples: list[dict], label: str, seed: int, *, view="bridge", ratios=DEFAULT_SPLIT
):
    """Fit on train patients, then expose fixed hourly tensors to StageNet.

    Use the task's own dense processors when requested, never a silent fallback.
    """
    cls = TASKS[label]
    if view == "dense":
        if "dense" not in getattr(cls, "views", {}):
            raise ValueError("Native YAIB dense view requires PyHealth #1590")
        task = cls(view="dense")
    elif view == "bridge":
        task = cls()
    else:
        raise ValueError(f"Unknown YAIB view: {view}")
    ids = [(s["patient_id"], s["stay_id"]) for s in samples]
    if any(patient is None or stay is None for patient, stay in ids):
        raise ValueError("Missing patient or stay ID")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate stay")
    grid = list(range(task.OBSERVATION_HOURS + 1))
    for row in samples:
        if list(row["dynamic"]["time"]) != grid or len(row["dynamic"]["values"]) != len(
            grid
        ):
            raise ValueError("Expected the complete observation grid without padding")
    builder = SampleBuilder(task.input_schema, task.output_schema)
    builder.fit(samples, split=PatientSplit(list(ratios), seed=seed))
    train, val, test = builder.split_indices
    if not all(map(len, (train, val, test))):
        raise ValueError("Need nonempty train, validation and test splits")

    def features(sample):
        if view == "dense":
            return {key: sample[key] for key in FEATURES}
        result = {}
        for key in FEATURES:
            values, missing, *_ = builder.input_processors[key].process(sample[key])
            tensor = torch.cat((values, missing.float()), dim=-1)
            result[key] = ([1.0] * len(tensor), tensor.tolist())
        return result

    # Reuse the fitted dense processors, or fit the bridge on training rows only.
    dataset = create_sample_dataset(
        samples=[{**features(samples[i]), label: samples[i][label]} for i in train],
        input_schema=task.input_schema
        if view == "dense"
        else {key: HourlyTensor for key in FEATURES},
        input_processors=builder.input_processors if view == "dense" else None,
        output_schema=task.output_schema,
        output_processors=builder.output_processors,
        dataset_name="synthetic_yaib",
    )
    held_out = create_sample_dataset(
        samples=[{**features(samples[i]), label: samples[i][label]} for i in test],
        input_schema=dataset.input_schema,
        output_schema=task.output_schema,
        input_processors=dataset.input_processors,
        output_processors=builder.output_processors,
        dataset_name="synthetic_yaib",
    )

    def batch(data):
        return next(iter(get_dataloader(data, batch_size=len(data), shuffle=False)))

    training = batch(dataset)
    inputs = batch(held_out)
    targets = inputs.pop(label)
    return dataset, training, inputs, targets, (train, val, test)
