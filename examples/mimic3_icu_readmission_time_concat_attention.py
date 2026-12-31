"""Train the BTY-73 attention-only architecture on ICUReadmissionMIMIC3.

Barbieri et al., Scientific Reports (2020):
https://doi.org/10.1038/s41598-020-58053-z
Official code: https://github.com/sebbarb/time_aware_attention

Real mode uses the reference's 90/10 patient split proportions, Adam at
0.001, 128 batch size, 80 fixed epochs, 0.5 dropout, and balanced binary
loss. Time maxima and vocabularies are fitted only on training patients.
PyHealth uses different cohort rules, raw chart tokens, and fixed static
features. These adaptations prevent claims of exact paper reproduction.
F1 uses a fixed threshold of 0.5 rather than optimizing on the test set.

The default run uses only fictional local CSVs and one CPU epoch.
    python examples/mimic3_icu_readmission_time_concat_attention.py
    python examples/mimic3_icu_readmission_time_concat_attention.py \
        --data-root /approved/mimic3 --cache-dir /approved/private-cache
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from mimic3_icu_readmission_static_logistic import write_synthetic_tables

from pyhealth.datasets import MIMIC3Dataset, PatientSplit, get_dataloader
from pyhealth.models import TimeConcatAttention
from pyhealth.tasks import ICUReadmissionMIMIC3
from pyhealth.trainer import Trainer


def write_synthetic_events(root: Path) -> None:
    """Add fictional clinical events to the synthetic static cohort."""
    write_synthetic_tables(root)
    with (root / "ICUSTAYS.csv").open(newline="", encoding="utf-8") as stream:
        stays = list(csv.DictReader(stream))
    dx, procedures, charts, meds = [], [], [], []
    for stay in stays:
        subject, hadm, icu = (stay["SUBJECT_ID"], stay["HADM_ID"], stay["ICUSTAY_ID"])
        intime = datetime.fromisoformat(stay["INTIME"])
        outtime = datetime.fromisoformat(stay["OUTTIME"])
        common = {"SUBJECT_ID": subject, "HADM_ID": hadm, "SEQ_NUM": 1}
        dx.append({**common, "ICD9_CODE": "4019"})
        procedures.append({**common, "ICD9_CODE": "3893"})
        for time, value in ((intime, 80), (outtime - timedelta(hours=1), 95)):
            charts.append(
                {
                    "SUBJECT_ID": subject,
                    "HADM_ID": hadm,
                    "ICUSTAY_ID": icu,
                    "CHARTTIME": time.isoformat(sep=" "),
                    "ITEMID": 220045,
                    "VALUE": str(value),
                    "VALUENUM": value,
                    "VALUEUOM": "bpm",
                }
            )
        meds.append(
            {
                "SUBJECT_ID": subject,
                "HADM_ID": hadm,
                "STARTDATE": (intime + timedelta(hours=1)).isoformat(sep=" "),
                "ENDDATE": outtime.isoformat(sep=" "),
                "DRUG": "SYNTHETIC",
                "DRUG_TYPE": "MAIN",
                "DRUG_NAME_POE": "SYNTHETIC",
                "DRUG_NAME_GENERIC": "SYNTHETIC",
                "FORMULARY_DRUG_CD": "SYN",
                "GSN": "000000",
                "NDC": "00000000000",
                "PROD_STRENGTH": "",
                "DOSE_VAL_RX": "1",
                "DOSE_UNIT_RX": "unit",
                "FORM_VAL_DISP": "1",
                "FORM_UNIT_DISP": "unit",
                "ROUTE": "",
            }
        )
    for name, rows in (
        ("DIAGNOSES_ICD", dx),
        ("PROCEDURES_ICD", procedures),
        ("CHARTEVENTS", charts),
        ("PRESCRIPTIONS", meds),
    ):
        with (root / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def training_time_scales(train) -> tuple[float, float]:
    """Fit per-stream positive maxima only on valid training events."""
    maxima = {"dp": 0.0, "cp": 0.0}
    for sample in train:
        for key, previous in maxima.items():
            times, codes = sample[key]
            # Processed raw samples store padded flat code IDs.
            times = np.asarray(times, dtype=np.float64)
            codes = np.asarray(codes)
            if len(times) != len(codes):
                raise ValueError("Temporal codes and timestamps must align")
            valid = times[codes != 0]
            if not np.isfinite(valid).all() or (valid < 0).any():
                raise ValueError("Invalid observed time in training data")
            if valid.size:
                maxima[key] = max(previous, float(valid.max()))
    return tuple(maxima[key] or 1.0 for key in ("dp", "cp"))


def run(root: Path, cache: Path, *, epochs: int, batch_size: int, seed: int):
    """Train on one patient partition, evaluate once on held-out patients."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    torch.manual_seed(seed)
    dataset = MIMIC3Dataset(
        root=str(root),
        cache_dir=cache,
        num_workers=1,
        tables=["diagnoses_icd", "procedures_icd", "prescriptions", "chartevents"],
    )
    task = ICUReadmissionMIMIC3()
    task.output_schema = {"readmission": ("binary", {"pos_weight": "balanced"})}
    train, test = dataset.set_task(task, split=PatientSplit((0.9, 0.1), seed))
    train_patients = {str(sample["patient_id"]) for sample in train}
    test_patients = {str(sample["patient_id"]) for sample in test}
    if train_patients & test_patients or not train_patients or not test_patients:
        raise ValueError("Expected nonempty patient-disjoint partitions")
    for part in (train, test):
        if {float(np.asarray(sample["readmission"]).item()) for sample in part} != {
            0.0,
            1.0,
        }:
            raise ValueError("Both partitions must include both outcomes")
    scales = training_time_scales(train)
    model = TimeConcatAttention(train, time_scales=scales)
    trainer = Trainer(
        model, metrics=["pr_auc", "roc_auc", "f1"], enable_logging=False, device="cpu"
    )
    trainer.train(
        get_dataloader(train, batch_size=batch_size, shuffle=True),
        optimizer_params={"lr": 0.001},
        epochs=epochs,
        load_best_model_at_last=False,
    )
    metrics = trainer.evaluate(
        get_dataloader(test, batch_size=batch_size, shuffle=False)
    )
    return {
        "model": "time_concat_attention",
        "train_patients": len(train_patients),
        "test_patients": len(test_patients),
        "train_stays": len(train),
        "test_stays": len(test),
        "train_time_scales": list(scales),
        "positive_weight": float(model.label_processor.weight.item()),
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "average_precision": float(metrics["pr_auc"]),
        "auroc": float(metrics["roc_auc"]),
        "f1_at_0_5": float(metrics["f1"]),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run a CPU smoke test or the adapted local MIMIC-III benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args(argv)
    if args.data_root is not None:
        if args.cache_dir is None:
            parser.error("--data-root requires an approved private --cache-dir")
        result = run(
            args.data_root,
            args.cache_dir,
            epochs=80 if args.epochs is None else args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        result["source"] = "local_mimic3"
    else:
        if args.cache_dir is not None:
            parser.error("--cache-dir is only used with --data-root")
        with tempfile.TemporaryDirectory(prefix="icu_attention_synthetic_") as path:
            root = Path(path)
            write_synthetic_events(root)
            result = run(
                root,
                root / "cache",
                epochs=1 if args.epochs is None else args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
            )
        result["source"] = "synthetic_smoke_test_not_clinical_performance"
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
