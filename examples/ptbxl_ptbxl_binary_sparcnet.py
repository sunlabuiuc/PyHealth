"""
PTB-XL binary ECG classification using PyHealth.

This example demonstrates the use of the PTBXLBinary task
with an existing PyHealth model to predict the presence or
absence of a specified ECG diagnostic label.

The ablation study investigates how variations in task
configuration affect classification performance.

PTB-XL binary ECG classification using PyHealth.

Experimental Setup:
    Model: SparcNet
    Epochs: 3
    Batch size: 32
    Dataset: Synthetic PTB-XL recordings

Task Variations:
    - Different target diagnostic codes
    - Baseline wander removal
    - Record-level standardization

Results:
    IMI False None {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 0.3415503203868866}
    IMI False record {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 1.7494220733642578}
    IMI True None {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 0.43704167008399963}
    IMI True record {'roc_auc': 0.7407407407407407, 'pr_auc': 0.6095238095238096, 'loss': 1.7488352060317993}
    LVH False None {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 2.982103109359741}
    LVH False record {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 0.6212735772132874}
    LVH True None {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 2.612111806869507}
    LVH True record {'roc_auc': 0.9166666666666667, 'pr_auc': 0.9150793650793649, 'loss': 0.6243049502372742}
    LBBB False None {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 0.6357962489128113}
    LBBB False record {'roc_auc': 0.5428571428571429, 'pr_auc': 0.6042424242424242, 'loss': 0.6405889391899109}
    LBBB True None {'roc_auc': 1.0, 'pr_auc': 1.0, 'loss': 0.3714141845703125}
    LBBB True record {'roc_auc': 0.7428571428571429, 'pr_auc': 0.8, 'loss': 1.0564333200454712}

Findings:
    With standardization disabled, every configuration reached a
    perfect roc_auc and pr_auc, so neither the target class nor
    baseline wander removal changed the outcome on its own.
    The preprocessing effects only appeared once record level
    standardization was applied, which removes the per lead
    amplitude cue the synthetic classes rely on. Under
    standardization alone, only LBBB degraded (1.00 to 0.54).
    Adding baseline wander removal on top of standardization
    lowered IMI (1.00 to 0.74) and LVH (1.00 to 0.92) but raised
    LBBB (0.54 to 0.74), which suggests the two preprocessing
    steps interact rather than acting independently. Loss values
    varied with the target class and the preprocessing settings.

Limitations:
    The results are based on a small dataset.
    Synthetic ECG recordings may be easier to classify
    than real ECG recordings.
"""

from pyhealth.datasets import PTBXLDataset, get_dataloader
from pyhealth.datasets.splitter import split_by_strat_fold
from pyhealth.tasks.ptbxl_binary import PTBXLBinary
from pyhealth.datasets import SampleDataset

import os
import tempfile
import numpy as np
import pandas as pd

from pyhealth.models import SparcNet
import torch
from pyhealth.trainer import Trainer

def main():
    with tempfile.TemporaryDirectory() as scratch:
        root = os.path.join(scratch, "ptbxl")
        cache_dir = os.path.join(scratch, "cache")
        os.makedirs(root)
        build_synthetic_ptbxl(root)

        for target_class in ["IMI", "LVH", "LBBB"]:
            for remove_baseline in [False, True]:
                for standardize in [None, "record"]:

                    cache_dir = os.path.join(
                        scratch,
                        f"cache_{remove_baseline}_{standardize}"
                    )

                    dataset = PTBXLDataset(
                        root=root,
                        cache_dir=cache_dir,
                        dev=False,
                    )

                    task = PTBXLBinary(
                        target_class=target_class,
                        remove_baseline=remove_baseline,
                        standardize=standardize,
                    )
                    samples = dataset.set_task(task)
                    assert isinstance(samples, SampleDataset)
                    train, val, test = split_by_strat_fold(samples)
                    torch.manual_seed(0)
                    model = SparcNet(dataset=samples)

                    trainer = Trainer(
                        model=model,
                        metrics=["roc_auc", "pr_auc"],
                        device="cpu",
                        enable_logging=False,
                    )

                    train_loader = get_dataloader(train, batch_size=32, shuffle=True)
                    val_loader = get_dataloader(val, batch_size=32, shuffle=False)
                    test_loader = get_dataloader(test, batch_size=32, shuffle=False)

                    trainer.train(
                        train_dataloader=train_loader,
                        val_dataloader=val_loader,
                        epochs=3,
                    )

                    results = trainer.evaluate(test_loader)
                    print(target_class, remove_baseline, standardize, results)



def build_synthetic_ptbxl(root: str,num_patients: int = 60,seed: int = 0) -> None:
    """Generate a small synthetic PTB-XL dataset."""

    rng = np.random.default_rng(seed)
    t = np.arange(1000) / 100.0

    rows, ecg_id = [], 0

    for patient in range(num_patients):
        for _ in range(1 + patient % 2):
            ecg_id += 1

            labels = list(
                rng.choice(
                    len(SYNTHETIC_CODES),
                    size=1 + rng.integers(0, 2),
                    replace=False
                )
            )

            signal = 0.3 * rng.normal(size=(1000, 12))

            for k in labels:
                signal[:, k] += np.sin(
                    2 * np.pi * (k + 1) * t
                )

            rel = f"records100/00000/{ecg_id:05d}_lr"

            os.makedirs(
                os.path.join(root, os.path.dirname(rel)),
                exist_ok=True
            )

            np.round(signal * 1000).astype("<i2").tofile(
                os.path.join(root, rel + ".dat")
            )

            header = [
                f"{os.path.basename(rel)} 12 100 1000"
            ] + [
                f"{os.path.basename(rel)}.dat 16 1000/mV 16 0 0 0 0 {lead}"
                for lead in LEADS
            ]

            with open(os.path.join(root, rel + ".hea"), "w") as handle:
                handle.write("\n".join(header) + "\n")

            codes = {
                SYNTHETIC_CODES[k]: 100.0 for k in labels
            }

            rows.append(
                {
                    "ecg_id": ecg_id,
                    "patient_id": float(patient),
                    "age": 60.0,
                    "sex": 1,
                    "site": 0,
                    "device": "CS-12",
                    "recording_date": f"199{patient % 10}-01-01 00:00:00",
                    "scp_codes": str(codes),
                    "strat_fold": 1 + patient % 10,
                    "filename_lr": rel,
                    "filename_hr": rel.replace(
                        "records100", "records500"
                    ),
                }
            )

    pd.DataFrame(rows).to_csv(
        os.path.join(root, "ptbxl_database.csv"),
        index=False
    )

    statements = pd.DataFrame(
        {
            "diagnostic": 1,
            "form": 0,
            "rhythm": 0,
            "diagnostic_class": SYNTHETIC_CODES,
            "diagnostic_subclass": SYNTHETIC_CODES,
        },
        index=pd.Index(SYNTHETIC_CODES, name="scp_code"),
    )

    statements.to_csv(
        os.path.join(root, "scp_statements.csv")
    )


if __name__ == "__main__":
    LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
    ]

    SYNTHETIC_CODES = ["NORM", "IMI", "LVH", "LBBB", "ASMI"]

    main()

