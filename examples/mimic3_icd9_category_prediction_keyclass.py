"""Example: KeyClass on MIMIC-III ICD-9 category prediction.

Paper: Gao et al., "Classifying Unstructured Clinical Notes via Automatic Weak
Supervision" (MLHC 2022), https://arxiv.org/abs/2206.12088

Runs the ICD9CategoryPrediction task with KeyClass and compares model
configurations: the warm-up learning rate, the hidden layer sizes, the dropout
and the number of keywords per category (top_k). Each configuration changes one
setting from the default. Use --ablation to run the 45-category scheme instead
of the paper's 19.

Usage:
    # Synthetic patients, no MIMIC-III access needed (checks the pipeline only)
    python examples/mimic3_icd9_category_prediction_keyclass.py --fake
    python examples/mimic3_icd9_category_prediction_keyclass.py --fake --ablation

    # MIMIC-III, with the CSV files in ./mimic_data
    python examples/mimic3_icd9_category_prediction_keyclass.py

Notes:
    * Note embeddings are cached in note_embeddings_cache.pt, so later
      configurations run much faster than the first.
    * Scores on the synthetic patients are templated and say nothing about real
      performance.
"""

import random
from datetime import datetime, timedelta

import polars as pl
from pyhealth.data import Patient
from pyhealth.datasets import (
    MIMIC3Dataset,
    PatientSplit,
    create_sample_dataset,
    get_dataloader,
    split_by_patient,
)
from pyhealth.models.keyclass import KeyClass, get_device
from pyhealth.tasks.icd9_category_prediction import (
    ICD9CategoryPrediction,
    set_category_scheme,
)
from pyhealth.trainer import Trainer

MIMIC_DATA_PATH = "./mimic_data"

# Each configuration changes one setting from the default. "model" holds KeyClass
# arguments; "top_k" is the number of keywords per category in the labeler.
CONFIGS = [
    {"name": "default"},
    {"name": "lr=1e-4", "model": {"lr": 1e-4}},
    {"name": "lr=1e-2", "model": {"lr": 1e-2}},
    {"name": "hidden=(128,)", "model": {"hidden_dims": (128,)}},
    {"name": "dropout=0.2", "model": {"dropout": 0.2}},
    {"name": "top_k=10", "top_k": 10},
]
METRICS = [
    "recall_samples",
    "precision_samples",
    "f1_samples",
    "roc_auc_macro",
]

# (ICD-9 code, phrase a discharge summary would contain), covering all 19 categories
FAKE_CODES = [
    ("0389", "sepsis with positive blood cultures"), ("1983", "metastatic cancer"),
    ("25000", "diabetes mellitus on insulin"), ("2851", "acute blood loss anemia"),
    ("2962", "major depression"), ("3453", "new onset seizure"),
    ("3659", "glaucoma"), ("4280", "congestive heart failure"),
    ("41401", "coronary artery disease"), ("486", "community acquired pneumonia"),
    ("5789", "gastrointestinal bleed"), ("5849", "acute kidney injury"),
    ("64891", "pregnancy complicated by preeclampsia"), ("6826", "cellulitis"),
    ("7330", "osteoporosis"), ("7455", "atrial septal defect"),
    ("7742", "neonatal jaundice"), ("8208", "hip fracture"),
    ("E8859", "mechanical fall at home"), ("V5861", "long term anticoagulation"),
]
FAKE_COLUMNS = {
    "timestamp": pl.Datetime, "event_type": pl.Utf8,
    "admissions/hadm_id": pl.Int64,
    "noteevents/hadm_id": pl.Int64, "noteevents/category": pl.Utf8,
    "noteevents/text": pl.Utf8,
    "diagnoses_icd/hadm_id": pl.Int64, "diagnoses_icd/icd9_code": pl.Utf8,
}


def _fake_patient(subject_id, rng):
    """Builds one synthetic patient with 1-2 admissions, codes and notes."""
    rows, start = [], datetime(2130, 1, 1)

    def row(event_type, ts, **values):
        r = {c: None for c in FAKE_COLUMNS}
        r.update({"timestamp": ts, "event_type": event_type},
                 **{k.replace("__", "/"): v for k, v in values.items()})
        return r

    for a in range(rng.randint(1, 2)):
        hadm = subject_id * 10 + a
        ts = start + timedelta(days=rng.randint(0, 3000))
        picks = rng.sample(FAKE_CODES, rng.randint(2, 5))
        rows.append(row("admissions", ts, admissions__hadm_id=hadm))
        for code, _ in picks:
            rows.append(row("diagnoses_icd", ts, diagnoses_icd__hadm_id=hadm,
                            diagnoses_icd__icd9_code=code))
        text = "Patient [**Known lastname 1**] admitted. " + " ".join(
            f"{p.capitalize()}." for _, p in picks) + " Discharge condition stable."
        rows.append(row("noteevents", ts, noteevents__hadm_id=hadm,
                        noteevents__category="Discharge summary",
                        noteevents__text=text))
        rows.append(row("noteevents", ts, noteevents__hadm_id=hadm,
                        noteevents__category="Nursing",
                        noteevents__text="No acute events overnight."))
    return Patient(patient_id=str(subject_id),
                   data_source=pl.DataFrame(rows, schema=FAKE_COLUMNS))


def make_fake_splits(task, n_patients=80, seed=0):
    """Runs the task on synthetic patients and splits them 70/0/30 by patient."""
    rng = random.Random(seed)
    samples = [s for i in range(1, n_patients + 1)
               for s in task(_fake_patient(i, rng))]
    dataset = create_sample_dataset(
        samples=samples,
        input_schema=task.input_schema,
        output_schema=task.output_schema,
        dataset_name="fake_mimic3",
        task_name=task.task_name,
    )
    return split_by_patient(dataset, (0.7, 0.0, 0.3), seed=42)


def main(ablation=False, fake=False):
    set_category_scheme(ablation)
    if fake:
        train_split, validation_split, test_split = make_fake_splits(
            ICD9CategoryPrediction()
        )
    else:
        base_dataset = MIMIC3Dataset(
            dataset_name="mimic3",
            root=MIMIC_DATA_PATH,
            tables=["DIAGNOSES_ICD", "NOTEEVENTS", "ADMISSIONS"],
        )
        train_split, validation_split, test_split = base_dataset.set_task(
            ICD9CategoryPrediction(),
            split=PatientSplit(ratios=(0.7, 0.0, 0.3), seed=42),
        )

    results = []
    for config in CONFIGS:
        model = KeyClass(train_split, **config.get("model", {})).to(get_device())
        if "top_k" in config:
            model.labeler.top_k = config["top_k"]
        model.fit(train_split, seed=0)
        trainer = Trainer(
            model, metrics=METRICS, device=get_device(), enable_logging=False
        )
        scores = trainer.evaluate(
            get_dataloader(test_split, batch_size=128, shuffle=False)
        )
        results.append((config["name"], scores))

    print(f"\n{'45' if ablation else '19'} categories")
    print(f"{'configuration':<16}" + "".join(f"{metric:>19}" for metric in METRICS))
    for name, scores in results:
        print(f"{name:<16}" + "".join(f"{scores[metric]:>19.3f}" for metric in METRICS))
    set_category_scheme(False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="KeyClass example and ablation.")
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Use the 45-category ablation scheme instead of the paper's 19.",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use fake data instead of protected MIMIC-III data",
    )
    args = parser.parse_args()
    main(ablation=args.ablation, fake=args.fake)
