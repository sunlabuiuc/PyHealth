"""RQ7 BTY-119: local CAUTI proxy pipeline and three-seed CPU smoke run.

Default uses 100 explicitly artificial patient histories. No downloaded or
credentialed patient records are used. For an authorized local MIMIC-IV
installation, supply --mimic-root. Only aggregate result.json is copied
out of the temporary run directory; this is not an official clinical result.

Run:
    python examples/clinical_tasks/cauti_mimic4.py --output-dir /tmp/cauti-demo
    python examples/clinical_tasks/cauti_mimic4.py --output-dir /tmp/cauti-demo --verify-views-only
"""

import argparse
import csv
import gzip
import json
import os
import random
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

SEEDS = [42, 1337, 2024]
ITEMS = {
    50912: ("Creatinine", "mg/dL", 1.0, 0.4),
    51006: ("Urea Nitrogen", "mg/dL", 15.0, 4.0),
    51301: ("White Blood Cells", "K/uL", 8.0, 2.0),
    50983: ("Sodium", "mEq/L", 138.0, 3.0),
    50971: ("Potassium", "mEq/L", 4.0, 0.4),
}


def _csv(root, name, rows):
    path = root / (name + ".csv.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _synthetic(root):
    """Create artificial MIMIC schema rows; no actual subject is represented."""
    rng = random.Random(119)
    t0 = datetime(2150, 1, 1, 8)
    tables = {
        x: []
        for x in (
            "hosp/patients",
            "hosp/admissions",
            "icu/icustays",
            "icu/procedureevents",
            "hosp/diagnoses_icd",
            "hosp/microbiologyevents",
            "hosp/labevents",
        )
    }
    for i in range(100):
        patient, adm, stay = 1000 + i, 2000 + i, 3000 + i
        positive = i % 2 == 0

        def at(hours):
            return (t0 + timedelta(hours=hours)).isoformat(sep=" ")

        tables["hosp/patients"].append(
            {
                "subject_id": patient,
                "gender": rng.choice(["M", "F"]),
                "anchor_age": rng.randint(22, 81),
                "anchor_year": 2150,
                "anchor_year_group": "2011 - 2013",
                "dod": "",
            }
        )
        tables["hosp/admissions"].append(
            {
                "subject_id": patient,
                "hadm_id": adm,
                "admittime": at(0),
                "dischtime": at(120),
                "deathtime": "",
                "admission_type": "URGENT",
                "admission_location": "OTHER",
                "insurance": "Other",
                "language": "ENGLISH",
                "marital_status": "SINGLE",
                "race": "UNKNOWN",
                "discharge_location": "HOME",
                "hospital_expire_flag": 0,
            }
        )
        tables["icu/icustays"].append(
            {
                "subject_id": patient,
                "hadm_id": adm,
                "stay_id": stay,
                "intime": at(0),
                "outtime": at(100),
                "first_careunit": "Medical Intensive Care Unit (MICU)",
                "last_careunit": "Medical Intensive Care Unit (MICU)",
            }
        )
        tables["icu/procedureevents"].append(
            {
                "subject_id": patient,
                "hadm_id": adm,
                "stay_id": stay,
                "itemid": 229351,
                "starttime": at(0),
                "endtime": at(90),
                "value": 90,
                "valueuom": "hour",
                "statusdescription": "FinishedRunning",
            }
        )
        tables["hosp/diagnoses_icd"].append(
            {
                "subject_id": patient,
                "hadm_id": adm,
                "icd_version": 10,
                "seq_num": 1,
                "icd_code": "T83511A" if positive else "I10",
            }
        )
        tables["hosp/microbiologyevents"].append(
            {
                "subject_id": patient,
                "hadm_id": adm,
                "micro_specimen_id": 4000 + i,
                "chartdate": at(52).split()[0],
                "charttime": at(52),
                "spec_itemid": 70079,
                "spec_type_desc": "URINE",
                "test_itemid": 90009,
                "test_name": "URINE CULTURE",
                "org_itemid": 80023 if positive else "",
                "org_name": "ESCHERICHIA COLI" if positive else "",
            }
        )
        for item, (_, unit, mean, sd) in ITEMS.items():
            for h in (1, 6, 12, 20):
                # Weak, intentionally artificial signal in measured WBC;
                # other features are independent of the constructed label.
                signal = 1.25 if item == 51301 and positive else 0.0
                value = round(max(0.01, rng.gauss(mean + signal, sd)), 3)
                tables["hosp/labevents"].append(
                    {
                        "subject_id": patient,
                        "hadm_id": adm,
                        "itemid": item,
                        "charttime": at(h),
                        "storetime": at(h + 0.1),
                        "value": value,
                        "valuenum": value,
                        "valueuom": unit,
                        "ref_range_lower": "",
                        "ref_range_upper": "",
                        "flag": "",
                    }
                )
    tables["hosp/d_labitems"] = [
        {"itemid": item, "label": name, "fluid": "Blood", "category": "Chemistry"}
        for item, (name, _, _, _) in ITEMS.items()
    ]
    for name, rows in tables.items():
        _csv(root, name, rows)


def _verify_views(root, work, output_dir):
    """Run the actual dataset processors, checking only anonymous aggregates."""
    from pyhealth.datasets import MIMIC4EHRDataset, PatientSplit
    from pyhealth.tasks import CAUTIPredictionMIMIC4

    dataset = MIMIC4EHRDataset(
        root=str(root),
        tables=list(CAUTIPredictionMIMIC4.REQUIRED_TABLES),
        num_workers=1,
        cache_dir=str(work / "views_cache"),
        dataset_name="cauti_view_check",
    )
    results = {}
    for seed in SEEDS:
        reference = None
        split_summary = {}
        for view in ("jagged", "dense", "tabular", "events"):
            parts = dataset.set_task(
                CAUTIPredictionMIMIC4(view=view),
                split=PatientSplit((0.8, 0.1, 0.1), seed=seed),
            )
            roster = [
                sorted(
                    (item["patient_id"], int(item["label"].item()))
                    for item in (part[i] for i in range(len(part)))
                )
                for part in parts
            ]
            patient_sets = [{pid for pid, _ in part} for part in roster]
            assert all(
                not a.intersection(b)
                for i, a in enumerate(patient_sets)
                for b in patient_sets[i + 1 :]
            )
            if reference is None:
                reference = roster
            else:
                assert roster == reference, f"roster or labels changed for {view}"
            split_summary[view] = [len(part) for part in roster]
        results[str(seed)] = split_summary
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "data_kind": "synthetic_schema_smoke_test",
        "all_view_rosters_equal": True,
        "patient_splits_disjoint": True,
        "sizes_by_seed_and_view": results,
    }
    (output_dir / "view_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic-root", type=Path, help="Your local authorized copy")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--verify-views-only",
        action="store_true",
        help="Check the four views on the synthetic fixture",
    )
    args = parser.parse_args()
    # Set thread limits before importing NumPy/Polars/PyTorch.
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ.setdefault(key, "1")
    from pyhealth.benchmarks import ModelBenchmark
    from pyhealth.tasks import CAUTIPredictionMIMIC4

    project = Path(__file__).resolve().parents[2]
    version = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=project,
        text=True,
    ).strip()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        root = args.mimic_root
        if root is None:
            root = work / "synthetic"
            _synthetic(root)
        if args.verify_views_only:
            if args.mimic_root is not None:
                parser.error("--verify-views-only is intended for synthetic data")
            _verify_views(root, work, args.output_dir)
            return
        task = {
            "task": {
                "id": "mimic4_cauti_proxy",
                "target": "pyhealth.tasks.CAUTIPredictionMIMIC4",
                "params": {"view": "tabular"},
                "dataset": {
                    "target": "pyhealth.datasets.MIMIC4EHRDataset",
                    "root": str(root.resolve()),
                    "tables": list(CAUTIPredictionMIMIC4.REQUIRED_TABLES),
                    "num_workers": 1,
                    "dataset_name": "cauti_proxy",
                },
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.8, 0.1, 0.1], "seeds": SEEDS},
            },
            "training": {
                "batch_size": 16,
                "epochs": args.epochs,
                "metrics": ["roc_auc", "pr_auc", "brier", "ECE"],
                "optimizer": {"target": "torch.optim.AdamW", "params": {"lr": 0.001}},
                "trainer": {
                    "monitor": "loss",
                    "monitor_criterion": "min",
                    "load_best_model_at_last": True,
                },
            },
            "models": [
                {
                    "id": "logistic_regression",
                    "name": "Logistic Regression",
                    "version": version,
                    "target": "pyhealth.models.LogisticRegression",
                    "params": {"embedding_dim": 16},
                }
            ],
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {
                "cache_dir": str(work / "cache"),
                "output_dir": str(work / "results"),
            },
        }
        result = next(iter(ModelBenchmark(env, [task]).run().values()))
        if result.status != "success":
            raise RuntimeError(result.metadata)
        output = work / "results/mimic4_cauti_proxy/logistic_regression/result.json"
        payload = json.loads(output.read_text())
        payload["metadata"]["data_kind"] = (
            "synthetic_schema_smoke_test" if args.mimic_root is None else "local_mimic"
        )
        payload["metadata"]["source_commit"] = version
        payload["metadata"]["epochs"] = args.epochs
        payload["metadata"]["synthetic_fixture_seed"] = (
            119 if args.mimic_root is None else None
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "result.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(payload["metrics"], indent=2))


if __name__ == "__main__":
    main()
