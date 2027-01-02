"""CLI runner for RQ6 general-ward deterioration benchmark (BTY-114).

Compares NEWS2 (Royal College of Physicians, 2017) and MEWS (Subbe et al.,
2001) against LogisticRegression, TabularHistGBM, and MLP on MIMIC-IV general
ward stays (:class:`~pyhealth.tasks.WardDeteriorationMIMIC4`).

Examples:
    Run on a local credentialed MIMIC-IV directory (with optional MIMIC-IV-ED):
        python examples/clinical_scores/ward_deterioration_benchmark.py \\
            --root /path/to/mimic-iv/2.2 \\
            --ed-root /path/to/mimic-iv-ed/2.2 \\
            --feature-set vitals_labs \\
            --output-dir leaderboard/research/rq6

    Run a self-contained synthetic MIMIC-IV general-ward smoke test:
        python examples/clinical_scores/ward_deterioration_benchmark.py --demo
"""

from __future__ import annotations

import argparse
import csv
import gzip
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import (
    WARD_BENCHMARK_SEEDS,
    WardDeteriorationBenchmark,
)
from pyhealth.datasets import MIMIC4Dataset, MIMIC4EHRDataset
from pyhealth.tasks import WardDeteriorationMIMIC4


def _write_csv_gz(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_synthetic_mimic4_ward_cohort(
    root: Path,
    n_patients: int = 120,
    seed: int = 42,
) -> Path:
    """Create a realistic synthetic MIMIC-IV EHR directory for smoke testing."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2150, 1, 1, 8, 0, 0)

    patients_rows: list[dict] = []
    admissions_rows: list[dict] = []
    transfers_rows: list[dict] = []
    icustays_rows: list[dict] = []
    chart_rows: list[dict] = []
    lab_rows: list[dict] = []

    lab_items = [
        {"itemid": 51301, "label": "White Blood Cells", "fluid": "Blood", "category": "Hematology"},
        {"itemid": 51222, "label": "Hemoglobin", "fluid": "Blood", "category": "Hematology"},
        {"itemid": 51265, "label": "Platelet Count", "fluid": "Blood", "category": "Hematology"},
        {"itemid": 50983, "label": "Sodium", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 50971, "label": "Potassium", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 50882, "label": "Bicarbonate", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 51006, "label": "Urea Nitrogen", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 50912, "label": "Creatinine", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 50931, "label": "Glucose", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 50885, "label": "Bilirubin, Total", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 50813, "label": "Lactate", "fluid": "Blood", "category": "Blood Gas"},
        {"itemid": 50862, "label": "Albumin", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 50868, "label": "Anion Gap", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": 51237, "label": "INR(PT)", "fluid": "Blood", "category": "Hematology"},
    ]

    transfer_seq = 1
    stay_seq = 300001
    for i in range(n_patients):
        sid = 100000 + i
        hadm = 200000 + i
        gender = "M" if i % 2 == 0 else "F"
        age = int(rng.integers(24, 92))
        deteriorates = bool(rng.random() < 0.28)
        t_adm = base_time + timedelta(days=int(i))
        ward_hours = int(rng.integers(36, 72))
        t_ward_end = t_adm + timedelta(hours=ward_hours)

        expire = 0
        deathtime = ""
        if deteriorates:
            if rng.random() < 0.75:
                # Unplanned ICU transfer
                t_icu_in = t_ward_end
                t_icu_out = t_icu_in + timedelta(hours=48)
                t_disch = t_icu_out + timedelta(hours=24)
                transfers_rows.append(
                    {
                        "subject_id": sid,
                        "hadm_id": hadm,
                        "transfer_id": transfer_seq,
                        "eventtype": "admit",
                        "careunit": "Medicine",
                        "intime": t_adm.strftime("%Y-%m-%d %H:%M:%S"),
                        "outtime": t_ward_end.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                transfer_seq += 1
                transfers_rows.append(
                    {
                        "subject_id": sid,
                        "hadm_id": hadm,
                        "transfer_id": transfer_seq,
                        "eventtype": "transfer",
                        "careunit": "Medical Intensive Care Unit (MICU)",
                        "intime": t_icu_in.strftime("%Y-%m-%d %H:%M:%S"),
                        "outtime": t_icu_out.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                transfer_seq += 1
                icustays_rows.append(
                    {
                        "subject_id": sid,
                        "hadm_id": hadm,
                        "stay_id": stay_seq,
                        "first_careunit": "Medical Intensive Care Unit (MICU)",
                        "last_careunit": "Medical Intensive Care Unit (MICU)",
                        "intime": t_icu_in.strftime("%Y-%m-%d %H:%M:%S"),
                        "outtime": t_icu_out.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                stay_seq += 1
            else:
                # In-hospital death on ward
                expire = 1
                deathtime = t_ward_end.strftime("%Y-%m-%d %H:%M:%S")
                t_disch = t_ward_end
                transfers_rows.append(
                    {
                        "subject_id": sid,
                        "hadm_id": hadm,
                        "transfer_id": transfer_seq,
                        "eventtype": "admit",
                        "careunit": "Medicine",
                        "intime": t_adm.strftime("%Y-%m-%d %H:%M:%S"),
                        "outtime": t_ward_end.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                transfer_seq += 1
        else:
            t_disch = t_ward_end
            transfers_rows.append(
                {
                    "subject_id": sid,
                    "hadm_id": hadm,
                    "transfer_id": transfer_seq,
                    "eventtype": "admit",
                    "careunit": "Medicine",
                    "intime": t_adm.strftime("%Y-%m-%d %H:%M:%S"),
                    "outtime": t_ward_end.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            transfer_seq += 1

        patients_rows.append(
            {
                "subject_id": sid,
                "gender": gender,
                "anchor_age": age,
                "anchor_year": 2150,
                "anchor_year_group": "2017 - 2019",
                "dod": deathtime[:10] if deathtime else "",
            }
        )
        admissions_rows.append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "admittime": t_adm.strftime("%Y-%m-%d %H:%M:%S"),
                "dischtime": t_disch.strftime("%Y-%m-%d %H:%M:%S"),
                "deathtime": deathtime,
                "admission_type": "EW EMER.",
                "admission_location": "EMERGENCY ROOM",
                "discharge_location": "DIED" if expire else "HOME",
                "insurance": "Medicare",
                "language": "ENGLISH",
                "marital_status": "MARRIED",
                "race": "WHITE",
                "hospital_expire_flag": expire,
            }
        )

        # Generate vitals & labs every 6 hours along the ward stay
        for h in range(0, ward_hours, 6):
            ts = t_adm + timedelta(hours=h)
            ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
            near_event = deteriorates and ((ward_hours - h) <= 24)
            sev = float(rng.uniform(0.6, 1.4)) if near_event else float(rng.uniform(0.0, 0.35))

            rr = float(np.clip(16.0 + 9.0 * sev + rng.normal(0, 2.0), 8, 42))
            spo2 = float(np.clip(97.5 - 6.0 * sev + rng.normal(0, 1.2), 82, 100))
            sbp = float(np.clip(124.0 - 28.0 * sev + rng.normal(0, 8.0), 65, 210))
            dbp = float(np.clip(74.0 - 12.0 * sev + rng.normal(0, 5.0), 35, 120))
            hr = float(np.clip(78.0 + 38.0 * sev + rng.normal(0, 8.0), 42, 165))
            temp_c = float(np.clip(36.8 + 1.5 * sev + rng.normal(0, 0.3), 34.5, 40.5))
            fio2 = 40.0 if (near_event and rng.random() < 0.65) else 21.0
            gcs = 13.0 if (near_event and rng.random() < 0.35) else 15.0

            for itemid, val, uom in [
                (220210, rr, "insp/min"),
                (220277, spo2, "%"),
                (220179, sbp, "mmHg"),
                (220180, dbp, "mmHg"),
                (220045, hr, "bpm"),
                (223762, temp_c, "C"),
                (223835, fio2, "%"),
                (226755, gcs, ""),
            ]:
                chart_rows.append(
                    {
                        "subject_id": sid,
                        "hadm_id": hadm,
                        "stay_id": "",
                        "charttime": ts_str,
                        "itemid": itemid,
                        "value": f"{val:.1f}",
                        "valuenum": round(val, 2),
                        "valueuom": uom,
                    }
                )

            # Labs every 12h
            if h % 12 == 0:
                lab_vals = [
                    (51301, max(1.0, 8.0 + 7.0 * sev + rng.normal(0, 2.0))),
                    (51222, np.clip(12.8 - 2.0 * sev + rng.normal(0, 1.0), 6.5, 17.5)),
                    (51265, np.clip(240.0 - 95.0 * sev + rng.normal(0, 35.0), 25, 600)),
                    (50983, np.clip(139.0 + rng.normal(0, 3.5), 120, 160)),
                    (50971, np.clip(4.1 + 0.6 * sev + rng.normal(0, 0.3), 2.5, 7.2)),
                    (50882, np.clip(24.0 - 5.5 * sev + rng.normal(0, 2.0), 10, 38)),
                    (51006, np.clip(16.0 + 22.0 * sev + rng.normal(0, 6.0), 5, 120)),
                    (50912, np.clip(0.9 + 1.4 * sev + rng.normal(0, 0.3), 0.4, 9.0)),
                    (50931, np.clip(110.0 + 50.0 * sev + rng.normal(0, 20.0), 55, 450)),
                    (50885, np.clip(0.8 + 1.8 * sev + rng.normal(0, 0.4), 0.2, 15.0)),
                    (50813, np.clip(1.2 + 2.8 * sev + rng.normal(0, 0.5), 0.5, 14.0)),
                    (50862, np.clip(3.8 - 0.9 * sev + rng.normal(0, 0.3), 1.5, 5.2)),
                    (50868, np.clip(12.0 + 6.0 * sev + rng.normal(0, 2.0), 4, 34)),
                    (51237, np.clip(1.05 + 0.6 * sev + rng.normal(0, 0.15), 0.8, 5.0)),
                ]
                for itemid, val in lab_vals:
                    lab_rows.append(
                        {
                            "subject_id": sid,
                            "hadm_id": hadm,
                            "itemid": itemid,
                            "charttime": ts_str,
                            "storetime": ts_str,
                            "value": f"{val:.2f}",
                            "valuenum": round(float(val), 2),
                            "valueuom": "",
                            "ref_range_lower": "",
                            "ref_range_upper": "",
                            "flag": "",
                        }
                    )

    _write_csv_gz(
        root / "hosp/patients.csv.gz",
        ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"],
        patients_rows,
    )
    _write_csv_gz(
        root / "hosp/admissions.csv.gz",
        [
            "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
            "admission_type", "admission_location", "discharge_location",
            "insurance", "language", "marital_status", "race", "hospital_expire_flag",
        ],
        admissions_rows,
    )
    _write_csv_gz(
        root / "hosp/transfers.csv.gz",
        ["subject_id", "hadm_id", "transfer_id", "eventtype", "careunit", "intime", "outtime"],
        transfers_rows,
    )
    _write_csv_gz(
        root / "icu/icustays.csv.gz",
        ["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime"],
        icustays_rows,
    )
    _write_csv_gz(
        root / "icu/chartevents.csv.gz",
        ["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "value", "valuenum", "valueuom"],
        chart_rows,
    )
    _write_csv_gz(
        root / "hosp/d_labitems.csv.gz",
        ["itemid", "label", "fluid", "category"],
        lab_items,
    )
    _write_csv_gz(
        root / "hosp/labevents.csv.gz",
        [
            "subject_id", "hadm_id", "itemid", "charttime", "storetime",
            "value", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper", "flag",
        ],
        lab_rows,
    )
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=str, default=None, help="Path to local MIMIC-IV root holding hosp/ and icu/")
    parser.add_argument("--ed-root", type=str, default=None, help="Optional path to local MIMIC-IV-ED root holding ed/")
    parser.add_argument("--demo", action="store_true", help="Run synthetic general-ward smoke test")
    parser.add_argument("--feature-set", choices=("score_inputs", "vitals_labs"), default="vitals_labs")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(WARD_BENCHMARK_SEEDS))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    if not args.demo and not args.root:
        parser.error("Provide --root /path/to/mimic-iv or pass --demo.")

    tmp_ctx = tempfile.TemporaryDirectory() if args.demo else None
    try:
        if args.demo:
            assert tmp_ctx is not None
            ehr_root = str(build_synthetic_mimic4_ward_cohort(Path(tmp_ctx.name)))
            dataset = MIMIC4EHRDataset(
                root=ehr_root,
                tables=["transfers", "labevents", "chartevents"],
            )
            n_boot = min(args.n_bootstrap, 100)
        elif args.ed_root:
            dataset = MIMIC4Dataset(
                ehr_root=args.root,
                ed_root=args.ed_root,
                ehr_tables=["transfers", "labevents", "chartevents"],
                ed_tables=["triage", "vitalsign"],
            )
            n_boot = args.n_bootstrap
        else:
            dataset = MIMIC4EHRDataset(
                root=args.root,
                tables=["transfers", "labevents", "chartevents"],
            )
            n_boot = args.n_bootstrap

        task = WardDeteriorationMIMIC4(feature_set=args.feature_set)
        benchmark = WardDeteriorationBenchmark(
            dataset=dataset,
            task=task,
            seeds=args.seeds,
            epochs=args.epochs,
            n_bootstrap=n_boot,
            output_dir=args.output_dir,
        )
        result = benchmark.run()
        for mname, mvals in result.metrics.items():
            print(f"{mname:22s} | AUROC={mvals['roc_auc']:.4f} | AUPRC={mvals['pr_auc']:.4f}")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
