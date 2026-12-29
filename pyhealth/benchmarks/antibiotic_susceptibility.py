"""Per-antibiotic susceptibility benchmark for RQ7 (BTY-122).

Provides:
- :func:`generate_synthetic_mimic4_microbiology`: deterministic synthetic
  MIMIC-IV EHR tables (``hosp/`` and ``icu/`` CSVs) for open CI testing and
  one-command local benchmarking without credentialed PhysioNet data.
- :func:`run_antibiotic_susceptibility_benchmark`: runs patient-split
  per-antibiotic evaluations across multiple model families (``LogisticRegression``,
  ``MLP``, ``RNN``, ``Transformer``) over seeds ``(42, 1337, 2024)``, reporting
  AUROC, AUPRC (with bootstrap CIs), ECE, and sensitivity/PPV at fixed alert
  rates (:func:`~pyhealth.metrics.clinical.alert_rate_metrics`) into aggregate
  ``result.json`` files (no per-patient outputs).
"""

from __future__ import annotations

import csv
import logging
import math
import subprocess
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..datasets import MIMIC4EHRDataset, get_dataloader, split_by_patient
from ..metrics import binary_metrics_fn
from ..metrics.bootstrap import bootstrap_ci
from ..metrics.calibration import ece_confidence_binary
from ..metrics.clinical import MIN_CELL, alert_rate_metrics
from ..models import MLP, RNN, Transformer
from ..tasks.antibiotic_susceptibility_mimic4 import (
    AntibioticSusceptibilityMIMIC4,
)
from ..trainer import Trainer
from .model import _write_json, summarize

RQ7_SEEDS: tuple[int, ...] = (42, 1337, 2024)
DEFAULT_SYNTHETIC_ANTIBIOTICS: tuple[str, ...] = (
    "CEFEPIME",
    "PIPERACILLIN/TAZO",
    "MEROPENEM",
    "LEVOFLOXACIN",
)
DEFAULT_ALERT_RATES: tuple[float, ...] = (0.10, 0.20, 0.30)

#: Minimum number of task samples needed to benchmark one antibiotic.
MIN_SAMPLES_PER_ANTIBIOTIC: int = 10

logger = logging.getLogger(__name__)


def _git_sha() -> str:
    """Return the short HEAD SHA, suffixed with ``-dirty`` for uncommitted changes."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"
    if not sha:
        return "unknown"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return sha
    return f"{sha}-dirty" if status else sha


def generate_synthetic_mimic4_microbiology(
    root: Path | str,
    n_patients: int = 180,
    antibiotics: Sequence[str] = DEFAULT_SYNTHETIC_ANTIBIOTICS,
    seed: int = 42,
) -> Path:
    """Create a deterministic synthetic MIMIC-IV folder with respiratory cultures.

    Produces ``hosp/{patients,admissions,diagnoses_icd,prescriptions,labevents,
    d_labitems,microbiologyevents}.csv.gz`` and ``icu/icustays.csv.gz`` using
    realistic resistance-risk structure (ICU stay, hospital length of stay,
    prior resistant cultures, prior antibiotic exposure, and elevated WBC/lactate).

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = generate_synthetic_mimic4_microbiology(tmp, n_patients=4)
        ...     (out / "hosp" / "microbiologyevents.csv.gz").is_file()
        True
    """
    import gzip

    root_path = Path(root)
    hosp_dir = root_path / "hosp"
    icu_dir = root_path / "icu"
    hosp_dir.mkdir(parents=True, exist_ok=True)
    icu_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    base_time = datetime(2020, 1, 15, 8, 0, 0)

    patients_rows: list[dict[str, Any]] = []
    adm_rows: list[dict[str, Any]] = []
    icu_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    rx_rows: list[dict[str, Any]] = []
    lab_rows: list[dict[str, Any]] = []
    micro_rows: list[dict[str, Any]] = []

    d_labitems_rows = [
        {"itemid": "51301", "label": "White Blood Cells", "fluid": "Blood", "category": "Hematology"},
        {"itemid": "50813", "label": "Lactate", "fluid": "Blood", "category": "Blood Gas"},
        {"itemid": "50912", "label": "Creatinine", "fluid": "Blood", "category": "Chemistry"},
        {"itemid": "51222", "label": "Hemoglobin", "fluid": "Blood", "category": "Hematology"},
        {"itemid": "51265", "label": "Platelet Count", "fluid": "Blood", "category": "Hematology"},
    ]

    ab_drug_names = {
        "CEFEPIME": "Cefepime",
        "PIPERACILLIN/TAZO": "Piperacillin-Tazobactam",
        "MEROPENEM": "Meropenem",
        "LEVOFLOXACIN": "Levofloxacin",
        "VANCOMYCIN": "Vancomycin",
        "CEFTRIAXONE": "Ceftriaxone",
        "CIPROFLOXACIN": "Ciprofloxacin",
        "TOBRAMYCIN": "Tobramycin",
        "GENTAMICIN": "Gentamicin",
        "AMPICILLIN/SULBACTAM": "Ampicillin-Sulbactam",
    }
    ab_base_resistance = {
        "CEFEPIME": -0.35,
        "PIPERACILLIN/TAZO": -0.25,
        "MEROPENEM": -0.75,
        "LEVOFLOXACIN": -0.10,
        "VANCOMYCIN": -0.90,
        "CEFTRIAXONE": 0.05,
        "CIPROFLOXACIN": -0.05,
        "TOBRAMYCIN": -0.45,
        "GENTAMICIN": -0.50,
        "AMPICILLIN/SULBACTAM": 0.25,
    }

    spec_counter = 10000
    hadm_counter = 200000
    stay_counter = 300000

    for i in range(n_patients):
        subj_id = str(1000 + i)
        age = int(rng.integers(25, 88))
        gender = "F" if rng.random() < 0.48 else "M"
        patients_rows.append(
            {
                "subject_id": subj_id,
                "gender": gender,
                "anchor_age": str(age),
                "anchor_year": "2020",
                "anchor_year_group": "2017 - 2019",
                "dod": "",
            }
        )

        # Latent patient colonization / chronic comorbidity risk.
        chronic_risk = float(rng.normal(0.0, 0.7))
        has_prior_adm = rng.random() < 0.55

        # Optional prior hospitalization 15-60 days earlier.
        prior_res_abs: set[str] = set()
        prior_exp_abs: set[str] = set()
        t_cur_adm = base_time + timedelta(days=int(rng.integers(0, 180)))

        if has_prior_adm:
            hadm_counter += 1
            prior_hadm = str(hadm_counter)
            prior_adm_t = t_cur_adm - timedelta(days=int(rng.integers(18, 65)))
            prior_disch_t = prior_adm_t + timedelta(days=int(rng.integers(3, 10)))
            adm_rows.append(
                {
                    "subject_id": subj_id,
                    "hadm_id": prior_hadm,
                    "admittime": prior_adm_t.strftime("%Y-%m-%d %H:%M:%S"),
                    "dischtime": prior_disch_t.strftime("%Y-%m-%d %H:%M:%S"),
                    "deathtime": "",
                    "admission_type": "EW EMER.",
                    "admission_location": "EMERGENCY ROOM",
                    "discharge_location": "HOME",
                    "insurance": "Medicare",
                    "language": "ENGLISH",
                    "marital_status": "MARRIED",
                    "race": "WHITE",
                    "hospital_expire_flag": "0",
                }
            )
            diag_code = "J449" if chronic_risk > 0.2 else "I10"
            diag_rows.append(
                {
                    "subject_id": subj_id,
                    "hadm_id": prior_hadm,
                    "seq_num": "1",
                    "icd_code": diag_code,
                    "icd_version": "10",
                }
            )
            # Prior antibiotic prescriptions and prior finalized culture.
            for ab in antibiotics:
                if rng.random() < (0.35 if chronic_risk > 0 else 0.15):
                    prior_exp_abs.add(ab)
                    rx_rows.append(
                        {
                            "subject_id": subj_id,
                            "hadm_id": prior_hadm,
                            "starttime": (prior_adm_t + timedelta(hours=6)).strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "stoptime": (prior_adm_t + timedelta(days=3)).strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "drug": ab_drug_names.get(ab, ab.title()),
                            "ndc": "00000000000",
                            "prod_strength": "1g",
                            "dose_val_rx": "1",
                            "dose_unit_rx": "g",
                            "route": "IV",
                        }
                    )
                if rng.random() < 0.45:
                    spec_counter += 1
                    p_res = 1.0 / (1.0 + math.exp(-(ab_base_resistance.get(ab, 0.0) + chronic_risk)))
                    is_res = rng.random() < p_res
                    if is_res:
                        prior_res_abs.add(ab)
                    c_t = prior_adm_t + timedelta(hours=12)
                    s_t = c_t + timedelta(hours=36)
                    micro_rows.append(
                        {
                            "subject_id": subj_id,
                            "hadm_id": prior_hadm,
                            "micro_specimen_id": str(spec_counter),
                            "chartdate": c_t.strftime("%Y-%m-%d 00:00:00"),
                            "charttime": c_t.strftime("%Y-%m-%d %H:%M:%S"),
                            "storedate": s_t.strftime("%Y-%m-%d 00:00:00"),
                            "storetime": s_t.strftime("%Y-%m-%d %H:%M:%S"),
                            "spec_itemid": "70062",
                            "spec_type_desc": "SPUTUM",
                            "test_itemid": "90039",
                            "test_name": "RESPIRATORY CULTURE",
                            "org_itemid": "80026",
                            "org_name": "PSEUDOMONAS AERUGINOSA",
                            "ab_itemid": "90017",
                            "ab_name": ab,
                            "dilution_text": "<=1" if not is_res else ">=16",
                            "dilution_comparison": "<=" if not is_res else ">=",
                            "dilution_value": "1" if not is_res else "16",
                            "interpretation": "R" if is_res else "S",
                        }
                    )

        # Current index hospitalization.
        hadm_counter += 1
        cur_hadm = str(hadm_counter)
        los_before_culture_h = int(rng.integers(4, 168))
        index_time = t_cur_adm + timedelta(hours=los_before_culture_h)
        cur_disch_t = index_time + timedelta(days=int(rng.integers(3, 12)))
        adm_rows.append(
            {
                "subject_id": subj_id,
                "hadm_id": cur_hadm,
                "admittime": t_cur_adm.strftime("%Y-%m-%d %H:%M:%S"),
                "dischtime": cur_disch_t.strftime("%Y-%m-%d %H:%M:%S"),
                "deathtime": "",
                "admission_type": "EW EMER.",
                "admission_location": "EMERGENCY ROOM",
                "discharge_location": "HOME",
                "insurance": "Medicare",
                "language": "ENGLISH",
                "marital_status": "SINGLE",
                "race": "WHITE",
                "hospital_expire_flag": "0",
            }
        )
        # Same-admission discharge diagnosis (must NOT leak!).
        diag_rows.append(
            {
                "subject_id": subj_id,
                "hadm_id": cur_hadm,
                "seq_num": "1",
                "icd_code": "J151",
                "icd_version": "10",
            }
        )

        in_icu = rng.random() < (0.55 if los_before_culture_h > 48 else 0.25)
        if in_icu:
            stay_counter += 1
            icu_rows.append(
                {
                    "subject_id": subj_id,
                    "hadm_id": cur_hadm,
                    "stay_id": str(stay_counter),
                    "first_careunit": "MICU",
                    "last_careunit": "MICU",
                    "intime": (t_cur_adm + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
                    "outtime": (index_time + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

        # Pre-culture labs (strictly before index_time).
        lab_t = index_time - timedelta(hours=int(rng.integers(2, 24)))
        lab_store_t = lab_t + timedelta(hours=1)
        wbc = max(1.0, float(rng.normal(11.5 + 2.5 * in_icu + 1.5 * chronic_risk, 3.0)))
        lactate = max(0.4, float(rng.normal(1.8 + 0.9 * in_icu, 0.7)))
        creat = max(0.4, float(rng.normal(1.1 + 0.3 * (age > 65), 0.4)))
        for itemid, val in (("51301", wbc), ("50813", lactate), ("50912", creat)):
            lab_rows.append(
                {
                    "subject_id": subj_id,
                    "hadm_id": cur_hadm,
                    "itemid": itemid,
                    "charttime": lab_t.strftime("%Y-%m-%d %H:%M:%S"),
                    "storetime": lab_store_t.strftime("%Y-%m-%d %H:%M:%S"),
                    "value": f"{val:.2f}",
                    "valuenum": f"{val:.2f}",
                    "valueuom": "unit",
                    "ref_range_lower": "0",
                    "ref_range_upper": "10",
                    "flag": "",
                }
            )

        # Index respiratory specimen tested against every antibiotic in the panel.
        spec_counter += 1
        cur_spec = str(spec_counter)
        result_t = index_time + timedelta(hours=42)
        for ab in antibiotics:
            logit_res = (
                ab_base_resistance.get(ab, -0.2)
                + 0.75 * chronic_risk
                + 0.95 * float(in_icu)
                + 0.008 * float(los_before_culture_h)
                + 1.35 * float(ab in prior_res_abs)
                + 0.75 * float(ab in prior_exp_abs)
                + 0.10 * (wbc - 11.0)
            )
            p_res = 1.0 / (1.0 + math.exp(-logit_res))
            is_res = rng.random() < p_res
            interp = "R" if is_res else "S"
            micro_rows.append(
                {
                    "subject_id": subj_id,
                    "hadm_id": cur_hadm,
                    "micro_specimen_id": cur_spec,
                    "chartdate": index_time.strftime("%Y-%m-%d 00:00:00"),
                    "charttime": index_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "storedate": result_t.strftime("%Y-%m-%d 00:00:00"),
                    "storetime": result_t.strftime("%Y-%m-%d %H:%M:%S"),
                    "spec_itemid": "70062",
                    "spec_type_desc": "BRONCHOALVEOLAR LAVAGE" if in_icu else "SPUTUM",
                    "test_itemid": "90039",
                    "test_name": "RESPIRATORY CULTURE",
                    "org_itemid": "80026",
                    "org_name": "PSEUDOMONAS AERUGINOSA",
                    "ab_itemid": "90017",
                    "ab_name": ab,
                    "dilution_text": "<=1" if not is_res else ">=16",
                    "dilution_comparison": "<=" if not is_res else ">=",
                    "dilution_value": "1" if not is_res else "16",
                    "interpretation": interp,
                }
            )

    def _write_gz(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
        with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    _write_gz(hosp_dir / "patients.csv.gz", ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"], patients_rows)
    _write_gz(hosp_dir / "admissions.csv.gz", ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type", "admission_location", "discharge_location", "insurance", "language", "marital_status", "race", "hospital_expire_flag"], adm_rows)
    _write_gz(icu_dir / "icustays.csv.gz", ["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime"], icu_rows)
    _write_gz(hosp_dir / "diagnoses_icd.csv.gz", ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"], diag_rows)
    _write_gz(hosp_dir / "prescriptions.csv.gz", ["subject_id", "hadm_id", "starttime", "stoptime", "drug", "ndc", "prod_strength", "dose_val_rx", "dose_unit_rx", "route"], rx_rows)
    _write_gz(hosp_dir / "d_labitems.csv.gz", ["itemid", "label", "fluid", "category"], d_labitems_rows)
    _write_gz(hosp_dir / "labevents.csv.gz", ["subject_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper", "flag"], lab_rows)
    _write_gz(hosp_dir / "microbiologyevents.csv.gz", ["subject_id", "hadm_id", "micro_specimen_id", "chartdate", "charttime", "storedate", "storetime", "spec_itemid", "spec_type_desc", "test_itemid", "test_name", "org_itemid", "org_name", "ab_itemid", "ab_name", "dilution_text", "dilution_comparison", "dilution_value", "interpretation"], micro_rows)
    return root_path


def _extract_tabular_xy(
    sample_ds: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the tabular design matrix, labels and patient ids of a split."""
    xs, ys, pids = [], [], []
    for sample in sample_ds:
        x = sample["tabular"]
        y = sample["susceptible"]
        xs.append(x.detach().cpu().numpy().ravel() if torch.is_tensor(x) else np.asarray(x, dtype=float).ravel())
        ys.append(float(y.item() if torch.is_tensor(y) else y))
        pids.append(str(sample["patient_id"]))
    return (
        np.asarray(xs, dtype=float),
        np.asarray(ys, dtype=float),
        np.asarray(pids, dtype=object),
    )


def _score_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: Sequence[Any] | None = None,
    alert_rates: Sequence[float] = DEFAULT_ALERT_RATES,
    n_bootstrap: int = 200,
    seed: int = 42,
    min_count: int = MIN_CELL,
) -> dict[str, Any]:
    """Score one seed's test predictions.

    When ``patient_ids`` is given, the 95% CIs come from a patient-level
    (cluster) bootstrap: whole patients are resampled with all their cultures,
    matching the patient-level train/val/test split. Without it the CIs are
    sample-level and optimistic when patients contribute several cultures;
    ``ci_resampling`` in the output records which one was used.

    Examples:
        >>> import numpy as np
        >>> y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        >>> p = np.array([0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.1])
        >>> out = _score_predictions(y, p, patient_ids=[1, 1, 2, 2, 3, 3, 4, 4], min_count=0)
        >>> out["ci_resampling"], out["n_test"], out["n_test_patients"]
        ('patient', 8, 4)
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.clip(np.asarray(y_prob, dtype=float).ravel(), 1e-7, 1.0 - 1e-7)
    groups = None
    if patient_ids is not None:
        groups = np.asarray([str(p) for p in patient_ids], dtype=object)
        if groups.shape[0] != y_true.shape[0]:
            msg = (
                f"patient_ids has {groups.shape[0]} entries but there are "
                f"{y_true.shape[0]} predictions"
            )
            raise ValueError(msg)
    base = binary_metrics_fn(y_true, y_prob, metrics=["roc_auc", "pr_auc", "f1"])
    ece = float(ece_confidence_binary(y_prob, y_true))
    # Count distinct patients in each class, not cultures from the same patient.
    ids = groups if groups is not None else np.arange(len(y_true))
    enough = all(len(set(ids[y_true == label])) >= min_count for label in (0, 1))
    # Alerts target non-susceptibility, the opposite of the classifier label.
    alerts = {}
    if enough:
        alerts = alert_rate_metrics(
            1.0 - y_true, 1.0 - y_prob, rates=alert_rates, min_count=min_count, groups=groups
        )

    ci_roc = bootstrap_ci(
        y_true,
        y_prob,
        "roc_auc",
        groups=groups,
        n_boot=n_bootstrap,
        seed=seed,
    )
    ci_pr = bootstrap_ci(
        y_true,
        y_prob,
        "pr_auc",
        groups=groups,
        n_boot=n_bootstrap,
        seed=seed,
    )
    return {
        "roc_auc": float(base["roc_auc"]),
        "roc_auc_ci95": [float(ci_roc["lower"]), float(ci_roc["upper"])],
        "pr_auc": float(base["pr_auc"]),
        "pr_auc_ci95": [float(ci_pr["lower"]), float(ci_pr["upper"])],
        "ci_resampling": "patient" if groups is not None else "sample",
        "f1": float(base["f1"]),
        "ece": ece,
        "prevalence_susceptible": float(np.mean(y_true)) if enough else None,
        "n_test": len(y_true) if enough else None,
        "n_test_patients": len(set(ids)) if enough else None,
        "resistance_alert_metrics": alerts,
    }


def _aggregate_seed_runs(seed_runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for metric in ("roc_auc", "pr_auc", "f1", "ece", "prevalence_susceptible"):
        vals = [
            r[metric] for r in seed_runs
            if r[metric] is not None and math.isfinite(r[metric])
        ]
        if metric == "prevalence_susceptible" and len(vals) != len(seed_runs):
            continue
        if vals:
            out[metric] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals)), 6),
            }
    # Aggregate sensitivity at each alert rate across seeds.
    alert_summary: dict[str, dict[str, dict[str, float]]] = {}
    by_seed = [r["resistance_alert_metrics"] for r in seed_runs]
    for rk in sorted(by_seed[0]):
        if any(rk not in rates or rates[rk].get("suppressed") for rates in by_seed):
            continue
        alert_summary[rk] = {}
        for sub in ("sensitivity", "ppv"):
            vals = [rates[rk][sub] for rates in by_seed if math.isfinite(rates[rk][sub])]
            if vals:
                alert_summary[rk][sub] = {
                    "mean": round(float(np.mean(vals)), 6),
                    "std": round(float(np.std(vals)), 6),
                }
    out["resistance_alert_metrics"] = alert_summary
    return out


def _json_scores(value: Any) -> Any:
    """Keep undefined scores and unbounded intervals out of JSON numeric fields."""
    if isinstance(value, dict):
        return {k: _json_scores(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_scores(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _report_fields(
    runs: Sequence[dict[str, Any]], dataset_label: str, commit: str
) -> dict[str, Any]:
    """Plain ModelBenchmark scores for the RQ7 reader, not resistance alerts."""
    scores = {
        str(run["seed"]): {
            "roc_auc": run["roc_auc"],
            "pr_auc": run["pr_auc"],
            "f1": run["f1"],
            "ECE": run["ece"],
        }
        for run in runs
    }
    seeds = {seed: {"metrics": _json_scores(row)} for seed, row in scores.items()}
    synthetic = dataset_label == "mimic4_synthetic"
    return {
        "version": f"synthetic-{commit}" if synthetic else commit,
        "metrics": summarize(list(scores.values())),
        "metadata": {"seeds": seeds},
    }


def run_antibiotic_susceptibility_benchmark(
    dataset_root: Path | str,
    output_dir: Path | str,
    antibiotics: Sequence[str] = DEFAULT_SYNTHETIC_ANTIBIOTICS,
    models: Sequence[str] = ("LogisticRegression", "MLP", "RNN", "Transformer"),
    seeds: Sequence[int] = RQ7_SEEDS,
    epochs: int = 8,
    batch_size: int = 32,
    *,
    dataset_label: str,
    command: str = "",
) -> dict[str, Any]:
    """Run per-antibiotic susceptibility benchmark and write aggregate result.json files.

    Unlike the standard ModelBenchmark training path, which returns scalar
    Trainer.evaluate metrics, this protocol needs aligned test predictions
    and patient IDs for cluster CIs and resistance alerts. It also compares
    a scikit-learn pipeline with Trainer models using different input views.
    Only aggregate metrics are written to disk. Only the synthetic fixture
    (``dataset_label="mimic4_synthetic"``) disables small-cell suppression.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:  # doctest: +SKIP
        ...     root = generate_synthetic_mimic4_microbiology(f"{tmp}/data", n_patients=30, antibiotics=("CEFEPIME",))
        ...     res = run_antibiotic_susceptibility_benchmark(root, f"{tmp}/out", antibiotics=("CEFEPIME",), models=("LogisticRegression",), seeds=(42,), dataset_label="mimic4_synthetic")
        ...     "CEFEPIME" in res["antibiotics"]
        True
    """
    if len(seeds) == 0 or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    output_root = Path(output_dir)
    dataset = MIMIC4EHRDataset(
        root=str(dataset_root),
        tables=["microbiologyevents", "prescriptions", "diagnoses_icd", "labevents"],
    )

    commit_sha = _git_sha()
    summary: dict[str, Any] = {
        "dataset": dataset_label,
        "commit": commit_sha,
        "command": command,
        "seeds": list(seeds),
        "antibiotics": {},
    }

    for ab in antibiotics:
        ab_slug = ab.lower().replace("/", "_").replace(" ", "_")
        summary["antibiotics"][ab] = {}

        for model_name in models:
            view = "tabular" if model_name == "LogisticRegression" else "all"
            task = AntibioticSusceptibilityMIMIC4(antibiotic=ab, view=view)
            samples = dataset.set_task(task)
            if len(samples) < MIN_SAMPLES_PER_ANTIBIOTIC:
                logger.warning(
                    "Skipping %s / %s: only %d samples (< %d required).",
                    ab,
                    model_name,
                    len(samples),
                    MIN_SAMPLES_PER_ANTIBIOTIC,
                )
                summary["antibiotics"][ab][model_name] = {
                    "skipped": True,
                    "n_samples": len(samples),
                }
                continue

            seed_results: list[dict[str, Any]] = []
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                train_ds, val_ds, test_ds = split_by_patient(
                    samples, [0.7, 0.15, 0.15], seed=seed
                )

                if model_name == "LogisticRegression":
                    x_tr, y_tr, _ = _extract_tabular_xy(train_ds)
                    x_te, y_te, test_pids = _extract_tabular_xy(test_ds)
                    clf = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=500, random_state=seed),
                    )
                    clf.fit(x_tr, y_tr)
                    y_prob = clf.predict_proba(x_te)[:, 1]
                    y_true = y_te
                else:
                    train_loader = get_dataloader(train_ds, batch_size=batch_size, shuffle=True)
                    val_loader = get_dataloader(val_ds, batch_size=batch_size, shuffle=False)
                    test_loader = get_dataloader(test_ds, batch_size=batch_size, shuffle=False)

                    if model_name == "MLP":
                        model = MLP(dataset=samples, embedding_dim=32, hidden_dim=32)
                    elif model_name == "RNN":
                        model = RNN(dataset=samples, embedding_dim=32, hidden_dim=32)
                    elif model_name == "Transformer":
                        model = Transformer(dataset=samples, embedding_dim=32, num_layers=1)
                    else:
                        raise ValueError(f"Unsupported model: {model_name!r}")

                    trainer = Trainer(model=model, device="cpu", enable_logging=False)
                    trainer.train(
                        train_dataloader=train_loader,
                        val_dataloader=val_loader,
                        epochs=epochs,
                        monitor="roc_auc",
                        optimizer_params={"lr": 1e-3},
                    )
                    y_true, y_prob, _, test_pids = trainer.inference(
                        test_loader, return_patient_ids=True
                    )

                seed_results.append(
                    {
                        "seed": int(seed),
                        **_score_predictions(
                            y_true, y_prob, patient_ids=test_pids, seed=seed,
                            min_count=0 if dataset_label == "mimic4_synthetic" else MIN_CELL,
                        ),
                    }
                )

            agg = _aggregate_seed_runs(seed_results)
            payload = {
                "bounty": "BTY-122",
                "rq": "RQ7",
                "dataset": dataset_label,
                "task": task.task_name,
                "antibiotic": ab,
                "model": model_name,
                "view": view,
                "commit": commit_sha,
                "command": command,
                "seeds": list(seeds),
                "summary": agg,
                "per_seed": _json_scores(seed_results),
                **_report_fields(seed_results, dataset_label, commit_sha),
            }
            out_file = (
                output_root
                / dataset_label
                / f"antibiotic_susceptibility_{ab_slug}"
                / model_name
                / "result.json"
            )
            _write_json(out_file, payload)
            summary["antibiotics"][ab][model_name] = agg

    return summary
