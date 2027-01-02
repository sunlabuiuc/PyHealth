"""Unit and integration tests for BTY-114 (RQ6 MIMIC-IV ward deterioration & NEWS2/MEWS)."""

from __future__ import annotations

import csv
import gzip
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from examples.clinical_scores.ward_deterioration_benchmark import (
    build_synthetic_mimic4_ward_cohort,
)
from pyhealth.benchmarks import (
    MEWSScoreModel,
    NEWS2ScoreModel,
    WardDeteriorationBenchmark,
    compare_deterioration_models,
    compute_mews_score,
    compute_news2_score,
    cutoff_operating_metrics,
)
from pyhealth.datasets import MIMIC4Dataset, MIMIC4EHRDataset, PatientSplit
from pyhealth.tasks import WardDeteriorationMIMIC4
from pyhealth.tasks.ward_deterioration_mimic4 import (
    ALL_DETERIORATION_FEATURES,
    SCORE_INPUT_FEATURES,
    _gcs_to_avpu,
    _temperature_to_celsius,
    age_group_bucket,
    is_general_ward_careunit,
    is_icu_careunit,
)


def _write_csv_gz(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestNEWS2Score:
    """Verify exact Royal College of Physicians (2017) NEWS2 scoring rules."""

    def test_normal_patient_scores_zero(self):
        res = compute_news2_score(
            {
                "respiratory_rate": 16,
                "spo2": 98,
                "supplemental_o2": 0,
                "sbp": 122,
                "heart_rate": 72,
                "temperature_c": 37.0,
                "avpu_level": 0,
            }
        )
        assert res["score"] == 0
        assert res["normalized_score"] == 0.0
        assert res["has_red_score"] is False
        assert res["risk_category"] == "low"
        assert res["scale_used"] == 1
        assert res["n_observed"] == 7

    def test_published_worked_example_high_risk(self):
        # RR 22 (+2), SpO2 93 (+2), O2 (+2), SBP 98 (+2), HR 115 (+2), Temp 38.4 (+1), Alert (0) = 11
        res = compute_news2_score(
            {
                "respiratory_rate": 22,
                "spo2": 93,
                "supplemental_o2": 1,
                "sbp": 98,
                "heart_rate": 115,
                "temperature_c": 38.4,
                "avpu_level": "A",
            }
        )
        assert res["score"] == 11
        assert res["components"] == {
            "respiratory_rate": 2,
            "spo2": 2,
            "supplemental_o2": 2,
            "sbp": 2,
            "heart_rate": 2,
            "consciousness": 0,
            "temperature_c": 1,
        }
        assert res["risk_category"] == "high"
        assert res["has_red_score"] is False

    def test_single_parameter_red_score_low_medium(self):
        # Only new confusion (+3) -> score 3, low_medium due to single-parameter 3
        res = compute_news2_score(
            {
                "respiratory_rate": 16,
                "spo2": 97,
                "supplemental_o2": 0,
                "sbp": 120,
                "heart_rate": 75,
                "temperature_c": 36.8,
                "avpu_level": "C",
            }
        )
        assert res["score"] == 3
        assert res["has_red_score"] is True
        assert res["risk_category"] == "low_medium"

    def test_medium_risk_cutoff_five(self):
        # RR 25 (+3) + O2 (+2) = 5 -> medium
        res = compute_news2_score(
            {
                "respiratory_rate": 25,
                "spo2": 96,
                "supplemental_o2": True,
                "sbp": 130,
                "heart_rate": 80,
                "temperature_c": 37.2,
                "avpu_level": 0,
            }
        )
        assert res["score"] == 5
        assert res["risk_category"] == "medium"

    def test_scale2_hypercapnic_respiratory_failure(self):
        # Target 88-92% = 0; >=93% on air = 0; 93-94% on O2 = 1; 95-96% on O2 = 2; >=97% on O2 = 3
        base = {
            "respiratory_rate": 16,
            "sbp": 120,
            "heart_rate": 75,
            "temperature_c": 37.0,
            "avpu_level": 0,
            "hypercapnic_scale2": 1,
        }
        assert compute_news2_score({**base, "spo2": 90, "supplemental_o2": 0})["components"]["spo2"] == 0
        assert compute_news2_score({**base, "spo2": 98, "supplemental_o2": 0})["components"]["spo2"] == 0
        assert compute_news2_score({**base, "spo2": 94, "supplemental_o2": 1})["components"]["spo2"] == 1
        assert compute_news2_score({**base, "spo2": 96, "supplemental_o2": 1})["components"]["spo2"] == 2
        assert compute_news2_score({**base, "spo2": 98, "supplemental_o2": 1})["components"]["spo2"] == 3
        assert compute_news2_score({**base, "spo2": 86, "supplemental_o2": 0})["components"]["spo2"] == 1
        assert compute_news2_score({**base, "spo2": 84, "supplemental_o2": 0})["components"]["spo2"] == 2
        assert compute_news2_score({**base, "spo2": 82, "supplemental_o2": 0})["components"]["spo2"] == 3
        assert compute_news2_score({**base, "spo2": 90, "supplemental_o2": 0})["scale_used"] == 2

    def test_extreme_boundaries_and_missing_values(self):
        # All extreme high/low boundaries
        res = compute_news2_score(
            {
                "respiratory_rate": 8,
                "spo2": 91,
                "supplemental_o2": 1,
                "sbp": 220,
                "heart_rate": 135,
                "temperature_c": 35.0,
                "avpu_level": 4,
            }
        )
        assert res["score"] == 20
        assert res["normalized_score"] == 1.0

        # Low-normal and borderline boundaries
        assert compute_news2_score({"respiratory_rate": 10})["components"]["respiratory_rate"] == 1
        assert compute_news2_score({"spo2": 95})["components"]["spo2"] == 1
        assert compute_news2_score({"sbp": 105})["components"]["sbp"] == 1
        assert compute_news2_score({"sbp": 88})["components"]["sbp"] == 3
        assert compute_news2_score({"heart_rate": 40})["components"]["heart_rate"] == 3
        assert compute_news2_score({"heart_rate": 48})["components"]["heart_rate"] == 1
        assert compute_news2_score({"heart_rate": 95})["components"]["heart_rate"] == 1
        assert compute_news2_score({"temperature_c": 35.5})["components"]["temperature_c"] == 1
        assert compute_news2_score({"temperature_c": 39.5})["components"]["temperature_c"] == 2

        # Missing values default to 0 contribution
        empty = compute_news2_score({})
        assert empty["score"] == 0
        assert empty["n_observed"] == 0


class TestMEWSScore:
    """Verify exact Subbe et al. (QJM 2001) MEWS scoring rules."""

    def test_normal_and_worked_examples(self):
        norm = compute_mews_score(
            {
                "sbp": 120,
                "heart_rate": 75,
                "respiratory_rate": 12,
                "temperature_c": 36.8,
                "avpu_level": 0,
            }
        )
        assert norm["score"] == 0
        assert norm["normalized_score"] == 0.0

        # SBP 78 (+2), HR 118 (+2), RR 24 (+2), Temp 38.7 (+2), Voice (+1) = 9
        crit = compute_mews_score(
            {
                "sbp": 78,
                "heart_rate": 118,
                "respiratory_rate": 24,
                "temperature_c": 38.7,
                "avpu_level": "V",
            }
        )
        assert crit["score"] == 9
        assert crit["components"] == {
            "sbp": 2,
            "heart_rate": 2,
            "respiratory_rate": 2,
            "temperature_c": 2,
            "avpu": 1,
        }

    def test_all_mews_boundaries(self):
        # Maximum possible MEWS = 3 + 3 + 3 + 2 + 3 = 14
        mx = compute_mews_score(
            {
                "sbp": 65,
                "heart_rate": 140,
                "respiratory_rate": 32,
                "temperature_c": 34.5,
                "avpu_level": "U",
            }
        )
        assert mx["score"] == 14
        assert mx["normalized_score"] == 1.0

        assert compute_mews_score({"sbp": 95})["components"]["sbp"] == 1
        assert compute_mews_score({"sbp": 205})["components"]["sbp"] == 2
        assert compute_mews_score({"heart_rate": 38})["components"]["heart_rate"] == 2
        assert compute_mews_score({"heart_rate": 45})["components"]["heart_rate"] == 1
        assert compute_mews_score({"heart_rate": 105})["components"]["heart_rate"] == 1
        assert compute_mews_score({"respiratory_rate": 8})["components"]["respiratory_rate"] == 2
        assert compute_mews_score({"respiratory_rate": 18})["components"]["respiratory_rate"] == 1
        assert compute_mews_score({"avpu_level": "P"})["components"]["avpu"] == 2
        assert compute_mews_score({"avpu_level": "C"})["components"]["avpu"] == 0
        assert compute_mews_score({})["score"] == 0


class TestTaskHelpersAndLeakage:
    """Verify cohort rules, careunit filtering, unit conversions, and zero future leakage."""

    def test_helpers(self):
        assert is_icu_careunit("Medical Intensive Care Unit (MICU)")
        assert is_icu_careunit("Coronary Care Unit (CCU)")
        assert not is_icu_careunit("Medicine")
        assert is_general_ward_careunit("Medicine")
        assert not is_general_ward_careunit("Emergency Department")
        assert not is_general_ward_careunit("PACU")
        assert not is_general_ward_careunit("Surgical Intensive Care Unit (SICU)")
        assert not is_general_ward_careunit("")

        assert abs((_temperature_to_celsius(98.6, "F") or 0.0) - 37.0) < 0.05
        assert abs((_temperature_to_celsius(100.4) or 0.0) - 38.0) < 0.05
        assert _temperature_to_celsius(37.2, "C") == 37.2
        assert _temperature_to_celsius(5.0, "C") is None

        assert _gcs_to_avpu(15) == 0
        assert _gcs_to_avpu(14) == 1
        assert _gcs_to_avpu(10) == 2
        assert _gcs_to_avpu(6) == 3
        assert _gcs_to_avpu(3) == 4
        assert _gcs_to_avpu(2) is None

        assert age_group_bucket(30) == "18-44"
        assert age_group_bucket(55) == "45-64"
        assert age_group_bucket(72) == "65-79"
        assert age_group_bucket(85) == "80+"
        assert age_group_bucket(None) == "unknown"

    def test_o2_device_room_air_exact_matching(self):
        """Ensure devices containing 'ra' (Endotracheal tube, Trach mask) count as supplemental O2."""
        task = WardDeteriorationMIMIC4()
        t0 = datetime(2150, 5, 1, 8, 0, 0)

        class _Ev:
            def __init__(self, ts, itemid, value):
                self.timestamp = ts
                self.itemid = itemid
                self.value = value
                self.valuenum = None
                self.valueuom = ""

        cases = [
            ("Endotracheal tube", 1.0),
            ("Trach mask", 1.0),
            ("Tracheostomy tube", 1.0),
            ("Nasal cannula", 1.0),
            ("Non-rebreather", 1.0),
            ("None", 0.0),
            ("Room air", 0.0),
            ("RA", 0.0),
        ]
        for idx, (label, expected) in enumerate(cases):
            ts = t0 + timedelta(minutes=idx)
            obs = task._collect_observations(
                chartevents=[_Ev(ts, 226732, label)],
                labevents=[],
                ed_vitals=[],
                ed_triage=[],
            )
            assert obs == [(ts, "supplemental_o2", expected)], f"Failed for {label!r}: {obs}"

    def test_task_validation_and_schemas(self):
        with pytest.raises(ValueError, match="feature_set"):
            WardDeteriorationMIMIC4(feature_set="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="horizon_hours"):
            WardDeteriorationMIMIC4(horizon_hours=0)
        with pytest.raises(ValueError, match="sample_every_hours"):
            WardDeteriorationMIMIC4(sample_every_hours=-1)
        with pytest.raises(ValueError, match="lookback_hours"):
            WardDeteriorationMIMIC4(lookback_hours=0)

        t_score = WardDeteriorationMIMIC4(feature_set="score_inputs")
        t_all = WardDeteriorationMIMIC4(feature_set="vitals_labs")
        assert t_score.feature_names == SCORE_INPUT_FEATURES
        assert t_all.feature_names == ALL_DETERIORATION_FEATURES

    def test_zero_future_leakage_and_ed_integration(self, tmp_path: Path):
        """Confirm future measurements after t never leak and ED vitals are captured before ward entry."""
        ehr_root = tmp_path / "ehr"
        ed_root = tmp_path / "ed"
        t0 = datetime(2150, 5, 1, 8, 0, 0)
        t_ward_in = t0 + timedelta(hours=2)
        t_icu_in = t_ward_in + timedelta(hours=30)
        t_disch = t_icu_in + timedelta(hours=24)

        _write_csv_gz(
            ehr_root / "hosp/patients.csv.gz",
            ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"],
            [
                {"subject_id": 1, "gender": "F", "anchor_age": 68, "anchor_year": 2150, "anchor_year_group": "2017 - 2019", "dod": ""},
                # Pediatric patient should be excluded by min_age=18
                {"subject_id": 2, "gender": "M", "anchor_age": 12, "anchor_year": 2150, "anchor_year_group": "2017 - 2019", "dod": ""},
            ],
        )
        _write_csv_gz(
            ehr_root / "hosp/admissions.csv.gz",
            [
                "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
                "admission_type", "admission_location", "discharge_location",
                "insurance", "language", "marital_status", "race", "hospital_expire_flag",
            ],
            [
                {
                    "subject_id": 1, "hadm_id": 101,
                    "admittime": t_ward_in.strftime("%Y-%m-%d %H:%M:%S"),
                    "dischtime": t_disch.strftime("%Y-%m-%d %H:%M:%S"),
                    "deathtime": "", "admission_type": "EW EMER.", "admission_location": "EMERGENCY ROOM",
                    "discharge_location": "HOME", "insurance": "Medicare", "language": "ENGLISH",
                    "marital_status": "MARRIED", "race": "WHITE", "hospital_expire_flag": 0,
                },
                {
                    "subject_id": 2, "hadm_id": 102,
                    "admittime": t_ward_in.strftime("%Y-%m-%d %H:%M:%S"),
                    "dischtime": t_disch.strftime("%Y-%m-%d %H:%M:%S"),
                    "deathtime": "", "admission_type": "EW EMER.", "admission_location": "EMERGENCY ROOM",
                    "discharge_location": "HOME", "insurance": "Other", "language": "ENGLISH",
                    "marital_status": "SINGLE", "race": "WHITE", "hospital_expire_flag": 0,
                },
            ],
        )
        _write_csv_gz(
            ehr_root / "hosp/transfers.csv.gz",
            ["subject_id", "hadm_id", "transfer_id", "eventtype", "careunit", "intime", "outtime"],
            [
                {"subject_id": 1, "hadm_id": 101, "transfer_id": 1, "eventtype": "ED", "careunit": "Emergency Department", "intime": t0.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_ward_in.strftime("%Y-%m-%d %H:%M:%S")},
                {"subject_id": 1, "hadm_id": 101, "transfer_id": 2, "eventtype": "admit", "careunit": "Medicine", "intime": t_ward_in.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_icu_in.strftime("%Y-%m-%d %H:%M:%S")},
                {"subject_id": 1, "hadm_id": 101, "transfer_id": 3, "eventtype": "transfer", "careunit": "Medical Intensive Care Unit (MICU)", "intime": t_icu_in.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_disch.strftime("%Y-%m-%d %H:%M:%S")},
                {"subject_id": 2, "hadm_id": 102, "transfer_id": 4, "eventtype": "admit", "careunit": "Medicine", "intime": t_ward_in.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_disch.strftime("%Y-%m-%d %H:%M:%S")},
            ],
        )
        _write_csv_gz(
            ehr_root / "icu/icustays.csv.gz",
            ["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime"],
            [
                {"subject_id": 1, "hadm_id": 101, "stay_id": 501, "first_careunit": "MICU", "last_careunit": "MICU", "intime": t_icu_in.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_disch.strftime("%Y-%m-%d %H:%M:%S")},
            ],
        )
        # Put a normal HR=74 in ED, and an alarming HR=145 + lactate=8.0 strictly AFTER t_ward_in + 1s
        t_after = t_ward_in + timedelta(seconds=1)
        _write_csv_gz(
            ehr_root / "icu/chartevents.csv.gz",
            ["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "value", "valuenum", "valueuom"],
            [
                {"subject_id": 1, "hadm_id": 101, "stay_id": "", "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "itemid": 220045, "value": "145", "valuenum": 145, "valueuom": "bpm"},
                {"subject_id": 1, "hadm_id": 101, "stay_id": "", "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "itemid": 226732, "value": "Nasal cannula", "valuenum": "", "valueuom": ""},
                {"subject_id": 1, "hadm_id": 101, "stay_id": "", "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "itemid": 220739, "value": "3", "valuenum": 3, "valueuom": ""},
                {"subject_id": 1, "hadm_id": 101, "stay_id": "", "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "itemid": 223900, "value": "4", "valuenum": 4, "valueuom": ""},
                {"subject_id": 1, "hadm_id": 101, "stay_id": "", "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "itemid": 223901, "value": "6", "valuenum": 6, "valueuom": ""},
            ],
        )
        _write_csv_gz(
            ehr_root / "hosp/d_labitems.csv.gz",
            ["itemid", "label", "fluid", "category"],
            [
                {"itemid": 50813, "label": "Lactate", "fluid": "Blood", "category": "Blood Gas"},
                {"itemid": 50818, "label": "pCO2", "fluid": "Blood", "category": "Blood Gas"},
                {"itemid": 50820, "label": "pH", "fluid": "Blood", "category": "Blood Gas"},
            ],
        )
        _write_csv_gz(
            ehr_root / "hosp/labevents.csv.gz",
            ["subject_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper", "flag"],
            [
                {"subject_id": 1, "hadm_id": 101, "itemid": 50813, "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "storetime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "value": "8.0", "valuenum": 8.0, "valueuom": "mmol/L", "ref_range_lower": "", "ref_range_upper": "", "flag": ""},
                {"subject_id": 1, "hadm_id": 101, "itemid": 50818, "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "storetime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "value": "55.0", "valuenum": 55.0, "valueuom": "mmHg", "ref_range_lower": "", "ref_range_upper": "", "flag": ""},
                {"subject_id": 1, "hadm_id": 101, "itemid": 50820, "charttime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "storetime": t_after.strftime("%Y-%m-%d %H:%M:%S"), "value": "7.38", "valuenum": 7.38, "valueuom": "", "ref_range_lower": "", "ref_range_upper": "", "flag": ""},
            ],
        )
        # ED vitals recorded 1h before ward admission (in Fahrenheit!)
        _write_csv_gz(
            ed_root / "ed/edstays.csv.gz",
            ["subject_id", "hadm_id", "stay_id", "intime", "outtime", "gender", "race", "arrival_transport", "disposition"],
            [
                {"subject_id": 1, "hadm_id": 101, "stay_id": 9001, "intime": t0.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_ward_in.strftime("%Y-%m-%d %H:%M:%S"), "gender": "F", "race": "WHITE", "arrival_transport": "AMBULANCE", "disposition": "ADMITTED"},
            ],
        )
        _write_csv_gz(
            ed_root / "ed/vitalsign.csv.gz",
            ["subject_id", "stay_id", "charttime", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "rhythm", "pain"],
            [
                {"subject_id": 1, "stay_id": 9001, "charttime": (t0 + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"), "temperature": 98.6, "heartrate": 74, "resprate": 16, "o2sat": 97, "sbp": 122, "dbp": 76, "rhythm": "SR", "pain": 0},
            ],
        )

        dataset = MIMIC4Dataset(
            ehr_root=str(ehr_root),
            ed_root=str(ed_root),
            ehr_tables=["transfers", "labevents", "chartevents"],
            ed_tables=["vitalsign"],
        )
        task = WardDeteriorationMIMIC4(
            feature_set="vitals_labs",
            horizon_hours=24.0,
            sample_every_hours=12.0,
            min_ward_hours=0.0,
            lookback_hours=24.0,
        )
        sd = dataset.set_task(task)
        # Only adult patient 1 included; prediction times at +0h, +12h, +24h (ICU at +30h)
        assert len(sd) == 3
        assert all(s["patient_id"] == "1" for s in sd)

        # Sample at +0h (30h before ICU -> label 0): MUST see ED HR=74, NOT future HR=145 or lactate=8.0
        s0 = sd[0]
        assert int(s0["deterioration_24h"].item()) == 0
        assert s0["raw_items"]["heart_rate"] == 74.0
        assert abs(s0["raw_items"]["temperature_c"] - 37.0) < 0.05
        assert "lactate" not in s0["raw_items"]
        assert s0["raw_items"]["supplemental_o2"] == 0.0

        # Sample at +12h (18h before ICU -> label 1): now sees HR=145, lactate=8.0, O2=1, GCS=13->AVPU=1, hypercapnic Scale 2
        s1 = sd[1]
        assert int(s1["deterioration_24h"].item()) == 1
        assert s1["raw_items"]["heart_rate"] == 145.0
        assert s1["raw_items"]["lactate"] == 8.0
        assert s1["raw_items"]["supplemental_o2"] == 1.0
        assert s1["raw_items"]["avpu_level"] == 1.0
        assert s1["raw_items"]["hypercapnic_scale2"] == 1.0

        # Disabling infer_hypercapnic_scale2 keeps NEWS2 strictly on Scale 1
        task_scale1 = WardDeteriorationMIMIC4(
            feature_set="vitals_labs",
            horizon_hours=24.0,
            sample_every_hours=12.0,
            min_ward_hours=0.0,
            lookback_hours=24.0,
            infer_hypercapnic_scale2=False,
        )
        sd_scale1 = dataset.set_task(task_scale1)
        assert sd_scale1[1]["raw_items"]["hypercapnic_scale2"] == 0.0


class TestWardDeteriorationBenchmark:
    """End-to-end RQ6 benchmark verification on synthetic MIMIC-IV ward cohorts."""

    @pytest.mark.parametrize("feature_set", ["score_inputs", "vitals_labs"])
    def test_benchmark_end_to_end_and_privacy(self, tmp_path: Path, feature_set: str):
        cohort_dir = build_synthetic_mimic4_ward_cohort(tmp_path / "mimic4", n_patients=80, seed=7)
        dataset = MIMIC4EHRDataset(
            root=str(cohort_dir),
            tables=["transfers", "labevents", "chartevents"],
        )
        out_dir = tmp_path / "out"
        task = WardDeteriorationMIMIC4(feature_set=feature_set, max_samples_per_admission=6)
        bench = WardDeteriorationBenchmark(
            dataset=dataset,
            task=task,
            seeds=(42, 1337),
            epochs=3,
            batch_size=32,
            n_bootstrap=30,
            output_dir=out_dir,
        )
        result = bench.run()

        expected_models = {
            "news2_raw",
            "news2_calibrated",
            "mews_raw",
            "mews_calibrated",
            "logistic_regression",
            "hist_gbm",
            "mlp",
        }
        assert set(result.metrics.keys()) == expected_models
        for mname, mvals in result.metrics.items():
            assert 0.5 < mvals["roc_auc"] <= 1.0, f"{mname} roc_auc={mvals['roc_auc']}"
            assert 0.2 < mvals["pr_auc"] <= 1.0, f"{mname} pr_auc={mvals['pr_auc']}"

        # Verify published cutoffs, paired bootstrap gains, and zero per-patient IDs in serialized JSON
        details = result.metadata
        assert result.status == "success"
        assert "NEWS2>=5" in details["models"]["news2_raw"]["published_cutoffs"]
        assert "NEWS2>=7" in details["models"]["news2_raw"]["published_cutoffs"]
        assert "MEWS>=5" in details["models"]["mews_raw"]["published_cutoffs"]
        assert "news2_raw" in details["pairwise_vs_clinical_scores"]
        assert "mews_raw" in details["pairwise_vs_clinical_scores"]

        for mname in expected_models:
            rfile = out_dir / "mimic4" / f"ward_deterioration_{feature_set}" / mname / "result.json"
            assert rfile.exists()
            raw_text = rfile.read_text(encoding="utf-8")
            assert "100000" not in raw_text
            assert "patient_id" not in raw_text
            parsed = json.loads(raw_text)
            assert "bootstrap_ci" in parsed
            assert "alert_rate_metrics" in parsed
            assert "net_benefit" in parsed
            assert "calibration_bins" in parsed
            assert "subgroups" in parsed

    def test_cutoff_operating_metrics_and_compare_helper(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([1, 2, 4, 5, 7, 9], dtype=float)
        res = cutoff_operating_metrics(y, s, cutoffs=(5, 7), prefix="NEWS2>=")
        assert res["NEWS2>=5"]["sensitivity"] == 1.0
        assert res["NEWS2>=5"]["specificity"] == 1.0
        assert res["NEWS2>=7"]["sensitivity"] == round(2 / 3, 4)

        cmp_res = compare_deterioration_models(
            y,
            {"news2_raw": s / 20.0, "model_a": np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])},
            patient_ids=["p1", "p2", "p3", "p4", "p5", "p6"],
            reference_models=("news2_raw",),
            n_resamples=20,
            seed=42,
        )
        assert "model_a" in cmp_res["news2_raw"]
        assert not math.isnan(cmp_res["news2_raw"]["model_a"]["delta_roc_auc"])

    def test_score_models_direct_forward(self, tmp_path: Path):
        cohort_dir = build_synthetic_mimic4_ward_cohort(tmp_path / "mimic4_direct", n_patients=30, seed=11)
        dataset = MIMIC4EHRDataset(
            root=str(cohort_dir),
            tables=["transfers", "labevents", "chartevents"],
        )
        train_ds, _, test_ds = dataset.set_task(
            WardDeteriorationMIMIC4(feature_set="score_inputs", max_samples_per_admission=4),
            split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=42),
        )
        for cls in (NEWS2ScoreModel, MEWSScoreModel):
            for cal in (False, True):
                model = cls(dataset=train_ds, calibrate=cal)
                model.fit(train_ds)
                sample = test_ds[0]
                out = model(raw_items=[sample["raw_items"]], deterioration_24h=[sample["deterioration_24h"]])
                assert out["y_prob"].shape == (1, 1)
                assert 0.0 <= float(out["y_prob"].item()) <= 1.0
                assert float(out["loss"].item()) >= 0.0

    def test_cli_demo_smoke(self, tmp_path: Path):
        import os

        repo_root = Path(__file__).resolve().parents[2]
        out_dir = tmp_path / "cli_out"
        cmd = [
            sys.executable,
            str(repo_root / "examples/clinical_scores/ward_deterioration_benchmark.py"),
            "--demo",
            "--seeds",
            "42",
            "--epochs",
            "2",
            "--n-bootstrap",
            "20",
            "--output-dir",
            str(out_dir),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=True)
        assert "news2_raw" in proc.stdout
        assert "mews_raw" in proc.stdout
        assert (out_dir / "mimic4/ward_deterioration_vitals_labs/comparison_summary.json").exists()

    def test_benchmark_evaluate_interface(self, tmp_path: Path):
        from pyhealth.benchmarks import Evaluation

        cohort_dir = build_synthetic_mimic4_ward_cohort(tmp_path / "mimic4_ev", n_patients=40, seed=19)
        dataset = MIMIC4EHRDataset(
            root=str(cohort_dir),
            tables=["transfers", "labevents", "chartevents"],
        )
        bench = WardDeteriorationBenchmark(
            dataset=dataset,
            models={
                "news2_raw": {"model": NEWS2ScoreModel, "model_kwargs": {"calibrate": False}},
                "mews_raw": {"model": MEWSScoreModel, "model_kwargs": {"calibrate": False}},
            },
            seeds=(42,),
            n_bootstrap=20,
        )
        assert bench.name == "ward_deterioration"
        ev = Evaluation({"feature_set": "score_inputs"})
        res_map = bench.evaluate([ev], output_dir=tmp_path / "ev_out")
        assert res_map[ev].status == "success"
        assert "news2_raw" in res_map[ev].metrics

        bad_ev = Evaluation({"feature_set": "nonexistent_feature_set"})
        bad_map = bench.evaluate([bad_ev], output_dir=tmp_path / "ev_out_bad")
        assert bad_map[bad_ev].status == "failed"
        assert "error" in bad_map[bad_ev].metadata

    def test_lab_storetime_and_sample_cap(self, tmp_path: Path):
        root = tmp_path / "mimic4_storetime"
        t0 = datetime(2150, 5, 1, 0, 0, 0)
        t_icu = t0 + timedelta(hours=96)
        t_disch = t_icu + timedelta(hours=12)
        t_icu2 = t0 + timedelta(hours=18)
        t_disch2 = t_icu2 + timedelta(hours=12)

        _write_csv_gz(
            root / "hosp/patients.csv.gz",
            ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"],
            [
                {"subject_id": 1, "gender": "M", "anchor_age": 65, "anchor_year": 2150, "anchor_year_group": "2017 - 2019", "dod": ""},
                {"subject_id": 2, "gender": "F", "anchor_age": 70, "anchor_year": 2150, "anchor_year_group": "2017 - 2019", "dod": ""},
            ],
        )
        _write_csv_gz(
            root / "hosp/admissions.csv.gz",
            [
                "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
                "admission_type", "admission_location", "discharge_location",
                "insurance", "language", "marital_status", "race", "hospital_expire_flag",
            ],
            [
                {
                    "subject_id": 1, "hadm_id": 101,
                    "admittime": t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "dischtime": t_disch.strftime("%Y-%m-%d %H:%M:%S"),
                    "deathtime": "", "admission_type": "EW EMER.", "admission_location": "EMERGENCY ROOM",
                    "discharge_location": "HOME", "insurance": "Medicare", "language": "ENGLISH",
                    "marital_status": "MARRIED", "race": "WHITE", "hospital_expire_flag": 0,
                },
                {
                    "subject_id": 2, "hadm_id": 102,
                    "admittime": t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "dischtime": t_disch2.strftime("%Y-%m-%d %H:%M:%S"),
                    "deathtime": "", "admission_type": "EW EMER.", "admission_location": "EMERGENCY ROOM",
                    "discharge_location": "HOME", "insurance": "Medicare", "language": "ENGLISH",
                    "marital_status": "SINGLE", "race": "WHITE", "hospital_expire_flag": 0,
                },
            ],
        )
        _write_csv_gz(
            root / "hosp/transfers.csv.gz",
            ["subject_id", "hadm_id", "transfer_id", "eventtype", "careunit", "intime", "outtime"],
            [
                {"subject_id": 1, "hadm_id": 101, "transfer_id": 1, "eventtype": "admit", "careunit": "Medicine", "intime": t0.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_icu.strftime("%Y-%m-%d %H:%M:%S")},
                {"subject_id": 1, "hadm_id": 101, "transfer_id": 2, "eventtype": "transfer", "careunit": "Medical Intensive Care Unit (MICU)", "intime": t_icu.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_disch.strftime("%Y-%m-%d %H:%M:%S")},
                {"subject_id": 2, "hadm_id": 102, "transfer_id": 3, "eventtype": "admit", "careunit": "Medicine", "intime": t0.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_icu2.strftime("%Y-%m-%d %H:%M:%S")},
                {"subject_id": 2, "hadm_id": 102, "transfer_id": 4, "eventtype": "transfer", "careunit": "Medical Intensive Care Unit (MICU)", "intime": t_icu2.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_disch2.strftime("%Y-%m-%d %H:%M:%S")},
            ],
        )
        _write_csv_gz(
            root / "icu/icustays.csv.gz",
            ["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime"],
            [
                {"subject_id": 1, "hadm_id": 101, "stay_id": 501, "first_careunit": "MICU", "last_careunit": "MICU", "intime": t_icu.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_disch.strftime("%Y-%m-%d %H:%M:%S")},
                {"subject_id": 2, "hadm_id": 102, "stay_id": 502, "first_careunit": "MICU", "last_careunit": "MICU", "intime": t_icu2.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_disch2.strftime("%Y-%m-%d %H:%M:%S")},
            ],
        )
        chart_rows = [
            {"subject_id": 1, "hadm_id": 101, "stay_id": "", "charttime": (t0 + timedelta(hours=h)).strftime("%Y-%m-%d %H:%M:%S"), "itemid": 220045, "value": "80", "valuenum": 80, "valueuom": "bpm"}
            for h in range(2, 96, 6)
        ] + [
            {"subject_id": 2, "hadm_id": 102, "stay_id": "", "charttime": (t0 + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"), "itemid": 220045, "value": "110", "valuenum": 110, "valueuom": "bpm"},
        ]
        _write_csv_gz(
            root / "icu/chartevents.csv.gz",
            ["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "value", "valuenum", "valueuom"],
            chart_rows,
        )
        _write_csv_gz(
            root / "hosp/d_labitems.csv.gz",
            ["itemid", "label", "fluid", "category"],
            [
                {"itemid": 50813, "label": "Lactate", "fluid": "Blood", "category": "Blood Gas"},
            ],
        )
        # Lab drawn at +5h (charttime <= +6h) but stored/posted at +8h (storetime > +6h) -> must NOT leak at +6h!
        _write_csv_gz(
            root / "hosp/labevents.csv.gz",
            ["subject_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper", "flag"],
            [
                {"subject_id": 1, "hadm_id": 101, "itemid": 50813, "charttime": (t0 + timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"), "storetime": (t0 + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M:%S"), "value": "7.5", "valuenum": 7.5, "valueuom": "mmol/L", "ref_range_lower": "", "ref_range_upper": "", "flag": ""},
            ],
        )

        ds = MIMIC4EHRDataset(root=str(root), tables=["transfers", "labevents", "chartevents"])
        t_uncapped = WardDeteriorationMIMIC4(feature_set="vitals_labs")
        assert t_uncapped.max_samples_per_admission is None
        samples_all = list(ds.set_task(t_uncapped))
        p1_all = [s for s in samples_all if s["patient_id"] == "1"]
        assert len(p1_all) == 15  # +6h, +12h, ..., +90h across 96h stay (not truncated at 12!)
        # At +6h (before storetime +8h), lactate must be missing; at +12h (after +8h), lactate == 7.5
        assert p1_all[0]["raw_items"].get("lactate") is None
        assert p1_all[1]["raw_items"].get("lactate") == 7.5

        t_capped = WardDeteriorationMIMIC4(feature_set="vitals_labs", max_samples_per_admission=3)
        samples_cap = list(ds.set_task(t_capped))
        p1_cap = [s for s in samples_cap if s["patient_id"] == "1"]
        assert len(p1_cap) == 3

    def test_in_hospital_death_label_path(self, tmp_path: Path):
        """Verify in-hospital death without ICU stay labels samples within 24h as 1."""
        root = tmp_path / "mimic4_death"
        t0 = datetime(2150, 6, 1, 0, 0, 0)
        t_death = t0 + timedelta(hours=36)

        _write_csv_gz(
            root / "hosp/patients.csv.gz",
            ["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"],
            [
                {"subject_id": 1, "gender": "M", "anchor_age": 72, "anchor_year": 2150, "anchor_year_group": "2017 - 2019", "dod": t_death.strftime("%Y-%m-%d")},
            ],
        )
        _write_csv_gz(
            root / "hosp/admissions.csv.gz",
            [
                "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
                "admission_type", "admission_location", "discharge_location",
                "insurance", "language", "marital_status", "race", "hospital_expire_flag",
            ],
            [
                {
                    "subject_id": 1, "hadm_id": 201,
                    "admittime": t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "dischtime": t_death.strftime("%Y-%m-%d %H:%M:%S"),
                    "deathtime": t_death.strftime("%Y-%m-%d %H:%M:%S"),
                    "admission_type": "EW EMER.", "admission_location": "EMERGENCY ROOM",
                    "discharge_location": "DIED", "insurance": "Medicare", "language": "ENGLISH",
                    "marital_status": "MARRIED", "race": "WHITE", "hospital_expire_flag": 1,
                },
            ],
        )
        _write_csv_gz(
            root / "hosp/transfers.csv.gz",
            ["subject_id", "hadm_id", "transfer_id", "eventtype", "careunit", "intime", "outtime"],
            [
                {"subject_id": 1, "hadm_id": 201, "transfer_id": 1, "eventtype": "admit", "careunit": "Medicine", "intime": t0.strftime("%Y-%m-%d %H:%M:%S"), "outtime": t_death.strftime("%Y-%m-%d %H:%M:%S")},
            ],
        )
        _write_csv_gz(
            root / "icu/icustays.csv.gz",
            ["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime"],
            [],
        )
        chart_rows = [
            {"subject_id": 1, "hadm_id": 201, "stay_id": "", "charttime": (t0 + timedelta(hours=h)).strftime("%Y-%m-%d %H:%M:%S"), "itemid": 220045, "value": "88", "valuenum": 88, "valueuom": "bpm"}
            for h in (0, 12, 24)
        ]
        _write_csv_gz(
            root / "icu/chartevents.csv.gz",
            ["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "value", "valuenum", "valueuom"],
            chart_rows,
        )
        _write_csv_gz(
            root / "hosp/d_labitems.csv.gz",
            ["itemid", "label", "fluid", "category"],
            [],
        )
        _write_csv_gz(
            root / "hosp/labevents.csv.gz",
            ["subject_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper", "flag"],
            [],
        )

        ds = MIMIC4EHRDataset(root=str(root), tables=["transfers", "labevents", "chartevents"])
        task = WardDeteriorationMIMIC4(
            feature_set="score_inputs",
            horizon_hours=24.0,
            sample_every_hours=12.0,
            min_ward_hours=0.0,
            lookback_hours=24.0,
        )
        samples = list(ds.set_task(task))
        # Prediction times at +0h (36h before death -> 0), +12h (24h -> 1), +24h (12h -> 1)
        assert len(samples) == 3
        labels = [int(s["deterioration_24h"].item()) for s in samples]
        assert labels == [0, 1, 1]
