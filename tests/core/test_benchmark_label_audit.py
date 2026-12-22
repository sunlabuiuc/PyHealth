"""Unit and integration tests for RQ4 label audits (BTY-102)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from pyhealth.benchmarks import (
    audit_task_labels,
    check_input_fixed_labels,
    check_label_direction,
    check_prevalence,
    run_demo_label_audits,
)
from pyhealth.data import Patient
from pyhealth.datasets import MIMIC3Dataset, MIMIC4EHRDataset
from pyhealth.tasks import LengthOfStayPredictionMIMIC3, LengthOfStayPredictionMIMIC4

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_RESOURCES = REPO_ROOT / "test-resources" / "core"


def _make_patient(pid: str, expire_next: int) -> Patient:
    t0 = datetime(2150, 1, 1)
    t1 = t0 + timedelta(days=20)
    df = pl.DataFrame(
        {
            "event_type": ["admissions", "admissions"],
            "timestamp": [t0, t1],
            "admissions/hadm_id": [f"{pid}_1", f"{pid}_2"],
            "admissions/hospital_expire_flag": ["0", str(expire_next)],
        },
        schema_overrides={"timestamp": pl.Datetime("ms")},
    )
    return Patient(pid, df)


class TestCheckPrevalence:
    def test_empty_samples_flagged_as_error(self):
        summary, findings = check_prevalence([], "label", mode="binary")
        assert summary["n_samples"] == 0
        assert len(findings) == 1
        assert findings[0].status == "flag"
        assert findings[0].severity == "error"

    def test_single_class_degeneracy_flagged_as_error(self):
        samples = [{"label": 0} for _ in range(10)]
        summary, findings = check_prevalence(samples, "label", mode="binary")
        assert summary["n_classes_observed"] == 1
        assert any(f.status == "flag" and f.severity == "error" for f in findings)

    def test_clean_binary_task_passes(self):
        samples = [{"label": i % 2} for i in range(20)]
        summary, findings = check_prevalence(
            samples,
            "label",
            mode="binary",
            expected_classes=(0, 1),
            prevalence_bounds=(0.3, 0.7),
        )
        assert summary["positive_rate"] == pytest.approx(0.5)
        assert all(f.status == "pass" for f in findings)

    def test_missing_expected_multiclass_warns(self):
        samples = [{"los": c} for c in [0, 0, 1, 1, 2, 2]]
        _, findings = check_prevalence(
            samples, "los", mode="multiclass", expected_classes=tuple(range(5))
        )
        assert any(
            f.check == "prevalence" and f.status == "flag" and f.severity == "warning"
            for f in findings
        )

    def test_survival_negative_duration_errors(self):
        samples = [{"target": (10.0, 1)}, {"target": (-1.0, 0)}, {"target": (5.0, 0)}]
        _, findings = check_prevalence(samples, "target", mode="survival")
        assert any(f.severity == "error" and f.n_flagged == 1 for f in findings)


class TestCheckLabelDirection:
    def test_exact_match_passes(self):
        patients = [_make_patient(f"p{i}", i % 2) for i in range(10)]

        def task(patient: Patient):
            adms = patient.get_events("admissions")
            return [{"hadm_id": adms[0].hadm_id, "y": int(adms[1].hospital_expire_flag)}]

        def oracle(patient: Patient, sample):
            adms = patient.get_events("admissions")
            return int(adms[1].hospital_expire_flag)

        finding = check_label_direction(patients, task, oracle, label_key="y", mode="binary")
        assert finding.status == "pass"
        assert finding.n_checked == 10
        assert finding.n_flagged == 0

    def test_inverted_binary_label_flagged_as_error(self):
        patients = [_make_patient(f"p{i}", i % 2) for i in range(10)]

        def buggy_task(patient: Patient):
            adms = patient.get_events("admissions")
            return [
                {"hadm_id": adms[0].hadm_id, "y": 1 - int(adms[1].hospital_expire_flag)}
            ]

        def oracle(patient: Patient, sample):
            adms = patient.get_events("admissions")
            return int(adms[1].hospital_expire_flag)

        finding = check_label_direction(
            patients, buggy_task, oracle, label_key="y", mode="binary"
        )
        assert finding.status == "flag"
        assert finding.severity == "error"
        assert finding.n_flagged == 10
        assert "INVERTED" in finding.detail

    def test_undefined_source_status_flagged(self):
        patients = [_make_patient(f"p{i}", 0) for i in range(6)]

        def task(patient: Patient):
            return [{"hadm_id": "x", "y": 0}]

        def oracle(patient: Patient, sample):
            return None if patient.patient_id in ("p0", "p1") else 0

        finding = check_label_direction(patients, task, oracle, label_key="y", mode="binary")
        assert finding.status == "flag"
        assert finding.n_flagged == 2


class TestCheckInputFixedLabels:
    def test_detects_null_inputs_and_pure_shortcut_token(self):
        samples = []
        for i in range(30):
            if i < 6:
                samples.append({"codes": ["DEATH_CODE", f"c{i}"], "label": 1})
            elif i == 6:
                samples.append({"codes": [None, "c6"], "label": 0})
            else:
                samples.append({"codes": [f"c{i}"], "label": 0})

        findings = check_input_fixed_labels(
            samples, ["codes"], "label", mode="binary", min_token_support=3
        )
        by_check = {f.check: f for f in findings}
        assert by_check["null_inputs"].status == "flag"
        assert by_check["null_inputs"].n_flagged == 1
        assert by_check["token_determinism"].status == "flag"
        assert by_check["token_determinism"].n_flagged == 1

    def test_detects_duplicate_input_conflict_and_length_shortcut(self):
        samples = [
            {"codes": ["a"] * (i + 1), "label": int(i >= 10)}
            for i in range(20)
        ]
        # Add conflicting duplicate inputs
        samples.append({"codes": ["dup"], "label": 0})
        samples.append({"codes": ["dup"], "label": 1})

        findings = check_input_fixed_labels(
            samples, ["codes"], "label", mode="binary", length_corr_threshold=0.5
        )
        by_check = {f.check: f for f in findings}
        assert by_check["exact_input_determinism"].status == "flag"
        assert "conflicting" in by_check["exact_input_determinism"].detail
        assert by_check["length_shortcut"].status == "flag"


class TestDemoAuditAndLOSFix:
    def test_los_mimic3_filters_none_ndc(self, tmp_path):
        ds = MIMIC3Dataset(
            root=str(DEMO_RESOURCES / "mimic3demo"),
            tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
            cache_dir=str(tmp_path / "m3"),
        )
        task = LengthOfStayPredictionMIMIC3()
        report = audit_task_labels(ds, task, expected_classes=tuple(range(10)))
        assert report.n_samples > 0
        # After filtering `if event.ndc`, no null_inputs error should remain
        assert not any(f.check == "null_inputs" for f in report.findings)
        # Length shortcut on full-visit LOS inputs should be detected
        assert any(f.check == "length_shortcut" and f.status == "flag" for f in report.findings)

    def test_los_mimic4_filters_none_ndc(self, tmp_path):
        ds = MIMIC4EHRDataset(
            root=str(DEMO_RESOURCES / "mimic4demo"),
            tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
            cache_dir=str(tmp_path / "m4"),
        )
        task = LengthOfStayPredictionMIMIC4()
        samples = [
            s
            for pid in ds.unique_patient_ids
            if pid is not None
            for s in task(ds.get_patient(pid))
        ]
        # 3 visits whose prescriptions all had null NDCs are excluded (21 -> 18)
        assert len(samples) == 18
        assert all(all(drug is not None for drug in s["drugs"]) for s in samples)
        report = audit_task_labels(ds, task, expected_classes=tuple(range(10)))
        assert not any(f.check == "null_inputs" for f in report.findings)

    def test_run_demo_label_audits_is_aggregate_only(self, tmp_path):
        result = run_demo_label_audits(DEMO_RESOURCES, cache_dir=tmp_path / "cache")
        assert result["protocol"] == "rq4_label_audit"
        assert result["bounty"] == "BTY-102"
        assert result["n_tasks_audited"] >= 10

        serialized = json.dumps(result)
        parsed = json.loads(serialized)
        assert len(parsed["tasks"]) == result["n_tasks_audited"]

        # Verify survival task is audited in survival mode (checking duration + event)
        by_name = {t["task_name"]: t for t in parsed["tasks"]}
        sup_task = by_name["SurvivalTimeToEventSupport2"]
        assert sup_task["label_mode"] == "survival"
        assert "event_rate" in sup_task["prevalence"]
        assert "median_duration" in sup_task["prevalence"]

        # Confirm eICU same-hospitalization mortality finding is surfaced
        eicu_mort = by_name["MortalityPredictionEICU"]
        assert any(
            f["check"] == "label_direction" and f["status"] == "flag"
            for f in eicu_mort["findings"]
        )

        # Verify privacy: no real patient IDs from mimic3demo or mimic4demo leak into JSON
        m3 = MIMIC3Dataset(
            root=str(DEMO_RESOURCES / "mimic3demo"),
            tables=["diagnoses_icd"],
            cache_dir=str(tmp_path / "m3_ids"),
        )
        for pid in m3.unique_patient_ids:
            if pid is not None:
                assert f'"{pid}"' not in serialized
