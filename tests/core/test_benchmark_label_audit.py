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

    def test_regression_non_finite_constant_and_pass(self):
        _, nan_findings = check_prevalence(
            [{"y": 1.0}, {"y": float("nan")}, {"y": 2.0}], "y", mode="regression"
        )
        assert any(f.severity == "error" and f.n_flagged == 1 for f in nan_findings)

        _, const_findings = check_prevalence(
            [{"y": 3.5}, {"y": 3.5}, {"y": 3.5}], "y", mode="regression"
        )
        assert any(f.status == "flag" for f in const_findings)

        summary, ok_findings = check_prevalence(
            [{"y": 1.0}, {"y": 2.0}, {"y": 3.0}], "y", mode="regression"
        )
        assert summary["mean"] == pytest.approx(2.0)
        assert all(f.status == "pass" for f in ok_findings)

    def test_multilabel_single_int_list_and_empty_set(self):
        samples = [{"codes": [42]}, {"codes": [42, 99]}, {"codes": []}]
        summary, findings = check_prevalence(samples, "codes", mode="multilabel")
        assert summary["n_samples"] == 3
        assert summary["n_unique_labels"] == 2
        assert summary["n_empty_label_samples"] == 1
        assert any(f.status == "flag" and f.n_flagged == 1 for f in findings)

        # Single-element integer multilabel list must not be unwrapped in direction check
        patients = [_make_patient("p0", 0)]
        finding = check_label_direction(
            patients,
            lambda p: [{"codes": [7]}],
            lambda p, s: [7],
            label_key="codes",
            mode="multilabel",
        )
        assert finding.status == "pass"
        assert finding.n_flagged == 0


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
        from pyhealth.tasks.length_of_stay_prediction import (
            LengthOfStayRegressionMIMIC3,
        )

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

        # Regression subclass intentionally inherits the same null-NDC filter
        reg_task = LengthOfStayRegressionMIMIC3()
        reg_samples = [
            s
            for pid in ds.unique_patient_ids
            if pid is not None
            for s in reg_task(ds.get_patient(pid))
        ]
        assert len(reg_samples) > 0
        assert all(all(drug is not None for drug in s["drugs"]) for s in reg_samples)
        assert len(reg_samples) <= report.n_samples

    def test_los_mimic4_filters_none_ndc(self, tmp_path):
        from pyhealth.tasks.length_of_stay_prediction import (
            LengthOfStayRegressionMIMIC4,
        )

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

        # Regression subclass intentionally inherits the same null-NDC filter (21 -> 18)
        reg_task = LengthOfStayRegressionMIMIC4()
        reg_samples = [
            s
            for pid in ds.unique_patient_ids
            if pid is not None
            for s in reg_task(ds.get_patient(pid))
        ]
        assert len(reg_samples) == 18
        assert all(all(drug is not None for drug in s["drugs"]) for s in reg_samples)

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

        # Verify top-level summary counts are consistent
        assert result["n_tasks_clean"] + result["n_tasks_flagged"] == result["n_tasks_audited"]

        # Verify privacy: no real patient IDs from mimic3demo, mimic4demo or eicudemo leak into JSON
        from pyhealth.datasets import MIMIC4EHRDataset, eICUDataset

        m3 = MIMIC3Dataset(
            root=str(DEMO_RESOURCES / "mimic3demo"),
            tables=["diagnoses_icd"],
            cache_dir=str(tmp_path / "m3_ids"),
        )
        m4 = MIMIC4EHRDataset(
            root=str(DEMO_RESOURCES / "mimic4demo"),
            tables=["diagnoses_icd"],
            cache_dir=str(tmp_path / "m4_ids"),
        )
        eicu = eICUDataset(
            root=str(DEMO_RESOURCES / "eicudemo"),
            tables=["diagnosis"],
            cache_dir=str(tmp_path / "eicu_ids"),
        )
        checked_ids = 0
        for ds in (m3, m4, eicu):
            for pid in ds.unique_patient_ids:
                if pid is not None and len(str(pid)) >= 4:
                    checked_ids += 1
                    assert f'"{pid}"' not in serialized
        assert checked_ids > 100
        for forbidden_key in ('"patient_id":', '"subject_id":', '"hadm_id":', '"visit_id":'):
            assert forbidden_key not in serialized

    def test_audit_applies_task_pre_filter_and_raises_on_missing_dir(self, tmp_path):
        from pyhealth.tasks.base_task import BaseTask

        class FilteredTask(BaseTask):
            task_name = "FilteredTask"
            input_schema = {"cond": "sequence"}
            output_schema = {"y": "binary"}

            def pre_filter(self, df):
                return df.filter(pl.col("patient_id") != "p_drop")

            def __call__(self, patient: Patient):
                return [{"cond": ["A"], "y": 1 if patient.patient_id == "p_keep_1" else 0}]

        t0 = datetime(2150, 1, 1)
        events = pl.DataFrame(
            {
                "patient_id": ["p_keep_0", "p_keep_1", "p_drop"],
                "event_type": ["admissions", "admissions", "admissions"],
                "timestamp": [t0, t0, t0],
            },
            schema_overrides={"timestamp": pl.Datetime("ms")},
        )

        class DummyDataset:
            dataset_name = "dummy"
            unique_patient_ids = ["p_keep_0", "p_keep_1", "p_drop"]
            global_event_df = events.lazy()

            def get_patient(self, pid):
                return Patient(pid, events.filter(pl.col("patient_id") == pid))

        report = audit_task_labels(DummyDataset(), FilteredTask())
        assert report.n_samples == 2
        assert report.n_patients == 2

        with pytest.raises(FileNotFoundError, match="No bundled demo dataset directories"):
            run_demo_label_audits(tmp_path / "does_not_exist")

    def test_los_tasks_omop_eicu_and_categorize_los_coverage(self):
        from pyhealth.tasks.length_of_stay_prediction import (
            LengthOfStayPredictioneICU,
            LengthOfStayPredictionOMOP,
            categorize_los,
        )

        assert categorize_los(0) == 0
        assert categorize_los(5) == 5
        assert categorize_los(10) == 8
        assert categorize_los(20) == 9

        # Empty-events guard across LOS tasks
        empty_df = pl.DataFrame(
            {"event_type": pl.Series([], dtype=pl.Utf8), "timestamp": pl.Series([], dtype=pl.Datetime("ms"))}
        )
        empty_p = Patient("p_empty", empty_df)
        assert LengthOfStayPredictionMIMIC3()(empty_p) == []
        assert LengthOfStayPredictionMIMIC4()(empty_p) == []
        assert LengthOfStayPredictioneICU()(empty_p) == []
        assert LengthOfStayPredictionOMOP()(empty_p) == []

        # OMOP valid + missing-codes visit
        t0 = datetime(2020, 1, 1)
        omop_df = pl.DataFrame(
            {
                "event_type": [
                    "visit_occurrence",
                    "visit_occurrence",
                    "condition_occurrence",
                    "procedure_occurrence",
                    "drug_exposure",
                ],
                "timestamp": [t0, t0, t0, t0, t0],
                "visit_occurrence/visit_occurrence_id": ["v1", "v2", None, None, None],
                "visit_occurrence/visit_start_datetime": [
                    "2020-01-01 00:00:00",
                    "2020-01-01 00:00:00",
                    None,
                    None,
                    None,
                ],
                "visit_occurrence/visit_end_datetime": [
                    "2020-01-04 00:00:00",
                    "2020-01-02 00:00:00",
                    None,
                    None,
                    None,
                ],
                "condition_occurrence/visit_occurrence_id": [None, None, "v1", None, None],
                "condition_occurrence/condition_concept_id": [None, None, "C1", None, None],
                "procedure_occurrence/visit_occurrence_id": [None, None, None, "v1", None],
                "procedure_occurrence/procedure_concept_id": [None, None, None, "P1", None],
                "drug_exposure/visit_occurrence_id": [None, None, None, None, "v1"],
                "drug_exposure/drug_concept_id": [None, None, None, None, "D1"],
            },
            schema_overrides={"timestamp": pl.Datetime("ms")},
        )
        omop_samples = LengthOfStayPredictionOMOP()(Patient("p_omop", omop_df))
        assert len(omop_samples) == 1
        assert omop_samples[0]["los"] == 3

        # eICU edge branches: missing stay_id, non-int offset, None offset
        eicu_df = pl.DataFrame(
            {
                "event_type": [
                    "patient",
                    "patient",
                    "patient",
                    "diagnosis",
                    "diagnosis",
                    "physicalexam",
                    "physicalexam",
                    "medication",
                    "medication",
                ],
                "timestamp": [t0] * 9,
                "patient/patientunitstayid": ["", "s_none", "s_bad", None, None, None, None, None, None],
                "patient/unitdischargeoffset": ["1440", None, "not_int", None, None, None, None, None, None],
                "diagnosis/patientunitstayid": [None, None, None, "s_none", "s_bad", None, None, None, None],
                "diagnosis/diagnosisstring": [None, None, None, "dx", "dx", None, None, None, None],
                "physicalexam/patientunitstayid": [None, None, None, None, None, "s_none", "s_bad", None, None],
                "physicalexam/physicalexamvalue": [None, None, None, None, None, "pe", "pe", None, None],
                "medication/patientunitstayid": [None, None, None, None, None, None, None, "s_none", "s_bad"],
                "medication/drugname": [None, None, None, None, None, None, None, "rx", "rx"],
            },
            schema_overrides={"timestamp": pl.Datetime("ms")},
        )
        assert LengthOfStayPredictioneICU()(Patient("p_eicu", eicu_df)) == []

    def test_clinical_definition_oracles_unit(self):
        from pyhealth.benchmarks.label_audit import (
            _eicu_los_oracle,
            _eicu_next_hospital_mortality_oracle,
            _mimic4_ihm_oracle,
            _mimic_los_oracle,
            _mimic_next_visit_mortality_oracle,
            _mimic_readmission_oracle,
        )

        # MIMIC admissions patient covering mortality, 15-day readmission, IHM, and LOS buckets
        mimic_df = pl.DataFrame(
            {
                "event_type": ["admissions"] * 5,
                "timestamp": [
                    datetime(2150, 1, 1, 0, 0, 0),
                    datetime(2150, 1, 12, 0, 0, 0),
                    datetime(2150, 2, 10, 0, 0, 0),
                    datetime(2150, 3, 20, 0, 0, 0),
                    datetime(2150, 3, 25, 0, 0, 0),
                ],
                "admissions/hadm_id": ["h1", "h2", "h3", "h4", "h5"],
                "admissions/dischtime": [
                    "2150-01-01 12:00:00",  # 0 days -> bucket 0; 10.5d gap to h2 -> readmit=1
                    "2150-01-15 00:00:00",  # 3 days -> bucket 3; 26d gap to h3 -> readmit=0
                    "2150-02-20",           # 10 days -> bucket 8 (date-only format); 28d gap
                    "2150-04-09 00:00:00",  # 20 days -> bucket 9; negative gap to h5 -> None
                    "2150-03-24 00:00:00",  # negative LOS -> None
                ],
                "admissions/hospital_expire_flag": ["0", "1", None, "0", "1"],
            },
            schema_overrides={"timestamp": pl.Datetime("ms")},
        )
        mp = Patient("p_mimic", mimic_df)

        # Next-visit mortality
        assert _mimic_next_visit_mortality_oracle(mp, {"hadm_id": "h1"}) == 1
        assert _mimic_next_visit_mortality_oracle(mp, {"hadm_id": "h2"}) is None
        assert _mimic_next_visit_mortality_oracle(mp, {"visit_id": "h3"}) == 0
        assert _mimic_next_visit_mortality_oracle(mp, {"hadm_id": "h5"}) is None

        # 15-day readmission oracle
        readmit15 = _mimic_readmission_oracle(15)
        assert readmit15(mp, {"visit_id": "h1"}) == 1
        assert readmit15(mp, {"visit_id": "h2"}) == 0
        assert readmit15(mp, {"visit_id": "h3"}) == 0
        assert readmit15(mp, {"visit_id": "h4"}) is None
        assert readmit15(mp, {"visit_id": "h5"}) is None

        # MIMIC-IV in-hospital mortality
        assert _mimic4_ihm_oracle(mp, {"admission_id": "h1"}) == 0
        assert _mimic4_ihm_oracle(mp, {"hadm_id": "h2"}) == 1
        assert _mimic4_ihm_oracle(mp, {"visit_id": "h3"}) is None

        # MIMIC LOS buckets (0: <1d, 1..7: days, 8: 8..14d, 9: >14d)
        assert _mimic_los_oracle(mp, {"visit_id": "h1"}) == 0
        assert _mimic_los_oracle(mp, {"visit_id": "h2"}) == 3
        assert _mimic_los_oracle(mp, {"visit_id": "h4"}) == 9
        assert _mimic_los_oracle(mp, {"visit_id": "h5"}) is None

        # eICU patient covering same-hospitalization skip, unknown status, Alive/Expired, and LOS
        t0 = datetime(2020, 1, 1)
        eicu_df = pl.DataFrame(
            {
                "event_type": ["patient"] * 5,
                "timestamp": [t0] * 5,
                "patient/patientunitstayid": ["u1", "u2", "u3", "u4", "u5"],
                "patient/hospitaldischargeyear": ["2014", "2014", "2014", "2015", "2015"],
                "patient/patienthealthsystemstayid": ["100", "100", "200", "300", "400"],
                "patient/unitvisitnumber": ["1", "2", "1", "1", "1"],
                "patient/hospitaldischargestatus": ["Alive", "Alive", "Expired", None, "Alive"],
                "patient/unitdischargeoffset": ["720", "4320", "14400", "28800", "-10"],
            },
            schema_overrides={"timestamp": pl.Datetime("ms")},
        )
        ep = Patient("p_eicu_oracle", eicu_df)

        # u1 -> u2 share patienthealthsystemstayid 100 -> None (same hospital stay)
        assert _eicu_next_hospital_mortality_oracle(ep, {"visit_id": "u1"}) is None
        # u2 -> u3 crosses to stay 200 (Expired) -> 1
        assert _eicu_next_hospital_mortality_oracle(ep, {"visit_id": "u2"}) == 1
        # u3 -> u4 has null status -> None
        assert _eicu_next_hospital_mortality_oracle(ep, {"visit_id": "u3"}) is None
        # u4 -> u5 crosses to stay 400 (Alive) -> 0
        assert _eicu_next_hospital_mortality_oracle(ep, {"visit_id": "u4"}) == 0
        # last stay -> None
        assert _eicu_next_hospital_mortality_oracle(ep, {"visit_id": "u5"}) is None

        # eICU LOS buckets
        assert _eicu_los_oracle(ep, {"visit_id": "u1"}) == 0
        assert _eicu_los_oracle(ep, {"visit_id": "u2"}) == 3
        assert _eicu_los_oracle(ep, {"visit_id": "u3"}) == 8
        assert _eicu_los_oracle(ep, {"visit_id": "u4"}) == 9
        assert _eicu_los_oracle(ep, {"visit_id": "u5"}) is None
