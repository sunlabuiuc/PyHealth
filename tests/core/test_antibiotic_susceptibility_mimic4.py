"""Unit, anti-leakage, and end-to-end benchmark tests for BTY-122 (RQ7)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pyhealth.benchmarks.antibiotic_susceptibility import (
    _aggregate_seed_runs,
    _json_scores,
    _report_fields,
    _score_predictions,
    generate_synthetic_mimic4_microbiology,
    run_antibiotic_susceptibility_benchmark,
)
from pyhealth.benchmarks.leakage import check_future_inputs
from pyhealth.datasets import MIMIC4EHRDataset
from pyhealth.metrics.bootstrap import bootstrap_ci
from pyhealth.tasks import (
    EMPIRICAL_ANTIBIOTICS,
    AntibioticSusceptibilityMIMIC4,
    make_antibiotic_tasks,
)


class _StubPatient:
    """Minimal in-memory Patient stub matching PyHealth's Event interface."""

    def __init__(self, patient_id: str, events: dict[str, list[SimpleNamespace]]):
        self.patient_id = patient_id
        self._events = events

    def get_events(self, event_type: str, **kwargs: Any) -> list[SimpleNamespace]:
        return list(self._events.get(event_type, []))


def _make_rich_stub_patient() -> _StubPatient:
    t0 = datetime(2021, 5, 10, 12, 0, 0)
    return _StubPatient(
        "p1",
        {
            "patients": [
                SimpleNamespace(
                    timestamp=None, gender="F", anchor_age="67", anchor_year="2021"
                )
            ],
            "admissions": [
                # Prior completed admission (should be counted)
                SimpleNamespace(
                    timestamp=datetime(2021, 4, 1, 8, 0),
                    hadm_id="100",
                    dischtime="2021-04-06 14:00:00",
                ),
                # Current admission (dischtime AFTER index_time -> diagnoses must NOT leak)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 8, 12, 0),
                    hadm_id="200",
                    dischtime="2021-05-18 16:00:00",
                ),
            ],
            "icustays": [
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 9, 0, 0),
                    hadm_id="200",
                    outtime="2021-05-14 00:00:00",
                )
            ],
            "diagnoses_icd": [
                # Prior admission diagnosis (VALID)
                SimpleNamespace(
                    timestamp=datetime(2021, 4, 6, 14, 0),
                    hadm_id="100",
                    icd_code="J449",
                    icd_version="10",
                ),
                # Current admission discharge diagnosis (FUTURE -> MUST BE EXCLUDED)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 18, 16, 0),
                    hadm_id="200",
                    icd_code="J151",
                    icd_version="10",
                ),
            ],
            "prescriptions": [
                # Prior cefepime (VALID)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 9, 6, 0),
                    hadm_id="200",
                    drug="Cefepime 2g IV",
                ),
                # Post-index prescription (FUTURE -> MUST BE EXCLUDED)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 14, 0),
                    hadm_id="200",
                    drug="Meropenem 1g IV",
                ),
            ],
            "labevents": [
                # Pre-culture WBC (VALID)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 6, 0),
                    hadm_id="200",
                    itemid="51301",
                    valuenum="16.4",
                    storetime="2021-05-10 07:00:00",
                ),
                # Pre-culture lab whose storetime is AFTER index_time (MUST BE EXCLUDED)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 11, 30),
                    hadm_id="200",
                    itemid="50813",
                    valuenum="4.9",
                    storetime="2021-05-10 13:00:00",
                ),
            ],
            "microbiologyevents": [
                # Prior finalized culture (VALID)
                SimpleNamespace(
                    timestamp=datetime(2021, 4, 2, 0, 0),
                    hadm_id="100",
                    micro_specimen_id="S1",
                    charttime="2021-04-02 09:00:00",
                    storetime="2021-04-04 09:00:00",
                    spec_type_desc="SPUTUM",
                    org_name="PSEUDOMONAS AERUGINOSA",
                    ab_name="CEFEPIME",
                    interpretation="R",
                ),
                # Concurrent culture collected earlier same day, NOT finalized yet (MUST NOT LEAK)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 0, 0),
                    hadm_id="200",
                    micro_specimen_id="S_CONCURRENT",
                    charttime="2021-05-10 08:00:00",
                    storetime="2021-05-12 08:00:00",
                    spec_type_desc="BLOOD CULTURE",
                    org_name="STAPHYLOCOCCUS AUREUS",
                    ab_name="VANCOMYCIN",
                    interpretation="S",
                ),
                # Index respiratory culture: Cefepime S + I duplicate (conservative -> 0)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 0, 0),
                    hadm_id="200",
                    micro_specimen_id="S_IDX",
                    charttime=t0.strftime("%Y-%m-%d %H:%M:%S"),
                    storetime="2021-05-12 10:00:00",
                    spec_type_desc="BRONCHOALVEOLAR LAVAGE",
                    org_name="PSEUDOMONAS AERUGINOSA",
                    ab_name="CEFEPIME",
                    interpretation="S",
                ),
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 0, 0),
                    hadm_id="200",
                    micro_specimen_id="S_IDX",
                    charttime=t0.strftime("%Y-%m-%d %H:%M:%S"),
                    storetime="2021-05-12 10:00:00",
                    spec_type_desc="BRONCHOALVEOLAR LAVAGE",
                    org_name="PSEUDOMONAS AERUGINOSA",
                    ab_name="CEFEPIME",
                    interpretation="I",
                ),
                # Index respiratory culture: Meropenem Susceptible -> 1
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 0, 0),
                    hadm_id="200",
                    micro_specimen_id="S_IDX",
                    charttime=t0.strftime("%Y-%m-%d %H:%M:%S"),
                    storetime="2021-05-12 10:00:00",
                    spec_type_desc="BRONCHOALVEOLAR LAVAGE",
                    org_name="PSEUDOMONAS AERUGINOSA",
                    ab_name="MEROPENEM",
                    interpretation="S",
                ),
                # Non-respiratory urine specimen (MUST BE EXCLUDED as target)
                SimpleNamespace(
                    timestamp=datetime(2021, 5, 10, 0, 0),
                    hadm_id="200",
                    micro_specimen_id="S_URINE",
                    charttime=t0.strftime("%Y-%m-%d %H:%M:%S"),
                    storetime="2021-05-12 10:00:00",
                    spec_type_desc="URINE",
                    org_name="E. COLI",
                    ab_name="CEFEPIME",
                    interpretation="S",
                ),
            ],
        },
    )


def test_task_extraction_and_strict_temporal_boundaries():
    patient = _make_rich_stub_patient()
    task = AntibioticSusceptibilityMIMIC4(antibiotic="CEFEPIME", view="all")
    samples = task(patient)

    # Expect 2 samples: S1 (prior sputum) and S_IDX (index BAL); urine excluded.
    assert len(samples) == 2
    idx_sample = next(s for s in samples if s["specimen_id"] == "S_IDX")

    # Duplicate S + I on S_IDX must conservatively resolve to 0 (non-susceptible).
    assert idx_sample["susceptible"] == 0

    # Prior finalized S1 is included; unfinalized concurrent blood culture is excluded.
    assert idx_sample["prior_cultures"] == ["PSEUDOMONAS_AERUGINOSA|CEFEPIME|R"]

    # Prior Cefepime included; post-index Meropenem excluded.
    assert idx_sample["prior_antibiotics"] == ["CEFEPIME"]

    # Prior admission diagnosis included; same-admission discharge diagnosis excluded.
    assert idx_sample["prior_diagnoses"] == ["ICD10_J449"]

    # Tabular vector checks.
    cols = AntibioticSusceptibilityMIMIC4.TABULAR_COLUMNS
    tab = dict(zip(cols, idx_sample["tabular"]))
    assert tab["age_years"] == pytest.approx(67.0)
    assert tab["sex_female"] == pytest.approx(1.0)
    assert tab["hours_since_admission"] == pytest.approx(48.0)
    assert tab["in_icu_at_index"] == pytest.approx(1.0)
    assert tab["prior_admissions_90d"] == pytest.approx(1.0)
    assert tab["prior_target_abx_exposure_90d"] == pytest.approx(1.0)
    assert tab["prior_target_resistant_90d"] == pytest.approx(1.0)
    assert tab["lab_wbc"] == pytest.approx(16.4)
    assert tab["lab_wbc_missing"] == pytest.approx(0.0)
    # Lactate had storetime after index_time -> must be missing.
    assert tab["lab_lactate_missing"] == pytest.approx(1.0)


@pytest.mark.parametrize("view", ["all", "sequence", "tabular"])
def test_views_and_task_card(view: str):
    patient = _make_rich_stub_patient()
    task = AntibioticSusceptibilityMIMIC4(antibiotic="MEROPENEM", view=view)
    samples = task(patient)
    assert len(samples) == 1
    assert samples[0]["susceptible"] == 1
    for key in task.input_schema:
        assert key in samples[0]
    if view == "sequence":
        assert samples[0]["patient_context"] == pytest.approx([67, 1, 48, 1, 1])
        assert "demographics" not in task.input_schema

    card = task.task_card()
    assert card is not None
    assert "MEROPENEM" in card.outcome["text"]
    assert "surveillance" in card.notes.lower()


def test_panel_keeps_distinct_targets_for_one_specimen():
    task = AntibioticSusceptibilityMIMIC4(antibiotic=None)
    rows = task(_make_rich_stub_patient())
    assert sorted((r["specimen_id"], r["antibiotic"], r["susceptible"]) for r in rows) == [
        ("S1", "CEFEPIME", 0),
        ("S_IDX", "CEFEPIME", 0),
        ("S_IDX", "MEROPENEM", 1),
    ]


def test_intermediate_excluded_before_duplicate_resolution():
    task = AntibioticSusceptibilityMIMIC4(
        antibiotic="CEFEPIME", treat_intermediate_as_resistant=False
    )
    rows = task(_make_rich_stub_patient())
    assert {r["specimen_id"]: r["susceptible"] for r in rows} == {"S1": 0, "S_IDX": 1}


def test_bootstrap_resamples_patients_with_all_their_samples():
    labels = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    probs = np.array([0.1, 0.3, 0.9, 0.7, 0.4, 0.2, 0.8, 0.6])
    groups = np.repeat(["a", "b", "c", "d"], 2)
    scores = _score_predictions(labels, probs, patient_ids=groups, n_bootstrap=50, seed=7, min_count=0)
    assert scores["ci_resampling"] == "patient"
    assert scores["n_test_patients"] == 4
    for metric in ("roc_auc", "pr_auc"):
        ci = bootstrap_ci(labels, probs, metric, groups=groups, n_boot=50, seed=7)
        assert scores[f"{metric}_ci95"] == pytest.approx([ci["lower"], ci["upper"]])
    with pytest.raises(ValueError, match="patient_ids"):
        _score_predictions(labels, probs, patient_ids=groups[:-1])


def test_small_cells_count_patients_and_do_not_mix_seeds():
    y = np.repeat([0, 1], 12)
    p = np.linspace(0.1, 0.9, len(y))
    small = _score_predictions(y, p, np.repeat([0, 1], 12), n_bootstrap=5)
    assert small["n_test"] is small["n_test_patients"] is None
    assert small["prevalence_susceptible"] is None
    assert small["resistance_alert_metrics"] == {}
    large = _score_predictions(y, p, range(len(y)), n_bootstrap=5)
    assert large["n_test_patients"] == 24
    assert large["resistance_alert_metrics"]["top 10%"]["suppressed"]
    synthetic = _score_predictions(y, p, range(len(y)), n_bootstrap=5, min_count=0)
    assert synthetic["resistance_alert_metrics"]["top 10%"]["ppv"] == 1
    for runs in ([small, synthetic], [synthetic, small]):
        result = _aggregate_seed_runs(runs)
        assert result["resistance_alert_metrics"] == {}
        assert "prevalence_susceptible" not in result
    assert _aggregate_seed_runs([large, synthetic])["resistance_alert_metrics"] == {}


def test_undefined_intervals_and_unbounded_alert_cost_are_json_null():
    row = {"roc_auc_ci95": [np.nan, np.nan], "alerts": {"nne": np.inf, "ppv": 0.0}}
    saved = _json_scores([row])
    assert saved == [{"roc_auc_ci95": [None, None], "alerts": {"nne": None, "ppv": 0.0}}]
    json.dumps(saved, allow_nan=False)


def test_make_antibiotic_tasks_panel():
    tasks = make_antibiotic_tasks(EMPIRICAL_ANTIBIOTICS[:3], view="tabular")
    assert len(tasks) == 3
    for ab, task in tasks.items():
        assert task.antibiotic == ab
        assert task.view == "tabular"


def test_synthetic_mimic4_zero_future_leakage(tmp_path: Path):
    syn_root = generate_synthetic_mimic4_microbiology(
        tmp_path / "mimic4_syn", n_patients=25, antibiotics=("CEFEPIME",), seed=7
    )
    dataset = MIMIC4EHRDataset(
        root=str(syn_root),
        tables=["microbiologyevents", "prescriptions", "diagnoses_icd", "labevents"],
    )
    task = AntibioticSusceptibilityMIMIC4(antibiotic="CEFEPIME", view="all")
    samples = dataset.set_task(task)
    assert len(samples) >= 20

    # Verify zero future leakage via PyHealth's BTY-101 leakage suite.
    patients = [dataset.get_patient(pid) for pid in dataset.unique_patient_ids[:15]]
    report = check_future_inputs(
        task,
        patients,
        task.prediction_extractor(),
        value_columns={"labevents": ["valuenum"]},
    )
    assert report.passed, f"Future input leakage detected: {report.to_dict()}"


def test_report_does_not_export_nonfinite_scores_or_invent_intervals():
    run = {"seed": 42, "roc_auc": np.nan, "pr_auc": 0.7, "f1": 0.5, "ece": 0.1}
    fields = _report_fields([run], "mimic4_synthetic", "abc1234")
    assert fields["version"] == "synthetic-abc1234"
    assert "roc_auc" not in fields["metrics"]
    entry = fields["metadata"]["seeds"]["42"]
    assert entry["metrics"]["roc_auc"] is None
    assert "translation" not in entry
    json.dumps(fields, allow_nan=False)


@pytest.mark.parametrize("seeds", [(), (42, 42)])
def test_report_requires_distinct_nonempty_seeds(tmp_path: Path, seeds):
    with pytest.raises(ValueError, match="seeds"):
        run_antibiotic_susceptibility_benchmark(
            tmp_path, tmp_path, seeds=seeds, dataset_label="mimic4_synthetic"
        )


def test_end_to_end_benchmark_runner_writes_result_json(tmp_path: Path):
    syn_root = generate_synthetic_mimic4_microbiology(
        tmp_path / "mimic4_syn",
        n_patients=70,
        antibiotics=("CEFEPIME", "MEROPENEM"),
        seed=42,
    )
    out_dir = tmp_path / "rq7_out"
    summary = run_antibiotic_susceptibility_benchmark(
        dataset_root=syn_root,
        output_dir=out_dir,
        dataset_label="mimic4_synthetic",
        antibiotics=("CEFEPIME", "MEROPENEM"),
        models=("LogisticRegression", "MLP", "RNN"),
        seeds=(42, 1337),
        epochs=2,
        batch_size=16,
    )
    for ab, slug in (("CEFEPIME", "cefepime"), ("MEROPENEM", "meropenem")):
        assert ab in summary["antibiotics"]
        for model in ("LogisticRegression", "MLP", "RNN"):
            res_path = (
                out_dir
                / "mimic4_synthetic"
                / f"antibiotic_susceptibility_{slug}"
                / model
                / "result.json"
            )
            assert res_path.is_file()
            data = json.loads(res_path.read_text(encoding="utf-8"))
            json.dumps(data, allow_nan=False)
            assert data["bounty"] == "BTY-122"
            assert "roc_auc" in data["summary"]
            assert "resistance_alert_metrics" in data["summary"]
            assert data["version"].startswith("synthetic")
            assert set(data["metrics"]) == {"roc_auc", "pr_auc", "ECE", "f1"}
            by_seed = data["metadata"]["seeds"]
            assert set(by_seed) == {"42", "1337"}
            for name, metric in data["metrics"].items():
                assert metric == pytest.approx(data["summary"][name.lower()], abs=1e-6)
            for run in data["per_seed"]:
                assert by_seed[str(run["seed"])] == {
                    "metrics": {name: run[name.lower()] for name in data["metrics"]}
                }
                assert run["ci_resampling"] == "patient"
                assert 0 < run["n_test_patients"] <= run["n_test"]
                assert "patient_ids" not in run
