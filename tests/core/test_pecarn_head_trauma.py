# Author: Haoyang Su
# Description: Unit and integration tests for RQ6 pediatric head trauma (BTY-113).

"""Tests for PECARNHeadTraumaDataset, task, clinical decision rules and benchmark."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pyhealth.benchmarks import (
    CATCHRuleModel,
    CHALICERuleModel,
    Evaluation,
    PECARNHeadTraumaBenchmark,
    PECARNRuleModel,
    check_task,
    compute_catch_tier,
    compute_chalice_flag,
    compute_pecarn_risk,
    compute_pecarn_tier,
)
from pyhealth.benchmarks.pecarn_head_trauma import (
    PECARN_PUBLISHED_PRIORS,
    compare_head_trauma_models,
    evaluate_head_trauma_predictions,
)
from pyhealth.datasets import (
    PatientSplit,
    PECARNHeadTraumaDataset,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.tasks import (
    PECARN_ALL_CLINICAL_FEATURES,
    PECARN_EXCLUDED_LEAKAGE_COLUMNS,
    PECARN_RULE_INPUT_FEATURES,
    PECARNHeadTraumaTask,
)
from pyhealth.trainer import Trainer


def _load_cli_module():
    cli_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "clinical_scores"
        / "pecarn_head_trauma_benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("pecarn_cli", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _base_under2_low_risk() -> dict[str, Any]:
    return {
        "AgeInMonth": 14,
        "AgeTwoPlus": 1,
        "GCSTotal": 15,
        "AMS": 0,
        "SFxPalp": 0,
        "SFxPalpDep": 92,
        "SFxBas": 0,
        "Hema": 0,
        "HemaLoc": 92,
        "HemaSize": 92,
        "LOCSeparate": 0,
        "LocLen": 92,
        "High_impact_InjSev": 1,
        "ActNorm": 1,
        "Vomit": 0,
        "VomitNbr": 92,
        "HA_verb": 91,
        "HASeverity": 92,
        "Amnesia_verb": 91,
        "AMSAgitated": 92,
        "AMSSleep": 92,
        "Seiz": 0,
        "FontBulg": 0,
        "NeuroD": 0,
    }


def _base_two_plus_low_risk() -> dict[str, Any]:
    return {
        "AgeInMonth": 96,
        "AgeTwoPlus": 2,
        "GCSTotal": 15,
        "AMS": 0,
        "SFxPalp": 0,
        "SFxPalpDep": 92,
        "SFxBas": 0,
        "Hema": 0,
        "HemaLoc": 92,
        "HemaSize": 92,
        "LOCSeparate": 0,
        "LocLen": 92,
        "High_impact_InjSev": 1,
        "ActNorm": 1,
        "Vomit": 0,
        "VomitNbr": 92,
        "HA_verb": 0,
        "HASeverity": 92,
        "Amnesia_verb": 0,
        "AMSAgitated": 92,
        "AMSSleep": 92,
        "Seiz": 0,
        "FontBulg": 0,
        "NeuroD": 0,
    }


class TestPECARNDecisionRules:
    """Verify exact Kuppermann et al. (2009) <2y and >=2y clinical rules."""

    def test_under_2_very_low_and_non_triggering_findings(self):
        base = _base_under2_low_risk()
        res = compute_pecarn_risk(base)
        assert res["age_stratum"] == "under_2"
        assert res["tier"] == 0
        assert res["risk_group"] == "very_low"
        assert res["published_risk"] == pytest.approx(
            PECARN_PUBLISHED_PRIORS["under_2"][0]
        )

        # Frontal scalp hematoma (HemaLoc == 1) is NOT a <2y predictor
        frontal = {**base, "Hema": 1, "HemaLoc": 1}
        assert compute_pecarn_tier(frontal) == 0.0

        # Brief LOC < 5 seconds (LocLen == 1) is NOT a <2y predictor
        brief_loc = {**base, "LOCSeparate": 1, "LocLen": 1}
        assert compute_pecarn_tier(brief_loc) == 0.0

        # Basilar skull fracture belongs to >=2y high-risk rule, not <2y
        basilar_only = {**base, "SFxBas": 1}
        assert compute_pecarn_tier(basilar_only) == 0.0

    @pytest.mark.parametrize(
        "override,expected_factor",
        [
            ({"Hema": 1, "HemaLoc": 2}, "non_frontal_hematoma"),
            ({"Hema": 1, "HemaLoc": 3}, "non_frontal_hematoma"),
            ({"LOCSeparate": 1, "LocLen": 2}, "loc_ge_5s"),
            ({"LOCSeparate": 2, "LocLen": 3}, "loc_ge_5s"),
            ({"LOCSeparate": 1, "LocLen": 4}, "loc_ge_5s"),
            ({"High_impact_InjSev": 3}, "severe_mechanism"),
            ({"ActNorm": 0}, "not_acting_normally"),
        ],
    )
    def test_under_2_intermediate_risk_predictors(self, override, expected_factor):
        case = {**_base_under2_low_risk(), **override}
        res = compute_pecarn_risk(case)
        assert res["tier"] == 1
        assert res["risk_group"] == "intermediate"
        assert expected_factor in res["intermediate_risk_factors"]
        assert res["published_risk"] == pytest.approx(0.009)

    @pytest.mark.parametrize(
        "override,expected_factor",
        [
            ({"GCSTotal": 14}, "gcs_le_14"),
            ({"AMS": 1}, "ams"),
            ({"SFxPalp": 1}, "palpable_skull_fracture"),
            ({"SFxPalp": 2}, "palpable_skull_fracture"),
        ],
    )
    def test_under_2_high_risk_predictors(self, override, expected_factor):
        case = {**_base_under2_low_risk(), **override}
        res = compute_pecarn_risk(case)
        assert res["tier"] == 2
        assert res["risk_group"] == "high"
        assert expected_factor in res["high_risk_factors"]
        assert res["published_risk"] == pytest.approx(0.044)

    def test_under_2_unclear_sfx_toggle(self):
        unclear = {**_base_under2_low_risk(), "SFxPalp": 2}
        assert compute_pecarn_tier(unclear, include_unclear_sfx=True) == 2.0
        assert compute_pecarn_tier(unclear, include_unclear_sfx=False) == 0.0

    def test_two_plus_very_low_and_non_triggering_findings(self):
        base = _base_two_plus_low_risk()
        res = compute_pecarn_risk(base)
        assert res["age_stratum"] == "two_plus"
        assert res["tier"] == 0
        assert res["risk_group"] == "very_low"
        assert res["published_risk"] == pytest.approx(0.0005)

        # Mild and moderate headache do NOT trigger >=2y severe headache rule
        for sev in (1, 2):
            case = {**base, "HA_verb": 1, "HASeverity": sev}
            assert compute_pecarn_tier(case) == 0.0

        # Non-frontal hematoma belongs to <2y rule, not >=2y
        assert compute_pecarn_tier({**base, "Hema": 1, "HemaLoc": 2}) == 0.0

        # Palpable skull fracture belongs to <2y rule, not >=2y
        assert compute_pecarn_tier({**base, "SFxPalp": 1}) == 0.0

    @pytest.mark.parametrize(
        "override,expected_factor",
        [
            ({"LOCSeparate": 1, "LocLen": 1}, "any_loc"),
            ({"LOCSeparate": 2, "LocLen": 92}, "any_loc"),
            ({"Vomit": 1, "VomitNbr": 1}, "vomiting"),
            ({"High_impact_InjSev": 3}, "severe_mechanism"),
            ({"HA_verb": 1, "HASeverity": 3}, "severe_headache"),
        ],
    )
    def test_two_plus_intermediate_risk_predictors(self, override, expected_factor):
        case = {**_base_two_plus_low_risk(), **override}
        res = compute_pecarn_risk(case)
        assert res["tier"] == 1
        assert res["risk_group"] == "intermediate"
        assert expected_factor in res["intermediate_risk_factors"]
        assert res["published_risk"] == pytest.approx(0.009)

    @pytest.mark.parametrize(
        "override,expected_factor",
        [
            ({"GCSTotal": 14}, "gcs_le_14"),
            ({"AMS": 1}, "ams"),
            ({"SFxBas": 1}, "basilar_skull_fracture"),
        ],
    )
    def test_two_plus_high_risk_predictors(self, override, expected_factor):
        case = {**_base_two_plus_low_risk(), **override}
        res = compute_pecarn_risk(case)
        assert res["tier"] == 2
        assert res["risk_group"] == "high"
        assert expected_factor in res["high_risk_factors"]
        assert res["published_risk"] == pytest.approx(0.043)

    def test_high_risk_dominates_intermediate_and_missing_returns_nan(self):
        both = {**_base_two_plus_low_risk(), "Vomit": 1, "SFxBas": 1}
        res = compute_pecarn_risk(both)
        assert res["tier"] == 2
        assert "basilar_skull_fracture" in res["high_risk_factors"]
        assert "vomiting" in res["intermediate_risk_factors"]

        assert math.isnan(compute_pecarn_tier({}))
        assert math.isnan(compute_pecarn_tier({"AgeInMonth": 36}))


class TestCATCHAndCHALICERules:
    """Verify CATCH (Osmond et al., 2010) and CHALICE (Dunning et al., 2006) rules."""

    def test_catch_tiers(self):
        base = _base_two_plus_low_risk()
        assert compute_catch_tier(base) == 0.0
        # Medium-risk predictors
        assert compute_catch_tier({**base, "SFxBas": 1}) == 1.0
        assert compute_catch_tier({**base, "Hema": 1, "HemaSize": 3}) == 1.0
        assert compute_catch_tier({**base, "High_impact_InjSev": 3}) == 1.0
        # Small/medium hematoma does NOT trigger CATCH medium risk
        assert compute_catch_tier({**base, "Hema": 1, "HemaSize": 2}) == 0.0
        # High-risk predictors
        assert compute_catch_tier({**base, "GCSTotal": 14}) == 2.0
        assert compute_catch_tier({**base, "SFxPalp": 1}) == 2.0
        assert compute_catch_tier({**base, "HA_verb": 1, "HASeverity": 3}) == 2.0
        assert compute_catch_tier({**base, "AMS": 1, "AMSAgitated": 1}) == 2.0
        assert math.isnan(compute_catch_tier({}))

    def test_chalice_criteria(self):
        base = _base_two_plus_low_risk()
        assert compute_chalice_flag(base) == 0.0
        # 1-2 vomiting episodes and GCS 14 in >=1y child do NOT trigger CHALICE
        assert compute_chalice_flag({**base, "Vomit": 1, "VomitNbr": 2}) == 0.0
        assert compute_chalice_flag({**base, "GCSTotal": 14}) == 0.0
        # Infant <1y with GCS 14 or large hematoma DOES trigger CHALICE
        infant = {**_base_under2_low_risk(), "AgeInMonth": 8}
        assert compute_chalice_flag({**infant, "GCSTotal": 14}) == 1.0
        assert compute_chalice_flag({**infant, "Hema": 1, "HemaSize": 3}) == 1.0
        # Older child triggers
        assert compute_chalice_flag({**base, "GCSTotal": 13}) == 1.0
        assert compute_chalice_flag({**base, "Vomit": 1, "VomitNbr": 3}) == 1.0
        assert compute_chalice_flag({**base, "LOCSeparate": 1, "LocLen": 4}) == 1.0
        assert compute_chalice_flag({**base, "Seiz": 1}) == 1.0
        assert compute_chalice_flag({**base, "NeuroD": 1}) == 1.0
        assert compute_chalice_flag({**infant, "FontBulg": 1}) == 1.0
        assert compute_chalice_flag({**base, "Amnesia_verb": 1}) == 1.0
        assert compute_chalice_flag({**base, "AMS": 1, "AMSSleep": 1}) == 1.0
        assert math.isnan(compute_chalice_flag({}))


class TestPECARNDatasetAndTask:
    """Verify loader DUA safeguards, skip-logic decoding, and leakage exclusion."""

    def test_missing_csv_raises_dua_instructions(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match=r"pecarn\.org/datasets"):
            PECARNHeadTraumaDataset(root=tmp_path)

    def test_multiple_csvs_require_csv_filename(self, tmp_path: Path):
        (tmp_path / "a.csv").write_text("PatNum,PosIntFinal\n1,0\n", encoding="utf-8")
        (tmp_path / "b.csv").write_text("PatNum,PosIntFinal\n2,1\n", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="csv_filename"):
            PECARNHeadTraumaDataset(root=tmp_path)
        ds = PECARNHeadTraumaDataset(
            root=tmp_path,
            csv_filename="a.csv",
            metadata_dir=str(tmp_path / "meta"),
            cache_dir=str(tmp_path / "cache"),
        )
        assert len(ds.unique_patient_ids) == 1

    def test_missing_outcomes_rejected_and_root_unmodified(self, tmp_path: Path):
        src_dir = tmp_path / "source"
        src_dir.mkdir()
        bad_csv = src_dir / "TBI PUD 10-08-2013.csv"
        pd.DataFrame([{"PatNum": 1, "AgeInMonth": 12}]).to_csv(bad_csv, index=False)
        with pytest.raises(ValueError, match="PosIntFinal"):
            PECARNHeadTraumaDataset(
                root=src_dir,
                metadata_dir=str(tmp_path / "meta"),
                cache_dir=str(tmp_path / "cache"),
            )

        # Valid CSV with mixed casing and missing PatNum fallback
        valid_df = pd.DataFrame(
            [
                {**_base_under2_low_risk(), "patnum": 42, "PosIntFinal": 0, "PosCT": 0},
                {**_base_two_plus_low_risk(), "patnum": np.nan, "PosIntFinal": 1, "PosCT": 1},
            ]
        )
        valid_df.to_csv(bad_csv, index=False)
        before_files = sorted(p.name for p in src_dir.iterdir())
        ds = PECARNHeadTraumaDataset(
            root=src_dir,
            metadata_dir=str(tmp_path / "meta"),
            cache_dir=str(tmp_path / "cache"),
        )
        after_files = sorted(p.name for p in src_dir.iterdir())
        assert before_files == after_files
        assert set(ds.unique_patient_ids) == {"pat_000042", "row_000001"}

    def test_no_leakage_columns_in_features_and_skip_codes_decoded(self, tmp_path: Path):
        leak_set = set(PECARN_EXCLUDED_LEAKAGE_COLUMNS)
        assert not (set(PECARN_RULE_INPUT_FEATURES) & leak_set)
        assert not (set(PECARN_ALL_CLINICAL_FEATURES) & leak_set)

        rows = [
            {
                **_base_under2_low_risk(),
                "PatNum": 1,
                "Gender": 1,
                "PosIntFinal": 0,
                "PosCT": np.nan,
            },
            {
                **_base_under2_low_risk(),
                "PatNum": 4,
                "Gender": 2,
                "GCSTotal": 14,
                "AMS": 1,
                "PosIntFinal": 1,
                "PosCT": 1,
            },
            {
                **_base_two_plus_low_risk(),
                "PatNum": 2,
                "Gender": 2,
                "GCSTotal": 13,  # Excluded when gcs_14_15_only=True
                "PosIntFinal": 1,
                "PosCT": 1,
            },
            {
                **_base_two_plus_low_risk(),
                "PatNum": 3,
                "Gender": 2,
                "Vomit": 1,
                "VomitNbr": 3,
                "PosIntFinal": 1,
                "PosCT": 1,
            },
            {
                **_base_two_plus_low_risk(),
                "PatNum": 5,
                "Gender": 1,
                "PosIntFinal": 0,
                "PosCT": 0,
            },
        ]
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        pd.DataFrame(rows).to_csv(src_dir / "TBI PUD 10-08-2013.csv", index=False)
        ds = PECARNHeadTraumaDataset(
            root=src_dir,
            metadata_dir=str(tmp_path / "meta"),
            cache_dir=str(tmp_path / "cache"),
        )

        # Raw unnormalized check for code 91/92 resolution
        task_raw = PECARNHeadTraumaTask(
            target="citbi",
            feature_set="all_clinical",
            gcs_14_15_only=True,
            normalize_features=False,
        )
        samples = ds.set_task(task_raw)
        assert len(samples) == 4  # PatNum 2 (GCS 13) excluded
        by_pid = {s["patient_id"]: s for s in samples}
        infant_feats = dict(
            zip(task_raw.feature_names, by_pid["pat_000001"]["features"].tolist())
        )
        # Skip code 92 when parent is 0 must resolve to 0.0, NOT NaN
        assert infant_feats["Hema_NonFrontal"] == 0.0
        assert infant_feats["LOC_Ge5Sec"] == 0.0
        assert infant_feats["VomitNbr"] == 0.0
        # Pre-verbal 91 resolves to 0.0
        assert infant_feats["HA_verb"] == 0.0
        assert infant_feats["HA_Severe"] == 0.0
        assert by_pid["pat_000001"]["sex"] == "M"
        assert by_pid["pat_000001"]["age_group"] == "<2y"
        assert by_pid["pat_000003"]["sex"] == "F"
        assert by_pid["pat_000003"]["age_group"] == "6-11y"

        # gcs_14_15_only=False retains GCS 13 row
        all_gcs = ds.set_task(
            PECARNHeadTraumaTask(gcs_14_15_only=False, normalize_features=False)
        )
        assert len(all_gcs) == 5

        # Age-stratum filter
        under_2_ds = ds.set_task(
            PECARNHeadTraumaTask(age_stratum="under_2", normalize_features=False)
        )
        assert len(under_2_ds) == 2
        two_plus_ds = ds.set_task(
            PECARNHeadTraumaTask(age_stratum="two_plus", normalize_features=False)
        )
        assert len(two_plus_ds) == 2

        # tbi_on_ct target keeps only encounters with recorded PosCT
        ct_ds = ds.set_task(
            PECARNHeadTraumaTask(target="tbi_on_ct", normalize_features=False)
        )
        assert len(ct_ds) == 3
        assert {s["patient_id"] for s in ct_ds} == {
            "pat_000003",
            "pat_000004",
            "pat_000005",
        }

        # TaskCard metadata present
        card = task_raw.task_card()
        assert len(card.features) == len(PECARN_ALL_CLINICAL_FEATURES)

    def test_decoder_edge_cases_and_validation_errors(self, tmp_path: Path):
        from pyhealth.tasks.pecarn_head_trauma import (
            _decode_age_months,
            _decode_age_two_plus,
            _decode_sex,
            _encode_head_trauma_row,
            _format_age_group,
            _to_pecarn_binary,
        )

        # Validation errors on invalid task parameters
        with pytest.raises(ValueError, match="target"):
            PECARNHeadTraumaTask(target="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="feature_set"):
            PECARNHeadTraumaTask(feature_set="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="age_stratum"):
            PECARNHeadTraumaTask(age_stratum="bad")  # type: ignore[arg-type]

        # Age, sex, binary, and special code decoders
        assert _decode_age_months({"AgeinYears": 5}) == 60.0
        assert math.isnan(_decode_age_months({"AgeInMonth": 999}))
        assert _decode_age_two_plus({"AgeTwoPlus": "< 2 years"}, float("nan")) == 0.0
        assert _decode_age_two_plus({"AgeTwoPlus": ">= 2 years"}, float("nan")) == 1.0
        assert _decode_age_two_plus({}, 30.0) == 1.0
        assert math.isnan(_decode_age_two_plus({}, float("nan")))

        assert _decode_sex("male") == (0.0, "M")
        assert _decode_sex("Female") == (1.0, "F")
        assert _decode_sex("other")[1] == "unknown"
        assert _format_age_group(36.0, 1.0) == "2-5y"
        assert _format_age_group(168.0, 1.0) == "12-17y"
        assert _format_age_group(float("nan"), 1.0) == ">=2y"
        assert _format_age_group(float("nan"), float("nan")) == "unknown"

        assert _to_pecarn_binary(True) == 1.0
        assert _to_pecarn_binary("yes") == 1.0
        assert _to_pecarn_binary("no") == 0.0
        assert math.isnan(_to_pecarn_binary(99))
        assert math.isnan(_to_pecarn_binary("invalid"))
        assert _to_pecarn_binary(92, not_applicable_value=0.0) == 0.0
        assert _to_pecarn_binary(91, preverbal_value=0.0) == 0.0

        # Row encoding branches: unclear SFxPalp, suspected LOC, frontal/non-frontal hema,
        # mild/moderate/severe headache, out-of-range GCS
        vals, items, _, _, stratum = _encode_head_trauma_row(
            {
                "AgeInMonth": 48,
                "Gender": "female",
                "GCSTotal": 99,
                "AMS": 1,
                "AMSAgitated": 1,
                "SFxPalp": 2,
                "SFxBas": 0,
                "Hema": 1,
                "HemaLoc": 1,
                "HemaSize": 2,
                "LOCSeparate": 2,
                "LocLen": 1,
                "High_impact_InjSev": 2,
                "ActNorm": 1,
                "Vomit": 0,
                "VomitNbr": 92,
                "HA_verb": 1,
                "HASeverity": 2,
            }
        )
        assert stratum == "two_plus"
        assert math.isnan(vals["GCSTotal"])
        assert vals["SFxPalp"] == 0.0
        assert vals["SFxPalp_Unclear"] == 1.0
        assert vals["Hema_NonFrontal"] == 0.0
        assert vals["LOC_Suspected"] == 1.0
        assert vals["LOC_Ge5Sec"] == 0.0
        assert vals["HA_Severe"] == 0.0
        assert vals["HASeverity_Ordinal"] == 2.0
        assert items["SFxPalp"] == 2

        # Direct CSV file passed as root, string PatNum, refresh_metadata=True
        csv_file = tmp_path / "custom_pecarn.csv"
        pd.DataFrame(
            [
                {**_base_under2_low_risk(), "PatNum": "ABC-1", "PosIntFinal": 0},
                {**_base_two_plus_low_risk(), "PatNum": "ABC-2", "PosIntFinal": 1},
                {**_base_two_plus_low_risk(), "PatNum": "ABC-3", "PosIntFinal": np.nan},
            ]
        ).to_csv(csv_file, index=False)
        ds = PECARNHeadTraumaDataset(
            root=csv_file,
            metadata_dir=str(tmp_path / "meta"),
            cache_dir=str(tmp_path / "cache"),
            refresh_metadata=True,
        )
        assert "pat_ABC-1" in ds.unique_patient_ids
        samples = ds.set_task(PECARNHeadTraumaTask(normalize_features=False))
        assert len(samples) == 2  # ABC-3 with missing PosIntFinal skipped

    def test_task_passes_pyhealth_leakage_checks(self, tmp_path: Path):
        cli = _load_cli_module()
        src_dir = tmp_path / "synthetic"
        cli.build_synthetic_pecarn_cohort(src_dir, n_patients=80, seed=7)
        ds = PECARNHeadTraumaDataset(
            root=src_dir,
            metadata_dir=str(tmp_path / "meta"),
            cache_dir=str(tmp_path / "cache"),
        )
        task = PECARNHeadTraumaTask(target="citbi", feature_set="all_clinical")
        split = PatientSplit(ratios=[0.7, 0.1, 0.2], seed=42)
        report = check_task(ds, task, split)
        # Only future-timestamp check is skipped for single-encounter ED rows
        for finding in report.findings:
            assert finding.status != "failed", finding


class TestRuleModelsAndBenchmark:
    """Verify rule models, Platt calibration, benchmark run, and CLI smoke test."""

    def test_rule_models_platt_and_trainer_guard(self):
        rows = []
        for idx in range(30):
            high = idx % 3 == 0
            items = (
                {**_base_under2_low_risk(), "GCSTotal": 14, "AMS": 1, "Seiz": 1}
                if high
                else _base_under2_low_risk()
            )
            rows.append(
                {
                    "patient_id": f"p{idx:02d}",
                    "features": [1.0 if high else 0.0],
                    "label": 1 if high else 0,
                    "rule_items": items,
                }
            )
        ds = create_sample_dataset(
            rows,
            input_schema={"features": "tensor"},
            output_schema={"label": "binary"},
        )
        loader = get_dataloader(ds, batch_size=10, shuffle=False)

        for cls in (PECARNRuleModel, CATCHRuleModel, CHALICERuleModel):
            raw_m = cls(ds, calibration="none").fit(loader)
            cal_m = cls(ds, calibration="platt").fit(loader)
            batch = next(iter(loader))
            raw_out = raw_m(**batch)
            cal_out = cal_m(**batch)
            assert raw_out["y_prob"].shape == (10, 1)
            assert cal_out["y_prob"].shape == (10, 1)
            assert float(cal_out["y_prob"][0]) > float(cal_out["y_prob"][1])
            # Trainer.train must refuse fit_outside_trainer models
            trainer = Trainer(model=raw_m, device="cpu", enable_logging=False)
            with pytest.raises(TypeError):
                trainer.train(train_dataloader=loader, epochs=1)

        with pytest.raises(ValueError, match="calibration"):
            PECARNRuleModel(ds, calibration="invalid")  # type: ignore[arg-type]

    def test_evaluate_and_compare_helpers(self):
        rng = np.random.default_rng(11)
        n = 120
        y = np.array([1] * 24 + [0] * (n - 24), dtype=float)
        p_rule = np.where(y == 1, 0.044, 0.0005)
        p_model = np.clip(
            np.where(y == 1, 0.25, 0.01) + rng.normal(0.0, 0.02, size=n),
            0.0001,
            0.99,
        )
        pids = [f"p{i:03d}" for i in range(n)]
        ages = ["<2y" if i % 2 == 0 else "6-11y" for i in range(n)]
        strata = ["under_2" if i % 2 == 0 else "two_plus" for i in range(n)]
        sexes = ["M" if i % 3 else "F" for i in range(n)]

        scalars, details = evaluate_head_trauma_predictions(
            y,
            p_rule,
            patient_ids=pids,
            age_groups=ages,
            age_strata=strata,
            sexes=sexes,
            n_boot=50,
            seed=42,
            min_count=5,
        )
        assert scalars["roc_auc"] == pytest.approx(1.0)
        assert "0.005" in details["cutoffs"]
        assert "0.02" in details["cutoffs"]
        assert "age_group" in details["subgroups"]
        assert "age_stratum" in details["subgroups"]
        assert "sex" in details["subgroups"]

        diff = compare_head_trauma_models(
            y, p_model, p_rule, groups=pids, n_boot=50, seed=42
        )
        assert "roc_auc" in diff and "pr_auc" in diff

    def test_benchmark_end_to_end_cache_and_privacy(self, tmp_path: Path):
        cli = _load_cli_module()
        data_root = tmp_path / "synthetic_pecarn"
        cli.build_synthetic_pecarn_cohort(data_root, n_patients=220, seed=42)

        models = (
            {
                "id": "pecarn_rule",
                "target": "pyhealth.benchmarks.PECARNRuleModel",
                "feature_set": "rule_inputs",
                "params": {"calibration": "none"},
            },
            {
                "id": "pecarn_rule_platt",
                "target": "pyhealth.benchmarks.PECARNRuleModel",
                "feature_set": "rule_inputs",
                "params": {"calibration": "platt"},
            },
            {
                "id": "catch_rule",
                "target": "pyhealth.benchmarks.CATCHRuleModel",
                "feature_set": "all_clinical",
                "params": {"calibration": "none"},
            },
            {
                "id": "chalice_rule",
                "target": "pyhealth.benchmarks.CHALICERuleModel",
                "feature_set": "all_clinical",
                "params": {"calibration": "none"},
            },
            {
                "id": "logreg_rule_inputs",
                "target": "pyhealth.models.LogisticRegression",
                "feature_set": "rule_inputs",
                "params": {"embedding_dim": 8},
            },
            {
                "id": "hist_gbm_all_clinical",
                "target": "pyhealth.benchmarks.TabularHistGBM",
                "feature_set": "all_clinical",
                "params": {"max_iter": 25, "max_depth": 3, "min_samples_leaf": 10},
            },
        )
        out_dir = tmp_path / "out"
        cache_dir = tmp_path / "cache"
        bm = PECARNHeadTraumaBenchmark(
            dataset_root=data_root,
            targets=("citbi",),
            age_strata=("all",),
            models=models,
            seeds=(42, 1337),
            epochs=3,
            batch_size=32,
            n_boot=40,
            min_count=5,
        )
        results = bm.run(cache_dir=cache_dir, output_dir=out_dir)
        assert len(results) == len(models)
        for ev, res in results.items():
            assert res.status == "success", res.metadata
            assert "roc_auc" in res.metrics
            assert "brier" in res.metrics
            assert set(res.metadata["seeds"].keys()) == {"42", "1337"}
            res_file = bm.run_output_dir(ev, out_dir) / "result.json"
            assert res_file.is_file()
            raw_text = res_file.read_text(encoding="utf-8")
            # Zero patient identifiers may appear in aggregate result artifacts
            assert "pat_1000" not in raw_text
            parsed = json.loads(raw_text)
            assert parsed["status"] == "success"
            assert "paired_vs_rules" in parsed["metadata"]["seeds"]["42"]["details"]

        # Cache reuse on second run
        cached = bm.run(cache_dir=cache_dir, output_dir=out_dir)
        for ev in bm.run_configs:
            assert bm.saved(ev, out_dir) is not None
            assert cached[ev].metrics == results[ev].metrics

        # Reject unknown evaluation
        with pytest.raises(ValueError, match="unknown evaluation"):
            bm.validate_evaluations([Evaluation({"dataset": "other"})])

    def test_age_stratified_benchmark_with_mlp_and_missing_rule_fallback(
        self, tmp_path: Path
    ):
        cli = _load_cli_module()
        data_root = tmp_path / "synthetic_strat"
        cli.build_synthetic_pecarn_cohort(data_root, n_patients=300, seed=13)
        models = (
            {
                "id": "pecarn_rule",
                "target": "pyhealth.benchmarks.PECARNRuleModel",
                "feature_set": "rule_inputs",
                "params": {"calibration": "none"},
            },
            {
                "id": "mlp_all_clinical",
                "target": "pyhealth.models.MLP",
                "feature_set": "all_clinical",
                "params": {"embedding_dim": 16, "hidden_dim": 16, "n_layers": 1},
            },
        )
        bm = PECARNHeadTraumaBenchmark(
            dataset_root=data_root,
            targets=("citbi",),
            age_strata=("under_2", "two_plus"),
            models=models,
            seeds=(42,),
            epochs=2,
            batch_size=32,
            n_boot=25,
            min_count=3,
        )
        res = bm.run(cache_dir=tmp_path / "cache", output_dir=tmp_path / "out")
        assert len(res) == 4
        for ev, item in res.items():
            assert item.status == "success", item.metadata
            assert ev.params["age_stratum"] in ("under_2", "two_plus")

        # Missing rule_items fallback uses fitted median prior without crashing
        ds = create_sample_dataset(
            [
                {"patient_id": "a", "features": [0.0], "label": 0, "rule_items": {}},
                {"patient_id": "b", "features": [1.0], "label": 1, "rule_items": {}},
            ],
            input_schema={"features": "tensor"},
            output_schema={"label": "binary"},
        )
        loader = get_dataloader(ds, batch_size=2, shuffle=False)
        model = PECARNRuleModel(ds).fit(loader)
        out = model(**next(iter(loader)))
        assert np.allclose(out["y_prob"].detach().cpu().numpy().ravel(), 0.009)

    def test_cli_synthetic_smoke(self, tmp_path: Path):
        cli = _load_cli_module()
        out_dir = tmp_path / "cli_out"
        rc = cli.main(
            [
                "--synthetic",
                "--n-synthetic",
                "160",
                "--models",
                "pecarn_rule",
                "hist_gbm_rule_inputs",
                "--seeds",
                "42",
                "--epochs",
                "2",
                "--n-boot",
                "20",
                "--min-count",
                "5",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        assert (
            out_dir / "pecarn_head_trauma" / "pecarn_head_trauma_citbi"
            / "pecarn_rule" / "result.json"
        ).is_file()
        assert (
            out_dir / "pecarn_head_trauma" / "pecarn_head_trauma_citbi"
            / "hist_gbm_rule_inputs" / "result.json"
        ).is_file()
