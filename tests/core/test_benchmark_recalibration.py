"""Unit and integration tests for RQ3 new-site recalibration (BTY-94)."""

from __future__ import annotations

import json
import math
import random

import pytest
import torch

from pyhealth.benchmarks import (
    RECALIBRATION_METHODS,
    NewSiteRecalibrationBenchmark,
    RecalibrationCurveReport,
    evaluate_recalibration_curve,
    split_target_patients,
    subsample_target_calibration_patients,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import LogisticRegression
from pyhealth.trainer import Trainer

CODES = [f"dx-{i}" for i in range(10)]
RISK = {"dx-0", "dx-1"}


def _make_site_dataset(n: int, intercept: float, slope: float, seed: int, prefix: str, ref=None):
    rng = random.Random(seed)
    samples = []
    for i in range(n):
        codes = rng.sample(CODES, k=rng.randint(2, 4))
        n_risk = len(RISK.intersection(codes))
        logit = intercept + slope * (1.2 * n_risk - 0.6)
        p = 1.0 / (1.0 + math.exp(-logit))
        samples.append(
            {
                "patient_id": f"{prefix}-{i}",
                "visit_id": f"{prefix}-{i}",
                "conditions": codes,
                "label": int(rng.random() < p),
            }
        )
    kwargs = {}
    if ref is not None:
        kwargs = {
            "input_processors": ref.input_processors,
            "output_processors": ref.output_processors,
        }
    return create_sample_dataset(
        samples=samples,
        input_schema={"conditions": "sequence"},
        output_schema={"label": "binary"},
        dataset_name=prefix,
        **kwargs,
    )


class TestTargetPatientSplits:
    def test_split_is_patient_disjoint_and_deterministic(self):
        ds = _make_site_dataset(120, -1.0, 1.0, seed=0, prefix="site")
        cal1, test1 = split_target_patients(ds, test_ratio=0.5, seed=42)
        cal2, test2 = split_target_patients(ds, test_ratio=0.5, seed=42)

        assert cal1 == cal2
        assert test1 == test2
        assert not (set(cal1) & set(test1))
        assert set(cal1) | set(test1) == set(ds.patient_to_index.keys())

    def test_nested_calibration_prefixes(self):
        ds = _make_site_dataset(200, -1.0, 1.0, seed=1, prefix="site")
        cal_pool, _ = split_target_patients(ds, test_ratio=0.5, seed=7)
        s25 = subsample_target_calibration_patients(cal_pool, 25)
        s50 = subsample_target_calibration_patients(cal_pool, 50)
        s100 = subsample_target_calibration_patients(cal_pool, 100)

        assert len(s25) == 25
        assert len(s50) == 50
        assert len(s100) == 100
        assert s50[:25] == s25
        assert s100[:50] == s50


class TestRecalibrationCurve:
    def test_recalibration_reduces_ece_under_prevalence_shift(self):
        torch.manual_seed(0)
        src = _make_site_dataset(600, intercept=-2.2, slope=1.1, seed=10, prefix="src")
        tgt = _make_site_dataset(600, intercept=-0.4, slope=0.8, seed=20, prefix="tgt", ref=src)

        model = LogisticRegression(dataset=src)
        Trainer(model=model, enable_logging=False).train(
            train_dataloader=get_dataloader(src, batch_size=64, shuffle=True),
            epochs=8,
        )
        # Base model weights, training mode, and requires_grad flags are preserved
        model.train()
        weight_snapshot = [p.detach().clone() for p in model.parameters()]

        report = evaluate_recalibration_curve(
            model,
            tgt,
            budgets=(25, 100, 250),
            methods=RECALIBRATION_METHODS,
            seeds=(42, 1337),
            n_bootstrap=20,
            ece_bins=10,
        )
        assert isinstance(report, RecalibrationCurveReport)
        uncal_ece = report.curves["uncalibrated"]["250"]["metrics"]["ECE"]["mean"]
        int_entry = report.curves["logistic_intercept"]["250"]
        int_ece = int_entry["metrics"]["ECE"]["mean"]
        is_ece = report.curves["logistic_intercept_slope"]["250"]["metrics"]["ECE"]["mean"]

        assert int_ece < uncal_ece
        assert is_ece < uncal_ece
        # Verify headline ECE recovery fraction formula and AU-ECE summary
        expected_rec = (uncal_ece - int_ece) / uncal_ece
        assert abs(int_entry["ece_recovery_fraction"] - expected_rec) < 1e-5
        assert report.summary["logistic_intercept"]["au_ece_curve"] is not None
        assert report.summary["logistic_intercept"]["au_ece_curve"] < report.summary["uncalibrated"]["au_ece_curve"]
        # Verify patient-clustered bootstrap 95% CIs exist for all reported CI metrics
        for mk in ("ECE", "brier", "roc_auc", "pr_auc"):
            ci = int_entry["bootstrap_ci_95"][mk]
            assert ci["lower_mean"] <= ci["upper_mean"]

        # Recalibration is monotonic in logits, so AUROC must stay preserved
        uncal_auc = report.curves["uncalibrated"]["250"]["metrics"]["roc_auc"]["mean"]
        int_auc = int_entry["metrics"]["roc_auc"]["mean"]
        assert abs(uncal_auc - int_auc) < 1e-4

        # Base model weights, training mode, and requires_grad flags are restored
        assert model.training
        for prev, curr in zip(weight_snapshot, model.parameters()):
            assert torch.allclose(prev, curr.detach())
            assert curr.requires_grad

    def test_handles_single_class_tiny_budget_gracefully(self):
        torch.manual_seed(0)
        src = _make_site_dataset(300, intercept=-1.5, slope=1.0, seed=1, prefix="src")
        # Target site with all-zero labels forces single-class calibration error
        tgt = _make_site_dataset(100, intercept=-20.0, slope=0.0, seed=2, prefix="tgt0", ref=src)

        model = LogisticRegression(dataset=src)
        Trainer(model=model, enable_logging=False).train(
            train_dataloader=get_dataloader(src, batch_size=64, shuffle=True),
            epochs=3,
        )
        report = evaluate_recalibration_curve(
            model, tgt, budgets=(10,), methods=("uncalibrated", "logistic_intercept"), seeds=(42,), n_bootstrap=0
        )
        assert report.curves["logistic_intercept"]["10"]["n_seeds_skipped"] == 1
        assert report.curves["logistic_intercept"]["10"]["n_seeds_evaluated"] == 0

    def test_benchmark_writes_aggregate_only_result_json(self, tmp_path):
        src_tr = _make_site_dataset(300, intercept=-2.0, slope=1.0, seed=3, prefix="str")
        src_te = _make_site_dataset(150, intercept=-2.0, slope=1.0, seed=4, prefix="ste", ref=src_tr)
        tgt = _make_site_dataset(300, intercept=-0.5, slope=0.8, seed=5, prefix="tgt", ref=src_tr)

        bench = NewSiteRecalibrationBenchmark(
            budgets=(25, 100),
            seeds=(42,),
            epochs=4,
            n_bootstrap=10,
            ece_bins=10,
        )
        report = bench.run_model(
            model_id="logistic_regression",
            model_factory=lambda ds: LogisticRegression(dataset=ds),
            source_train=src_tr,
            source_test=src_te,
            target_dataset=tgt,
            dataset_name="synthetic_site_shift",
            task_name="site_a_to_site_b",
            output_dir=tmp_path,
        )
        out_file = tmp_path / "synthetic_site_shift" / "site_a_to_site_b" / "logistic_regression" / "result.json"
        assert out_file.is_file()
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        assert payload["bounty"] == "BTY-94"
        assert payload["protocol"] == "rq3_new_site_recalibration"
        assert "ECE" in payload["source_in_distribution"]
        # Verify zero patient IDs appear anywhere in serialized output
        serialized = out_file.read_text(encoding="utf-8")
        for prefix in ("str-", "ste-", "tgt-"):
            assert prefix not in serialized
        assert report.summary["logistic_intercept"]["best_ece"] is not None

    def test_validation_budget_clamp_and_negative_slope_counting(self):
        torch.manual_seed(7)
        src = _make_site_dataset(300, intercept=-1.0, slope=1.5, seed=11, prefix="src")
        # Inverted target slope forces LogisticRecalibration to fit a negative slope
        tgt = _make_site_dataset(120, intercept=0.0, slope=-1.5, seed=12, prefix="tgt", ref=src)

        # Clamping when requested budget exceeds available calibration pool
        cal_pool, _ = split_target_patients(tgt, test_ratio=0.5, seed=0)
        clamped = subsample_target_calibration_patients(cal_pool, len(cal_pool) + 50)
        assert clamped == list(cal_pool)

        # Argument validation errors
        with pytest.raises(ValueError, match="test_ratio"):
            split_target_patients(tgt, test_ratio=1.0, seed=0)
        with pytest.raises(ValueError, match="n_patients"):
            subsample_target_calibration_patients(cal_pool, 0)

        model = LogisticRegression(dataset=src)
        Trainer(model=model, enable_logging=False).train(
            train_dataloader=get_dataloader(src, batch_size=64, shuffle=True),
            epochs=6,
        )
        with pytest.raises(ValueError, match="Unknown recalibration method"):
            evaluate_recalibration_curve(
                model, tgt, budgets=(25,), methods=("not_a_method",), seeds=(42,), n_bootstrap=0
            )

        report = evaluate_recalibration_curve(
            model,
            tgt,
            budgets=(40,),
            methods=("uncalibrated", "logistic_intercept_slope"),
            seeds=(42,),
            n_bootstrap=0,
        )
        entry = report.curves["logistic_intercept_slope"]["40"]
        assert entry["n_seeds_evaluated"] == 1
        assert entry["n_negative_slope_fits"] == 1

    def test_bootstrap_clusters_by_patient_id(self):
        import numpy as np

        from pyhealth.benchmarks.recalibration import _compute_binary_calibration_metrics

        # Repeat 20 patients 10 times each (200 rows) with identical per-patient outcomes.
        # Patient-clustered bootstrap resamples 20 clusters and yields wider CIs than
        # unclustered row-level resampling over 200 independent rows.
        base_y = np.array([0, 1] * 10, dtype=float)
        base_p = np.linspace(0.1, 0.9, 20)
        y_true = np.repeat(base_y, 10)
        y_prob = np.repeat(base_p, 10)
        clustered_groups = np.repeat(np.arange(20), 10)
        row_groups = np.arange(len(y_true))

        _, ci_clustered = _compute_binary_calibration_metrics(
            y_true, y_prob, groups=clustered_groups, n_bootstrap=200, seed=42, ece_bins=10
        )
        _, ci_rows = _compute_binary_calibration_metrics(
            y_true, y_prob, groups=row_groups, n_bootstrap=200, seed=42, ece_bins=10
        )
        clustered_width = ci_clustered["brier"]["upper"] - ci_clustered["brier"]["lower"]
        row_width = ci_rows["brier"]["upper"] - ci_rows["brier"]["lower"]
        assert clustered_width > row_width * 1.5
