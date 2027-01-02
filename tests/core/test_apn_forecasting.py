# Author: Haixiang Tang (@hansontang)
# Description: Synthetic unit tests for the RQ5 APN PhysioNet 2012 benchmark.
"""Tests for :mod:`pyhealth.benchmarks.apn_forecasting`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from itertools import cycle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from pyhealth.benchmarks import (
    APN_PHYSIONET2012_REPORTED,
    ForecastPredictions,
    aggregate_multiseed_forecasts,
    build_apn_rq5_report,
    compare_apn_forecasts,
    format_port_report,
    load_port_results,
    run_apn_physionet2012_benchmark,
)

REPO = Path(__file__).resolve().parents[2]
COMMITTED_RESULT = (
    REPO
    / "examples"
    / "rq5"
    / "physionet2012"
    / "forecasting"
    / "apn"
    / "result.json"
)


def _toy_arrays():
    truth = np.array(
        [
            [[1.0, np.nan], [2.0, 3.0]],
            [[0.0, 4.0], [np.nan, np.nan]],
        ],
        dtype=np.float64,
    )
    apn_pred = np.array(
        [
            [[1.0, 9.0], [2.0, 3.0]],
            [[1.0, 4.0], [9.0, 9.0]],
        ],
        dtype=np.float64,
    )
    base_pred = np.array(
        [
            [[2.0, -5.0], [3.0, 4.0]],
            [[2.0, 6.0], [-5.0, -5.0]],
        ],
        dtype=np.float64,
    )
    return truth, apn_pred, base_pred


def test_pooled_mse_mae_and_unobserved_masking():
    truth, apn_pred, base_pred = _toy_arrays()
    apn = ForecastPredictions(0, ("p0", "p1"), truth, apn_pred)
    base = ForecastPredictions(0, ("p0", "p1"), truth, base_pred)
    res = compare_apn_forecasts(apn, base, draws=100, bootstrap_seed=7)

    # 5 observed targets total:
    # p0 has 3 observed targets (errors 0, 0, 0 for APN; 1, 1, 1 for base).
    # p1 has 2 observed targets (errors 1, 0 for APN; 2, 2 for base).
    assert res["mse"]["reproduction"] == pytest.approx(1.0 / 5.0)
    assert res["mae"]["reproduction"] == pytest.approx(1.0 / 5.0)
    assert res["mse"]["baseline"] == pytest.approx((3.0 + 8.0) / 5.0)
    assert res["mae"]["baseline"] == pytest.approx((3.0 + 4.0) / 5.0)
    assert res["mse"]["reported"] == APN_PHYSIONET2012_REPORTED["mse"]
    assert res["mae"]["reported"] == APN_PHYSIONET2012_REPORTED["mae"]
    assert res["mse"]["gap_to_reported"] == pytest.approx(
        1.0 / 5.0 - APN_PHYSIONET2012_REPORTED["mse"]
    )
    assert res["mse"]["gap_to_baseline"] == pytest.approx(-10.0 / 5.0)
    assert res["mse"]["gap_to_baseline_upper"] < 0.0


def test_pair_by_patient_order_and_null_byte_keys():
    truth, apn_pred, base_pred = _toy_arrays()
    for second in ("p1", "p0\0"):
        apn = ForecastPredictions(0, ("p0", second), truth, apn_pred)
        reversed_base = ForecastPredictions(
            0, (second, "p0"), truth[::-1], base_pred[::-1]
        )
        r_rev = compare_apn_forecasts(
            apn, reversed_base, draws=64, bootstrap_seed=3
        )
        r_same = compare_apn_forecasts(
            apn,
            ForecastPredictions(0, ("p0", second), truth, base_pred),
            draws=64,
            bootstrap_seed=3,
        )
        assert r_rev == r_same
        self_cmp = compare_apn_forecasts(
            apn,
            ForecastPredictions(
                0, (second, "p0"), truth[::-1], apn_pred[::-1]
            ),
            draws=64,
            bootstrap_seed=3,
        )
        assert self_cmp["mse"]["gap_to_baseline"] == 0.0
        assert self_cmp["mse"]["gap_to_baseline_lower"] == 0.0
        assert self_cmp["mse"]["gap_to_baseline_upper"] == 0.0


def test_paired_bootstrap_preserves_patient_multiplicity():
    ids = ("a", "b", "c")
    # 1 observed target per patient: squared errors (0, 1, 4) vs (1, 1, 1).
    truth = np.zeros((3, 1, 1), dtype=np.float64)
    apn = ForecastPredictions(
        0, ids, truth, np.array([[[0.0]], [[1.0]], [[2.0]]])
    )
    base = ForecastPredictions(
        0, ids, truth, np.array([[[1.0]], [[1.0]], [[1.0]]])
    )
    # Draw [0, 0, 2]: APN MSE = 4/3, base MSE = 1 -> gap = +1/3.
    # Draw [0, 1, 1]: APN MSE = 2/3, base MSE = 1 -> gap = -1/3.
    with patch.object(np.random, "default_rng") as factory:
        factory.return_value.integers.side_effect = cycle(
            [np.array([[0, 0, 2], [0, 1, 1]])]
        )
        res = compare_apn_forecasts(apn, base, draws=2)
    assert res["mse"]["gap_to_baseline"] == pytest.approx(2.0 / 3.0)
    assert res["mse"]["gap_to_baseline_lower"] == pytest.approx(
        -1.0 / 3.0 + 0.025 * (2.0 / 3.0)
    )
    assert res["mse"]["gap_to_baseline_upper"] == pytest.approx(
        1.0 / 3.0 - 0.025 * (2.0 / 3.0)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": 1},
        {"seed": True},
        {"patients": ("p0", "p0")},
        {"patients": ("p0", "p2")},
        {"patients": ("p0", " ")},
        {"patients": ("p0",)},
        {"truth": np.zeros((2, 2, 2))},
        {"truth": np.full((2, 2, 2), np.nan)},
        {"truth": np.array([[[np.inf, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])},
        {"predictions": np.full((2, 2, 2), np.nan)},
        {"predictions": np.full((2, 2, 2), np.inf)},
        {"predictions": np.zeros((2, 1, 2))},
    ],
)
def test_reject_invalid_or_unpaired_inputs(changes):
    truth, apn_pred, base_pred = _toy_arrays()
    apn = ForecastPredictions(0, ("p0", "p1"), truth, apn_pred)
    base = ForecastPredictions(0, ("p0", "p1"), truth, base_pred)
    if "patients" in changes and len(changes["patients"]) == 1:
        bad = ForecastPredictions(
            0, ("p0",), truth[:1], base_pred[:1]
        )
    else:
        bad = base._replace(**changes)
    with pytest.raises(ValueError):
        compare_apn_forecasts(apn, bad, draws=10)


def test_reject_invalid_draws_and_empty_multiseed():
    truth, apn_pred, base_pred = _toy_arrays()
    apn = ForecastPredictions(0, ("p0", "p1"), truth, apn_pred)
    base = ForecastPredictions(0, ("p0", "p1"), truth, base_pred)
    with pytest.raises(ValueError, match="bootstrap draws"):
        compare_apn_forecasts(apn, base, draws=1)
    with pytest.raises(ValueError, match="at least one"):
        aggregate_multiseed_forecasts([])
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate_multiseed_forecasts([(apn, base), (apn, base)], draws=10)


def test_multiseed_aggregation_and_port_report_integration(tmp_path):
    truth, apn_pred, base_pred = _toy_arrays()
    pairs = [
        (
            ForecastPredictions(s, ("p0", "p1"), truth, apn_pred + 0.01 * s),
            ForecastPredictions(s, ("p0", "p1"), truth, base_pred + 0.01 * s),
        )
        for s in (0, 1, 2)
    ]
    agg = aggregate_multiseed_forecasts(pairs, draws=64, bootstrap_seed=11)
    assert agg["seeds"] == [0, 1, 2]
    assert agg["n_patients"] == 2
    assert agg["n_observed_targets"] == 5
    assert agg["summary"]["mse"]["winner"] == "reproduction"
    assert agg["summary"]["mse"]["direction"] == "lower"
    assert (
        agg["bootstrap_95"]["mse"]["reproduction_minus_baseline"][0]
        <= agg["bootstrap_95"]["mse"]["reproduction_minus_baseline"][1]
    )

    report = build_apn_rq5_report(
        agg,
        commit="deadbeef",
        samples={"train": 10, "validation": 2, "test": 2},
        training={"model": "pyhealth.models.APN", "epochs": 2},
        baseline_info={"model": "pyhealth.models.GRUForecaster"},
        deviations=["Synthetic check."],
    )
    out = tmp_path / "physionet2012" / "forecasting" / "apn" / "result.json"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps(report), encoding="utf-8")

    rows = load_port_results(tmp_path, {"Signals": ["physionet2012"]})
    assert len(rows) == 2
    assert {r["metric"] for r in rows} == {"mse", "mae"}
    assert all(r["domain"] == "Signals" for r in rows)
    assert all(r["direction"] == "lower" for r in rows)
    assert all(r["seeds"] == 3 for r in rows)
    table = format_port_report(rows)
    assert "## Signals" in table
    assert "Synthetic check." in table


def test_end_to_end_synthetic_benchmark_runner(tmp_path):
    from pyhealth.datasets import create_sample_dataset

    rng = np.random.default_rng(42)

    def make_split(prefix: str, n: int):
        rows = []
        for i in range(n):
            x = rng.normal(size=(8, 3)).astype(np.float32)
            x[0, 1] = np.nan
            y = rng.normal(size=(2, 3)).astype(np.float32)
            y[1, 2] = np.nan
            rows.append(
                {
                    "patient_id": f"{prefix}{i}",
                    "x": x,
                    "x_time": np.arange(8, dtype=np.float32) / 10.0,
                    "y_time": np.array([8.0, 9.0], dtype=np.float32) / 10.0,
                    "y": y,
                }
            )
        return create_sample_dataset(
            rows,
            input_schema={
                "x": "tensor",
                "x_time": "tensor",
                "y_time": "tensor",
            },
            output_schema={"y": "tensor"},
        )

    out_path = tmp_path / "physionet2012" / "forecasting" / "apn" / "result.json"
    report = run_apn_physionet2012_benchmark(
        make_split("tr", 8),
        make_split("va", 4),
        make_split("te", 4),
        seeds=(0, 1),
        device="cpu",
        max_epochs=2,
        patience=2,
        batch_size=4,
        apn_params={"hidden_dim": 8, "num_patches": 2, "time_dim": 4},
        gru_hidden_dim=8,
        gru_lrs=(1e-3, 3e-3),
        bootstrap_draws=30,
        commit="testsha",
        output_path=out_path,
    )
    assert out_path.is_file()
    raw = out_path.read_text(encoding="utf-8")
    # Aggregate-only: no patient identifiers leak into saved JSON.
    for pid in ("tr0", "va0", "te0", "te3"):
        assert pid not in raw
    for metric in ("mse", "mae"):
        assert np.isfinite(report["summary"][metric]["reproduction"])
        assert np.isfinite(report["summary"][metric]["baseline"])
    assert "linear_forecaster" in report["extra_baselines"]
    assert "last_value_forecaster" in report["extra_baselines"]
    rows = load_port_results(tmp_path, {"Signals": ["physionet2012"]})
    assert len(rows) == 2


def test_committed_rq5_result_valid_for_port_report():
    assert COMMITTED_RESULT.is_file()
    data = json.loads(COMMITTED_RESULT.read_text(encoding="utf-8"))
    assert len(data["seeds"]) == 5
    assert data["samples"]["test"] > 1000
    assert "train_only_standardization" in data["sensitivity_checks"]
    # Verify port_report loads the committed file cleanly.
    rows = load_port_results(
        REPO / "examples" / "rq5", {"Signals": ["physionet2012"]}
    )
    assert len(rows) == 2
    assert {r["metric"] for r in rows} == {"mse", "mae"}
    assert all(r["seeds"] == 5 for r in rows)


def test_cli_help_runs():
    script = REPO / "examples" / "rq5" / "run_apn_physionet2012.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "--standardization" in proc.stdout
