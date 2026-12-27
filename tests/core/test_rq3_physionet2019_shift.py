"""Tests for the BTY-91 shift runner, on synthetic PhysioNet 2019 stays."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pyhealth.datasets import PhysioNet2019Dataset
from pyhealth.datasets.physionet2019 import DYNAMIC_VARIABLES, STATIC_VARIABLES

RUNNER = (
    Path(__file__).resolve().parents[2]
    / "leaderboard/research/rq3/physionet2019/run_shift.py"
)
HEADER = list(DYNAMIC_VARIABLES) + list(STATIC_VARIABLES) + ["ICULOS", "SepsisLabel"]


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_shift", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_stay(path: Path, hours: int, onset: int | None, rng) -> None:
    """One stay: HR and Temp every hour, Lactate every third hour."""
    lines = ["|".join(HEADER)]
    for hour in range(1, hours + 1):
        row = dict.fromkeys(HEADER, "NaN")
        row.update(Age=60, Gender=1, Unit1=1, Unit2=0, HospAdmTime=-1.0, ICULOS=hour)
        septic = onset is not None
        row["HR"] = round(rng.normal(95 if septic else 80, 5), 1)
        row["Temp"] = round(rng.normal(37.0, 0.4), 2)
        if hour % 3 == 0:
            row["Lactate"] = round(rng.normal(2.5 if septic else 1.2, 0.3), 2)
        row["SepsisLabel"] = int(septic and hour >= onset)
        lines.append("|".join(str(row[c]) for c in HEADER))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """Sixty stays per hospital, a third of them septic with onset after hour 4."""
    root = tmp_path_factory.mktemp("physionet2019")
    rng = np.random.default_rng(0)
    for hospital, first in (("A", 1), ("B", 100001)):
        for k in range(60):
            onset = 5 + k % 4 if k % 3 == 0 else None
            _write_stay(
                root / f"training_set{hospital}" / f"p{first + k:06d}.psv",
                hours=8 + k % 5,
                onset=onset,
                rng=rng,
            )
    return root


def test_split_holds_out_the_target_hospital(runner):
    hospitals = {f"a{i}": "A" for i in range(20)} | {f"b{i}": "B" for i in range(10)}
    patient_to_index = {pid: [i] for i, pid in enumerate(hospitals)}
    split = runner.HospitalShiftSplit(hospitals, "B", seed=1)
    parts = split.split_indices(patient_to_index)
    assert [len(p) for p in parts] == [16, 2, 2, 10]
    assert set(parts[3]) == {patient_to_index[f"b{i}"][0] for i in range(10)}
    assert len(np.unique(np.concatenate(parts))) == 30
    assert split.to_dict()["target"] == "B"


def test_scores_add_prevalence_and_lift(runner):
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.2).astype(int)
    p = np.clip(0.2 + 0.3 * (y - 0.2) + rng.normal(0, 0.15, 200), 0.01, 0.99)
    out = runner.scores(y, p)
    assert out["prevalence"] == pytest.approx(y.mean())
    assert out["pr_auc_lift"] == pytest.approx(out["pr_auc"] / y.mean())
    assert set(runner.METRICS) <= set(out)
    bounds = runner.bootstrap_intervals(y, p, seed=0, n_boot=50)
    assert set(bounds) == set(out)
    assert all(lo <= hi for lo, hi in bounds.values())


def test_intervals_skip_infinite_resamples(runner):
    # Perfectly separated classes give an infinite calibration slope.
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.1, 0.2, 0.8, 0.9])
    bounds = runner.bootstrap_intervals(y, p, seed=0, n_boot=30)
    assert all(np.isfinite(lo) and np.isfinite(hi) for lo, hi in bounds.values())


def test_series_task_and_summaries(runner, root, tmp_path):
    dataset = PhysioNet2019Dataset(root=str(root), cache_dir=str(tmp_path / "cache"))
    hospitals = runner.patient_hospitals(dataset)
    assert sorted(set(hospitals.values())) == ["A", "B"]
    task = runner.SepsisSeries(max_stay_hours=None, clean_clinical_units=True)
    parts = dataset.set_task(
        task, split=runner.HospitalShiftSplit(hospitals, "B", seed=42)
    )
    assert len(parts) == 4
    train, _, _, shifted = parts
    assert {str(shifted[i]["hospital"]) for i in range(len(shifted))} == {"B"}
    assert {str(train[i]["hospital"]) for i in range(len(train))} == {"A"}
    features = runner.summary_features(train)
    assert features.shape == (len(train), 5 * len(DYNAMIC_VARIABLES))
    assert np.isfinite(features).all()


def test_run_writes_one_result_per_model(runner, root, tmp_path):
    out = tmp_path / "results"
    args = runner.parse_args(
        [
            "--root", str(root),
            "--cache-dir", str(tmp_path / "cache"),
            "--work-dir", str(tmp_path / "work"),
            "--output-dir", str(out),
            "--seeds", "42",
            "--n-boot", "20",
            "--epochs", "1",
        ]
    )
    runner.run(args)
    for model in ("length_only", "summary_lr", "rnn_gru"):
        result = json.loads((out / "sepsis_a_to_b" / model / "result.json").read_text())
        metrics = result["metrics"]
        for part in ("in_dist", "shifted", "change"):
            assert f"{part}/roc_auc" in metrics
        seed = result["metadata"]["seeds"]["42"]
        assert seed["n"]["shifted"] == 60
        assert seed["intervals"]["shifted/roc_auc"][0] <= seed["intervals"]["shifted/roc_auc"][1]
        assert result["metadata"]["protocol"]["processors_fit_on"] == "train"
