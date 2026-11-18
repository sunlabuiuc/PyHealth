"""Metric, partition and offline execution checks for the GRAFT example.

Contributors (UIUC CS598 Deep Learning for Healthcare):
Shiyuan Wang (NetID: shiyuan8; GitHub: Saran-Wang).
Kyle Cruz (NetID: kcruz27; GitHub: kcruz27).
Dangelo Feliciano (NetID: dfeli3; GitHub: dangelofeli).

Paper: GRAFT: Decoupling Ranking and Calibration for Survival Analysis.
https://proceedings.mlr.press/v340/ashhad26a.html
"""

import copy
import json

import numpy as np
import pytest
import torch

from examples.gbsg_survival_graft import (
    ablation_main,
    evaluate_survival,
    integrated_brier_training_km,
    main,
    split_samples,
    synthetic_samples,
)


def test_ablation_command_pairs_all_five_arms(tmp_path):
    pytest.importorskip("lifelines")
    pytest.importorskip("torchsort")
    report = ablation_main(
        [
            "--ablation",
            "--epochs",
            "1",
            "--synthetic-samples",
            "64",
            "--threads",
            "1",
            "--output-dir",
            str(tmp_path / "ablation"),
        ]
    )
    assert set(report["arms"]) == {
        "full_penalty_0",
        "full_penalty_0.001",
        "full_penalty_0.01",
        "full_penalty_0.1",
        "linear_penalty_0.01",
    }
    configs = []
    for name in report["arms"]:
        metadata = json.loads((tmp_path / "ablation" / name / "run.json").read_text())
        configs.append(metadata["config"])
    assert [c["reg_weight"] for c in configs] == [0.0, 0.001, 0.01, 0.1, 0.01]
    assert [c["linear_only"] for c in configs] == [False, False, False, False, True]
    assert (tmp_path / "ablation/ablation.json").exists()


def test_c_index_direction_and_equal_duration_conventions():
    pytest.importorskip("lifelines")
    from pyhealth.datasets import create_sample_dataset

    records = [
        {
            "patient_id": str(i),
            "features": [score],
            "duration": [time],
            "event": [event],
        }
        for i, (score, time, event) in enumerate(
            [(1.0, 1.0, 1.0), (0.0, 1.0, 0.0), (2.0, 2.0, 1.0)]
        )
    ]
    ds = create_sample_dataset(
        records, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"}
    )

    class FixedScores:
        def predict_score(self, x):
            return x

        def predict_survival(self, x, times):
            return torch.full((len(x), len(times)), 0.5, dtype=torch.float64)

    result = evaluate_survival(FixedScores(), ds, ds, 5)
    assert result["harrell_c_index"] == 0.5
    assert result["pyhealth_harrell_c_index"] == 1.0


def test_brier_against_hand_calculation():
    pytest.importorskip("lifelines")
    # Training censor survival: G(1)=1, G(2)=2/3.
    result = integrated_brier_training_km(
        np.array([1.0, 2.0, 4.0, 5.0]),
        np.array([1, 0, 1, 1]),
        np.array([1.0, 3.0]),
        np.array([1, 0]),
        np.array([[0.2, 0.1], [0.8, 0.6]]),
        np.array([1.0, 2.0]),
    )
    np.testing.assert_allclose(result["brier_scores"], [0.04, 0.125])
    assert result["ibs"] == pytest.approx(0.0825)


def test_brier_matches_original_loop_and_clips_unsupported_tail():
    pytest.importorskip("lifelines")
    from lifelines import KaplanMeierFitter

    train_t, train_e = np.array([1.0, 2.0, 4.0, 5.0]), np.array([1, 0, 1, 0])
    t, e = np.array([1.0, 3.0, 6.0]), np.array([1, 0, 1])
    grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    s = np.array(
        [
            [0.4, 0.3, 0.2, 0.1, 0.05, 0.01],
            [0.9, 0.8, 0.6, 0.4, 0.3, 0.2],
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        ]
    )
    result = integrated_brier_training_km(train_t, train_e, t, e, s, grid)
    km = KaplanMeierFitter().fit(train_t, 1 - train_e)
    brier, kept = [], []
    for i, time in enumerate(grid):
        g = float(km.survival_function_at_times(min(time, train_t.max())).iloc[0])
        if g < 0.01:
            continue
        value = 0.0
        for j in range(len(t)):
            if t[j] <= time and e[j] == 1:
                gj = float(km.survival_function_at_times(t[j]).iloc[0])
                if gj > 0.01:
                    value += s[j, i] ** 2 / gj
            elif t[j] > time:
                value += (1 - s[j, i]) ** 2 / g
        brier.append(value / len(t))
        kept.append(time)
    np.testing.assert_allclose(result["brier_scores"], brier)
    assert result["grid_points_retained"] == 4
    assert result["ibs"] == pytest.approx(
        np.trapezoid(brier, kept) / (kept[-1] - kept[0])
    )


def test_unsupported_brier_returns_null_and_bad_curves_raise():
    pytest.importorskip("lifelines")
    args = (
        np.array([1.0, 2.0]),
        np.array([0, 0]),
        np.array([3.0, 4.0]),
        np.array([1, 0]),
    )
    result = integrated_brier_training_km(*args, np.ones((2, 2)), np.array([3.0, 4.0]))
    assert result["ibs"] is None and result["grid_points_retained"] == 0
    with pytest.raises(ValueError, match="survival"):
        integrated_brier_training_km(*args, np.full((2, 2), 2.0), np.array([3.0, 4.0]))


def test_grouped_partition_reproducible_and_duplicates_stay_together():
    raw = synthetic_samples(80, 1)
    duplicate = copy.deepcopy(raw[0])
    duplicate["patient_id"] = "duplicate"
    raw.append(duplicate)
    parts, meta = split_samples(raw, "grouped", 42, 1)
    _, again = split_samples(raw, "grouped", 42, 1)
    assert meta == again
    memberships = [
        set(meta["split_source_ids"][name]) for name in ["train", "valid", "test"]
    ]
    assert sum(map(len, parts)) == len(raw)
    assert set.union(*memberships) == {s["patient_id"] for s in raw}
    assert not memberships[0] & memberships[1]
    assert not memberships[0] & memberships[2]
    assert not memberships[1] & memberships[2]
    assert any({raw[0]["patient_id"], "duplicate"} <= group for group in memberships)


def test_fold_normalization_is_training_only():
    from sklearn.model_selection import KFold

    raw = synthetic_samples(90, 1)
    _, meta = split_samples(raw, "graft-cv", 42, 2)
    outer_pool, test = list(KFold(3, shuffle=True, random_state=42).split(raw))[1]
    assert meta["split_source_ids"]["test"] == [raw[i]["patient_id"] for i in test]
    assert len(outer_pool) == meta["counts"]["train"] + meta["counts"]["valid"]
    train_ids = set(meta["split_source_ids"]["train"])
    expected = np.array([s["features"] for s in raw if s["patient_id"] in train_ids])
    np.testing.assert_allclose(meta["preprocessing"]["feature_mean"], expected.mean(0))
    changed = copy.deepcopy(raw)
    for s in changed:
        if s["patient_id"] not in train_ids:
            s["features"] = [x * 100 + 50 for x in s["features"]]
    _, altered = split_samples(changed, "graft-cv", 42, 2)
    assert altered["preprocessing"] == meta["preprocessing"]


def test_offline_example_end_to_end(tmp_path):
    pytest.importorskip("lifelines")
    pytest.importorskip("torchsort")
    result = main(
        [
            "--epochs",
            "2",
            "--synthetic-samples",
            "64",
            "--threads",
            "1",
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    assert 0 <= result["harrell_c_index"] <= 1
    assert 0 <= result["pyhealth_harrell_c_index"] <= 1
    assert result["ibs"] is not None and np.isfinite(result["ibs"])
    assert (tmp_path / "run/graft.pt").exists()
    saved = json.loads((tmp_path / "run/results.json").read_text())
    assert saved == result
    metadata = json.loads((tmp_path / "run/run.json").read_text())
    assert metadata["source"]["source"] == "synthetic"
    assert metadata["preprocessing"]["fitted_on"] == "train only"
    repeated = main(
        [
            "--epochs",
            "2",
            "--synthetic-samples",
            "64",
            "--threads",
            "1",
            "--output-dir",
            str(tmp_path / "repeat"),
        ]
    )
    for key in ["harrell_c_index", "ibs", "selected_validation_loss", "gate_values"]:
        assert repeated[key] == result[key]
    with pytest.raises(FileExistsError):
        main(["--output-dir", str(tmp_path / "run")])
