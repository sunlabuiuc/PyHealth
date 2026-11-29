"""Checks that configuration selection cannot use held-out test scores.

Authors: Xiangwen Wang (xw120@illinois.edu), Qichang Liu (qichang4@illinois.edu).
Paper: Contrastive Pretraining for Stress Detection with Multimodal Wearable
Sensor Data and Surveys (Yang, Yu, and Sano, CHIL 2025).
https://proceedings.mlr.press/v287/yang25a.html
"""

import importlib.util
from pathlib import Path

import pytest


def selector():
    path = (
        Path(__file__).parents[2]
        / "examples/wearable/lifesnaps_stressdetection_wearable_clsp_grid.py"
    )
    spec = importlib.util.spec_from_file_location("hyperparameters", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.select_candidate


def test_selection_ignores_test_scores():
    candidates = [
        {"validation_auc": 0.8, "test_auc": 0.1, "budget_scale": 3, "lr": 0.003},
        {"validation_auc": 0.7, "test_auc": 0.9, "budget_scale": 1, "lr": 0.001},
    ]
    choose = selector()
    assert choose(candidates) is candidates[0]
    candidates[0]["test_auc"], candidates[1]["test_auc"] = 0.99, 0.01
    assert choose(candidates) is candidates[0]


def test_selection_ties_prefer_smaller_budget_then_rate():
    candidates = [
        {"validation_auc": 0.8, "budget_scale": 3, "lr": 0.0003},
        {"validation_auc": 0.8, "budget_scale": 1, "lr": 0.003},
        {"validation_auc": 0.8, "budget_scale": 1, "lr": 0.001},
    ]
    assert selector()(candidates) is candidates[2]
    assert selector()(list(reversed(candidates))) is candidates[2]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
def test_undefined_validation_does_not_fall_back_to_test(value):
    with pytest.raises(ValueError, match="finite validation"):
        selector()(
            [{"validation_auc": value, "test_auc": 1, "budget_scale": 1, "lr": 0.001}]
        )
