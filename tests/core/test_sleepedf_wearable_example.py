"""Tiny deterministic checks of the existing-dataset model adaptation.

Authors: Xiangwen Wang (xw120@illinois.edu), Qichang Liu (qichang4@illinois.edu).
Model paper: Contrastive Pretraining for Stress Detection with Multimodal
Wearable Sensor Data and Surveys (Yang, Yu, and Sano, CHIL 2025).
https://proceedings.mlr.press/v287/yang25a.html
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def helpers():
    path = Path(__file__).parents[2] / "examples/wearable/sleepedf_sleepwake_utils.py"
    spec = importlib.util.spec_from_file_location("sleepwake_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rms_bins_have_known_amplitude_and_no_label_input():
    signal = np.array([2, 3, 4])[:, None] * np.ones((3, 3000)) * 1e-6
    actual = helpers().window_features(signal)
    assert actual.shape == (3, 24)
    np.testing.assert_allclose(
        actual, np.log1p(np.array([2, 3, 4]))[:, None] * np.ones((3, 24))
    )


@pytest.mark.parametrize("invalid", [np.zeros((3, 2999)), np.full((3, 3000), np.nan)])
def test_rms_rejects_invalid_windows(invalid):
    with pytest.raises(ValueError, match="finite SleepEDF"):
        helpers().window_features(invalid)


def test_binary_task_preserves_targets_and_static_context(tmp_path):
    helper = helpers()
    helper.synthetic_sleepedf(tmp_path)
    event = SimpleNamespace(signal_file=str(tmp_path / "person0.npz"), age=25, sex=1)
    patient = SimpleNamespace(patient_id="0", get_events=lambda: [event])
    task = helper.SleepWakeWindows(synthetic=True)
    samples = task(patient)
    assert task.output_schema == {"awake": "binary"}
    assert len(samples) == 16
    assert [r["awake"] for r in samples] == list(np.arange(16) % 2)
    for row in samples:
        assert row["sensors"].shape == (3, 24)
        np.testing.assert_array_equal(row["context"], [25, 1])
        assert "stress" not in row and row["patient_id"] == "0"
