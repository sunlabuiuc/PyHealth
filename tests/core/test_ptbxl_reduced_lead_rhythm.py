"""Synthetic tests for reduced-lead rhythm classification (Lawson Darrow, ldarrow2)."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from pyhealth.tasks import PTBXLReducedLeadRhythm


@pytest.mark.parametrize(
    "lead_set,keep", [("all", range(12)), ("limb", range(6)), ("II", [1])]
)
@pytest.mark.parametrize("shape", [(12, 8), (3, 12, 8)])
def test_mask_preserves_positions_dtype_and_source(lead_set, keep, shape):
    signal = np.arange(1, np.prod(shape) + 1, dtype=np.float32).reshape(shape)
    task = PTBXLReducedLeadRhythm("scp_statements.csv", lead_set)
    result = task.mask_signal(signal)
    expected = np.zeros_like(signal)
    expected[..., keep, :] = signal[..., keep, :]
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == signal.dtype
    assert not np.shares_memory(result, signal)


@pytest.mark.parametrize("shape", [(100,), (2, 6, 100), (1000, 12), (1, 2, 12, 100)])
def test_rejects_invalid_layout(shape):
    with pytest.raises(ValueError, match="expected"):
        PTBXLReducedLeadRhythm("scp.csv").mask_signal(np.zeros(shape))


def test_rejects_unknown_lead_set():
    with pytest.raises(ValueError, match="lead_set"):
        PTBXLReducedLeadRhythm("scp.csv", "chest")


def test_paired_samples_keep_rhythm_labels_folds_and_preprocessing(tmp_path):
    scp = tmp_path / "scp_statements.csv"
    scp.write_text("scp,diagnostic,form,rhythm\nAFIB,,,1\n1AVB,1,,\nNORM,1,,\n")
    records = [
        SimpleNamespace(
            scp_codes=codes, strat_fold="10", sampling_rate=100, signal_file=f
        )
        for codes, f in [
            ("{'AFIB': 0, '1AVB': 100, 'NORM': 100}", "rhythm"),
            ("{'NORM': 100}", "skip"),
        ]
    ]
    patient = Mock(patient_id="p1")
    patient.get_events.return_value = records
    raw = np.random.default_rng(4).normal(size=(12, 1000)).astype(np.float32)
    with patch("pyhealth.datasets.ptbxl.load_ptbxl_record", return_value=raw) as read:
        samples = {}
        for name in ("all", "limb", "II"):
            (sample,) = PTBXLReducedLeadRhythm(str(scp), name)(patient)
            samples[name] = sample["signal"]
            assert sample["labels"] == ["1AVB", "AFIB"]
            assert sample["groups"] == ["rhythm"]
            assert sample["strat_fold"] == 10
            assert sample["patient_id"] == "p1"
        assert [c.args for c in read.call_args_list] == [("rhythm",)] * 3
    np.testing.assert_allclose(samples["all"].std(axis=1), 1, atol=1e-4)
    for name, keep in [("limb", list(range(6))), ("II", [1])]:
        np.testing.assert_array_equal(samples[name][keep], samples["all"][keep])
        assert not samples[name][[i for i in range(12) if i not in keep]].any()
