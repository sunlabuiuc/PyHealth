"""Small PTBXLDataset-backed fixture checks for the H1 ablation example.

Contributor: Chia Yang Tsai (UIUC NetID: ct68).
Paper: Sethi et al., MLHC 2025.
ProtoECGNet: Case-Based Interpretable Deep Learning for Multi-Label ECG
Classification with Contrastive Learning.
https://proceedings.mlr.press/v298/sethi25a.html
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.signal import butter, filtfilt

from pyhealth.models import protoecgnet
from tests.core.test_protoecgnet_h1_model import TinyBNBackbone

EXAMPLE_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples/ecg/ptbxl/ptbxl_multilabel_classification_protoecgnet_h1.py"
)
spec = importlib.util.spec_from_file_location("protoecgnet_h1_example", EXAMPLE_PATH)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def test_macro_metrics_report_eligibility_and_keep_zero_targets():
    y = np.array([[1, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float32)
    p = np.array([[0.9, 0.1, 0.1], [0.2, 0.1, 0.9], [0.1, 0.1, 0.1]], dtype=np.float32)
    metrics = example._classification(y, p)
    assert metrics["eligible_labels"] == 2
    assert metrics["total_labels"] == 3
    assert metrics["positive_support"] == [1, 0, 1]
    assert metrics["negative_support"] == [2, 3, 2]
    assert metrics["macro_auroc"] == 1.0
    assert metrics["macro_ap"] == 1.0


def test_macro_metrics_with_no_eligible_label_are_explicit():
    metrics = example._classification(np.zeros((2, 3)), np.ones((2, 3)) * 0.5)
    assert metrics["eligible_labels"] == 0
    assert metrics["macro_auroc"] is None and metrics["macro_ap"] is None


@pytest.mark.parametrize(
    "leads,valid",
    [
        ("I II III AVR AVL AVF V1 V2 V3 V4 V5 V6", True),
        ("I II III aVR aVL aVF V1 V2 V3 V4 V5 V6", True),
        ("II I III AVR AVL AVF V1 V2 V3 V4 V5 V6", False),
        ("I II III AVR AVL AVF V1 V2 V3 V4 V5 V7", False),
    ],
)
def test_real_dataset_adapter_preserves_zero_targets_and_skips_heldout_waveforms(
    tmp_path,
    leads,
    valid,
):
    wfdb = pytest.importorskip("wfdb")
    root = tmp_path / "ptbxl"
    root.mkdir()
    rng = np.random.default_rng(59852)
    rows = []
    for eid, fold, codes in [
        (1, 1, {"NDT": 100.0}),
        (2, 2, {"NST_": 0.0}),
        (3, 8, {}),
        (4, 9, {"NDT": 100.0}),
        (5, 9, {}),
        (6, 10, {"NDT": 100.0}),
    ]:
        rel = f"records100/{eid:05d}_lr"
        rows.append(
            {
                "ecg_id": eid,
                "patient_id": float(100 + eid),
                "age": 45,
                "sex": 1,
                "site": 0,
                "device": "synthetic",
                "recording_date": "2000-01-01 00:00:00",
                "scp_codes": str(codes),
                "strat_fold": fold,
                "filename_lr": rel,
                "filename_hr": f"records500/{eid:05d}_hr",
            }
        )
        if fold == 10:
            continue  # A real attempted held-out read must fail.
        folder = root / "records100"
        folder.mkdir(exist_ok=True)
        wfdb.wrsamp(
            record_name=f"{eid:05d}_lr",
            fs=100,
            units=["mV"] * 12,
            sig_name=leads.split(),
            p_signal=rng.normal(size=(1000, 12)) * 0.1,
            fmt=["16"] * 12,
            write_dir=str(folder),
        )
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    pd.DataFrame(
        {"description": ["synthetic"], "diagnostic": [1]}, index=["NDT"]
    ).to_csv(root / "scp_statements.csv")
    output = tmp_path / "cache"
    output.mkdir()
    if not valid:
        with pytest.raises(ValueError, match="canonical 12-lead order"):
            example._ptbxl_splits(root, output, 0, 0)
        return
    train, validation, y = example._ptbxl_splits(root, output, 0, 0)
    assert len(train) == 3 and len(validation) == 2
    assert [train[i]["ecg_id"] for i in range(3)] == [1, 2, 3]
    assert y.shape == (3, 52)
    assert y[0, 0] == 1 and y[1, 1] == 1  # Unknown likelihood is a positive key.
    assert y[2].sum() == 0 and train[2]["labels"].sum() == 0
    assert all(train[i]["strat_fold"] in range(1, 9) for i in range(3))
    assert all(validation[i]["strat_fold"] == 9 for i in range(2))
    raw, _ = wfdb.rdsamp(str(root / "records100/00001_lr"))
    b, a = butter(1, 0.5 / (100 / 2), btype="high")
    expected = torch.from_numpy(
        np.ascontiguousarray(filtfilt(b, a, raw.T, axis=-1), dtype=np.float32)
    )
    assert torch.equal(train[0]["signal"], expected)
    assert not (root / "records100/00006_lr.hea").exists()


def test_observed_loader_records_actual_matched_two_epoch_streams():
    train, _, _ = example._synthetic_splits(598)
    loaders = [
        example._ObservedPairedLoader(
            train, batch_size=4, stream_seed=example.TRAIN_NOISE_STREAM, seed=598
        )
        for _ in range(2)
    ]
    for loader in loaders:
        for _ in range(2):
            for batch in loader:
                assert batch["signal"].shape == batch["noisy_signal"].shape
    assert loaders[0].stream_hashes == loaders[1].stream_hashes
    assert loaders[0].consumed_batches == {"1": 2, "2": 2}
    assert loaders[0].stream_hashes["1"] != loaders[0].stream_hashes["2"]


def test_synthetic_run_demo_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(protoecgnet, "ResNet2dBackbone", TinyBNBackbone)
    threads = torch.get_num_threads()
    output = tmp_path / "demo"
    try:
        with torch.random.fork_rng():
            report = example.run_demo(
                SimpleNamespace(
                    root=None,
                    output_dir=output,
                    seed=598,
                    batch_size=4,
                    joint_epochs=2,
                    refit_epochs=1,
                    learning_rate=1e-4,
                    lambda_cons=117608.0,
                )
            )
        assert json.loads((output / "comparison.json").read_text()) == report
        assert report["scope"] == "synthetic_pipeline_demo"
        assert report["fold10_used"] is False
        assert report["matched_initialization_and_consumed_batches"]
        assert set(report["arms"]) == {"paired_lambda0", "paired_consistency"}
        for arm, result in report["arms"].items():
            assert all(
                result[k]
                for k in (
                    "joint_classifier_frozen",
                    "refit_feature_state_frozen",
                    "strict_reload",
                )
            )
            assert result["noise_epochs_completed"] == 2
            assert result["projection_covered"] == result["projection_total"] == 4
            state = torch.load(output / f"{arm}.ckpt", weights_only=True)
            assert state["_extra_state"]["stage"] == "classifier"
            assert (
                len(state["_extra_state"]["projection_provenance"]["source_records"])
                == 4
            )
    finally:
        torch.set_num_threads(threads)
