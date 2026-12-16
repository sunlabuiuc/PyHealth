from types import SimpleNamespace

import pandas as pd
import torch

from pyhealth.models import TaskAug
from pyhealth.models.taskaug import BasicBlock1D
from pyhealth.tasks.ptbxl_71_scp import PTBXLDiagnosticSCPClassification


class _MockSampleDataset(list):
    """Lightweight list subclass exposing input_schema and output_schema for BaseModel."""

    def __init__(self, samples, input_schema, output_schema):
        super().__init__(samples)
        self.input_schema = input_schema
        self.output_schema = output_schema


def test_basic_block_1d_identity_and_downsample():
    # Identity residual block preserves shape
    identity_block = BasicBlock1D(in_channels=12, out_channels=12, stride=1)
    x = torch.randn(2, 12, 100)
    assert identity_block(x).shape == (2, 12, 100)

    # Downsampling residual block halves temporal length and doubles channels
    downsample_block = BasicBlock1D(in_channels=12, out_channels=24, stride=2)
    assert downsample_block(x).shape == (2, 24, 50)


def test_taskaug_multilabel_train_and_eval():
    multilabel_samples = _MockSampleDataset(
        [
            {
                "signal": torch.randn(12, 200),
                "labels": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            },
            {
                "signal": torch.randn(12, 200),
                "labels": torch.tensor([0.0, 1.0, 0.0, 0.0]),
            },
        ],
        input_schema={"signal": "tensor"},
        output_schema={"labels": "multilabel"},
    )

    model = TaskAug(
        dataset=multilabel_samples,
        feature_keys=["signal"],
        label_key="labels",
        mode="multilabel",
        num_stages=2,
    )

    # Training mode applies augmentations and produces gradients on parameters
    model.train()
    x_in = torch.randn(2, 12, 200)
    y_in = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    out = model(signal=x_in, labels=y_in)

    assert out["loss"] is not None
    assert out["loss"].requires_grad
    assert out["y_prob"].shape == (2, 4)

    out["loss"].backward()
    assert model.operation_probs[0].grad is not None

    # Eval mode disables training augmentations deterministically
    model.eval()
    aug_eval = model.apply_augmentations(x_in, y_in)
    assert torch.equal(aug_eval, x_in)


def test_taskaug_multiclass_without_overwriting_fc():
    # Scalar class indices (0-d tensors) for multiclass classification
    multiclass_samples = _MockSampleDataset(
        [
            {"signal": torch.randn(12, 200), "label": torch.tensor(0)},
            {"signal": torch.randn(12, 200), "label": torch.tensor(2)},
        ],
        input_schema={"signal": "tensor"},
        output_schema={"label": "multiclass"},
    )

    model = TaskAug(
        dataset=multiclass_samples,
        feature_keys=["signal"],
        label_key="label",
        mode="multiclass",
        num_stages=1,
    )

    assert model.fc.out_features == 3
    out = model(signal=torch.randn(2, 12, 200), label=torch.tensor([0, 2]))
    assert out["y_prob"].shape == (2, 3)
    assert torch.allclose(out["y_prob"].sum(dim=-1), torch.ones(2), atol=1e-5)


def test_diagnostic_scp_task_with_tmp_csv(tmp_path):
    scp_csv = tmp_path / "scp_statements.csv"
    pd.DataFrame(
        {
            "diagnostic": [1, 1, 0],
        },
        index=["NORM", "IMI", "NONDIAG"],
    ).to_csv(scp_csv)

    task = PTBXLDiagnosticSCPClassification(scp_statements_path=str(scp_csv))

    # Mock patient object with two ECG events: one valid, one with only non-diagnostic code
    events = [
        SimpleNamespace(
            record_id=101,
            signal=torch.randn(12, 128),
            scp_codes="{'NORM': 100.0, 'IMI': 80.0, 'NONDIAG': 50.0}",
        ),
        SimpleNamespace(
            record_id=102,
            signal=torch.randn(12, 128),
            scp_codes={"NONDIAG": 90.0},
        ),
    ]
    patient = SimpleNamespace(
        patient_id="pat_1",
        get_events=lambda event_type="records": events,
    )

    samples = task(patient)
    assert len(samples) == 1
    assert samples[0]["record_id"] == "101"
    assert samples[0]["labels"] == ["IMI", "NORM"]
