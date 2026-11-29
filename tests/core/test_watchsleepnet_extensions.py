"""Regression tests for optional WatchSleepNet model extensions."""

import pytest
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import WatchSleepNet


@pytest.fixture
def dataset():
    """Create a small synthetic dataset without participant recordings."""
    return create_sample_dataset(
        samples=[
            {
                "patient_id": "synthetic",
                "ibi": [[0.8] * 40] * 4,
                "label": [0, 1, 1, 2],
            }
        ],
        input_schema={"ibi": "tensor"},
        output_schema={"label": "tensor"},
    )


def _make_model(dataset, **kwargs):
    config = {
        "input_length": 40,
        "res_channels": (4, 8),
        "res_strides": (2, 2),
        "hidden_dim": 8,
        "lstm_layers": 1,
        "num_heads": 2,
        "tcn_layers": 1,
        "dropout": 0.0,
    }
    config.update(kwargs)
    return WatchSleepNet(dataset, **config)


def _input():
    generator = torch.Generator().manual_seed(42)
    return torch.randn(2, 4, 40, generator=generator)


def test_residual_attention_default(dataset):
    """Omitting the option is equivalent to explicitly disabling it."""
    default = _make_model(dataset).eval()
    explicit = _make_model(dataset, residual_attention=False).eval()

    explicit.load_state_dict(default.state_dict(), strict=True)

    assert default.residual_attention is False

    x = _input()

    with torch.no_grad():
        torch.testing.assert_close(
            default.encode(x),
            explicit.encode(x),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("bidirectional", [True, False])
def test_residual_attention_forward(dataset, bidirectional):
    """Verify the residual addition against an explicit calculation."""
    baseline = _make_model(
        dataset,
        residual_attention=False,
        bidirectional=bidirectional,
    ).eval()

    residual = _make_model(
        dataset,
        residual_attention=True,
        bidirectional=bidirectional,
    ).eval()

    residual.load_state_dict(baseline.state_dict(), strict=True)

    x = _input()

    with torch.no_grad():
        batch, steps, length = x.shape

        features = baseline.resnet(x.reshape(batch * steps, 1, length))
        features = baseline.collapse(features).squeeze(-1)
        features = features.reshape(batch, steps, -1)

        features = baseline.tcn(features.transpose(1, 2)).transpose(1, 2)

        recurrent, _ = baseline.lstm(features)

        mask = None
        if not bidirectional:
            mask = torch.triu(
                torch.ones(steps, steps, dtype=torch.bool),
                diagonal=1,
            )

        attended, _ = baseline.attention(
            recurrent,
            recurrent,
            recurrent,
            attn_mask=mask,
        )

        expected_baseline = baseline.fc(attended)
        expected_residual = baseline.fc(recurrent + attended)

        actual_baseline = baseline.encode(x)
        actual_residual = residual.encode(x)

        torch.testing.assert_close(actual_baseline, expected_baseline)
        torch.testing.assert_close(actual_residual, expected_residual)

        assert not torch.allclose(actual_baseline, actual_residual)


def test_residual_attention_backward(dataset):
    """Gradients remain finite throughout the enabled architecture."""
    model = _make_model(dataset, residual_attention=True).train()

    x = _input().requires_grad_(True)

    labels = torch.tensor([[0, 1, 1, 2], [2, 1, 0, 1]])

    result = model(ibi=x, label=labels)

    assert result["logit"].shape == (2, 4, 3)
    assert torch.isfinite(result["loss"])

    result["loss"].backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0

    checked = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        # Empty parameters do not represent functional model weights.
        if parameter.numel() == 0:
            continue

        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        checked += 1

    assert checked > 0
    assert model.lstm.weight_ih_l0.grad.abs().sum().item() > 0
    assert model.attention.in_proj_weight.grad.abs().sum().item() > 0
    assert model.fc.weight.grad.abs().sum().item() > 0


def test_residual_attention_parameter_count(dataset):
    """The switch introduces no new parameters or checkpoint keys."""
    baseline = _make_model(dataset)
    residual = _make_model(dataset, residual_attention=True)

    assert sum(p.numel() for p in baseline.parameters()) == sum(
        p.numel() for p in residual.parameters()
    )

    assert baseline.state_dict().keys() == residual.state_dict().keys()

    residual.load_state_dict(baseline.state_dict(), strict=True)
    baseline.load_state_dict(residual.state_dict(), strict=True)


def test_residual_attention_invalid_configuration(dataset):
    """Residual attention requires an enabled attention module."""
    with pytest.raises(ValueError, match="residual_attention"):
        _make_model(
            dataset,
            use_attention=False,
            residual_attention=True,
        )


@pytest.mark.parametrize("invalid", [1, "true", None])
def test_residual_attention_invalid_type(dataset, invalid):
    """Reject non-boolean residual attention settings."""
    with pytest.raises(ValueError, match="residual_attention"):
        _make_model(
            dataset,
            residual_attention=invalid,
        )


def test_residual_attention_preserves_causality(dataset):
    """Future epochs cannot change earlier causal predictions."""
    model = _make_model(
        dataset,
        bidirectional=False,
        residual_attention=True,
    ).eval()

    x = _input()
    changed = x.clone()
    changed[:, 2:] += 10.0

    with torch.no_grad():
        original = model.encode(x)
        modified = model.encode(changed)

    torch.testing.assert_close(
        original[:, :2],
        modified[:, :2],
        rtol=1e-5,
        atol=1e-6,
    )
