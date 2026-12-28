"""The multichannel forecasters: outputs, loss, training and input checks."""


import numpy as np
import pytest
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import (
    GRUForecaster,
    LastValueForecaster,
    LinearForecaster,
    TCNForecaster,
    TransformerForecaster,
)

L, H, C = 8, 3, 2
INPUT = {"x": "tensor", "x_time": "tensor", "y_time": "tensor"}
OUTPUT = {"y": "tensor"}


def _ramp(n, slope):
    base = np.arange(L + H)[:, None] * slope
    out = []
    for i in range(n):
        offset = np.random.default_rng(i).normal(size=(1, C))
        series = base + offset
        out.append({"patient_id": f"p{i}", "x": series[:L].astype(np.float32), "x_time": np.arange(L, dtype=np.float32),
                    "y_time": np.arange(L, L + H, dtype=np.float32), "y": series[L:].astype(np.float32)})
    return out


def _data(n=64, slope=0.5):
    return create_sample_dataset(_ramp(n, slope), INPUT, OUTPUT)


def _batch(samples):
    return {k: torch.tensor(np.stack([s[k] for s in samples])) for k in ("x", "x_time", "y_time", "y")}


def test_last_value_forecaster_repeats_the_last_value_and_scores_by_hand():
    data = _data(4)
    model = LastValueForecaster(data).eval()
    batch = _batch(_ramp(4, 0.5))
    out = model(**batch)
    assert torch.allclose(out["y_prob"], batch["x"][:, -1:, :].expand(-1, H, -1))
    expected = ((batch["y"] - batch["x"][:, -1:, :]) ** 2).mean()
    assert float(out["loss"]) == pytest.approx(float(expected), rel=1e-5)
    assert set(out) == {"y_prob", "y_true", "loss"} and model.mode == "forecast" and model.label_processors == {}


def test_missing_targets_are_left_out_of_the_loss_and_no_target_means_no_loss():
    model = LastValueForecaster(_data(4)).eval()
    batch = _batch(_ramp(4, 0.5))
    batch["y"][0, 0, 0] = float("nan")
    assert torch.isfinite(model(**batch)["loss"])
    assert "loss" not in model(x=batch["x"])


@pytest.mark.parametrize("cls", [LinearForecaster, GRUForecaster, TCNForecaster, TransformerForecaster])
def test_every_forecaster_returns_the_right_shape_and_trains(cls):
    data = _data(64, slope=0.5)
    model = cls(data)
    batch = _batch(_ramp(64, 0.5))
    out = model(**batch)
    assert tuple(out["y_prob"].shape) == (64, H, C)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.02)
    first = float(out["loss"])
    for _ in range(60):
        optimiser.zero_grad()
        model(**batch)["loss"].backward()
        optimiser.step()
    assert float(model(**batch)["loss"]) < first * 0.8 or first < 1e-3


def test_linear_forecaster_learns_a_ramp():
    data = _data(200, slope=0.5)
    model = LinearForecaster(data)
    batch = _batch(_ramp(200, 0.5))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        optimiser.zero_grad()
        model(**batch)["loss"].backward()
        optimiser.step()
    assert float(model(**batch)["loss"]) < 0.02          # persistence would give about 0.25 * (1 + 4 + 9) / 3


def test_forecaster_input_checks():
    data = _data(4)
    model = LastValueForecaster(data)
    with pytest.raises(KeyError, match="Missing"):
        model(y=torch.zeros(1, H, C))
    with pytest.raises(ValueError, match="x must have shape"):
        model(x=torch.zeros(2, L + 1, C))
    with pytest.raises(ValueError, match="input_key"):
        LastValueForecaster(data, input_key="nope")
    with pytest.raises(ValueError, match="target_key"):
        LastValueForecaster(data, target_key="nope")


def test_missing_context_keeps_the_last_observed_value_as_the_anchor():
    model = LastValueForecaster(_data(4)).eval()
    x = torch.arange(L * C, dtype=torch.float32).reshape(1, L, C) + 1.0
    x[0, -2:, 0] = float("nan")          # the last two steps of channel 0 are unobserved
    x[0, :, 1] = float("nan")            # channel 1 is never observed
    out = model(x=x)["y_prob"]
    assert torch.equal(out[0, :, 0], x[0, -3, 0].repeat(H))
    assert torch.equal(out[0, :, 1], torch.zeros(H))
