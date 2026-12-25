"""Binary models: AdaptiveConformalInference gives the same sets as an equivalent two-class model and keeps native outputs."""

import numpy as np
import pytest
import torch

from pyhealth.calib.predictionset.aci import AdaptiveConformalInference
from pyhealth.datasets import get_dataloader
from pyhealth.trainer import Trainer


class _ProbabilityModel(torch.nn.Module):
    """Return known probabilities as a binary or a two-class model."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.feature_keys, self.label_keys = ["p"], ["label"]
        self.drop = torch.nn.Dropout(0.0)
        self.register_buffer("_device", torch.empty(0))

    @property
    def device(self):
        return self._device.device

    def forward(self, p, label=None, embed=False, **kwargs):
        positive = torch.as_tensor(p, dtype=torch.float64, device=self.device)
        columns = positive[:, None] if self.mode == "binary" else torch.stack([1 - positive, positive], dim=1)
        result = {"y_prob": self.drop(columns)}
        if label is not None:
            truth = torch.as_tensor(label, device=self.device)
            result["y_true"] = truth.float()[:, None] if self.mode == "binary" else truth.long()
        if embed:
            result["embed"] = torch.stack([positive, positive.square()], dim=1)
        return result


def _samples(seed, count):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, count)
    return [{"p": float(v), "label": int(y)} for v, y in zip(p, rng.binomial(1, p))]


def _run(mode, calibration, test):
    model = _ProbabilityModel(mode)
    predictor = AdaptiveConformalInference(model, alpha=0.2)
    predictor.calibrate(calibration)
    batch = next(iter(get_dataloader(test, batch_size=len(test), shuffle=False)))
    with torch.no_grad():
        return predictor, predictor(**batch)


def test_binary_sets_match_a_two_class_model():
    calibration, test = _samples(3, 400), _samples(11, 64)
    predictor, binary = _run("binary", calibration, test)
    _, reference = _run("multiclass", calibration, test)

    assert predictor.mode == "binary"
    assert tuple(binary["y_predset"].shape) == (len(test), 2)
    assert tuple(binary["y_prob"].shape) == (len(test), 1)
    np.testing.assert_array_equal(binary["y_predset"].cpu().numpy(), reference["y_predset"].cpu().numpy())
    np.testing.assert_allclose(binary["y_prob"].cpu().numpy()[:, 0], [row["p"] for row in test])


@pytest.mark.parametrize("mode", ["multiclass", "binary"])
def test_runs_through_the_trainer(mode):
    calibration, test = _samples(3, 40), _samples(11, 16)
    model = _ProbabilityModel(mode)
    forward = model.forward

    def with_loss(**batch):
        result = forward(**batch)
        if "y_true" in result:
            result["loss"] = result["y_prob"].sum() * 0 + 1.0
        return result

    model.forward = with_loss
    predictor = AdaptiveConformalInference(model, alpha=0.2)
    predictor.calibrate(calibration)
    loader = get_dataloader(test, batch_size=8, shuffle=False)
    y_true, y_prob, loss = Trainer(model=predictor, enable_logging=False, device="cpu").inference(loader)
    assert len(y_true) == len(y_prob) == len(test) and loss == 1.0
