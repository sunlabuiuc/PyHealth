"""Binary models: OrdinalAPS gives the same sets as an equivalent two-class model and keeps native outputs."""

import numpy as np
import torch

from pyhealth.calib.predictionset.ordinal import OrdinalAPS
from pyhealth.datasets import get_dataloader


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
    predictor = OrdinalAPS(model, alpha=0.2)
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


def test_binary_sets_hold_the_likelier_class_and_add_the_other_when_unsure():
    calibration, test = _samples(3, 400), _samples(11, 64)
    predictor, binary = _run("binary", calibration, test)
    p = np.array([row["p"] for row in test])
    top, both = np.maximum(p, 1 - p), binary["y_predset"].cpu().numpy().all(axis=1)

    np.testing.assert_array_equal(both, top <= predictor.t)
    assert both.any() and not both.all()
    assert binary["y_predset"].cpu().numpy()[np.arange(len(p)), (p > 0.5).astype(int)].all()
