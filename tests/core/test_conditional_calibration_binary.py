"""Binary models: ConditionalCalibration gives the same sets as an equivalent two-class model and keeps native outputs."""

import numpy as np
import torch

from pyhealth.calib.predictionset.conditional_calibration import ConditionalCalibration
from pyhealth.datasets import get_dataloader


class _ProbabilityModel(torch.nn.Module):
    """Return known probabilities (and a two-number embedding) as a binary or a two-class model."""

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


def _run(mode, make, calibration, test):
    predictor = make(_ProbabilityModel(mode))
    predictor.calibrate(calibration)
    predictor.eval()
    batch = next(iter(get_dataloader(test, batch_size=len(test), shuffle=False)))
    with torch.no_grad():
        return predictor, predictor(**batch)


def _assert_binary_matches_two_class(make, calibration, test):
    predictor, binary = _run("binary", make, calibration, test)
    _, reference = _run("multiclass", make, calibration, test)

    assert predictor.mode == "binary"
    assert tuple(binary["y_predset"].shape) == (len(test), 2)
    assert tuple(binary["y_prob"].shape) == (len(test), 1)
    np.testing.assert_array_equal(binary["y_predset"].cpu().numpy(), reference["y_predset"].cpu().numpy())
    np.testing.assert_allclose(binary["y_prob"].cpu().numpy()[:, 0], [row["p"] for row in test])


def test_binary_sets_match_a_two_class_model():
    make = lambda model: ConditionalCalibration(model, alpha=0.2, random_state=0)
    _assert_binary_matches_two_class(make, _samples(3, 200), _samples(11, 32))


def test_saps_lambda_reaches_the_scores():
    calibration = _samples(5, 60)
    scores = []
    for weight in (0.01, 5.0):
        predictor = ConditionalCalibration(_ProbabilityModel("multiclass"), alpha=0.2, score_type="saps", saps_lambda=weight, random_state=0)
        predictor.calibrate(calibration)
        scores.append(np.asarray(predictor.cal_scores_))
    assert not np.allclose(scores[0], scores[1])
