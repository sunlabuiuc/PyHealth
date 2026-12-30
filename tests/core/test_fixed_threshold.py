"""FixedThreshold: the no-guarantee multilabel / segmentation reference."""

import pytest
import torch

from pyhealth.calib.predictionset import ConformalRiskControl, FixedThreshold


class _Probs(torch.nn.Module):
    """Returns fixed probabilities, so every set is known exactly."""

    def __init__(self, mode, probs):
        super().__init__()
        self.mode = mode
        self.register_buffer("_device", torch.empty(0))
        self._probs = torch.as_tensor(probs, dtype=torch.float64)

    @property
    def device(self):
        return self._device.device

    def forward(self, rows=None, **_):
        return {"y_prob": self._probs[torch.as_tensor(rows, dtype=torch.long)]}


MULTILABEL = [[0.9, 0.5, 0.49, 0.1], [0.2, 0.51, 0.8, 0.0]]


def _ready(model, **kw):
    predictor = FixedThreshold(model, **kw)
    predictor.calibrate(None)
    return predictor


def test_keeps_labels_at_or_above_the_threshold():
    out = _ready(_Probs("multilabel", MULTILABEL))(rows=[0, 1])
    assert out["y_predset"].tolist() == [[True, True, False, False], [False, True, True, False]]


def test_threshold_is_configurable():
    out = _ready(_Probs("multilabel", MULTILABEL), threshold=0.8)(rows=[0, 1])
    assert out["y_predset"].tolist() == [[True, False, False, False], [False, False, True, False]]


def test_alpha_and_calibration_data_change_nothing():
    model = _Probs("multilabel", MULTILABEL)
    a = _ready(model, alpha=0.01)(rows=[0, 1])["y_predset"]
    b = _ready(model, alpha=0.2)(rows=[0, 1])["y_predset"]
    assert torch.equal(a, b)
    predictor = FixedThreshold(model, alpha=0.1)
    predictor.calibrate(object())          # never inspected
    assert float(predictor.t) == 0.5


def test_must_be_calibrated_before_use():
    with pytest.raises(RuntimeError, match="calibrate"):
        FixedThreshold(_Probs("multilabel", MULTILABEL))(rows=[0])


def test_rejects_wrong_modes_and_bad_arguments():
    with pytest.raises(NotImplementedError):
        FixedThreshold(_Probs("multiclass", MULTILABEL))
    with pytest.raises(ValueError, match="threshold"):
        FixedThreshold(_Probs("multilabel", MULTILABEL), threshold=1.5)
    with pytest.raises(ValueError, match="loss"):
        FixedThreshold(_Probs("multilabel", MULTILABEL), loss="other")
    with pytest.raises(ValueError, match="target_class"):
        FixedThreshold(_Probs("multilabel", MULTILABEL), target_class=1)


def test_segmentation_masks_match_the_crc_interface():
    probs = torch.tensor([[[[0.9, 0.2], [0.6, 0.4]]]])          # (batch, 1 channel, H, W)
    model = _Probs("segmentation_binary", probs)
    out = _ready(model)(rows=[0])
    assert out["y_predset"].tolist() == [[[True, False], [True, False]]]
    crc = ConformalRiskControl(model, alpha=0.1)
    for name in ("t", "loss", "target_class", "ignore_index", "segmentation"):
        assert hasattr(_ready(model), name) and hasattr(crc, name)
