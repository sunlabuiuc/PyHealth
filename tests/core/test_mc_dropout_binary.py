"""MCDropout on a binary model: two-class sets, native binary outputs, for both kinds of head."""

import pytest

from pyhealth.calib.predictionset.mc_dropout import MCDropout
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RNN


def _data():
    samples = [{"patient_id": str(i), "codes": ["a", "b"][: 1 + i % 2], "label": i % 2} for i in range(12)]
    return create_sample_dataset(samples, {"codes": "sequence"}, {"label": "binary"}, in_memory=True)


@pytest.mark.parametrize("head", ["full", "last"])
def test_binary_model_gives_two_class_sets_and_native_outputs(head):
    data = _data()
    predictor = MCDropout(RNN(data), alpha=0.1, passes=5, head=head, head_epochs=2, random_state=0)
    predictor.fit(data)
    out = predictor.eval()(**next(iter(get_dataloader(data, batch_size=4))))

    assert predictor.mode == "binary"
    assert tuple(out["y_predset"].shape) == (4, 2)
    assert tuple(out["y_prob"].shape) == (4, 1)
    assert tuple(out["y_true"].shape) == (4, 1)
    assert out["y_predset"].any(dim=1).all()
