from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from pyhealth.processors.label_processor import BinaryLabelProcessor
from pyhealth.trainer import Trainer


class _StubModel(nn.Module):
    def __init__(self, label_processor=None):
        super().__init__()
        self.param = nn.Parameter(torch.zeros(1))
        self.label_key = "label"
        self.dataset = SimpleNamespace(
            output_processors={"label": label_processor}
            if label_processor is not None
            else {}
        )

    def forward(self, **kwargs):
        return {
            "loss": self.param.sum(),
            "y_true": torch.zeros(1),
            "y_prob": torch.zeros(1),
        }


def test_trainer_inference_and_evaluate_empty_dataloader_without_label():
    trainer = Trainer(model=_StubModel(), device="cpu")

    y_true, y_prob, loss_mean, extra, pids = trainer.inference(
        [],
        additional_outputs=["emb"],
        return_patient_ids=True,
    )
    assert isinstance(y_true, np.ndarray) and y_true.shape == (0,)
    assert isinstance(y_prob, np.ndarray) and y_prob.shape == (0,)
    assert loss_mean == 0.0
    assert extra["emb"].shape == (0,)
    assert pids == []

    scores = trainer.evaluate([])
    assert scores == {"loss": 0.0}


def test_trainer_inference_and_evaluate_empty_dataloader_with_label():
    trainer = Trainer(
        model=_StubModel(label_processor=BinaryLabelProcessor()),
        metrics=["accuracy"],
        device="cpu",
    )

    y_true, y_prob, loss_mean = trainer.inference([])
    assert isinstance(y_true, np.ndarray) and y_true.shape == (0,)
    assert isinstance(y_prob, np.ndarray) and y_prob.shape == (0,)
    assert loss_mean == 0.0

    scores = trainer.evaluate([])
    assert scores == {"loss": 0.0}
