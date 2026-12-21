import numpy as np
import pytest
import torch
import torch.nn as nn

from pyhealth.processors.label_processor import BinaryLabelProcessor
from pyhealth.trainer import Trainer


class _StubModel(nn.Module):
    def __init__(self, label_processor=None):
        super().__init__()
        self.param = nn.Parameter(torch.zeros(1))
        if label_processor is not None:
            self.label_processors = {"label": label_processor}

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

    with pytest.raises(ValueError, match="empty dataloader"):
        trainer.evaluate([])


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

    with pytest.raises(ValueError, match="empty dataloader"):
        trainer.evaluate([])


def test_trainer_train_raises_on_empty_val_or_test_dataloader():
    trainer = Trainer(model=_StubModel(), device="cpu")
    train_loader = [{"x": torch.zeros(1)}]

    with pytest.raises(ValueError, match="empty dataloader"):
        trainer.train(
            train_dataloader=train_loader,
            val_dataloader=[],
            epochs=1,
            monitor=None,
        )

    with pytest.raises(ValueError, match="empty dataloader"):
        trainer.train(
            train_dataloader=train_loader,
            test_dataloader=[],
            epochs=1,
        )
