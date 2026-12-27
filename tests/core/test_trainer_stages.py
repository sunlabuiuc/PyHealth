"""Tests for training in stages with ``Trainer.train(..., stage=...)``."""

import copy
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP, MultiViewContrastiveTimeSeriesModel
from pyhealth.trainer import Trainer, get_metrics_fn

VIEWS = ("xt", "xd", "xf")


class TestTrainerStages(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        samples = [
            {
                "patient_id": f"p{i}",
                "label": i % 2,
                **{view: torch.randn(8, 1) for view in VIEWS},
            }
            for i in range(4)
        ]
        self.dataset = create_sample_dataset(
            samples,
            input_schema={view: "tensor" for view in VIEWS},
            output_schema={"label": "multiclass"},
        )
        self.loader = get_dataloader(self.dataset, batch_size=2)
        self.model = MultiViewContrastiveTimeSeriesModel(self.dataset, hidden_dim=8)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _trainer(self, model=None):
        trainer = Trainer(
            model=model or self.model,
            device="cpu",
            output_path=self.tmp.name,
            exp_name="stages",
            metrics=["accuracy"],
        )
        # Trainer adds a file handler; close it so that the folder can be removed.
        self.addCleanup(self._close_log_handlers)
        return trainer

    @staticmethod
    def _close_log_handlers():
        import logging

        logger = logging.getLogger("pyhealth.trainer")
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler):
                handler.close()
                logger.removeHandler(handler)

    def _files(self, trainer):
        return {name for name in os.listdir(trainer.exp_path) if "ckpt" in name}

    def test_pretrain_then_finetune(self):
        trainer = self._trainer()
        trainer.train(
            self.loader,
            val_dataloader=self.loader,
            epochs=1,
            stage="pretrain",
            monitor="loss",
            monitor_criterion="min",
        )
        self.assertEqual(
            self._files(trainer), {"pretrain_last.ckpt", "pretrain_best.ckpt"}
        )
        self.assertEqual(set(trainer.evaluate(self.loader)), {"loss"})

        y_true, y_prob, loss, extra = trainer.inference(
            self.loader, additional_outputs=["z_t"]
        )
        self.assertIsNone(y_true)
        self.assertIsNone(y_prob)
        self.assertGreater(loss, 0)
        self.assertEqual(extra["z_t"].shape, (4, 8))

        # No monitor: the pretraining checkpoint must not be restored.
        trainer.train(self.loader, epochs=1, stage="finetune")
        self.assertEqual(
            self._files(trainer),
            {"pretrain_last.ckpt", "pretrain_best.ckpt", "finetune_last.ckpt"},
        )
        state = self.model.state_dict()
        finetuned = torch.load(
            os.path.join(trainer.exp_path, "finetune_last.ckpt"), weights_only=True
        )
        pretrained = torch.load(
            os.path.join(trainer.exp_path, "pretrain_best.ckpt"), weights_only=True
        )
        for key, value in state.items():
            torch.testing.assert_close(value, finetuned[key])
        self.assertFalse(
            torch.equal(
                state["temporal_projection.weight"],
                pretrained["temporal_projection.weight"],
            )
        )
        self.assertEqual(set(trainer.evaluate(self.loader)), {"accuracy", "loss"})
        y_true, y_prob, _ = trainer.inference(self.loader)
        self.assertEqual(y_true.shape, (4,))
        self.assertEqual(y_prob.shape, (4, 2))

    def test_model_without_stages_raises(self):
        dataset = create_sample_dataset(
            [{"patient_id": f"p{i}", "codes": ["a"], "label": i % 2} for i in range(2)],
            input_schema={"codes": "sequence"},
            output_schema={"label": "binary"},
        )
        trainer = self._trainer(MLP(dataset))
        with self.assertRaises(TypeError):
            trainer.train(get_dataloader(dataset, batch_size=2), stage="pretrain")

    def test_no_stage_keeps_checkpoint_names(self):
        self.model.set_stage("finetune")
        trainer = self._trainer()
        trainer.train(
            self.loader, val_dataloader=self.loader, epochs=1, monitor="accuracy"
        )
        self.assertEqual(self.model.training_stage, "finetune")
        self.assertEqual(self._files(trainer), {"last.ckpt", "best.ckpt"})

    def test_stage_restores_the_best_epoch_from_memory(self):
        # Without an output directory there are no checkpoint files.
        trainer = Trainer(model=self.model, device="cpu", enable_logging=False)
        states, losses = [], iter([1.0, 2.0, 3.0])

        def evaluate(_):
            states.append(copy.deepcopy(self.model.state_dict()))
            return {"loss": next(losses)}

        with patch.object(trainer, "evaluate", side_effect=evaluate):
            trainer.train(
                self.loader,
                val_dataloader=self.loader,
                epochs=3,
                stage="pretrain",
                monitor="loss",
                monitor_criterion="min",
                patience=2,
            )
        self.assertEqual(len(states), 3)
        weight = "temporal_projection.weight"
        self.assertFalse(torch.equal(states[0][weight], states[2][weight]))
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, states[0][key])

    def test_early_stopping_and_test_split_while_pretraining(self):
        trainer = self._trainer()
        scores = [{"loss": 1.0}, {"loss": 2.0}, {"loss": 0.5}]
        with patch.object(trainer, "evaluate", side_effect=scores) as evaluate:
            trainer.train(
                self.loader,
                val_dataloader=self.loader,
                test_dataloader=self.loader,
                epochs=5,
                steps_per_epoch=3,  # more than the loader's two batches
                max_grad_norm=1.0,
                stage="pretrain",
                monitor="loss",
                monitor_criterion="min",
                patience=1,
            )
        # two epochs, then the test split
        self.assertEqual(evaluate.call_count, 3)

    def test_last_weights_are_kept_without_memory_or_files(self):
        trainer = Trainer(model=self.model, device="cpu", enable_logging=False)
        states, losses = [], iter([1.0, 2.0])

        def evaluate(_):
            states.append(copy.deepcopy(self.model.state_dict()))
            return {"loss": next(losses)}

        with (
            patch.object(trainer, "evaluate", side_effect=evaluate),
            self.assertLogs("pyhealth.trainer", "WARNING"),
        ):
            trainer.train(
                self.loader,
                val_dataloader=self.loader,
                epochs=2,
                stage="pretrain",
                monitor="loss",
                monitor_criterion="min",
                keep_best_in_memory=False,
            )
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, states[1][key])

    def test_unknown_monitor_criterion_raises(self):
        with self.assertRaisesRegex(ValueError, "median"):
            self._trainer().train(
                self.loader,
                val_dataloader=self.loader,
                epochs=1,
                stage="pretrain",
                monitor="loss",
                monitor_criterion="median",
            )

    def test_model_fit_outside_the_trainer_raises(self):
        self.model.fit_outside_trainer = True
        with self.assertRaisesRegex(TypeError, "model.fit"):
            self._trainer().train(self.loader, epochs=1, stage="pretrain")

    def test_patient_ids_without_predictions(self):
        self.model.set_stage("pretrain")
        y_true, y_prob, _, patient_ids = self._trainer().inference(
            self.loader, return_patient_ids=True
        )
        self.assertIsNone(y_true)
        self.assertIsNone(y_prob)
        self.assertEqual(patient_ids, ["p0", "p1", "p2", "p3"])


class PlainModel(nn.Module):
    """A module that is no BaseModel; it has a ``mode`` only if one is given."""

    def __init__(self, mode=None):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        if mode is not None:
            self.mode = mode

    def forward(self, x, y, **kwargs):
        logit = self.linear(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logit, y)
        return {"loss": loss, "y_true": y, "y_prob": torch.sigmoid(logit)}


class TestInferenceWithoutLabelProcessor(unittest.TestCase):
    def setUp(self):
        self.batches = [
            {"x": torch.tensor([[0.0], [1.0]]), "y": torch.tensor([[0.0], [1.0]])},
            {"x": torch.tensor([[2.0]]), "y": torch.tensor([[1.0]])},
        ]

    def _trainer(self, mode=None):
        return Trainer(model=PlainModel(mode), device="cpu", enable_logging=False)

    def test_predictions_are_concatenated(self):
        trainer = self._trainer()
        y_true, y_prob, loss = trainer.inference(self.batches)
        np.testing.assert_array_equal(y_true, [[0.0], [1.0], [1.0]])
        with torch.no_grad():
            expected = torch.sigmoid(
                trainer.model.linear(torch.tensor([[0.0], [1.0], [2.0]]))
            )
        np.testing.assert_allclose(y_prob, expected.numpy(), rtol=1e-6)
        self.assertEqual(trainer.evaluate(self.batches), {"loss": loss})

    def test_metrics_function_of_a_mode(self):
        scores = get_metrics_fn("binary")(
            np.array([0, 1]), np.array([0.2, 0.9]), metrics=["roc_auc"]
        )
        self.assertEqual(scores, {"roc_auc": 1.0})
        with self.assertRaises(ValueError):
            get_metrics_fn("no_such_mode")

    def test_mode_selects_the_metrics(self):
        scores = self._trainer("binary").evaluate(self.batches)
        self.assertIn("roc_auc", scores)
        with self.assertRaises(ValueError):
            self._trainer("no_such_mode").evaluate(self.batches)


if __name__ == "__main__":
    unittest.main()
