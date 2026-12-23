"""Tests for training in stages with ``Trainer.train(..., stage=...)``."""

import os
import tempfile
import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP, MultiViewContrastiveTimeSeriesModel
from pyhealth.trainer import Trainer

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


if __name__ == "__main__":
    unittest.main()
