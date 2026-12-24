"""Unit tests for Trainer FileHandler cleanup and empty-dataloader guards."""

import logging
import math
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from pyhealth.trainer import Trainer
from pyhealth.trainer import logger as trainer_logger


class _DummyModel(nn.Module):
    def __init__(self, mode: str | None = None):
        super().__init__()
        self.mode = mode
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        return {"loss": self.weight.sum()}


class TestTrainerSafety(unittest.TestCase):
    def tearDown(self):
        for handler in list(trainer_logger.handlers):
            if isinstance(handler, logging.FileHandler):
                trainer_logger.removeHandler(handler)
                handler.close()

    def test_multiple_trainers_do_not_leak_file_handlers(self):
        with tempfile.TemporaryDirectory() as tmp:
            t1 = Trainer(
                _DummyModel(),
                device="cpu",
                enable_logging=True,
                output_path=tmp,
                exp_name="exp1",
            )
            h1 = t1._log_handler
            self.assertIsInstance(h1, logging.FileHandler)

            t2 = Trainer(
                _DummyModel(),
                device="cpu",
                enable_logging=True,
                output_path=tmp,
                exp_name="exp2",
            )
            h2 = t2._log_handler
            self.assertIsInstance(h2, logging.FileHandler)
            self.assertNotEqual(h1, h2)

            file_handlers = [
                h
                for h in trainer_logger.handlers
                if isinstance(h, logging.FileHandler)
            ]
            self.assertEqual(len(file_handlers), 1)
            self.assertIs(file_handlers[0], h2)

            # close() detaches and is idempotent
            t2.close()
            t2.close()
            remaining = [
                h
                for h in trainer_logger.handlers
                if isinstance(h, logging.FileHandler)
            ]
            self.assertEqual(len(remaining), 0)

    def test_preexisting_external_file_handler_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            external = logging.FileHandler(f"{tmp}/external.log")
            trainer_logger.addHandler(external)
            try:
                t1 = Trainer(
                    _DummyModel(),
                    device="cpu",
                    enable_logging=True,
                    output_path=tmp,
                    exp_name="exp1",
                )
                self.assertIn(external, trainer_logger.handlers)
                self.assertIsNotNone(external.stream)
                t1.close()
                self.assertIn(external, trainer_logger.handlers)
                self.assertIsNotNone(external.stream)
            finally:
                trainer_logger.removeHandler(external)
                external.close()

    def test_empty_dataloader_guards(self):
        trainer = Trainer(
            _DummyModel(mode=None), device="cpu", enable_logging=False
        )
        empty_loader = DataLoader([], batch_size=2)

        # train() with 0 steps should not raise ZeroDivisionError
        trainer.train(train_dataloader=empty_loader, epochs=1)

        # evaluate() with mode=None on empty dataloader returns NaN loss
        scores = trainer.evaluate(empty_loader)
        self.assertIn("loss", scores)
        self.assertTrue(math.isnan(scores["loss"]))

        # inference() on empty dataloader raises a clear ValueError
        with self.assertRaisesRegex(ValueError, "empty"):
            trainer.inference(empty_loader)


if __name__ == "__main__":
    unittest.main()
