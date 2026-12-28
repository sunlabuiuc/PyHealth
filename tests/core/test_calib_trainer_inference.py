"""Predictors that build their own output work with Trainer.inference."""

import unittest

import numpy as np

from pyhealth.calib.predictioninterval import (
    CVPlus,
    EnbPI,
    JackknifePlusAfterBootstrap,
    MCDropoutInterval,
)
from pyhealth.calib.predictionset import SPCI, MCDropout, NexCP
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RNN
from pyhealth.trainer import Trainer

N = 60


def dataset(label, schema):
    samples = [{"patient_id": str(i), "codes": ["a", "b"][: 1 + i % 2], "y": label(i)} for i in range(N)]
    return create_sample_dataset(samples, {"codes": "sequence"}, {"y": schema}, in_memory=True)


def members(data):
    return [RNN(data) for _ in range(3)]


class TestIntervals(unittest.TestCase):
    def build(self, data):
        rows = np.random.default_rng(0).integers(0, N, (3, N))
        interval = MCDropoutInterval(RNN(data), passes=3, random_state=0)
        interval.calibrate(data)
        enbpi = EnbPI(members(data), rows, alpha=0.2)
        enbpi.fit(data)
        bootstrap = JackknifePlusAfterBootstrap(members(data), rows, alpha=0.2)
        bootstrap.fit(data)
        cross = CVPlus(members(data), np.arange(N) % 3, alpha=0.2)
        cross.fit(data)
        nexcp = NexCP(RNN(data), alpha=0.2)
        nexcp.calibrate(data)
        spci = SPCI(RNN(data), alpha=0.2, lags=3, n_trees=5)
        spci.calibrate(data)
        return interval, enbpi, bootstrap, cross, nexcp, spci

    def test_loss_is_the_squared_error_of_the_prediction(self):
        data = dataset(lambda i: (i % 5) / 5, "regression")
        for predictor in self.build(data):
            with self.subTest(predictor=type(predictor).__name__):
                trainer = Trainer(predictor, enable_logging=False, device="cpu")
                y_true, y_prob, loss = trainer.inference(get_dataloader(data, N))
                expected = np.mean((np.ravel(y_true) - np.ravel(y_prob)) ** 2)
                self.assertAlmostEqual(loss, float(expected), places=5)
                self.assertIn("loss", trainer.evaluate(get_dataloader(data, 16)))
                unlabelled = predictor(codes=next(iter(get_dataloader(data, 4)))["codes"])
                self.assertNotIn("loss", unlabelled)
                self.assertNotIn("y_true", unlabelled)


class TestSets(unittest.TestCase):
    def test_loss_is_the_negative_log_likelihood(self):
        for schema, label in (("multiclass", lambda i: i % 3), ("binary", lambda i: i % 2)):
            data = dataset(label, schema)
            for head in ("full", "last"):
                with self.subTest(mode=schema, head=head):
                    predictor = MCDropout(RNN(data), passes=3, head=head, head_epochs=1, random_state=0)
                    predictor.fit(data)
                    trainer = Trainer(predictor, enable_logging=False, device="cpu")
                    y_true, y_prob, loss = trainer.inference(get_dataloader(data, N))
                    y_true = np.ravel(y_true).astype(int)
                    if schema == "binary":
                        y_prob = np.stack([1 - np.ravel(y_prob), np.ravel(y_prob)], axis=1)
                    expected = -np.mean(np.log(y_prob[np.arange(N), y_true]))
                    self.assertAlmostEqual(loss, float(expected), places=5)
                    self.assertIn("loss", trainer.evaluate(get_dataloader(data, 16)))
                    self.assertNotIn("loss", predictor(codes=next(iter(get_dataloader(data, 4)))["codes"]))


if __name__ == "__main__":
    unittest.main()
