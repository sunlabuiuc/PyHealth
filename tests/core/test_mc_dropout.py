"""Monte Carlo dropout baselines."""

import unittest

import torch
from torch import nn

from pyhealth.calib.predictioninterval import MCDropoutInterval
from pyhealth.calib.predictionset import MCDropout
from pyhealth.calib.predictionset.mc_dropout import (
    dropout_modules,
    dropout_on,
    top_probability_sets,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP, RNN


def data(labels, mode):
    samples = [
        {"patient_id": f"p{i}", "visit_id": f"v{i}", "codes": ["a", "b"] if i % 2 else ["c", "d", "a"], "label": y}
        for i, y in enumerate(labels)
    ]
    return create_sample_dataset(samples, {"codes": "sequence"}, {"label": mode}, in_memory=True)


def batch_of(dataset, size=6):
    return next(iter(get_dataloader(dataset, batch_size=size, shuffle=False)))


class TestPieces(unittest.TestCase):
    def test_top_probability_sets_by_hand(self):
        probs = torch.tensor([[0.5, 0.3, 0.2], [0.95, 0.03, 0.02]])
        self.assertEqual(top_probability_sets(probs, 0.2).tolist(), [[True, True, False], [True, False, False]])
        self.assertEqual(top_probability_sets(probs, 0.01).tolist(), [[True, True, True], [True, True, True]])

    def test_only_dropout_modules_switch_on(self):
        net = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(0.5)).eval()
        found = dropout_modules(net)
        self.assertEqual(found, [net[2]])
        with dropout_on(found):
            self.assertTrue(net[2].training)
            self.assertFalse(net[1].training)
        self.assertFalse(net[2].training)


class TestMCDropoutSets(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.data = data([i % 3 for i in range(24)], "multiclass")

    def test_a_model_with_dropout_is_sampled_and_averaged(self):
        predictor = MCDropout(RNN(self.data), alpha=0.1, passes=20, random_state=1)
        self.assertEqual(predictor.head_mode, "full")
        batch = batch_of(self.data)
        samples = predictor.eval().sample_probabilities(**batch)
        self.assertEqual(tuple(samples.shape), (20, 6, 3))
        self.assertGreater(float(samples.std(0).max()), 0.0)
        out = predictor.eval()(**batch)
        torch.testing.assert_close(out["y_prob"], samples.mean(0))
        torch.testing.assert_close(out["y_prob"].sum(-1), torch.ones(6))
        self.assertTrue(bool(out["y_predset"].gather(1, out["y_prob"].argmax(1, keepdim=True)).all()))

    def test_passes_repeat_after_eval_and_leave_the_model_in_eval_mode(self):
        model = RNN(self.data)
        predictor = MCDropout(model, passes=5, random_state=3)
        batch = batch_of(self.data)
        first = predictor.eval()(**batch)["y_prob"]
        torch.testing.assert_close(predictor.eval()(**batch)["y_prob"], first)
        self.assertFalse(any(m.training for m in model.modules()))

    def test_a_model_without_dropout_gets_a_new_last_layer(self):
        model = MLP(self.data)
        with self.assertRaises(ValueError):
            MCDropout(model, head="full")
        before = {k: v.clone() for k, v in model.state_dict().items()}
        predictor = MCDropout(model, passes=10, head_epochs=2, random_state=0)
        self.assertEqual(predictor.head_mode, "last")
        with self.assertRaises(RuntimeError):
            predictor.eval()(**batch_of(self.data))
        predictor.fit(self.data)
        samples = predictor.eval().sample_probabilities(**batch_of(self.data))
        self.assertGreater(float(samples.std(0).max()), 0.0)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])  # the trained model is untouched

class TestMCDropoutInterval(unittest.TestCase):
    def test_interval_is_centred_on_the_mean_of_the_passes(self):
        torch.manual_seed(0)
        regression = data([float(i % 4) for i in range(24)], "regression")
        predictor = MCDropoutInterval(RNN(regression), alpha=0.1, passes=10, random_state=0)
        with self.assertRaises(RuntimeError):
            predictor(**batch_of(regression))
        predictor.calibrate(regression)
        self.assertGreater(predictor.noise_variance, 0.0)
        out = predictor.eval()(**batch_of(regression))
        lower, upper = out["y_interval"][:, 0], out["y_interval"][:, 1]
        torch.testing.assert_close((lower + upper) / 2, out["y_prob"][:, 0])
        self.assertTrue(bool((upper > lower).all()))

    def test_models_without_dropout_are_refused(self):
        regression = data([float(i % 4) for i in range(8)], "regression")
        with self.assertRaises(ValueError):
            MCDropoutInterval(MLP(regression))


def test_noise_variance_when_the_passes_surround_the_truth():
    import numpy as np

    from pyhealth.calib.predictioninterval.mc_dropout import fit_noise_variance

    truth = np.random.default_rng(0).normal(size=500)
    samples = np.stack([truth - 2.0, truth + 2.0])  # the mean prediction is exact
    assert abs(fit_noise_variance(samples, truth) - 4.0) < 0.2


if __name__ == "__main__":
    unittest.main()
