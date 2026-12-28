"""Conformal PID control and AgACI, from their update rules to inference on a model."""

import math
import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import AgACI, ConformalPID
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


def _data(n=40):
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 0.1 * i} for i in range(n)]
    return create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True)


def _pid(**kwargs):
    method = ConformalPID(MLP(_data()).eval(), alpha=kwargs.pop("alpha", 0.2), **kwargs)
    method._calibration_scores = np.arange(1, 11) / 10.0
    method.reset()
    return method


class TestConformalPID(unittest.TestCase):
    def test_the_tracker_starts_at_the_calibration_quantile(self):
        method = _pid(integrator=None)
        self.assertEqual(method.q, 0.9)  # rank ceil(0.8 * 11) = 9
        method._update(0.95, True)
        method.reset()
        self.assertEqual(method.q, 0.9)

    def test_quantile_tracker_update_by_hand(self):
        method = _pid(integrator=None)
        method._update(0.95, True)  # step size 0.1 * 1.0, the largest recent score
        self.assertAlmostEqual(method.q, 0.9 + 0.1 * (1 - 0.2))
        method._update(0.1, False)
        self.assertAlmostEqual(method.q, 0.98 - 0.1 * 0.2)

    def test_the_step_size_follows_the_trailing_window(self):
        method = _pid(integrator=None, window=2)
        method._update(0.2, True)  # the window holds 1.0 and 0.2
        method._update(0.2, True)  # the window holds 0.2 and 0.2
        self.assertAlmostEqual(method.q, 0.9 + 0.1 * 0.8 + 0.02 * 0.8)

    def test_tangent_integrator_by_hand_and_at_its_limits(self):
        method = _pid(integrator="tan")
        c_sat = (2 / math.pi) * (math.ceil(math.log(1000) * 0.1) - 1 / math.log(1000))
        self.assertAlmostEqual(method.c_sat, c_sat)
        method._update(0.95, True)
        x = 0.8 * math.log(2) / c_sat  # one miss: the error sum is 1 - alpha
        self.assertAlmostEqual(method.q, 0.98 + math.tan(x))
        method._error_sum, method._t = 100.0, 2
        self.assertEqual(method._integrator(), np.inf)
        method._error_sum = -100.0
        self.assertEqual(method._integrator(), -np.inf)

    def test_constructor_checks(self):
        model = MLP(_data())
        for kwargs in (
            {"integrator": "linear"},
            {"eta_scale": 0.0},
            {"window": 0},
            {"horizon": 1},
            {"delta": 0.0},
            {"score_bound": 0.0},
            {"horizon": 2, "delta": 0.01},  # C_sat would not be positive
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ConformalPID(model, alpha=0.1, **kwargs)

    def test_inference_on_a_regression_model(self):
        data = _data()
        method = ConformalPID(MLP(data).eval(), alpha=0.2)
        method.calibrate(data)
        start = method.q
        batch = next(iter(get_dataloader(data, batch_size=5)))
        out = method(**batch)
        self.assertEqual(tuple(out["y_interval"].shape), (5, 2))
        self.assertNotEqual(method.q, start)


class TestAgACIInference(unittest.TestCase):
    def test_labels_update_the_experts_and_their_absence_does_not(self):
        data = _data()
        method = AgACI(MLP(data).eval(), alpha=0.2)
        method.calibrate(data)
        batch = next(iter(get_dataloader(data, batch_size=6)))

        silent = method(x=batch["x"])
        self.assertEqual(tuple(silent["y_interval"].shape), (6, 2))
        np.testing.assert_array_equal(method.expert_alpha, np.full(len(method.gammas), 0.2))

        out = method(**batch)
        self.assertEqual(tuple(out["y_interval"].shape), (6, 2))
        self.assertTrue(bool(torch.isfinite(out["y_interval"]).all()))
        np.testing.assert_allclose(out["y_true"].numpy(), batch["y"].numpy())
        self.assertTrue(torch.isfinite(out["loss"]))
        # an expert with a positive step size has moved its level
        self.assertTrue((method.expert_alpha[np.asarray(method.gammas) > 0] != 0.2).all())
        method.reset()
        np.testing.assert_array_equal(method.expert_alpha, np.full(len(method.gammas), 0.2))


class TestEvaluationThroughTheTrainer(unittest.TestCase):
    def test_agaci_can_be_evaluated_by_trainer_inference(self):
        from pyhealth.trainer import Trainer

        data = _data()
        method = AgACI(MLP(data).eval(), alpha=0.2)
        method.calibrate(data)
        y_true, y_prob, loss = Trainer(model=method, enable_logging=False).inference(get_dataloader(data, batch_size=6))
        self.assertEqual(len(y_true), len(data))
        self.assertEqual(len(y_prob), len(data))
        self.assertTrue(np.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
