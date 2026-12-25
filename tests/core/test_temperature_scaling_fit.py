"""TemperatureScaling must find the NLL-minimising temperature (Guo et al. 2017)."""

import unittest
from unittest import mock

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax

from pyhealth.calib.calibration import TemperatureScaling
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP

TARGET = "pyhealth.calib.calibration.temperature_scale.prepare_numpy_dataset"


def make_dataset(mode, n_classes=3):
    samples = []
    for i in range(12):
        label = {
            "multiclass": i % n_classes,
            "binary": i % 2,
            "multilabel": [i % n_classes],
        }[mode]
        samples.append(
            {
                "patient_id": f"p{i}",
                "record_id": f"r{i}",
                "x": [float(i), 1.0, 0.5],
                "label": label,
            }
        )
    return create_sample_dataset(
        samples,
        input_schema={"x": "tensor"},
        output_schema={"label": mode},
        dataset_name=f"ts_{mode}",
    )


def make_model(mode, n_classes=3):
    return MLP(make_dataset(mode, n_classes), embedding_dim=4, hidden_dim=4)


def fit(mode, logits, labels, **kwargs):
    scaler = TemperatureScaling(make_model(mode))
    with mock.patch(TARGET, return_value={"y_true": labels, "logit": logits}):
        scaler.calibrate(cal_dataset=None, **kwargs)
    return scaler


def multiclass_nll(logits, labels, temperature):
    log_p = log_softmax(logits / temperature, axis=1)
    return -log_p[np.arange(len(labels)), labels].mean()


def bce(logits, labels, temperature):
    p = np.clip(expit(logits / temperature), 1e-12, 1 - 1e-12)
    return -(labels * np.log(p) + (1 - labels) * np.log(1 - p)).mean()


def argmin(loss):
    return minimize_scalar(loss, bounds=(0.05, 30.0), method="bounded").x


def multiclass_data(true_temperature, seed=0, n=15000, k=4):
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=2.0, size=(n, k))
    probs = np.exp(log_softmax(logits / true_temperature, axis=1))
    labels = (probs.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
    return logits.astype(np.float32), labels.astype(np.int64)


class TestTemperatureScaling(unittest.TestCase):
    def test_multiclass_reaches_the_nll_minimiser_for_over_and_under_confidence(self):
        for true_temperature in (0.6, 1.0, 2.5, 4.0):
            with self.subTest(true_temperature=true_temperature):
                logits, labels = multiclass_data(true_temperature)
                best = argmin(lambda t: multiclass_nll(logits, labels, t))
                fitted = float(fit("multiclass", logits, labels).temperature)
                self.assertAlmostEqual(fitted, best, delta=0.02)
                self.assertAlmostEqual(fitted, true_temperature, delta=0.2)

    def test_binary_is_platt_scaling_of_the_logit(self):
        rng = np.random.default_rng(1)
        logits = rng.normal(scale=2.0, size=(15000, 1)).astype(np.float32)
        labels = (rng.random((15000, 1)) < expit(logits / 3.0)).astype(np.float32)
        best = argmin(lambda t: bce(logits, labels, t))
        fitted = float(fit("binary", logits, labels).temperature)
        self.assertAlmostEqual(fitted, best, delta=0.02)

    def test_multilabel_shared_temperature(self):
        rng = np.random.default_rng(2)
        logits = rng.normal(scale=2.0, size=(15000, 3)).astype(np.float32)
        labels = (rng.random(logits.shape) < expit(logits / 2.0)).astype(np.float32)
        best = argmin(lambda t: bce(logits, labels, t))
        fitted = float(fit("multilabel", logits, labels).temperature)
        self.assertAlmostEqual(fitted, best, delta=0.02)

    def test_multilabel_one_temperature_per_class(self):
        rng = np.random.default_rng(3)
        truths = np.array([0.7, 2.0, 4.0])
        logits = rng.normal(scale=2.0, size=(15000, 3)).astype(np.float32)
        labels = (rng.random(logits.shape) < expit(logits / truths)).astype(np.float32)
        fitted = fit("multilabel", logits, labels, mult_temp=True).temperature
        for j in range(3):
            best = argmin(lambda t: bce(logits[:, j], labels[:, j], t))
            self.assertAlmostEqual(float(fitted[j]), best, delta=0.03, msg=f"class {j}")

    def test_result_does_not_depend_on_the_starting_temperature(self):
        logits, labels = multiclass_data(3.0, seed=5, n=8000)
        results = []
        for start in (0.5, 1.5, 6.0):
            scaler = TemperatureScaling(make_model("multiclass"))
            scaler.temperature.data.fill_(start)
            with mock.patch(TARGET, return_value={"y_true": labels, "logit": logits}):
                scaler.calibrate(cal_dataset=None)
            results.append(float(scaler.temperature))
        self.assertLess(max(results) - min(results), 0.02)

    def test_recalibrating_gives_the_same_answer(self):
        logits, labels = multiclass_data(2.0, seed=6, n=8000)
        scaler = fit("multiclass", logits, labels)
        first = float(scaler.temperature)
        with mock.patch(TARGET, return_value={"y_true": labels, "logit": logits}):
            scaler.calibrate(cal_dataset=None)
        self.assertAlmostEqual(float(scaler.temperature), first, delta=0.01)

    def test_calibrated_probabilities_have_lower_nll_than_the_originals(self):
        logits, labels = multiclass_data(3.0, seed=7, n=8000)
        scaler = fit("multiclass", logits, labels)
        before = multiclass_nll(logits, labels, 1.0)
        after = multiclass_nll(logits, labels, float(scaler.temperature))
        self.assertLess(after, before - 0.05)

    def test_forward_divides_the_logits_by_the_temperature(self):
        for mode in ("multiclass", "binary", "multilabel"):
            with self.subTest(mode=mode):
                dataset = make_dataset(mode)
                model = MLP(dataset, embedding_dim=4, hidden_dim=4)
                scaler = TemperatureScaling(model)
                scaler.temperature.data.fill_(2.0)
                batch = next(iter(get_dataloader(dataset, batch_size=8, shuffle=False)))
                with torch.no_grad():
                    base = model(**batch)
                    out = scaler(**batch)
                torch.testing.assert_close(out["logit"], base["logit"] / 2.0)
                torch.testing.assert_close(
                    out["y_prob"], model.label_processor.activation(base["logit"] / 2.0)
                )
                self.assertTrue(torch.isfinite(out["loss"]))

    def test_a_non_positive_or_non_finite_temperature_is_rejected(self):
        # A negative temperature would reverse the class ranking, so it must raise.
        logits, labels = multiclass_data(2.0, seed=8, n=500)
        for bad in (-1.0, 0.0, float("nan"), float("inf")):
            with self.subTest(temperature=bad):
                scaler = TemperatureScaling(make_model("multiclass"))
                forced = lambda closure: scaler.temperature.data.fill_(bad)
                with mock.patch(TARGET, return_value={"y_true": labels, "logit": logits}):
                    with mock.patch("torch.optim.LBFGS.step", side_effect=forced):
                        with self.assertRaisesRegex(
                            RuntimeError, "non-positive or non-finite"
                        ):
                            scaler.calibrate(cal_dataset=None)


if __name__ == "__main__":
    unittest.main()
