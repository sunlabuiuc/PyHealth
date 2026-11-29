"""Synthetic tests for the Weibull AFT model with average and DRO losses.

Extends Hu and Chen, 2022. https://arxiv.org/abs/2211.10508
"""

import math
import tempfile
import unittest
import warnings

import numpy as np
import torch
from scipy.stats import weibull_min

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    DROWeibullAFT,
    chi_square_dro_loss,
    fit_dro_cox,
    weibull_individual_losses,
    weibull_time_scale,
)


def cohort(n=40, seed=0, unit=1.0):
    """Weibull times with mu = 1 - 0.8 * x0, sigma = 0.5 and random censoring."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 2)).astype("float32")
    time = np.exp(1.0 - 0.8 * features[:, 0]) * rng.weibull(2.0, size=n)
    censor = rng.exponential(8.0, size=n)
    samples = [
        {
            "patient_id": str(i),
            "features": features[i].tolist(),
            "duration": [float(min(time[i], censor[i]) * unit)],
            "event": [float(time[i] <= censor[i])],
        }
        for i in range(n)
    ]
    dataset = create_sample_dataset(
        samples=samples,
        input_schema={"features": "tensor"},
        output_schema={"duration": "tensor", "event": "tensor"},
    )
    return dataset, next(iter(get_dataloader(dataset, batch_size=n)))


class TestLikelihood(unittest.TestCase):
    def test_matches_scipy(self):
        rng = np.random.default_rng(1)
        mu, log_sigma = rng.normal(size=50), rng.normal(scale=0.4, size=50)
        time = rng.exponential(2.0, size=50) + 0.05
        event = rng.integers(0, 2, size=50).astype(float)
        law = weibull_min(c=np.exp(-log_sigma), scale=np.exp(mu))
        # Density of log T is t * f(t).
        want = -np.where(event == 1, law.logpdf(time) + np.log(time), law.logsf(time))
        got = weibull_individual_losses(
            *(torch.tensor(a) for a in (mu, log_sigma, time, event))
        )
        np.testing.assert_allclose(got.numpy(), want, rtol=1e-9)

    def test_positive_durations_required(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            weibull_individual_losses(*(torch.zeros(1),) * 4)

    def test_extreme_z_stays_finite_with_gradient(self):
        log_scale = torch.tensor([-500.0, 0.0], requires_grad=True)
        log_sigma = torch.full((2,), -5.0)
        losses = weibull_individual_losses(
            log_scale, log_sigma, torch.full((2,), 2.0), torch.ones(2)
        )
        total = chi_square_dro_loss(losses, 0.5)
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(log_scale.grad).all())
        self.assertLess(log_scale.grad[0].item(), 0.0)

    def test_time_scale(self):
        got = weibull_time_scale(torch.tensor([0.0, 3.0]), torch.tensor([0.0, 0.0]))
        self.assertEqual(got, 3.5)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.dataset, self.batch = cohort()

    def build(self, dataset=None, **kwargs):
        torch.manual_seed(0)
        return DROWeibullAFT(dataset or self.dataset, **kwargs)

    def test_loss_is_average_or_dro_of_separate_losses(self):
        for shared in (False, True):
            for hidden in (None, 4):
                kwargs = {"shared_shape": shared, "hidden_dim": hidden}
                kwargs["min_duration"] = 1e-6
                base = self.build(alpha=None, **kwargs)
                robust = self.build(alpha=0.5, **kwargs)
                mu, log_sigma = base.weibull_parameters(self.batch["features"])
                losses = weibull_individual_losses(
                    mu,
                    log_sigma,
                    self.batch["duration"].reshape(-1),
                    self.batch["event"].reshape(-1),
                )
                torch.testing.assert_close(base(**self.batch)["loss"], losses.mean())
                torch.testing.assert_close(
                    robust(**self.batch)["loss"], chi_square_dro_loss(losses, 0.5)
                )

    def test_each_loss_uses_one_patient(self):
        model = self.build(alpha=None)
        whole = model(**self.batch)["loss"]
        parts = [
            model(**{k: v[i : i + 1] for k, v in self.batch.items()})["loss"]
            for i in range(40)
        ]
        torch.testing.assert_close(whole, torch.stack(parts).mean())

    def test_loss_does_not_depend_on_time_unit(self):
        values = []
        for unit in (1.0, 365.0):
            dataset, batch = cohort(unit=unit)
            model = self.build(
                dataset, alpha=0.3, time_scale=2.0 * unit, min_duration=0.01 * unit
            )
            values.append(model(**batch)["loss"])
        torch.testing.assert_close(values[0], values[1], rtol=1e-4, atol=1e-4)

    def test_zero_duration_is_floored(self):
        model = self.build(min_duration=0.5)
        batch = dict(self.batch)
        batch["duration"] = torch.zeros_like(batch["duration"])
        self.assertTrue(torch.isfinite(model(**batch)["loss"]))
        batch["duration"] = batch["duration"] - 1
        with self.assertRaisesRegex(ValueError, "negative"):
            model(**batch)

    def test_survival_matches_risk_score(self):
        model = self.build(hidden_dim=4)
        features = self.batch["features"]
        risk = model(features=features)["logit"].reshape(-1)
        for i in range(5):
            median = torch.exp(-risk[i])
            probability = model.survival(features[i : i + 1], median.reshape(1))
            self.assertAlmostEqual(probability.item(), 0.5, places=4)
        curve = model.survival(features, torch.tensor([0.1, 1.0, 10.0]))
        self.assertEqual(curve.shape, (40, 3))
        self.assertTrue(bool((curve[:, 1:] <= curve[:, :-1]).all()))
        with self.assertRaisesRegex(ValueError, "positive"):
            model.survival(features, torch.tensor([0.0]))

    def test_shared_shape(self):
        model = self.build(shared_shape=True)
        _, log_sigma = model.weibull_parameters(self.batch["features"])
        self.assertEqual(len(set(log_sigma.tolist())), 1)
        model(**self.batch)["loss"].backward()
        self.assertNotEqual(model.log_sigma.grad.item(), 0.0)

    def test_extreme_features_do_not_diverge(self):
        batch = dict(self.batch)
        batch["features"] = batch["features"].clone()
        batch["features"][0] = 40.0
        for hidden in (None, 4):
            model = self.build(alpha=0.1, hidden_dim=hidden)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                history = fit_dro_cox(model, batch, lr=0.01, iterations=50)
            self.assertLess(history[-1]["loss"], history[0]["loss"])

    def test_starts_from_one_exponential_model(self):
        model = self.build(hidden_dim=4, time_scale=3.0)
        mu, log_sigma = model.weibull_parameters(self.batch["features"])
        torch.testing.assert_close(mu, torch.full((40,), math.log(3.0)))
        torch.testing.assert_close(log_sigma, torch.zeros(40))

    def test_gradients_and_small_batch_warning(self):
        model = self.build(alpha=0.1, hidden_dim=4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model(**self.batch)["loss"].backward()
        self.assertTrue(any("larger batch" in str(w.message) for w in caught))
        for parameter in model.network.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_state_dict_keeps_time_scale(self):
        model = self.build(time_scale=7.0)
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            torch.save(model.state_dict(), handle.name)
            other = self.build(time_scale=1.0)
            other.load_state_dict(torch.load(handle.name, weights_only=True))
        torch.testing.assert_close(
            other(**self.batch)["logit"], model(**self.batch)["logit"]
        )
        self.assertAlmostEqual(other.log_time_scale.item(), math.log(7.0), places=6)

    def test_errors(self):
        for kwargs in (
            {"alpha": 1.0},
            {"hidden_dim": 0},
            {"time_scale": 0},
            {"min_duration": 0},
            {"feature_key": "x"},
            {"event_key": "x"},
        ):
            with self.assertRaises(ValueError):
                self.build(**kwargs)
        model = self.build()
        with self.assertRaisesRegex(ValueError, "both"):
            model(features=self.batch["features"], duration=self.batch["duration"])
        with self.assertRaisesRegex(ValueError, "finite"):
            model(features=torch.full((2, 2), float("nan")))

    def test_training_recovers_parameters(self):
        dataset, batch = cohort(n=1500, seed=2)
        scale = weibull_time_scale(batch["duration"], batch["event"])
        torch.manual_seed(0)
        model = DROWeibullAFT(
            dataset,
            alpha=None,
            shared_shape=True,
            time_scale=scale,
            min_duration=1e-4,
        )
        fit_dro_cox(model, batch, lr=0.05, iterations=300)
        weight = model.network.weight[0].tolist()
        intercept = (model.network.bias[0] + model.log_time_scale).item()
        self.assertAlmostEqual(weight[0], -0.8, delta=0.05)
        self.assertAlmostEqual(weight[1], 0.0, delta=0.05)
        self.assertAlmostEqual(intercept, 1.0, delta=0.05)
        self.assertAlmostEqual(math.exp(model.log_sigma.item()), 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
