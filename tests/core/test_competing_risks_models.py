"""Competing-risks tasks and models: cause assignment, hand-checked likelihoods at zero logits, probabilities at the horizon and recovery of known hazards."""
import math
import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import DeepHitCR, MultinomialHazardCR


def _data(n=24, causes=2, seed=0):
    rng = np.random.default_rng(seed)
    samples = [{"patient_id": f"p{i}", "features": [float(rng.normal()), 1.0], "duration": [float(1.0 + rng.uniform(0, 9))], "event": [float(rng.integers(0, causes + 1))]} for i in range(n)]
    return create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"}, in_memory=True)


def _batch(dataset):
    rows = [dataset[i] for i in range(len(dataset))]
    return {"features": torch.stack([torch.as_tensor(r["features"], dtype=torch.float32) for r in rows]),
            "duration": torch.stack([torch.as_tensor(r["duration"], dtype=torch.float32).reshape(-1)[0] for r in rows]),
            "event": torch.stack([torch.as_tensor(r["event"], dtype=torch.float32).reshape(-1)[0] for r in rows])}


class TestModels(unittest.TestCase):
    def test_multinomial_hazard_loss_at_zero_logits_matches_a_hand_calculation(self):
        data = _data(); model = MultinomialHazardCR(data, num_causes=2, horizon=5.0, hidden_dims=(4,), num_intervals=4)
        torch.nn.init.zeros_(model.head.weight); torch.nn.init.zeros_(model.head.bias)
        batch = _batch(data)
        out = model(**batch)
        j = model._interval(batch["duration"]).double()
        # uniform pi = 1/3: an event in interval j costs (j + 1) log 3, a censoring j log 3
        expected = (torch.where(batch["event"] > 0.5, j + 1, j) * math.log(3)).mean()
        self.assertAlmostEqual(float(out["loss"]), float(expected), places=5)

    def test_deephit_cr_loss_at_zero_logits_matches_a_hand_calculation(self):
        data = _data(); model = DeepHitCR(data, num_causes=2, horizon=5.0, alpha=1.0, hidden_dims=(4,), num_intervals=4)
        torch.nn.init.zeros_(model.head.weight); torch.nn.init.zeros_(model.head.bias)
        batch = _batch(data)
        out = model(**batch)
        c, k = model.num_cuts, 2
        j = model._interval(batch["duration"]).double()
        total = k * c + 1                                                       # all cells equally likely
        event = math.log(total) * torch.ones_like(j)
        censored = math.log(total) - torch.log((c - 1 - j) * k + 1)             # cells in later intervals and the tail
        expected = torch.where(batch["event"] > 0.5, event, censored).mean()
        self.assertAlmostEqual(float(out["loss"]), float(expected), places=5)

    def test_deephit_cr_ranking_term_matches_a_pairwise_calculation(self):
        data = _data(); torch.manual_seed(0)
        model = DeepHitCR(data, num_causes=2, horizon=5.0, alpha=0.0, sigma=0.1, hidden_dims=(4,), num_intervals=4).eval()
        batch = _batch(data)
        out = model(**batch)
        n, causes, cuts = len(data), 2, model.num_cuts
        incidence = out["logit"].exp()[:, : causes * cuts].reshape(n, causes, cuts).cumsum(dim=2)
        interval = model._interval(batch["duration"]).tolist()
        duration, event = batch["duration"].tolist(), batch["event"].tolist()
        total = 0.0
        for i in range(n):
            for j in range(n):
                cause = int(event[i]) - 1
                if cause >= 0 and duration[i] < duration[j]:
                    difference = float(incidence[i, cause, interval[i]] - incidence[j, cause, interval[i]])
                    total += math.exp(-difference / 0.1)
        self.assertGreater(total, 0.0)
        self.assertAlmostEqual(float(out["loss"]) / (total / n), 1.0, places=4)

    def test_probabilities_at_a_horizon_past_the_last_cut_follow_the_closed_form(self):
        data = _data(); model = MultinomialHazardCR(data, num_causes=2, horizon=1e6, hidden_dims=(4,), num_intervals=4)
        torch.nn.init.zeros_(model.head.weight); torch.nn.init.zeros_(model.head.bias)
        prob = model(**_batch(data))["y_prob"]
        q, c = 1 / 3, model.num_cuts
        self.assertAlmostEqual(float(prob[0, 0]), q ** c, places=5)             # no event in any of the intervals
        self.assertAlmostEqual(float(prob[0, 1]), (1 - q ** c) / 2, places=5)  # the causes share the rest equally

    def test_outputs_are_probability_vectors_for_both_models(self):
        data = _data(causes=3)
        for cls in (MultinomialHazardCR, DeepHitCR):
            model = cls(data, num_causes=3, horizon=4.0, hidden_dims=(8,), num_intervals=5)
            prob = model(**_batch(data))["y_prob"]
            self.assertEqual(tuple(prob.shape), (len(data), 4))
            self.assertTrue(bool((prob >= -1e-6).all())); np.testing.assert_allclose(prob.sum(dim=1).detach().numpy(), 1.0, atol=1e-5)

    def test_a_linear_model_recovers_known_constant_hazards(self):
        rng = np.random.default_rng(0); n = 3000
        t = rng.exponential(1 / 0.15, size=n); cause = np.where(rng.uniform(size=n) < 2 / 3, 1, 2); c = rng.exponential(1 / 0.05, size=n)
        duration, event = np.minimum(t, c), np.where(t <= c, cause, 0)
        samples = [{"patient_id": f"p{i}", "features": [float(rng.normal())], "duration": [float(max(duration[i], 1e-3))], "event": [float(event[i])]} for i in range(n)]
        data = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"}, in_memory=True)
        for cls, kwargs in ((MultinomialHazardCR, {}), (DeepHitCR, {"alpha": 1.0})):
            torch.manual_seed(0)
            model = cls(data, num_causes=2, horizon=5.0, hidden_dims=(), num_intervals=10, **kwargs)
            batch = _batch(data); opt = torch.optim.Adam(model.parameters(), lr=0.05)
            for _ in range(300):
                opt.zero_grad(); model(**batch)["loss"].backward(); opt.step()
            model.eval()
            with torch.no_grad():
                prob = model(**batch)["y_prob"].mean(dim=0).numpy()
            truth = np.array([math.exp(-0.75), (0.10 / 0.15) * (1 - math.exp(-0.75)), (0.05 / 0.15) * (1 - math.exp(-0.75))])
            np.testing.assert_allclose(prob, truth, atol=0.04, err_msg=cls.__name__)

    def test_argument_and_event_checks(self):
        data = _data()
        with self.assertRaises(ValueError):
            MultinomialHazardCR(data, num_causes=1)
        with self.assertRaises(ValueError):
            DeepHitCR(data, horizon=0)
        model = MultinomialHazardCR(data, num_causes=2, hidden_dims=(4,), num_intervals=4)
        bad = _batch(data); bad["event"] = bad["event"] + 3
        with self.assertRaises(ValueError):
            model(**bad)


class TestNeuralFineGrayCR(unittest.TestCase):
    def test_outputs_and_the_horizon_probabilities(self):
        from pyhealth.models import NeuralFineGrayCR
        data = _data(causes=2)
        torch.manual_seed(0)
        model = NeuralFineGrayCR(data, num_causes=2, horizon=4.0, hidden_dims=(6,), survival_dims=(6,)).eval()
        batch = _batch(data)
        with torch.no_grad():
            out = model(**batch)
            cif = model.inner(model.input_norm(batch["features"]), time=torch.full((len(data),), 4.0, dtype=torch.float32))["cif"].float()
        self.assertEqual(tuple(out["y_prob"].shape), (len(data), 3))
        np.testing.assert_allclose(out["y_prob"].sum(dim=1).numpy(), 1.0, atol=1e-5)
        np.testing.assert_allclose(out["y_prob"][:, 1:].numpy(), cif.numpy(), atol=1e-5)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(tuple(out["y_true"].shape), (len(data), 2))

    def test_a_duration_past_the_last_cut_is_scored_in_the_last_interval(self):
        data = _data()
        for cls in (MultinomialHazardCR, DeepHitCR):
            torch.manual_seed(0)
            model = cls(data, num_causes=2, horizon=4.0, hidden_dims=(4,), num_intervals=4).eval()
            batch = _batch(data)
            last = float(model.cuts[-1])
            at_end = {**batch, "duration": torch.full_like(batch["duration"], last)}
            beyond = {**batch, "duration": torch.full_like(batch["duration"], last + 100.0)}
            self.assertAlmostEqual(float(model(**beyond)["loss"]), float(model(**at_end)["loss"]), places=6)

    def test_a_training_batch_of_one_row_is_accepted(self):
        from pyhealth.models import NeuralFineGrayCR
        data = _data(causes=2); torch.manual_seed(0)
        model = NeuralFineGrayCR(data, num_causes=2, horizon=4.0, hidden_dims=(6,), survival_dims=(6,)).train()
        out = model(**{key: value[:1] for key, value in _batch(data).items()})
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_trains_through_the_loss_and_checks_its_arguments(self):
        from pyhealth.models import NeuralFineGrayCR
        data = _data(causes=2); torch.manual_seed(1)
        model = NeuralFineGrayCR(data, num_causes=2, horizon=4.0, hidden_dims=(6,), survival_dims=(6,)); batch = _batch(data)
        before = float(model(**batch)["loss"]); optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        for _ in range(60):
            optimizer.zero_grad(); model(**batch)["loss"].backward(); optimizer.step()
        self.assertLess(float(model(**batch)["loss"]), before)
        with self.assertRaises(ValueError):
            NeuralFineGrayCR(data, num_causes=1)
        bad = _batch(data); bad["event"] = bad["event"] + 3
        with self.assertRaises(ValueError):
            model(**bad)


if __name__ == "__main__":
    unittest.main()
