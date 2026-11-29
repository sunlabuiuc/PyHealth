# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""Synthetic tests for DRO-COX and DRO-COX (SPLIT)."""

import math
import tempfile
import unittest
import warnings

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.metrics.survival import concordance_index
from pyhealth.models import (
    DROCox,
    chi_square_dro_loss,
    cox_individual_losses,
    dro_cox_split_ids,
    fit_dro_cox,
)
from pyhealth.trainer import Trainer


def brute_cox(risk, time, event, ref_risk=None, ref_time=None):
    """Equations 3 and 8 written as plain loops."""
    losses = []
    for i in range(len(risk)):
        if ref_risk is None:
            members = [risk[j] for j in range(len(risk)) if time[j] >= time[i]]
        else:
            members = [risk[i]]
            members += [r for r, t in zip(ref_risk, ref_time) if t >= time[i]]
        total = math.log(sum(math.exp(r) for r in members))
        losses.append(event[i] * (total - risk[i]))
    return losses


def grid_dro(losses, alpha):
    """Equation 7 minimized by repeatedly refining a grid over eta."""
    losses = np.asarray(losses, dtype=float)
    c = math.sqrt(2 * (1 / alpha - 1) ** 2 + 1)
    low, high = losses.min() - 100.0, losses.max()
    for _ in range(8):
        grid = np.linspace(low, high, 2001)
        excess = np.maximum(losses[None, :] - grid[:, None], 0)
        values = c * np.sqrt((excess**2).mean(axis=1)) + grid
        best = int(values.argmin())
        low, high = grid[max(best - 1, 0)], grid[min(best + 1, 2000)]
    return values[best]


def random_cohort(n, seed, ties=True):
    rng = np.random.default_rng(seed)
    risk = torch.tensor(rng.normal(size=n), dtype=torch.float64)
    if ties:
        time = torch.tensor(rng.integers(1, 6, size=n), dtype=torch.float64)
    else:
        time = torch.tensor(rng.permutation(n) + 1, dtype=torch.float64)
    event = torch.tensor(rng.integers(0, 2, size=n), dtype=torch.float64)
    return risk, time, event


class TestCoxLosses(unittest.TestCase):
    def test_matches_loops_with_ties(self):
        risk, time, event = random_cohort(5, 0)
        got = cox_individual_losses(risk, time, event)
        want = brute_cox(risk.tolist(), time.tolist(), event.tolist())
        np.testing.assert_allclose(got.numpy(), want, atol=1e-10)

    def test_split_matches_loops(self):
        risk, time, event = random_cohort(5, 1)
        ref_risk, ref_time, _ = random_cohort(4, 2)
        # One patient outlives every reference patient: empty reference set.
        time[0], event[0] = 100.0, 1.0
        got = cox_individual_losses(risk, time, event, ref_risk, ref_time)
        want = brute_cox(
            risk.tolist(),
            time.tolist(),
            event.tolist(),
            ref_risk.tolist(),
            ref_time.tolist(),
        )
        np.testing.assert_allclose(got.numpy(), want, atol=1e-10)
        self.assertEqual(got[0].item(), 0.0)

    def test_gradients(self):
        risk, time, event = random_cohort(5, 3)
        ref_risk, ref_time, _ = random_cohort(4, 4)
        time[0] = 100.0
        risk.requires_grad_(True)
        ref_risk.requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda r: cox_individual_losses(r, time, event), (risk,)
            )
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda r, s: cox_individual_losses(r, time, event, s, ref_time),
                (risk, ref_risk),
            )
        )

    def test_one_reference_argument_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "both"):
            cox_individual_losses(*random_cohort(3, 0), torch.zeros(2))


class TestDROLoss(unittest.TestCase):
    def test_matches_grid_search(self):
        rng = np.random.default_rng(5)
        for alpha in (0.1, 0.15, 0.3, 0.5, 0.9):
            losses = rng.exponential(size=20) * (rng.random(20) < 0.4)
            got = chi_square_dro_loss(torch.tensor(losses), alpha).item()
            self.assertAlmostEqual(got, grid_dro(losses, alpha), places=6)
            self.assertGreaterEqual(got, losses.mean())

    def test_gradient(self):
        losses = torch.linspace(0, 3, 5, dtype=torch.float64).requires_grad_(True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: chi_square_dro_loss(x, 0.3), (losses,), atol=1e-4
            )
        )

    def test_small_batch_returns_largest_loss(self):
        losses = torch.tensor([1.0, 2.0, 5.0], requires_grad=True)
        value = chi_square_dro_loss(losses, 0.1)
        value.backward()
        self.assertEqual(value.item(), 5.0)
        self.assertEqual(losses.grad.tolist(), [0.0, 0.0, 1.0])

    def test_all_zero_losses_have_finite_gradient(self):
        losses = torch.zeros(5, requires_grad=True)
        value = chi_square_dro_loss(losses, 0.2)
        value.backward()
        self.assertEqual(value.item(), 0.0)
        self.assertTrue(torch.isfinite(losses.grad).all())

    def test_errors(self):
        for alpha in (0.0, 1.0):
            with self.assertRaisesRegex(ValueError, "alpha"):
                chi_square_dro_loss(torch.ones(3), alpha)
        with self.assertRaisesRegex(ValueError, "empty"):
            chi_square_dro_loss(torch.empty(0), 0.5)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        samples = []
        for i in range(5):
            x = rng.normal(size=3)
            samples.append(
                {
                    "patient_id": f"p{i}",
                    "features": x.tolist(),
                    "duration": [float(rng.exponential(np.exp(-x[0])) + 0.01)],
                    "event": [float(i != 4)],
                }
            )
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dataset = create_sample_dataset(
            samples,
            {"features": "tensor"},
            {"duration": "tensor", "event": "tensor"},
        )
        cls.loader = get_dataloader(cls.dataset, batch_size=5, shuffle=False)
        cls.batch = next(iter(cls.loader))
        cls.d1 = ["p0", "p2", "p4"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def labels(self):
        return (
            self.batch["duration"].reshape(-1).float(),
            self.batch["event"].reshape(-1).float(),
        )

    def test_shapes_and_backward(self):
        for hidden in (None, 24):
            for alpha, d1 in ((None, None), (0.3, None), (0.3, self.d1)):
                model = DROCox(self.dataset, alpha, hidden, d1)
                output = model(**self.batch)
                self.assertEqual(output["logit"].shape, (5, 1))
                self.assertEqual(output["y_true"].shape, (5, 2))
                output["loss"].backward()
                for parameter in model.network.parameters():
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_l2_penalizes_weights_only(self):
        for hidden in (None, 4):
            torch.manual_seed(0)
            plain = DROCox(self.dataset, None, hidden)
            torch.manual_seed(0)
            ridge = DROCox(self.dataset, None, hidden, l2=0.5)
            penalty = sum(
                p.square().sum() for p in ridge.network.parameters() if p.dim() > 1
            )
            extra = ridge(**self.batch)["loss"] - plain(**self.batch)["loss"]
            self.assertAlmostEqual(extra.item(), 0.5 * penalty.item(), places=5)

    def test_l2_gradient_pulls_weights_toward_zero(self):
        torch.manual_seed(0)
        plain = DROCox(self.dataset, None)
        torch.manual_seed(0)
        ridge = DROCox(self.dataset, None, l2=100.0)
        for model in (plain, ridge):
            model(**self.batch)["loss"].backward()
        weight = ridge.network.weight
        torch.testing.assert_close(
            weight.grad - plain.network.weight.grad, 200.0 * weight.detach()
        )

    def test_rejects_bad_l2(self):
        for value in (-1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                DROCox(self.dataset, None, l2=value)

    def test_linear_has_no_intercept(self):
        model = DROCox(self.dataset)
        self.assertEqual(sum(p.numel() for p in model.network.parameters()), 3)
        self.assertIsNone(model.mode)

    def test_each_method_computes_its_loss(self):
        duration, event = self.labels()
        torch.manual_seed(0)
        model = DROCox(self.dataset, alpha=None)
        risk = model(features=self.batch["features"])["logit"].reshape(-1)
        losses = cox_individual_losses(risk, duration, event)
        loss = model(**self.batch)["loss"]
        self.assertAlmostEqual(loss.item(), (losses.sum() / event.sum()).item(), 5)

        model.alpha = 0.3
        loss = model(**self.batch)["loss"]
        self.assertAlmostEqual(loss.item(), chi_square_dro_loss(losses, 0.3).item(), 5)

        model.d1_ids = frozenset(self.d1)
        first = torch.tensor([i in model.d1_ids for i in self.batch["patient_id"]])
        want = sum(
            chi_square_dro_loss(
                cox_individual_losses(
                    risk[a], duration[a], event[a], risk[b], duration[b]
                ),
                0.3,
            )
            for a, b in ((first, ~first), (~first, first))
        )
        self.assertAlmostEqual(model(**self.batch)["loss"].item(), want.item(), 5)

    def test_split_batch_without_both_halves(self):
        model = DROCox(self.dataset, 0.3, d1_ids=["absent"])
        with self.assertRaisesRegex(ValueError, "both D1 and D2"):
            model(**self.batch)
        model.eval()
        unsplit = DROCox(self.dataset, 0.3)
        unsplit.load_state_dict(model.state_dict())
        unsplit.eval()
        self.assertEqual(
            model(**self.batch)["loss"].item(), unsplit(**self.batch)["loss"].item()
        )

    def test_prediction_without_labels(self):
        output = DROCox(self.dataset)(features=self.batch["features"])
        self.assertEqual(sorted(output), ["logit", "y_prob"])

    def test_small_batch_warns(self):
        with self.assertWarnsRegex(UserWarning, "single largest"):
            DROCox(self.dataset, alpha=0.1)(**self.batch)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            DROCox(self.dataset, alpha=0.5)(**self.batch)

    def test_errors(self):
        for kwargs, message in (
            ({"alpha": 1.5}, "alpha"),
            ({"hidden_dim": 0}, "hidden_dim"),
            ({"alpha": None, "d1_ids": ["p0"]}, "needs an alpha"),
            ({"d1_ids": []}, "empty"),
            ({"feature_key": "x"}, "input"),
            ({"event_key": "x"}, "output"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                DROCox(self.dataset, **kwargs)
        model = DROCox(self.dataset)
        bad = dict(self.batch, features=self.batch["features"] * float("nan"))
        with self.assertRaisesRegex(ValueError, "finite"):
            model(**bad)

    def test_trainer_lowers_loss_and_reports_it(self):
        for d1 in (None, self.d1):
            torch.manual_seed(0)
            model = DROCox(self.dataset, alpha=0.5, d1_ids=d1)
            before = model(**self.batch)["loss"].item()
            trainer = Trainer(model, enable_logging=False, device="cpu")
            trainer.train(self.loader, epochs=1, optimizer_params={"lr": 0.01})
            model.train()
            self.assertLess(model(**self.batch)["loss"].item(), before)
            self.assertEqual(list(trainer.evaluate(self.loader)), ["loss"])


class TestSplitIds(unittest.TestCase):
    def test_halves_are_disjoint_stratified_and_repeatable(self):
        ids = [str(i) for i in range(5)]
        events = [i % 2 for i in range(5)]
        d1, d2 = dro_cox_split_ids(ids, events)
        self.assertEqual((len(d1), len(d2)), (2, 3))
        self.assertEqual(sorted(d1 + d2), sorted(ids))
        self.assertEqual((d1, d2), dro_cox_split_ids(ids[::-1], events[::-1]))
        self.assertIn(sum(int(i) % 2 for i in d1), (0, 1, 2))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            dro_cox_split_ids(["a", "a"], [0, 1])
        with self.assertRaisesRegex(ValueError, "length"):
            dro_cox_split_ids(["a", "b"], [0])


class TestTrainingLoop(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n = 5
        features = rng.normal(size=(n, 3)).astype("float32")
        duration = rng.exponential(np.exp(-features[:, 0])).astype("float32")
        self.samples = [
            {
                "patient_id": str(i),
                "features": features[i].tolist(),
                "duration": [float(duration[i])],
                "event": [float(i != 4)],
            }
            for i in range(n)
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"features": "tensor"},
            output_schema={"duration": "tensor", "event": "tensor"},
        )
        self.batch = next(iter(get_dataloader(self.dataset, batch_size=n)))

    def build(self, **kwargs):
        torch.manual_seed(0)
        return DROCox(self.dataset, **kwargs)

    def test_matches_plain_adam_loop(self):
        d1 = ["0", "2", "4"]
        for kwargs in (
            {"alpha": None},
            {"alpha": 0.5, "hidden_dim": 4},
            {"alpha": 0.5, "d1_ids": d1},
        ):
            expected = self.build(**kwargs)
            optimizer = torch.optim.Adam(expected.parameters(), lr=0.01)
            losses = []
            for _ in range(2):
                optimizer.zero_grad()
                loss = expected(**self.batch)["loss"]
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            model = self.build(**kwargs)
            history = fit_dro_cox(model, self.batch, iterations=2)
            self.assertEqual([r["loss"] for r in history], losses)
            for got, want in zip(model.parameters(), expected.parameters()):
                torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_matches_pyhealth_trainer(self):
        loop = self.build(alpha=0.5)
        fit_dro_cox(loop, self.batch, iterations=1)
        other = self.build(alpha=0.5)
        trainer = Trainer(other, device="cpu", enable_logging=False)
        trainer.train(
            get_dataloader(self.dataset, batch_size=5, shuffle=True),
            epochs=1,
            optimizer_params={"lr": 0.01},
        )
        torch.testing.assert_close(other.network.weight, loop.network.weight)

    def test_history_and_validation_do_not_change_training(self):
        plain = self.build(alpha=0.5)
        fit_dro_cox(plain, self.batch, iterations=3)
        watched = self.build(alpha=0.5)
        history = fit_dro_cox(
            watched, self.batch, iterations=3, val_batch=self.batch, eval_every=2
        )
        self.assertEqual([r["iteration"] for r in history], [1, 2, 3])
        scored = [r["iteration"] for r in history if "val_c_index" in r]
        self.assertEqual(scored, [2, 3])
        self.assertFalse(watched.training)
        torch.testing.assert_close(watched.network.weight, plain.network.weight)
        with torch.no_grad():
            risk = watched(features=self.batch["features"])["logit"]
        want = concordance_index(
            self.batch["duration"].numpy(),
            self.batch["event"].numpy(),
            risk.numpy(),
        )
        self.assertEqual(history[-1]["val_c_index"], want)

    def test_errors(self):
        model = self.build(alpha=0.5)
        for kwargs in ({"lr": 0}, {"iterations": 0}, {"eval_every": 0}):
            with self.assertRaises(ValueError):
                fit_dro_cox(model, self.batch, **kwargs)
        unlabeled = {"features": self.batch["features"]}
        with self.assertRaisesRegex(ValueError, "duration"):
            fit_dro_cox(model, unlabeled)
        with self.assertRaisesRegex(ValueError, "duration"):
            fit_dro_cox(model, self.batch, val_batch=unlabeled)
        diverged = self.build(alpha=None)
        with torch.no_grad():
            diverged.network.weight.fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "iteration 1"):
            fit_dro_cox(diverged, self.batch, iterations=1)


if __name__ == "__main__":
    unittest.main()
