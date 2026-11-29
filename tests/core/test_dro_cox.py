"""Synthetic tests for DRO-COX and DRO-COX (SPLIT).

Paper: Hu and Chen, 2022. https://arxiv.org/abs/2211.10508
"""

import math
import tempfile
import unittest
import warnings

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    DROCox,
    chi_square_dro_loss,
    cox_individual_losses,
    dro_cox_split_ids,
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
        risk, time, event = random_cohort(25, 0)
        got = cox_individual_losses(risk, time, event)
        want = brute_cox(risk.tolist(), time.tolist(), event.tolist())
        np.testing.assert_allclose(got.numpy(), want, atol=1e-10)

    def test_split_matches_loops(self):
        risk, time, event = random_cohort(20, 1)
        ref_risk, ref_time, _ = random_cohort(13, 2)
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
        risk, time, event = random_cohort(8, 3)
        ref_risk, ref_time, _ = random_cohort(7, 4)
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
            losses = rng.exponential(size=400) * (rng.random(400) < 0.4)
            got = chi_square_dro_loss(torch.tensor(losses), alpha).item()
            self.assertAlmostEqual(got, grid_dro(losses, alpha), places=6)
            self.assertGreaterEqual(got, losses.mean())

    def test_gradient(self):
        losses = torch.linspace(0, 3, 60, dtype=torch.float64).requires_grad_(True)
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
        losses = torch.zeros(500, requires_grad=True)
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
        for i in range(40):
            x = rng.normal(size=3)
            samples.append(
                {
                    "patient_id": f"p{i}",
                    "features": x.tolist(),
                    "duration": [float(rng.exponential(np.exp(-x[0])) + 0.01)],
                    "event": [float(i % 4 != 0)],
                }
            )
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dataset = create_sample_dataset(
            samples,
            {"features": "tensor"},
            {"duration": "tensor", "event": "tensor"},
        )
        cls.loader = get_dataloader(cls.dataset, batch_size=40, shuffle=False)
        cls.batch = next(iter(cls.loader))
        cls.d1 = [f"p{i}" for i in range(0, 40, 2)]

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
                self.assertEqual(output["logit"].shape, (40, 1))
                self.assertEqual(output["y_true"].shape, (40, 2))
                output["loss"].backward()
                for parameter in model.network.parameters():
                    self.assertTrue(torch.isfinite(parameter.grad).all())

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
            trainer.train(self.loader, epochs=5, optimizer_params={"lr": 0.05})
            model.train()
            self.assertLess(model(**self.batch)["loss"].item(), before)
            self.assertEqual(list(trainer.evaluate(self.loader)), ["loss"])


class TestSplitIds(unittest.TestCase):
    def test_halves_are_disjoint_stratified_and_repeatable(self):
        ids = [str(i) for i in range(21)]
        events = [i % 2 for i in range(21)]
        d1, d2 = dro_cox_split_ids(ids, events)
        self.assertEqual((len(d1), len(d2)), (10, 11))
        self.assertEqual(sorted(d1 + d2), sorted(ids))
        self.assertEqual((d1, d2), dro_cox_split_ids(ids[::-1], events[::-1]))
        self.assertIn(sum(int(i) % 2 for i in d1), (4, 5, 6))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            dro_cox_split_ids(["a", "a"], [0, 1])
        with self.assertRaisesRegex(ValueError, "length"):
            dro_cox_split_ids(["a", "b"], [0])


if __name__ == "__main__":
    unittest.main()
