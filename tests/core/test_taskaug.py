"""Small, synthetic binary ECG tests for TaskAug.

Author: Yixuan Wang (yixuan41).
Paper: Data Augmentation for Electrocardiograms (Raghu et al., 2022).
Paper link: https://proceedings.mlr.press/v174/raghu22a.html
"""

import io
import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import TaskAug
from pyhealth.models.taskaug import _ECGPolicy, _time_mask


class TestTaskAug(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, self.rng_state)
        torch.manual_seed(32)
        self.x = torch.randn(4, 2, 64)
        self.y = torch.tensor([0, 1, 0, 1])

    def test_pyhealth_batch_and_unlabeled_inference(self):
        samples = [
            {"patient_id": f"p{i}", "ecg": x.numpy(), "target": int(y)}
            for i, (x, y) in enumerate(zip(self.x, self.y))
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"ecg": "tensor"},
            output_schema={"target": "binary"},
        )
        batch = next(iter(get_dataloader(dataset, batch_size=4, shuffle=False)))
        model = TaskAug(dataset, num_leads=2, width=2).eval()
        with torch.no_grad():
            labeled = model(**batch)
            prediction = model(ecg=batch["ecg"])
            torch.manual_seed(123)
            repeated = model(ecg=batch["ecg"])
        self.assertEqual(set(prediction), {"logit", "y_prob"})
        self.assertEqual(prediction["y_prob"].shape, (4, 1))
        self.assertEqual(labeled["y_true"].shape, (4, 1))
        self.assertTrue(torch.isfinite(labeled["loss"]))
        torch.testing.assert_close(prediction["y_prob"], labeled["y_prob"])
        torch.testing.assert_close(repeated["y_prob"], prediction["y_prob"])

    def test_classifier_step_does_not_update_policy(self):
        for mode in ("none", "mask", "frozen", "learned"):
            with self.subTest(mode=mode):
                model = TaskAug(num_leads=2, width=2, augmentation=mode)
                result = model(waveform=self.x, label=self.y)
                result["loss"].backward()
                self.assertTrue(torch.isfinite(model.classifier[-1].weight.grad).all())
                self.assertGreater(model.classifier[-1].weight.grad.abs().sum(), 0)
                self.assertTrue(all(p.grad is None for p in model.policy.parameters()))

    def test_hyperstep_changes_only_policy(self):
        model = TaskAug(num_leads=2, width=2)
        before = {k: v.clone() for k, v in model.classifier.state_dict().items()}
        initial = [p.detach().clone() for p in model.policy.parameters()]
        optimizer = torch.optim.RMSprop(model.policy.parameters(), lr=1e-2)
        torch.manual_seed(7)
        loss = model.policy_step(
            self.x, self.y, -self.x, 1 - self.y, optimizer=optimizer
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(loss.requires_grad)
        self.assertTrue(model.training and model.classifier.training)
        for name, value in model.classifier.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.classifier.parameters()))
        self.assertTrue(
            any(
                torch.any(p != old)
                for p, old in zip(model.policy.parameters(), initial)
            )
        )
        for p in model.policy.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_hypergradient_matches_scalar_finite_difference(self):
        # Scalar logistic regression makes the Hessian and its Neumann series
        # evaluable without autograd. Use a deterministic scale as the policy.
        class Scale(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.factor = torch.nn.Parameter(torch.tensor(0.3, dtype=torch.double))

            def forward(self, x, labels):
                return (1 + self.factor) * x

        model = TaskAug(num_leads=1, width=1).double()
        model.classifier = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool1d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(1, 1, bias=False, dtype=torch.double),
        )
        model.policy = Scale()
        with torch.no_grad():
            model.classifier[-1].weight.fill_(0.4)
        x = torch.tensor([-1.0, 2.0], dtype=torch.double)
        v = torch.tensor([-0.5, 0.75], dtype=torch.double)
        y = torch.tensor([0.0, 1.0], dtype=torch.double)
        factor, delta, eta = 0.3, 1e-5, 0.1

        def training_gradient(scale):
            z = (1 + scale) * x
            return (((0.4 * z).sigmoid() - y) * z).mean()

        mixed = training_gradient(factor + delta) - training_gradient(factor - delta)
        mixed /= 2 * delta
        z = (1 + factor) * x
        pred = (0.4 * z).sigmoid()
        hessian = (pred * (1 - pred) * z.square()).mean()
        validation = (((0.4 * v).sigmoid() - y) * v).mean()
        expected = -eta * mixed * (2 - eta * hessian) * validation

        optimizer = torch.optim.SGD(model.policy.parameters(), lr=1.0)
        model.policy_step(
            x[:, None, None].expand(-1, 1, 2),
            y,
            v[:, None, None].expand(-1, 1, 2),
            y,
            optimizer=optimizer,
            inner_lr=eta,
            neumann_terms=1,
        )
        torch.testing.assert_close(
            model.policy.factor.grad, expected, rtol=1e-8, atol=1e-12
        )
        torch.testing.assert_close(model.policy.factor, factor - expected)

    def test_all_transforms_are_finite_and_class_conditional(self):
        policy = _ECGPolicy()
        with torch.no_grad():
            policy.magnitudes[:, :, 0] = -1
            policy.magnitudes[:, :, 1] = 1
        for op in range(len(policy.operations)):
            with self.subTest(operation=policy.operations[op]):
                x = self.x.detach().requires_grad_()
                transformed = policy._transform(x, op, policy.magnitudes[0], self.y)
                self.assertEqual(transformed.shape, x.shape)
                self.assertTrue(torch.isfinite(transformed).all())
                transformed.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                if policy.operations[op] not in {"mask", "identity"}:
                    grad = policy.magnitudes.grad
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad[..., 0].abs().sum(), 0)
                    self.assertGreater(grad[..., 1].abs().sum(), 0)
                    policy.zero_grad(set_to_none=True)

    def test_fixed_mask(self):
        ones = torch.ones(4, 2, 20)
        masked = _time_mask(ones, 0.25)
        self.assertTrue(((masked == 0).sum(dim=-1) == 5).all())
        torch.testing.assert_close(masked[:, 0], masked[:, 1])
        for row in masked[:, 0]:
            indices = torch.where(row == 0)[0]
            self.assertEqual(int(indices[-1] - indices[0]), 4)
        torch.testing.assert_close(ones, _time_mask(ones, 0))
        torch.testing.assert_close(torch.zeros_like(ones), _time_mask(ones, 1))

    def test_save_and_load_state_dict(self):
        model = TaskAug(num_leads=2, width=2, augmentation="learned").eval()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        reloaded = TaskAug(num_leads=2, width=2, augmentation="learned").eval()
        reloaded.load_state_dict(torch.load(buffer, weights_only=True))
        with torch.no_grad():
            expected = model(waveform=self.x)["y_prob"]
            actual = reloaded(waveform=self.x)["y_prob"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_invalid_inputs(self):
        model = TaskAug(num_leads=2, width=2)
        for params in ({"augmentation": "wrong"}, {"mask_fraction": 1.1}, {"width": 0}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                TaskAug(**params)
        with self.assertRaisesRegex(ValueError, "waveform|Expected"):
            model(waveform=self.x.transpose(1, 2))
        with self.assertRaisesRegex(ValueError, "binary label"):
            model(waveform=self.x, label=self.y * 2)
        policy_opt = torch.optim.RMSprop(model.policy.parameters(), lr=1e-2)
        with self.assertRaisesRegex(ValueError, "optimizer"):
            model.policy_step(
                self.x,
                self.y,
                self.x,
                self.y,
                optimizer=torch.optim.Adam(model.parameters()),
            )
        with self.assertRaisesRegex(ValueError, "inner_lr"):
            model.policy_step(
                self.x, self.y, self.x, self.y, optimizer=policy_opt, inner_lr=0.0
            )
        with self.assertRaisesRegex(ValueError, "neumann_terms"):
            model.policy_step(
                self.x, self.y, self.x, self.y, optimizer=policy_opt, neumann_terms=-1
            )
        model.eval()
        with self.assertRaisesRegex(ValueError, "train mode"):
            model.policy_step(self.x, self.y, self.x, self.y, optimizer=policy_opt)
        frozen = TaskAug(num_leads=2, width=2, augmentation="frozen")
        with self.assertRaisesRegex(ValueError, "learned"):
            frozen.policy_step(
                self.x,
                self.y,
                self.x,
                self.y,
                optimizer=torch.optim.RMSprop(frozen.policy.parameters(), lr=1e-2),
            )
