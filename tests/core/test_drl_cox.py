# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Tests for native PyHealth model fitting, prediction, and serialization."""

import unittest

import numpy as np
import torch

from pyhealth.models._drl_cox_solver import drl_cox_objective
from pyhealth.models.drl_cox import DRLCox, collect_survival_arrays


class TestDRLCox(unittest.TestCase):
    """Verify the external-fit model's PyHealth interface."""

    def test_forward_shapes_censoring_and_input_gradients(self) -> None:
        """The model predicts differentiably with respect to inputs."""
        model = DRLCox(input_dim=2, gamma=1)
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            model(features=[[1, 2]])
        # Known coefficients for a solver-independent forward-pass unit test.
        model.coef_.copy_(torch.tensor([0.6, -0.3], dtype=torch.float64))
        model.fitted_.fill_(True)
        features = torch.tensor(
            [[1.0, 1.0], [2.0, 0.0], [-1.0, 1.0]],
            dtype=torch.float64, requires_grad=True,
        )
        t = torch.tensor([9.0, 2.0, 9.0])
        e = torch.tensor([0.0, 1.0, 1.0])
        out = model(features=features, duration=t, event=e)
        self.assertEqual(out["risk_score"].shape, (3,))
        self.assertEqual(out["y_prob"].shape, (3, 1))
        self.assertEqual(out["y_true"].shape, (3, 2))
        expected = drl_cox_objective(
            features.detach().numpy(), t.numpy(), e.numpy(),
            model.coef_.numpy(), 0.0, 0.0, gamma=1,
        )
        self.assertAlmostEqual(out["loss"].item(), expected, delta=1e-12)
        out["risk_score"].sum().backward()
        torch.testing.assert_close(features.grad, model.coef_.repeat(3, 1))
        with self.assertRaisesRegex(ValueError, "together"):
            model(features=features, duration=t)
        with self.assertRaisesRegex(ValueError, "shape"):
            model(features=[[1.0]])

    def test_collecting_samples_and_batched_data(self) -> None:
        """The collector preserves complete survival labels from a batch."""
        rows = [
            dict(features=[1.0, 2.0], duration=[3.0], event=[1.0]),
            dict(features=[2.0, 3.0], duration=[5.0], event=[0.0]),
        ]
        x, t, e = collect_survival_arrays(rows)
        np.testing.assert_array_equal(x, [[1, 2], [2, 3]])
        np.testing.assert_array_equal(t, [3, 5])
        np.testing.assert_array_equal(e, [True, False])
        complete_loader = torch.utils.data.DataLoader(rows, batch_size=2)
        batch_x, batch_t, batch_e = collect_survival_arrays(complete_loader)
        np.testing.assert_array_equal(batch_x, x)
        np.testing.assert_array_equal(batch_t, t)
        np.testing.assert_array_equal(batch_e, e)
        with self.assertRaisesRegex(ValueError, "Missing"):
            collect_survival_arrays([dict(features=[1.0], duration=[1.0])])
        loader = torch.utils.data.DataLoader(rows, batch_size=2, drop_last=True)
        with self.assertRaisesRegex(ValueError, "drop_last"):
            collect_survival_arrays(loader)

    def test_native_fit_path_and_checkpoint(self) -> None:
        """Fit a tiny genuine SampleDataset with the optional conic solver."""
        try:
            import cvxpy as cp
        except ImportError:
            self.skipTest("CVXPY is optional; install the drlcox extra")
        if "CLARABEL" not in cp.installed_solvers():
            self.skipTest("CLARABEL is optional; install the drlcox extra")
        from pyhealth.datasets import create_sample_dataset, get_dataloader

        x = [[0.3, 0.2], [1.0, 0.4], [0.6, -0.2], [0.2, -0.1], [-0.5, 0.3]]
        t, e = [6.0, 2.0, 3.0, 8.0, 9.0], [0, 1, 1, 1, 0]
        raw = [
            dict(patient_id=f"p{i}", features=features, duration=[t[i]], event=[e[i]])
            for i, features in enumerate(x)
        ]
        dataset = create_sample_dataset(
            samples=raw,
            input_schema={"features": "tensor"},
            output_schema={"duration": "tensor", "event": "tensor"},
            in_memory=True,
        )
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        model = DRLCox(dataset, epsilon=0.1, gamma=3).fit(loader, epsilons=[0.1, 0.2])
        self.assertTrue(model.fit_outside_trainer)
        self.assertIsNotNone(model.fit_path_)
        self.assertFalse(model.fit_path_.errors)
        self.assertTrue(bool(model.fitted_))
        risks = model(features=torch.tensor(x))["risk_score"]
        self.assertTrue(bool(torch.isfinite(risks).all()))
        self.assertEqual(risks.shape, (5,))
        model.select_epsilon(0.2)
        self.assertAlmostEqual(model.selected_epsilon_.item(), 0.2)
        clone = DRLCox(dataset, epsilon=0.1, gamma=3)
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(clone.predict_risk(x), model.predict_risk(x))
