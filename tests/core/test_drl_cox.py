# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Model, cohort collection, checkpoint, and optional fitting tests."""

import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import drl_cox as model_module
from pyhealth.models._drl_cox_solver import (
    DRLCoxPath,
    DRLCoxSolution,
    drl_cox_objective,
)
from pyhealth.models.drl_cox import DRLCox, collect_survival_arrays


X = [[0.3, 0.2], [1.0, 0.4], [0.6, -0.2], [0.2, -0.1], [-0.5, 0.3]]
T = [6.0, 2.0, 3.0, 8.0, 9.0]
E = [0, 1, 1, 1, 0]


def native_dataset():
    """A small in-memory PyHealth dataset; no real patient data or solver."""
    return create_sample_dataset(
        samples=[
            dict(patient_id=f"p{i}", features=row, duration=[T[i]], event=[E[i]])
            for i, row in enumerate(X)
        ],
        input_schema={"features": "tensor"},
        output_schema={"duration": "tensor", "event": "tensor"},
        in_memory=True,
    )


def mock_solution(beta, epsilon):
    """A known, finite coefficient vector for model-interface testing."""
    beta = np.asarray(beta, dtype=np.float64)
    objective = drl_cox_objective(X, T, E, beta, 0.0, epsilon, gamma=3)
    return DRLCoxSolution(
        beta, 0.0, epsilon, objective, objective, "optimal", "CLARABEL", 0.0, 3
    )


class TestDRLCox(unittest.TestCase):
    def test_forward_shapes_censoring_and_input_gradients(self):
        """Predict differentiably, including ties and censored risk-set members."""
        for tie_mode in ("inclusive", "prefix"):
            with self.subTest(tie_mode=tie_mode):
                model = DRLCox(input_dim=2, gamma=1, tie_mode=tie_mode)
                with self.assertRaisesRegex(RuntimeError, "fitted"):
                    model(features=[[1, 2]])
                model.coef_.copy_(torch.tensor([0.6, -0.3], dtype=torch.float64))
                model.fitted_.fill_(True)
                features = torch.tensor(
                    [[1.0, 1.0], [2.0, 0.0], [-1.0, 1.0]],
                    dtype=torch.float64, requires_grad=True,
                )
                t, e = torch.tensor([9.0, 2.0, 9.0]), torch.tensor([0.0, 1.0, 1.0])
                out = model(features=features, duration=t, event=e)
                self.assertIsNone(model.mode)
                self.assertTrue(model.fit_outside_trainer)
                self.assertEqual(out["risk_score"].shape, (3,))
                self.assertEqual(out["y_prob"].shape, (3, 1))
                self.assertEqual(out["y_true"].shape, (3, 2))
                torch.testing.assert_close(out["logit"], out["y_prob"])
                expected = drl_cox_objective(
                    features.detach().numpy(), t.numpy(), e.numpy(),
                    model.coef_.numpy(),
                    0.0, 0.0, gamma=1, tie_mode=tie_mode,
                )
                self.assertAlmostEqual(out["loss"].item(), expected, places=12)
                out["risk_score"].sum().backward()
                torch.testing.assert_close(features.grad, model.coef_.repeat(3, 1))
                self.assertEqual(model.predict_risk([1.0, 2.0]).shape, (1,))
                torch.testing.assert_close(
                    model.forward_from_embedding(features)["risk_score"],
                    out["risk_score"],
                )
                self.assertNotIn("loss", model(features=features))

    def test_collecting_samples_and_batched_data(self):
        """Preserve order and outcomes through samples, tensors, and batching."""
        rows = [
            dict(features=[1.0, 2.0], duration=[3.0], event=[1.0]),
            dict(features=[2.0, 3.0], duration=[5.0], event=[0.0]),
        ]
        x, t, e = collect_survival_arrays(rows)
        np.testing.assert_array_equal(x, [[1, 2], [2, 3]])
        np.testing.assert_array_equal(t, [3, 5])
        np.testing.assert_array_equal(e, [True, False])
        for source in (
            iter(rows), torch.utils.data.DataLoader(rows, batch_size=2),
            dict(features=torch.tensor(x, requires_grad=True), duration=t, event=e),
        ):
            actual = collect_survival_arrays(source)
            for arr, expected in zip(actual, (x, t, e)):
                np.testing.assert_array_equal(arr, expected)
        one_column, _, _ = collect_survival_arrays(
            dict(features=[2.0, 3.0], duration=[3.0, 5.0], event=[1, 0])
        )
        self.assertEqual(one_column.shape, (2, 1))
        with self.assertRaisesRegex(ValueError, "Missing"):
            collect_survival_arrays([dict(features=[1.0], duration=[1.0])])
        with self.assertRaisesRegex(TypeError, "dictionary"):
            collect_survival_arrays([[1.0]])
        with self.assertRaisesRegex(ValueError, "empty"):
            collect_survival_arrays([])
        loader = torch.utils.data.DataLoader(rows, batch_size=3, drop_last=True)
        with self.assertRaisesRegex(ValueError, "drop_last"):
            collect_survival_arrays(loader)

    def test_invalid_model_arguments(self):
        """Validate the model configuration before allocating fitted buffers."""
        for kwargs, message in (
            ({"input_dim": 0}, "input_dim"),
            ({"input_dim": 1.5}, "input_dim"),
            ({"input_dim": 2, "epsilon": -0.1}, "epsilon"),
            ({"input_dim": 2, "epsilon": np.nan}, "epsilon"),
            ({"input_dim": 2, "feature_key": "duration"}, "distinct"),
            ({"input_dim": 2, "gamma": 0}, "gamma"),
            ({}, "dataset or input_dim"),
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, message),
            ):
                DRLCox(**kwargs)

    def test_invalid_prediction_and_outcomes(self):
        """Reject unpaired, invalid or shape-mismatched survival labels."""
        model = DRLCox(input_dim=2)
        model.fitted_.fill_(True)
        for features, message in (
            ([[1.0]], "shape"), (np.empty((0, 2)), "shape"),
            ([[np.inf, 2.0]], "finite"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                model(features=features)
        for kwargs, message in (
            ({"duration": [1.0]}, "together"),
            ({"event": [1]}, "together"),
            ({"duration": [1.0, 2.0], "event": [1]}, "outcome arrays"),
            ({"duration": [0.0], "event": [1]}, "positive"),
            ({"duration": [1.0], "event": [2]}, "only 0 and 1"),
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, message),
            ):
                model(features=[[1.0, 2.0]], **kwargs)
        loss = model(features=[[1.0, 2.0]], duration=[1.0], event=[0])["loss"]
        self.assertEqual(loss.item(), 0.0)

    def test_native_fit_path_and_checkpoint_without_solver(self):
        """Exercise fit, radius selection and buffers on a native dataset."""
        dataset = native_dataset()
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        model = DRLCox(dataset, epsilon=0.1, gamma=3)
        self.assertEqual(model.input_dim, 2)
        candidates = {
            0.2: mock_solution([0.8, -0.3], 0.2),
            0.1: mock_solution([0.4, 0.6], 0.1),
        }
        path = DRLCoxPath(candidates, {}, 0.01)
        with patch.object(
            model_module, "solve_drl_cox_path", return_value=path
        ) as solve:
            self.assertIs(model.fit(loader, epsilons=[0.1, 0.2]), model)
        fitted_x, fitted_t, fitted_e, radii = solve.call_args.args
        expected = collect_survival_arrays(dataset)
        for actual, original in zip((fitted_x, fitted_t, fitted_e), expected):
            np.testing.assert_array_equal(actual, original)
        self.assertEqual(len(fitted_t), len(T))
        self.assertEqual(radii, [0.1, 0.2])
        self.assertEqual(solve.call_args.kwargs["gamma"], 3)
        self.assertEqual(model.selected_epsilon_.item(), 0.1)
        self.assertIs(model.fit_path_, path)
        np.testing.assert_allclose(
            model.predict_risk(X).numpy(), np.asarray(X) @ candidates[0.1].beta
        )
        self.assertIs(model.select_epsilon(0.2), model)
        self.assertAlmostEqual(model.objective_.item(), candidates[0.2].objective)
        clone = DRLCox(dataset)
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(clone.predict_risk(X), model.predict_risk(X))
        self.assertEqual(clone.selected_epsilon_.item(), 0.2)
        # A checkpoint stores the active fit, not the grid.
        with self.assertRaisesRegex(ValueError, "No successful"):
            clone.select_epsilon(0.2)

    def test_fit_errors_and_radius_selection(self):
        """An unavailable radius uses a successful fit; failures stay visible."""
        model = DRLCox(input_dim=2, epsilon=0.01)
        data = dict(features=X, duration=T, event=E)
        with self.assertRaisesRegex(ValueError, "No successful"):
            model.select_epsilon(0.01)
        with self.assertRaisesRegex(ValueError, "input_dim"):
            model.fit(dict(features=[[1.0]], duration=[1.0], event=[1]))
        with patch.dict(sys.modules, {"cvxpy": None}):
            with self.assertRaisesRegex(ImportError, "pip install cvxpy"):
                model.fit(data)
        path = DRLCoxPath(
            {0.2: mock_solution([1.0, 0.0], 0.2)}, {0.01: "mock failure"}, 0.0
        )
        with patch.object(model_module, "solve_drl_cox_path", return_value=path):
            model.fit(data, epsilons=[0.2, 0.01])
        self.assertEqual(model.selected_epsilon_.item(), 0.2)
        with self.assertRaisesRegex(ValueError, "No successful"):
            model.select_epsilon(0.01)
        failed_path = DRLCoxPath({}, {0.01: "mock failure"}, 0.0)
        with patch.object(
            model_module, "solve_drl_cox_path", return_value=failed_path
        ) as solve:
            with self.assertRaisesRegex(RuntimeError, "mock failure"):
                model.fit(data)
            self.assertEqual(solve.call_args.args[3], [0.01])
        self.assertFalse(bool(model.fitted_.item()))

    def test_native_fit_path_and_checkpoint(self):
        """Retain the real numerical integration test when optional packages exist."""
        try:
            import cvxpy as cp
        except ImportError:
            self.skipTest("Install cvxpy and clarabel for conic integration tests")
        if "CLARABEL" not in cp.installed_solvers():
            self.skipTest("Install clarabel for conic integration tests")
        dataset = native_dataset()
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        model = DRLCox(dataset, epsilon=0.1, gamma=3).fit(loader, epsilons=[0.1, 0.2])
        self.assertIsNotNone(model.fit_path_)
        self.assertFalse(model.fit_path_.errors)
        self.assertTrue(bool(model.fitted_))
        risks = model(features=torch.tensor(X))["risk_score"]
        self.assertEqual(risks.shape, (5,))
        self.assertTrue(bool(torch.isfinite(risks).all()))
        model.select_epsilon(0.2)
        clone = DRLCox(dataset, epsilon=0.1, gamma=3)
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(clone.predict_risk(X), model.predict_risk(X))


if __name__ == "__main__":
    unittest.main()
