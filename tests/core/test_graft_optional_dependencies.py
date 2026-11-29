"""GRAFT unit tests with controlled optional-package boundaries.

These stubs exercise GRAFT's logic, not the external soft-rank/Cox algorithms.
The real-package integration tests remain in test_graft.py.

Contributor: Taejun Oh (NetID: taejuno2).
Paper: GRAFT: Decoupling Ranking and Calibration for Survival Analysis.
Paper link: https://arxiv.org/abs/2602.07884v2.
"""

import math
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from pyhealth.models import GRAFT
from pyhealth.models.graft import _fingerprint
from tests.core.test_graft import _calibrated, _ready


def _cohorts():
    train = {
        "features": [[0.0, 0.0], [0.6, 0.0], [0.1, 0.0], [-0.3, 0.0], [0.2, 0.0]],
        "duration": [1.0, 2.0, 3.0, 4.0, 5.0],
        "event": [1, 0, 1, 1, 0],
        "patient_id": [f"p{i}" for i in range(5)],
    }
    validation = {
        "features": [[100.0, 100.0], [200.0, 200.0]],
        "duration": [2.0, 9.0],
        "event": [1, 1],
        "patient_id": ["v0", "v1"],
    }
    return train, validation


def _fitting_model():
    return GRAFT(
        n_features=2,
        hidden_dim=2,
        min_neighbors=2,
        min_events=1,
        max_neighbors=4,
        dropout=0,
    )


def _package_stubs():
    rank = ModuleType("torchsort")
    rank.soft_rank = Mock(side_effect=lambda values, **kwargs: values + 2.0)
    lifelines = ModuleType("lifelines")
    lifelines.__path__ = []
    utils = ModuleType("lifelines.utils")
    utils.concordance_index = Mock(return_value=0.75)
    lifelines.utils = utils

    cox = Mock()
    cox.params_ = pd.Series({"score": -0.5})
    cox._norm_mean = pd.Series({"score": 0.25})
    cox.baseline_cumulative_hazard_ = pd.DataFrame(
        {"baseline": [0.1, 0.2, 0.4]}, index=[1.0, 3.0, 5.0]
    )
    cox.fit.return_value = cox
    cox.predict_partial_hazard.side_effect = lambda frame: np.exp(
        cox.params_["score"] * (frame["score"] - cox._norm_mean["score"])
    )
    lifelines.CoxPHFitter = Mock(return_value=cox)

    survival = ModuleType("sksurv")
    survival.__path__ = []
    nonparametric = ModuleType("sksurv.nonparametric")
    censor = Mock()
    censor.unique_time_ = np.array([-math.inf, 1.0, 3.0, 5.0])
    censor.prob_ = np.array([1.0, 0.9, 0.8, 0.7])
    censor.fit.return_value = censor
    nonparametric.CensoringDistributionEstimator = Mock(return_value=censor)
    util = ModuleType("sksurv.util")
    util.Surv = SimpleNamespace(
        from_arrays=Mock(
            side_effect=lambda event, time: np.rec.fromarrays(
                [event, time], names="event,time"
            )
        )
    )
    survival.nonparametric = nonparametric
    survival.util = util
    return {
        "torchsort": rank,
        "lifelines": lifelines,
        "lifelines.utils": utils,
        "sksurv": survival,
        "sksurv.nonparametric": nonparametric,
        "sksurv.util": util,
    }


class TestGRAFTOptionalPackageBoundaries(unittest.TestCase):
    def test_loss_midranks_monte_carlo_and_gradient(self):
        packages = _package_stubs()
        scores = torch.tensor([0.0, 0.02, 0.01], requires_grad=True)
        targets = torch.tensor([[1.0, 3.0], [1.0, 2.0], [4.0, 1.0]])
        expected_ranks = np.array([[1.5, 1.5, 3.0], [3.0, 2.0, 1.0]])
        expected = -np.mean(
            [
                np.corrcoef(scores.detach().numpy(), ranks)[0, 1]
                for ranks in expected_ranks
            ]
        )
        with patch.dict(sys.modules, packages):
            result = _ready(rank_tau=0.25)._loss(scores, targets)
        self.assertAlmostEqual(
            float(result["ranking_loss"].detach()), expected, places=5
        )
        result["loss"].backward()
        self.assertTrue(bool(torch.isfinite(scores.grad).all()))
        self.assertGreater(float(scores.grad.norm()), 0.0)
        call = packages["torchsort"].soft_rank.call_args
        self.assertEqual(call.args[0].shape, (1, 3))
        self.assertEqual(call.kwargs["regularization"], "l2")
        self.assertEqual(call.kwargs["regularization_strength"], 0.25)

    def test_loss_penalties_constants_and_invalid_targets(self):
        packages = _package_stubs()
        model = _ready(use_gates=True, sigma=0.5, gate_l0=0.01, l2=0.001)
        with torch.no_grad():
            model.eta.copy_(torch.tensor([-0.5, 0.5]))
            model.beta.copy_(torch.tensor([1.0, 2.0]))
            model.intercept.fill_(3.0)
        with patch.dict(sys.modules, packages):
            output = model._loss(torch.arange(3.0), torch.ones(3))
            self.assertEqual(float(output["ranking_loss"].detach()), 0.0)
            self.assertEqual(int(output["constant_target_draws"]), 1)
            self.assertAlmostEqual(float(output["gate_penalty"].detach()), 0.01)
            self.assertAlmostEqual(float(output["l2_penalty"].detach()), 0.0145)
            for targets in (
                torch.ones(2),
                torch.empty(3, 0),
                torch.ones(3, requires_grad=True),
            ):
                with self.subTest(targets=targets), self.assertRaises(ValueError):
                    model._loss(torch.arange(3.0), targets)

    def test_fit_restores_best_checkpoint_and_preserves_caller_rng(self):
        train, validation = _cohorts()
        model = _fitting_model()
        packages = _package_stubs()
        checkpoints = []

        def validation_score(*args):
            checkpoints.append(model.beta.detach().clone())
            return [0.8, 0.6, 0.7][len(checkpoints) - 1]

        packages["lifelines.utils"].concordance_index.side_effect = validation_score
        rng_before = torch.random.get_rng_state().clone()
        with patch.dict(sys.modules, packages):
            model.fit(train, validation, epochs=4, patience=2, batch_size=2)
        torch.testing.assert_close(rng_before, torch.random.get_rng_state())
        torch.testing.assert_close(model.beta, checkpoints[0])
        self.assertFalse(torch.equal(checkpoints[0], checkpoints[-1]))
        np.testing.assert_allclose(model.feature_mean.numpy(), [0.12, 0.0])
        self.assertEqual(model.training_info_["best_epoch"], 1)
        self.assertEqual(model.training_info_["stop_reason"], "patience")
        self.assertEqual(model.training_info_["training_subjects"], 5)
        self.assertTrue(model.ranking_fitted_)
        self.assertIsNone(model._gate_generator)
        self.assertFalse(model.training)

    def test_fit_epoch_limit_and_invalid_cohorts(self):
        train, validation = _cohorts()
        packages = _package_stubs()
        model = _fitting_model()
        with patch.dict(sys.modules, packages):
            model.fit(train, validation, epochs=1, patience=2, batch_size=5)
            self.assertEqual(model.training_info_["stop_reason"], "maximum_epochs")
            for settings in (
                {"epochs": 0},
                {"patience": 0},
                {"batch_size": 1},
                {"learning_rate": 0},
                {"learning_rate": math.nan},
                {"min_delta": -1},
            ):
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    model.fit(train, validation, **settings)
            with self.assertRaisesRegex(ValueError, "overlap"):
                model.fit(train, train)
            with self.assertRaisesRegex(ValueError, "increasing"):
                model.fit(train, validation, row_ids=[4, 3, 2, 1, 0])
            with self.assertRaisesRegex(ValueError, "integer"):
                model.fit(train, validation, row_ids=np.arange(5, dtype=float))

    def test_fit_nonfinite_loss_cleans_up_training_state(self):
        train, validation = _cohorts()
        packages = _package_stubs()
        packages["torchsort"].soft_rank.side_effect = lambda values, **kwargs: (
            values * float("nan")
        )
        model = _fitting_model()
        with (
            patch.dict(sys.modules, packages),
            self.assertRaisesRegex(FloatingPointError, "Nonfinite loss"),
        ):
            model.fit(train, validation, epochs=1)
        self.assertFalse(model.ranking_fitted_)
        self.assertIsNone(model._gate_generator)
        self.assertFalse(model.training)

    def test_calibration_copies_external_state_and_uses_only_training_rows(self):
        train, _ = _cohorts()
        model = _ready()
        x, times, events, _ = model._cohort(train)
        model.ranking_fitted_ = True
        model._training_fingerprint = _fingerprint(x, times, events)
        packages = _package_stubs()
        with patch.dict(sys.modules, packages):
            model.fit_calibration(train)
        cox = packages["lifelines"].CoxPHFitter.return_value
        packages["lifelines"].CoxPHFitter.assert_called_once_with(penalizer=0.0)
        frame, duration_key, event_key = cox.fit.call_args.args
        self.assertEqual((duration_key, event_key), ("duration", "event"))
        np.testing.assert_array_equal(frame["duration"], times)
        np.testing.assert_array_equal(frame["event"], events)
        np.testing.assert_allclose(frame["score"], model.predict_score(x))
        state = model.calibration_
        self.assertEqual(state["subjects"], 5)
        self.assertEqual(state["coefficient"], -0.5)
        self.assertEqual(state["score_mean"], 0.25)
        self.assertEqual(state["baseline_cumulative_hazard"], [0.1, 0.2, 0.4])
        self.assertEqual(state["censor_probabilities"], [1.0, 0.9, 0.8, 0.7])

    def test_calibration_rejects_changed_training_and_invalid_external_output(self):
        train, _ = _cohorts()
        for failure in ("unfitted", "changed", "nonfinite", "decreasing", "negative"):
            model = _ready()
            x, times, events, _ = model._cohort(train)
            model.ranking_fitted_ = failure != "unfitted"
            model._training_fingerprint = _fingerprint(x, times, events)
            packages = _package_stubs()
            cox = packages["lifelines"].CoxPHFitter.return_value
            data = train
            if failure == "changed":
                data = dict(train, event=[0, 1, 1, 1, 0])
            elif failure == "nonfinite":
                cox.params_["score"] = math.nan
            elif failure == "decreasing":
                cox.baseline_cumulative_hazard_.iloc[:, 0] = [0.2, 0.1, 0.4]
            elif failure == "negative":
                cox.baseline_cumulative_hazard_.iloc[:, 0] = [-0.1, 0.2, 0.4]
            error = RuntimeError if failure == "unfitted" else ValueError
            if failure == "nonfinite":
                error = FloatingPointError
            with self.subTest(failure=failure), patch.dict(sys.modules, packages):
                with self.assertRaises(error):
                    model.fit_calibration(data)
            self.assertIsNone(model.calibration_)

    def test_nonnegative_calibration_slope_warns_without_flipping_score(self):
        train, _ = _cohorts()
        model = _ready()
        x, times, events, _ = model._cohort(train)
        model.ranking_fitted_ = True
        model._training_fingerprint = _fingerprint(x, times, events)
        before = model.predict_score(x)
        packages = _package_stubs()
        packages["lifelines"].CoxPHFitter.return_value.params_["score"] = 0.5
        with patch.dict(sys.modules, packages), self.assertWarns(RuntimeWarning):
            model.fit_calibration(train)
        np.testing.assert_array_equal(before, model.predict_score(x))
        self.assertTrue(model.calibration_["nonnegative_slope"])

    def test_brier_uses_saved_training_censor_distribution_and_fixed_grid(self):
        model = _calibrated()
        data = {
            "features": [[float(i), 1.0] for i in range(5)],
            "duration": [1.0, 2.0, 2.0, 4.2, 7.0],
            "event": [1, 1, 0, 1, 0],
        }
        grid = np.array([1.25, 2.0, 2.7, 3.8])
        packages = _package_stubs()
        with (
            patch.dict(sys.modules, packages),
            patch.object(model, "predict_survival", return_value=np.full((5, 4), 0.5)),
        ):
            result = model.evaluate_survival(data, grid, horizon=4.5)
        expected = np.array([0.25, 0.275, 0.275, 0.275])
        np.testing.assert_allclose(result["brier"], expected)
        self.assertAlmostEqual(result["ibs"], np.trapezoid(expected, grid) / 2.55)
        self.assertEqual(result["c_index"], 0.75)
        self.assertEqual(result["administratively_censored"], 1)
        arguments = packages["lifelines.utils"].concordance_index.call_args.args
        np.testing.assert_array_equal(arguments[0], data["duration"])
        np.testing.assert_array_equal(arguments[2], data["event"])

    def test_brier_rejects_unsupported_weights_horizons_and_floors(self):
        data = {
            "features": [[0.0, 1.0], [2.0, 1.0]],
            "duration": [1.0, 6.0],
            "event": [1, 0],
        }
        for grid, horizon, floor in (
            ([1.5, 3.0], 5.0, 0.05),
            ([1.5, 3.0], 3.0, 0.05),
            ([1.5, 3.0], 6.0, 0.05),
            ([1.5, 3.0], 4.5, 0),
            ([1.5, 3.0], 4.5, 1.1),
        ):
            with self.subTest(grid=grid, horizon=horizon, floor=floor):
                with (
                    patch.dict(sys.modules, _package_stubs()),
                    self.assertRaises(ValueError),
                ):
                    _calibrated().evaluate_survival(data, grid, horizon, floor)

    def test_prediction_works_without_packages_and_methods_report_missing_packages(
        self,
    ):
        unavailable = {
            "torchsort": None,
            "lifelines": None,
            "lifelines.utils": None,
            "sksurv": None,
            "sksurv.nonparametric": None,
            "sksurv.util": None,
        }
        train, validation = _cohorts()
        with patch.dict(sys.modules, unavailable):
            model = _calibrated()
            self.assertTrue(
                np.isfinite(model.predict_survival([[1.0, 1.0]], [1.0, 2.0])).all()
            )
            with self.assertRaisesRegex(ImportError, "torchsort"):
                model._loss(torch.arange(3.0), torch.arange(3.0))
            with self.assertRaisesRegex(ImportError, "lifelines"):
                model.fit(train, validation)
            with self.assertRaisesRegex(ImportError, "scikit-survival"):
                model.fit_calibration(train)
            with self.assertRaisesRegex(ImportError, "lifelines"):
                model.evaluate_survival(train, [1.0, 2.0], 3.0)
        packages = _package_stubs()
        packages["sksurv"] = None
        packages["sksurv.nonparametric"] = None
        packages["sksurv.util"] = None
        with (
            patch.dict(sys.modules, packages),
            self.assertRaisesRegex(ImportError, "scikit-survival"),
        ):
            _ready().fit_calibration(train)


if __name__ == "__main__":
    unittest.main()
