"""Synthetic tests for the fixed-expert SUPPORT2 example's preprocessing/metrics.

Author: Shuxian Xu (NetID: sx30).
Paper: Let the Experts Speak: Improving Survival Prediction & Calibration
via Mixture-of-Experts Heads, https://proceedings.mlr.press/v297/morrill26a.html.

The two hand-calculated ``_score_predictions`` tests require the optional
``scikit-survival==0.25.0`` package and report a unittest skip when it is absent.
Install the example dependencies documented in ``examples.support2_experiment``
to run them. The remaining preprocessing, IPCW ECE, and neural experiment smoke
tests run without scikit-survival. The experiment smoke test mocks scoring and
classical models; the one-epoch ablation smoke test mocks scoring only.
"""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from examples import support2_experiment, support2_survival_moe
from examples.support2_experiment import (
    _bin_durations,
    _censoring_kaplan_meier,
    _censoring_probability,
    _evaluation_times,
    _ipcw_equal_mass_ece,
    _score_predictions,
    _survival_from_pmf,
    prepare_split,
    run_experiment,
)
from examples.support2_survival_moe import create_synthetic_support2
from pyhealth.models import PersonalizedSurvivalMoE, SurvivalMoE


def _tied_duration_data() -> pd.DataFrame:
    durations = np.tile(np.arange(1, 301), 2)
    return pd.DataFrame(
        {
            "sno": [f"patient-{index}" for index in range(len(durations))],
            "age": np.linspace(20, 90, len(durations)),
            "d.time": durations,
            "death": np.tile([0, 1], 300),
        }
    )


class Support2SurvivalMoEExampleTest(unittest.TestCase):
    def test_run_ablation_one_epoch_writes_single_seed_outputs(self):
        scores = {
            "ece": 0.1,
            "c_index": 62.5,
            "brier_25": 0.2,
            "brier_50": 0.25,
            "brier_75": 0.3,
        }
        with TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "support2.csv"
            output_dir = root / "ablation"
            create_synthetic_support2(csv_path, n_samples=200, seed=11)
            # Keep real preprocessing/training; reduce the sweep to one setting
            # and mock only the optional scikit-survival scoring boundary.
            with (
                patch.dict(
                    support2_survival_moe.STUDY_CONFIGS, {"A2": (("time_bins", 6),)}
                ),
                patch.object(
                    support2_survival_moe, "_score_predictions", return_value=scores
                ) as scorer,
            ):
                metrics, summary, stability = support2_survival_moe.run_ablation(
                    csv_path,
                    output_dir,
                    seeds=(11,),
                    max_epochs=1,
                    batch_size=64,
                    studies=("A2",),
                    device_name="cpu",
                )

            scorer.assert_called_once()
            self.assertEqual(len(metrics), 1)
            self.assertEqual(len(summary), 1)
            self.assertEqual(metrics.loc[0, "actual_time_bins"], 6)
            self.assertTrue(stability.empty)  # One seed has no seed pairs.
            recorded = pd.read_csv(output_dir / "ablation_by_seed.csv")
            self.assertEqual(recorded.loc[0, "setting"], "bins_6")
            self.assertEqual(recorded.loc[0, "seed"], 11)
            recorded_summary = pd.read_csv(output_dir / "ablation_summary.csv")
            for metric, value in scores.items():
                self.assertEqual(recorded.loc[0, metric], value)
                self.assertEqual(recorded_summary.loc[0, f"{metric}_mean"], value)
            assignments = pd.read_csv(output_dir / "ablation_assignments.csv")
            self.assertEqual(len(assignments), 200)
            self.assertEqual(assignments["sno"].nunique(), 200)
            self.assertEqual(set(assignments["seed"]), {11})
            self.assertTrue(
                pd.read_csv(output_dir / "ablation_routing_stability.csv").empty
            )

    def test_run_experiment_trains_existing_baseline_and_writes_outputs(self):
        # Exercise loading, preprocessing, training, PMF evaluation and output
        # writing even without scikit-survival. Only its scoring/classical-model
        # boundaries are mocked; metric correctness is checked separately below.
        trained_models = []
        train = support2_experiment._train_neural_model

        def capture_model(**kwargs):
            model = train(**kwargs)
            trained_models.append(model)
            return model

        def score(split, risk, survival, all_times, brier_times, ece_times):
            self.assertEqual(risk.shape, (len(split.x_test),))
            self.assertTrue(np.isfinite(risk).all())
            self.assertEqual(survival.shape, (len(split.x_test), len(all_times)))
            self.assertTrue(np.all((survival >= 0) & (survival <= 1 + 1e-6)))
            self.assertTrue(np.all(np.diff(survival, axis=1) <= 1e-6))
            return {
                "ece": 0.1 * len(trained_models),
                "c_index": 60.0,
                "brier_25": 0.1,
                "brier_50": 0.2,
                "brier_75": 0.3,
            }

        with TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "support2.csv"
            output_dir = root / "results"
            create_synthetic_support2(csv_path, n_samples=200, seed=11)
            with (
                patch.object(
                    support2_experiment,
                    "_train_neural_model",
                    side_effect=capture_model,
                ),
                patch.object(
                    support2_experiment, "_score_predictions", side_effect=score
                ),
                patch.object(
                    support2_experiment, "_fit_classical_models", return_value={}
                ),
            ):
                metrics, summary = run_experiment(
                    csv_path,
                    output_dir=output_dir,
                    seeds=(11, 22),
                    max_epochs=1,
                    batch_size=64,
                    hidden_dim=8,
                    num_layers=1,
                    num_experts=2,
                    num_time_bins=6,
                    device_name="cpu",
                    include_rsf=False,
                )

            self.assertEqual(len(metrics), 4)
            self.assertEqual(set(summary["model"]), {"fixed", "personalized_single"})
            self.assertTrue(
                np.isfinite(metrics.select_dtypes("number").to_numpy()).all()
            )
            for fixed, baseline in zip(trained_models[::2], trained_models[1::2]):
                self.assertIsInstance(fixed, SurvivalMoE)
                self.assertIsInstance(baseline, PersonalizedSurvivalMoE)
                self.assertEqual(baseline.num_experts, 1)

            for filename in (
                "metrics_by_seed.csv",
                "metrics_summary.csv",
                "routing_stability_ari.csv",
                "cluster_profiles.csv",
            ):
                self.assertTrue((output_dir / filename).exists(), filename)
            assignments = pd.read_csv(output_dir / "fixed_moe_assignments.csv")
            self.assertEqual(len(assignments), 400)
            self.assertEqual(set(assignments["seed"]), {11, 22})
            self.assertEqual(
                assignments.groupby("seed")["sno"].nunique().tolist(), [200, 200]
            )
            paired = pd.read_csv(
                output_dir / "paired_differences_vs_personalized_single.csv"
            )
            difference = "ece_difference_vs_personalized_single"
            np.testing.assert_allclose(
                paired.loc[paired["model"] == "personalized_single", difference],
                0.0,
            )
            np.testing.assert_allclose(
                paired.loc[paired["model"] == "fixed", difference],
                -0.1,
            )

    def test_time_grid_preserves_requested_bin_count_with_ties(self):
        split = prepare_split(_tied_duration_data(), seed=11, num_time_bins=100)
        self.assertEqual(len(split.time_grid), 100)
        self.assertTrue(np.all(np.diff(split.time_grid) > 0))

    def test_censored_time_on_grid_point_maps_to_next_bin(self):
        bins = _bin_durations(
            np.array([20.0, 20.0, 15.0, 35.0]),
            np.array([1, 0, 0, 0]),
            np.array([10.0, 20.0, 30.0]),
        )
        np.testing.assert_array_equal(bins, [1, 2, 1, 2])

    def test_ece_times_do_not_depend_on_time_grid(self):
        data = _tied_duration_data()
        coarse = _evaluation_times(prepare_split(data, seed=11, num_time_bins=25))
        fine = _evaluation_times(prepare_split(data, seed=11, num_time_bins=200))
        np.testing.assert_array_equal(coarse[1], fine[1])

    def test_survival_conversion_at_and_between_bin_boundaries(self):
        survival = _survival_from_pmf(
            np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]]),
            np.array([10.0, 20.0, 30.0]),
            np.array([0.0, 10.0, 15.0, 20.0, 30.0, 40.0]),
        )
        np.testing.assert_allclose(
            survival,
            [[1.0, 0.8, 0.8, 0.5, 0.0, 0.0], [1.0, 0.4, 0.4, 0.1, 0.0, 0.0]],
        )

    def test_censoring_kaplan_meier_handles_ties_and_left_limits(self):
        times, survival = _censoring_kaplan_meier(
            np.array([3.0, 1.0, 2.0, 2.0]),
            np.array([False, True, False, True]),
        )
        np.testing.assert_array_equal(times, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(survival, [1.0, 2 / 3, 0.0])
        query = np.array([0.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(
            _censoring_probability(times, survival, query, left_limit=True),
            [1.0, 1.0, 2 / 3, 1e-6],
        )
        np.testing.assert_allclose(
            _censoring_probability(times, survival, query, left_limit=False),
            [1.0, 2 / 3, 1e-6, 1e-6],
        )

    def test_ipcw_ece_matches_hand_calculated_weighted_outcome(self):
        # At t=2 the event gets weight 1, the survivor gets weight 1.5,
        # and the patient censored at t=1 is excluded: outcome rate = 0.6.
        ece = _ipcw_equal_mass_ece(
            durations_train=np.array([1.0, 2.0, 3.0, 4.0]),
            events_train=np.array([True, False, True, False]),
            durations_test=np.array([1.0, 3.0, 1.0]),
            events_test=np.array([True, True, False]),
            prediction_times=np.array([2.0]),
            predicted_survival=np.full((3, 1), 0.5),
            num_groups=1,
        )
        self.assertAlmostEqual(ece, 0.1)

    def test_ipcw_ece_is_zero_for_perfect_uncensored_predictions(self):
        durations = np.array([1.0, 3.0, 4.0])
        events = np.ones(3, dtype=bool)
        ece = _ipcw_equal_mass_ece(
            durations,
            events,
            durations,
            events,
            np.array([2.0]),
            np.array([[0.0], [1.0], [1.0]]),
        )
        self.assertEqual(ece, 0.0)

    def test_uncensored_ipcw_weights_and_equal_mass_ece_by_hand(self):
        durations = np.array([1.0, 3.0, 4.0, 2.0])
        events = np.ones(4, dtype=bool)
        times, survival = _censoring_kaplan_meier(durations, events)
        np.testing.assert_array_equal(survival, np.ones(4))
        for left_limit in (True, False):
            np.testing.assert_array_equal(
                _censoring_probability(
                    times,
                    survival,
                    np.array([0.0, 1.0, 1.5, 2.5, 5.0]),
                    left_limit=left_limit,
                ),
                np.ones(5),
            )
        ece = _ipcw_equal_mass_ece(
            durations,
            events,
            durations,
            events,
            np.array([1.5, 2.5]),
            np.array([[0.2, 0.1], [0.8, 0.6], [0.6, 0.4], [0.4, 0.2]]),
            num_groups=2,
        )
        # With weights 1, sorted pairs at t=1.5 have predicted means 0.3/0.7
        # and observed means 0.5/1. At t=2.5 the means are 0.15/0.5 and 0/1.
        self.assertAlmostEqual(ece, (0.2 + 0.3 + 0.15 + 0.5) / 4)

    @unittest.skipUnless(find_spec("sksurv"), "requires example scikit-survival")
    def test_score_predictions_uncensored_c_index_brier_and_ece_by_hand(self):
        split = SimpleNamespace(
            duration_train=np.array([1.0, 2.0, 3.0, 5.0]),
            event_train=np.ones(4, dtype=bool),
            duration_test=np.array([1.0, 2.0, 4.0]),
            event_test=np.ones(3, dtype=bool),
        )
        scores = _score_predictions(
            split,
            risk=np.array([3.0, 1.0, 2.0]),
            predicted_survival=np.array(
                [
                    [0.4, 0.3, 0.2, 0.15, 0.1],
                    [0.8, 0.7, 0.4, 0.3, 0.2],
                    [0.95, 0.9, 0.8, 0.7, 0.6],
                ]
            ),
            all_times=np.array([1.25, 1.5, 2.5, 3.0, 3.5]),
            brier_times=np.array([1.5, 2.5, 3.5]),
            ece_times=np.array([1.25, 3.0]),
        )
        # Two of the three patient pairs are concordant; report percent.
        self.assertAlmostEqual(scores["c_index"], 100 * 2 / 3)
        # Uncensored Brier scores are mean squared errors against I(T > t).
        self.assertAlmostEqual(scores["brier_25"], (0.3**2 + 0.3**2 + 0.1**2) / 3)
        self.assertAlmostEqual(scores["brier_50"], (0.2**2 + 0.4**2 + 0.2**2) / 3)
        self.assertAlmostEqual(scores["brier_75"], (0.1**2 + 0.2**2 + 0.4**2) / 3)
        # Each patient is its own ECE group; use only the two ECE columns.
        self.assertAlmostEqual(scores["ece"], (0.4 + 0.2 + 0.05 + 0.15 + 0.3 + 0.3) / 6)

    @unittest.skipUnless(find_spec("sksurv"), "requires example scikit-survival")
    def test_score_predictions_censored_brier_and_ece_by_hand(self):
        split = SimpleNamespace(
            duration_train=np.array([1.0, 2.0, 3.0, 5.0]),
            event_train=np.array([True, False, True, True]),
            duration_test=np.array([1.0, 1.5, 4.0]),
            event_test=np.array([True, False, True]),
        )
        horizons = np.array([2.5, 3.0, 3.5])
        scores = _score_predictions(
            split,
            risk=np.array([3.0, 2.0, 1.0]),
            predicted_survival=np.array(
                [
                    [0.3, 0.2, 0.1],
                    [0.6, 0.5, 0.4],
                    [0.9, 0.8, 0.7],
                ]
            ),
            all_times=horizons,
            brier_times=horizons,
            ece_times=horizons,
        )
        # Training G(t)=2/3 at all horizons. Test weights are 1 for the
        # event at t=1, 0 for censoring at t=1.5, and 1.5 for the survivor.
        # Brier averages over all three patients, including the zero weight.
        self.assertAlmostEqual(scores["c_index"], 100.0)
        self.assertAlmostEqual(scores["brier_25"], (0.3**2 + 1.5 * 0.1**2) / 3)
        self.assertAlmostEqual(scores["brier_50"], (0.2**2 + 1.5 * 0.2**2) / 3)
        self.assertAlmostEqual(scores["brier_75"], (0.1**2 + 1.5 * 0.3**2) / 3)
        self.assertAlmostEqual(scores["ece"], (0.3 + 0.1 + 0.2 + 0.2 + 0.1 + 0.3) / 6)

    def test_ipcw_ece_rejects_horizon_without_observable_outcomes(self):
        with self.assertRaisesRegex(ValueError, "could not be estimated"):
            _ipcw_equal_mass_ece(
                np.array([1.0, 3.0]),
                np.array([True, True]),
                np.array([1.0]),
                np.array([False]),
                np.array([2.0]),
                np.array([[0.5]]),
            )


if __name__ == "__main__":
    unittest.main()
