"""Tests for RiskProgressionSimDataset and the RiskProgressionPrediction task.

Everything is simulated, so no data files are needed. The simulator and the
task are tested on plain arrays and hand-made patients. The dataset is built
once from a tiny cohort (4 patients, 12 visits) in a temporary folder that is
deleted afterwards.
"""

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from pyhealth.datasets import BaseDataset, RiskProgressionSimDataset, get_dataloader
from pyhealth.datasets.risk_progression_sim import (
    CONFIG_FILE,
    NUM_STATES,
    PATIENTS_FILE,
    STATE_ANGLES_DEG,
    TRAJECTORY_ANGLES_DEG,
    TRAJECTORY_OUTCOMES,
    TRAJECTORY_STATES,
    VISITS_FILE,
    RiskProgressionSimConfig,
    simulate_risk_progression,
)
from pyhealth.models import RNN, TemporalSCL
from pyhealth.tasks import RiskProgressionPrediction
from pyhealth.tasks.risk_progression_prediction import impute_trajectory

START = datetime(2000, 1, 1)


def fake_patient(patient_id, rows, outcome="1"):
    """A minimal stand-in for a PyHealth patient (only what the task uses).

    ``rows`` is a list of (features text, state) pairs, one per daily visit.
    """
    visits = [
        SimpleNamespace(
            timestamp=START + timedelta(days=day), features=features, state=state
        )
        for day, (features, state) in enumerate(rows)
    ]
    infos = [] if outcome is None else [SimpleNamespace(outcome=outcome)]
    events = {"visits": visits, "patients": infos}
    return SimpleNamespace(
        patient_id=patient_id, get_events=lambda event_type=None: events[event_type]
    )


THREE_VISITS = [("1.0;0.0", "0"), ("0.7;0.7", "2"), ("0.2;1.0", "4")]


class TestSimulator(unittest.TestCase):
    """The simulator on its own: plain numpy, no files."""

    def test_shapes_and_values(self):
        data = simulate_risk_progression(RiskProgressionSimConfig(n_per_pattern=3))
        self.assertEqual(data["features"].shape, (12, 3, 2))
        self.assertEqual(data["state"].shape, (12, 3))
        self.assertEqual(
            data["pattern"].tolist(), [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
        )
        self.assertEqual(data["outcome"].tolist(), [1] * 6 + [0] * 6)
        self.assertEqual(set(data["state"].ravel().tolist()), set(range(NUM_STATES)))

    def test_points_lie_on_the_unit_circle(self):
        data = simulate_risk_progression(RiskProgressionSimConfig(n_per_pattern=5))
        radius = np.linalg.norm(data["features"], axis=-1)
        np.testing.assert_allclose(radius, 1.0, atol=1e-12)

    def test_without_noise_every_visit_sits_on_its_state(self):
        config = RiskProgressionSimConfig(n_per_pattern=1, noise_std_deg=0.0)
        data = simulate_risk_progression(config)
        angles = np.deg2rad(np.asarray(STATE_ANGLES_DEG))[data["state"]]
        expected = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        np.testing.assert_allclose(data["features"], expected, atol=1e-12)

    def test_trajectory_tables_agree(self):
        for angles, states in zip(TRAJECTORY_ANGLES_DEG, TRAJECTORY_STATES):
            self.assertEqual(tuple(STATE_ANGLES_DEG[s] for s in states), angles)
        # The two outcome classes share their two starting states.
        starts = {TRAJECTORY_STATES[i][0] for i, y in enumerate(TRAJECTORY_OUTCOMES)}
        self.assertEqual(starts, {0, 1})
        # The positive class is the upper half of the circle.
        for angles, outcome in zip(TRAJECTORY_ANGLES_DEG, TRAJECTORY_OUTCOMES):
            self.assertEqual(outcome, int(angles[-1] > 0))

    def test_same_seed_same_data_other_seed_other_data(self):
        config = RiskProgressionSimConfig(n_per_pattern=2)
        first = simulate_risk_progression(config, seed=3)["features"]
        again = simulate_risk_progression(config, seed=3)["features"]
        other = simulate_risk_progression(config, seed=4)["features"]
        np.testing.assert_array_equal(first, again)
        self.assertFalse(np.allclose(first, other))

    def test_nuisance_features_leave_the_signal_unchanged(self):
        plain = simulate_risk_progression(RiskProgressionSimConfig(n_per_pattern=2))
        config = RiskProgressionSimConfig(n_per_pattern=2, n_nuisance=3)
        wide = simulate_risk_progression(config)
        self.assertEqual(wide["features"].shape, (8, 3, 5))
        np.testing.assert_array_equal(wide["features"][..., :2], plain["features"])

    def test_missing_values_only_hide_entries(self):
        plain = simulate_risk_progression(RiskProgressionSimConfig(n_per_pattern=50))
        config = RiskProgressionSimConfig(n_per_pattern=50, missing_rate=0.3)
        holed = simulate_risk_progression(config)["features"]
        missing = np.isnan(holed)
        self.assertAlmostEqual(missing.mean(), 0.3, delta=0.05)
        np.testing.assert_array_equal(holed[~missing], plain["features"][~missing])

    def test_features_are_centred_on_zero(self):
        # The trajectories mirror each other across both axes, so 0 is the
        # population median of every feature (the task's default fill value).
        config = RiskProgressionSimConfig(n_per_pattern=200, n_nuisance=2)
        features = simulate_risk_progression(config)["features"]
        medians = np.median(features.reshape(-1, 4), axis=0)
        np.testing.assert_allclose(medians, 0.0, atol=0.1)

    def test_config_properties(self):
        # The default noise is the 0.05 radians of the authors' code.
        default = RiskProgressionSimConfig()
        self.assertAlmostEqual(np.deg2rad(default.noise_std_deg), 0.05)
        config = RiskProgressionSimConfig(n_per_pattern=7, n_nuisance=4)
        self.assertEqual(config.n_features, 6)
        self.assertEqual(config.n_patients, 28)
        self.assertEqual(RiskProgressionSimConfig(**config.to_dict()), config)

    def test_invalid_settings_raise(self):
        for bad in (
            {"n_per_pattern": 0},
            {"noise_std_deg": -1.0},
            {"n_nuisance": -1},
            {"nuisance_std": -0.1},
            {"missing_rate": 1.0},
            {"missing_rate": -0.1},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                RiskProgressionSimConfig(**bad)


class TestPrepareData(unittest.TestCase):
    """Writing the simulated files (no PyHealth loading involved)."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.config = RiskProgressionSimConfig(n_per_pattern=1, missing_rate=0.5)

    def test_files_and_contents(self):
        RiskProgressionSimDataset.prepare_data(self.root, self.config, seed=1)
        for name in (VISITS_FILE, PATIENTS_FILE, CONFIG_FILE):
            self.assertTrue(os.path.exists(os.path.join(self.root, name)), name)
        visits = pd.read_csv(os.path.join(self.root, VISITS_FILE))
        patients = pd.read_csv(os.path.join(self.root, PATIENTS_FILE))
        self.assertEqual(len(visits), 12)
        self.assertEqual(visits["step"].tolist(), [0, 1, 2] * 4)
        self.assertEqual(patients["outcome"].tolist(), [1, 1, 0, 0])
        self.assertEqual(patients["patient_id"].nunique(), 4)
        # Missing values are written as "nan" and every row has two entries.
        texts = visits["features"].tolist()
        self.assertTrue(all(len(text.split(";")) == 2 for text in texts))
        self.assertTrue(any("nan" in text for text in texts))
        with open(os.path.join(self.root, CONFIG_FILE)) as f:
            self.assertEqual(json.load(f)["seed"], 1)

    def test_reusing_a_folder(self):
        first = RiskProgressionSimDataset.prepare_data(self.root, self.config, seed=1)
        same = RiskProgressionSimDataset.prepare_data(self.root, self.config, seed=1)
        saved = RiskProgressionSimDataset.prepare_data(self.root)
        self.assertEqual(first, (self.config, 1))
        self.assertEqual(same, first)
        self.assertEqual(saved, first)

    def test_reusing_a_folder_with_other_settings_raises(self):
        RiskProgressionSimDataset.prepare_data(self.root, self.config, seed=1)
        other = RiskProgressionSimConfig(n_per_pattern=2)
        with self.assertRaises(ValueError):
            RiskProgressionSimDataset.prepare_data(self.root, other, seed=1)
        with self.assertRaises(ValueError):
            RiskProgressionSimDataset.prepare_data(self.root, self.config, seed=2)

    def test_incomplete_folder_raises(self):
        RiskProgressionSimDataset.prepare_data(self.root, self.config, seed=1)
        os.remove(os.path.join(self.root, CONFIG_FILE))
        with self.assertRaises(ValueError):
            RiskProgressionSimDataset.prepare_data(self.root)


class TestImputation(unittest.TestCase):
    def test_carry_forward_then_fallback(self):
        nan = np.nan
        values = np.array([[1.0, nan], [nan, nan], [3.0, 4.0], [nan, nan]])
        filled, recorded = impute_trajectory(values, fill_values=[0.5, 9.0])
        self.assertEqual(
            filled.tolist(), [[1.0, 9.0], [1.0, 9.0], [3.0, 4.0], [3.0, 4.0]]
        )
        self.assertEqual(
            recorded.tolist(), [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
        )

    def test_default_fallback_is_zero_and_input_is_untouched(self):
        values = np.array([[np.nan, 2.0]])
        filled, _ = impute_trajectory(values)
        self.assertEqual(filled.tolist(), [[0.0, 2.0]])
        self.assertTrue(np.isnan(values[0, 0]))

    def test_wrong_number_of_fill_values_raises(self):
        with self.assertRaises(ValueError):
            impute_trajectory(np.zeros((2, 3)), fill_values=[0.0, 1.0])


class TestRiskProgressionPredictionTask(unittest.TestCase):
    """Task logic, tested on hand-made patients (no dataset needed)."""

    def test_task_attributes(self):
        task = RiskProgressionPrediction()
        self.assertEqual(task.task_name, "RiskProgressionPrediction")
        self.assertEqual(
            task.input_schema,
            {"trajectory": "tensor", "times": "tensor", "length": "tensor"},
        )
        self.assertEqual(task.output_schema, {"outcome": "binary"})

    def test_schema_follows_the_options(self):
        task = RiskProgressionPrediction(label="state", time_inputs=False)
        self.assertEqual(task.input_schema, {"trajectory": "tensor"})
        self.assertEqual(task.output_schema, {"state": "multiclass"})
        # The class-level schemas are not changed by an instance.
        self.assertIn("times", RiskProgressionPrediction.input_schema)
        self.assertEqual(RiskProgressionPrediction.output_schema, {"outcome": "binary"})

    def test_invalid_options_raise(self):
        for bad in (
            {"sample_level": "visit"},
            {"label": "mortality"},
            {"observed_steps": 0},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                RiskProgressionPrediction(**bad)

    def test_trajectory_level_gives_one_sample(self):
        samples = RiskProgressionPrediction()(fake_patient("p1", THREE_VISITS))
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["patient_id"], "p1")
        self.assertEqual(sample["visit_id"], "p1_2")
        self.assertEqual(sample["trajectory"], [[1.0, 0.0], [0.7, 0.7], [0.2, 1.0]])
        self.assertEqual(sample["times"], [0.0, 1.0, 2.0])
        self.assertEqual(sample["length"], 3.0)
        self.assertEqual(
            (sample["step"], sample["state"], sample["outcome"]), (2, 4, 1)
        )

    def test_snapshot_level_gives_one_sample_per_visit(self):
        task = RiskProgressionPrediction(sample_level="snapshot")
        samples = task(fake_patient("p1", THREE_VISITS, outcome="0"))
        self.assertEqual([s["step"] for s in samples], [0, 1, 2])
        self.assertEqual([s["state"] for s in samples], [0, 2, 4])
        self.assertEqual([s["outcome"] for s in samples], [0, 0, 0])
        self.assertEqual(
            [s["trajectory"] for s in samples],
            [[[1.0, 0.0]], [[0.7, 0.7]], [[0.2, 1.0]]],
        )
        self.assertEqual([s["times"] for s in samples], [[0.0], [1.0], [2.0]])
        self.assertEqual([s["length"] for s in samples], [1.0, 1.0, 1.0])

    def test_prediction_window_keeps_the_first_visits(self):
        task = RiskProgressionPrediction(observed_steps=2)
        sample = task(fake_patient("p1", THREE_VISITS))[0]
        self.assertEqual(sample["trajectory"], [[1.0, 0.0], [0.7, 0.7]])
        self.assertEqual(
            (sample["length"], sample["step"], sample["state"]), (2.0, 1, 2)
        )
        # The outcome stays the outcome of the whole trajectory.
        self.assertEqual(sample["outcome"], 1)
        snapshots = RiskProgressionPrediction(
            sample_level="snapshot", observed_steps=1
        )(fake_patient("p1", THREE_VISITS))
        self.assertEqual(len(snapshots), 1)

    def test_missing_values_are_filled_and_flagged(self):
        rows = [("nan;0.0", "0"), ("0.7;nan", "2"), ("nan;nan", "4")]
        task = RiskProgressionPrediction(
            missing_indicators=True, fill_values=[5.0, 6.0]
        )
        sample = task(fake_patient("p1", rows))[0]
        self.assertEqual(
            sample["trajectory"],
            [[5.0, 0.0, 0.0, 1.0], [0.7, 0.0, 1.0, 0.0], [0.7, 0.0, 0.0, 0.0]],
        )
        # A snapshot is filled from the visits before it, not only from itself.
        task = RiskProgressionPrediction(sample_level="snapshot")
        self.assertEqual(task(fake_patient("p1", rows))[2]["trajectory"], [[0.7, 0.0]])

    def test_wrong_fill_values_raise(self):
        task = RiskProgressionPrediction(fill_values=[0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            task(fake_patient("p1", THREE_VISITS))

    def test_patients_without_visits_or_outcome_give_no_samples(self):
        task = RiskProgressionPrediction()
        self.assertEqual(task(fake_patient("p1", [])), [])
        self.assertEqual(task(fake_patient("p2", THREE_VISITS, outcome=None)), [])
        for unknown in (None, "", "unknown"):
            patient = SimpleNamespace(
                patient_id="p3",
                get_events=lambda event_type=None, u=unknown: (
                    [SimpleNamespace(outcome=u)]
                    if event_type == "patients"
                    else fake_patient("p3", THREE_VISITS).get_events("visits")
                ),
            )
            self.assertEqual(task(patient), [], unknown)


class TestRiskProgressionSimDataset(unittest.TestCase):
    """Loading through PyHealth, on a 4-patient cohort built once."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.config = RiskProgressionSimConfig(n_per_pattern=1, n_nuisance=1)
        cls.dataset = RiskProgressionSimDataset(
            root=os.path.join(cls.tmp, "data"),
            config=cls.config,
            seed=0,
            cache_dir=os.path.join(cls.tmp, "cache"),
        )
        cls.truth = simulate_risk_progression(cls.config, seed=0)
        # Load the tables once here, so that no single test pays for it.
        cls.patient_ids = sorted(cls.dataset.unique_patient_ids)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_is_a_pyhealth_dataset(self):
        self.assertIsInstance(self.dataset, BaseDataset)
        self.assertEqual(self.dataset.dataset_name, "risk_progression_sim")
        self.assertEqual(sorted(self.dataset.tables), ["patients", "visits"])
        self.assertEqual(self.dataset.sim_config, self.config)
        self.assertEqual(self.dataset.sim_seed, 0)

    def test_patients_are_loaded(self):
        self.assertEqual(self.patient_ids, [f"sim_{i:06d}" for i in range(4)])

    def test_events_match_the_simulation(self):
        for index in range(4):
            patient = self.dataset.get_patient(f"sim_{index:06d}")
            visits = patient.get_events(event_type="visits")
            infos = patient.get_events(event_type="patients")
            self.assertEqual(len(visits), 3)
            self.assertEqual(len(infos), 1)
            self.assertEqual(int(infos[0].outcome), self.truth["outcome"][index])
            self.assertEqual(int(infos[0].pattern), index)
            for step, visit in enumerate(visits):
                self.assertEqual(visit.timestamp, START + timedelta(days=step))
                self.assertEqual(int(visit.step), step)
                self.assertEqual(int(visit.state), self.truth["state"][index, step])
                values = [float(v) for v in visit.features.split(";")]
                np.testing.assert_allclose(
                    values, self.truth["features"][index, step], atol=1e-6
                )

    def test_feature_medians(self):
        medians = self.dataset.feature_medians()
        expected = np.median(self.truth["features"].reshape(-1, 3), axis=0)
        np.testing.assert_allclose(medians, expected, atol=1e-6)
        one = self.dataset.feature_medians(patient_ids=["sim_000000"])
        np.testing.assert_allclose(
            one, np.median(self.truth["features"][0], axis=0), atol=1e-6
        )

    def test_feature_medians_skip_missing_values(self):
        # With seed 1, patient 0 never has its second feature recorded.
        config = RiskProgressionSimConfig(n_per_pattern=1, missing_rate=0.5)
        dataset = RiskProgressionSimDataset(
            root=os.path.join(self.tmp, "data_missing"),
            config=config,
            seed=1,
            cache_dir=os.path.join(self.tmp, "cache_missing"),
        )
        features = simulate_risk_progression(config, seed=1)["features"]
        self.assertTrue(np.isnan(features[0, :, 1]).all())
        np.testing.assert_allclose(
            dataset.feature_medians(),
            np.nanmedian(features.reshape(-1, 2), axis=0),
            atol=1e-6,
        )
        one = dataset.feature_medians(patient_ids=["sim_000000"])
        self.assertAlmostEqual(one[0], np.nanmedian(features[0, :, 0]), places=6)
        self.assertEqual(one[1], 0.0)  # never recorded: falls back to 0

    def test_default_task(self):
        self.assertIsInstance(self.dataset.default_task, RiskProgressionPrediction)

    def test_set_task_and_models(self):
        samples = self.dataset.set_task()
        self.assertEqual(len(samples), 4)
        sample = samples[0]
        self.assertEqual(tuple(sample["trajectory"].shape), (3, 3))
        self.assertEqual(sample["times"].tolist(), [0.0, 1.0, 2.0])
        batch = next(iter(get_dataloader(samples, batch_size=4)))
        model = TemporalSCL(
            samples, "trajectory", time_key="times", length_key="length"
        )
        output = model(**batch)
        self.assertEqual(tuple(output["y_prob"].shape), (4, 1))
        output["loss"].backward()
        joint = model.joint_forward(
            batch["trajectory"], batch["outcome"].reshape(-1), batch["times"]
        )
        self.assertTrue(torch.isfinite(joint["loss"]))

    def test_snapshot_state_task_with_a_sequence_model(self):
        task = RiskProgressionPrediction(
            sample_level="snapshot", label="state", time_inputs=False
        )
        samples = self.dataset.set_task(task)
        self.assertEqual(len(samples), 12)
        states = sorted(int(sample["state"]) for sample in samples)
        self.assertEqual(states, sorted(self.truth["state"].ravel().tolist()))
        batch = next(iter(get_dataloader(samples, batch_size=12)))
        model = RNN(dataset=samples, embedding_dim=4, hidden_dim=4)
        output = model(**batch)
        self.assertEqual(tuple(output["y_prob"].shape), (12, NUM_STATES))
        self.assertTrue(torch.isfinite(output["loss"]))


if __name__ == "__main__":
    unittest.main()
