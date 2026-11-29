"""Tests for the glucose control reinforcement learning task."""

import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np

from pyhealth.tasks import GlucoseControlTask
from pyhealth.tasks.glucose_control import rl4bg_root


class MockEvent:
    """Synthetic patient event."""

    def __init__(self, attributes):
        self.attr_dict = attributes


class MockPatient:
    """Synthetic patient with physiological and controller parameters."""

    def __init__(self):
        self.patient_id = "adult#001"

        self.physiology = {
            "bw": 70.0,
            "u2ss": 1.8,
        }

        self.controller_params = {
            "cr": 10.0,
            "cf": 35.0,
        }

        self.events = {
            "simglucose": [MockEvent(self.physiology)],
            "quest2": [MockEvent(self.controller_params)],
        }

        self.requested_events = []

    def get_events(self, event_type):
        self.requested_events.append(event_type)

        return self.events[event_type]


class MockAction:
    """Synthetic basal-bolus insulin action."""

    def __init__(self, basal, bolus):
        self.basal = basal
        self.bolus = bolus


class MockSimulator:
    """Simulator with deterministic states and rewards."""

    def __init__(self, termination_step=None, **kwargs):
        # Store simulator configuration for validation.
        self.config = kwargs

        self.sample_time = 5
        self.ideal_basal = 0.02
        self.basal_scaling = kwargs["basal_scaling"]

        self.termination_step = termination_step

        # Generate synthetic states.
        state_size = int(kwargs["n_hours"] * 60 / self.sample_time) * 2

        self.states = [np.full(state_size, float(i)) for i in range(4)]

        self.rewards = [-2.0, -3.0, -4.0]
        self.meals = [2.0, 0.0, 1.0]
        self.glucose = [150.0, 160.0, 140.0]

        self.CGM_hist = [140.0]

        # Expose CGM history through env.env.CGM_hist.
        self.env = self

        self.current_step = 0

        # Record all insulin actions received.
        self.actions = []

    def get_state(self):
        return self.states[self.current_step]

    def step(self, action):
        self.actions.append(action)

        i = self.current_step

        next_state = self.states[i + 1]
        reward = self.rewards[i]

        info = {
            "meal": self.meals[i],
        }

        self.CGM_hist.append(self.glucose[i])

        self.current_step += 1

        done = self.current_step == self.termination_step

        return next_state, reward, done, info


class MockController:
    """Basal-bolus controller with predefined insulin actions."""

    def __init__(self, insulin_scale, **kwargs):
        # Store controller configuration for validation.
        self.config = kwargs

        # Record glucose and carbohydrate inputs.
        self.inputs = []

        self.actions = [
            # Normalized action = 0.5
            MockAction(
                basal=0.5 * insulin_scale,
                bolus=0.0,
            ),
            # Normalized action = 1.2 (upper clipping)
            MockAction(
                basal=0.2 * insulin_scale,
                bolus=1.0 * insulin_scale,
            ),
            # Normalized action = -0.1 (lower clipping)
            MockAction(
                basal=-0.1 * insulin_scale,
                bolus=0.0,
            ),
            # Action generated after the final transition.
            MockAction(
                basal=0.5 * insulin_scale,
                bolus=0.0,
            ),
        ]

    def manual_bb_policy(self, carbs, glucose):
        i = len(self.inputs)

        self.inputs.append(
            {
                "carbs": carbs,
                "glucose": glucose,
            }
        )

        return self.actions[i]


def mock_magni_reward(*_args, **_kwargs):
    """Placeholder for the default Magni reward function."""
    return -1.0


def mock_custom_reward(*_args, **_kwargs):
    """Placeholder for a user-defined reward function."""
    return -2.0


class TestGlucoseControlTask(unittest.TestCase):
    def setUp(self):
        self.patient = MockPatient()

        self.simulator = None
        self.controller = None

        self.termination_step = None

        self.root_dir = Path.cwd() / "mock_rl4bg"

        # Create fake RL4BG modules.
        module_names = [
            "bgp",
            "bgp.rl",
            "bgp.rl.reward_functions",
            "bgp.simglucose",
            "bgp.simglucose.envs",
            "bgp.simglucose.envs.simglucose_gym_env",
            "bgp.simglucose.controller",
            "bgp.simglucose.controller.basal_bolus_ctrller",
        ]

        modules = {name: ModuleType(name) for name in module_names}

        # Connect parent packages to their child modules.
        for name in module_names:
            parent, _, child = name.rpartition(".")

            if parent:
                modules[parent].__path__ = []
                setattr(
                    modules[parent],
                    child,
                    modules[name],
                )

        # Register simulator.
        simulator_module = modules["bgp.simglucose.envs.simglucose_gym_env"]

        simulator_module.DeepSACT1DEnv = self.create_simulator

        simulator_module.__file__ = str(
            self.root_dir / "bgp" / "simglucose" / "envs" / "simglucose_gym_env.py"
        )

        # Register basal-bolus controller.
        controller_module = modules["bgp.simglucose.controller.basal_bolus_ctrller"]

        controller_module.ManualBBController = self.create_controller

        # Register reward function.
        reward_module = modules["bgp.rl.reward_functions"]

        reward_module.magni_reward = mock_magni_reward

        # Temporarily replace RL4BG modules.
        patcher = patch.dict(sys.modules, modules)

        patcher.start()
        self.addCleanup(patcher.stop)

    def create_simulator(self, **kwargs):
        """Create and retain the mock simulator."""

        self.simulator = MockSimulator(
            termination_step=self.termination_step,
            **kwargs,
        )

        return self.simulator

    def create_controller(self, **kwargs):
        """Create and retain the mock controller."""

        insulin_scale = self.simulator.ideal_basal * self.simulator.basal_scaling

        self.controller = MockController(
            insulin_scale=insulin_scale,
            **kwargs,
        )

        return self.controller

    def test_task_initialization(self):
        task = GlucoseControlTask()

        self.assertEqual(task.task_name, "glucose_control")
        self.assertEqual(task.duration_hrs, 24)
        self.assertEqual(task.history_hrs, 4)
        self.assertEqual(task.seed, 1)
        self.assertTrue(task.hist_init)
        self.assertIsNone(task.root_dir)
        self.assertIsNone(task.reward_fun)
        self.assertIsNone(task.patient_id)

    def test_task_schema(self):
        task = GlucoseControlTask()

        self.assertEqual(
            task.input_schema,
            {
                "state": "tensor",
                "action": "tensor",
                "reward": "tensor",
                "next_state": "tensor",
                "done": "tensor",
                "truncated": "tensor",
            },
        )

        self.assertEqual(task.output_schema, {})

    def test_rl4bg_root(self):
        self.assertEqual(
            Path(rl4bg_root()),
            self.root_dir,
        )

    def test_patient_filtering(self):
        task = GlucoseControlTask(
            patient_id="child#001",
        )

        samples = task(self.patient)

        self.assertEqual(samples, [])

        # No simulator or controller should be created.
        self.assertIsNone(self.simulator)
        self.assertIsNone(self.controller)

        self.assertEqual(
            self.patient.requested_events,
            [],
        )

    def test_transition_generation(self):
        task = GlucoseControlTask(
            duration_hrs=0.25,
            patient_id=self.patient.patient_id,
        )

        samples = task(self.patient)

        self.assertEqual(len(samples), 3)

        expected_keys = {
            "patient_id",
            "step",
            *task.input_schema.keys(),
        }

        expected_actions = [0.5, 1.0, 0.0]

        for i, sample in enumerate(samples):
            self.assertEqual(
                set(sample.keys()),
                expected_keys,
            )

            self.assertEqual(
                sample["patient_id"],
                self.patient.patient_id,
            )

            self.assertEqual(sample["step"], i)

            self.assertEqual(
                sample["state"],
                self.simulator.states[i].tolist(),
            )

            self.assertEqual(
                sample["next_state"],
                self.simulator.states[i + 1].tolist(),
            )

            self.assertEqual(len(sample["state"]), 96)
            self.assertEqual(len(sample["next_state"]), 96)

            self.assertEqual(len(sample["action"]), 1)

            self.assertAlmostEqual(
                sample["action"][0],
                expected_actions[i],
            )

            self.assertEqual(
                sample["reward"],
                [self.simulator.rewards[i]],
            )

            self.assertEqual(sample["done"], [0.0])

            self.assertEqual(
                sample["truncated"],
                [float(i == len(samples) - 1)],
            )

        # Verify state continuity.
        for i in range(len(samples) - 1):
            self.assertEqual(
                samples[i]["next_state"],
                samples[i + 1]["state"],
            )

        # Verify normalized actions passed to simulator.
        self.assertEqual(
            self.simulator.actions,
            expected_actions,
        )

        # Verify glucose and meal inputs to controller.
        expected_inputs = [
            {
                "carbs": 0,
                "glucose": 140,
            }
        ]

        for meal, glucose in zip(
            self.simulator.meals,
            self.simulator.glucose,
            strict=True,
        ):
            expected_inputs.append(
                {
                    "carbs": meal * self.simulator.sample_time,
                    "glucose": glucose,
                }
            )

        self.assertEqual(
            self.controller.inputs,
            expected_inputs,
        )

    def test_simulator_configuration(self):
        task = GlucoseControlTask(duration_hrs=0.25)

        task(self.patient)

        expected_config = {
            "reward_fun": mock_magni_reward,
            "patient_name": self.patient.patient_id,
            "seeds": {
                "numpy": 1,
                "sensor": 1,
                "scenario": 1,
            },
            "reset_lim": {
                "lower_lim": 10,
                "upper_lim": 1000,
            },
            "bw_meals": True,
            "n_hours": 4,
            "norm": False,
            "action_scale": "basal",
            "basal_scaling": 43.2,
            "action_bias": 0,
            "action_cap": None,
            "reward_bias": 0,
            "termination_penalty": 1e5,
            "update_seed_on_reset": True,
            "hist_init": True,
            "harrison_benedict": True,
            "meal_duration": 5,
            "source_dir": str(self.root_dir),
        }

        self.assertEqual(
            self.simulator.config,
            expected_config,
        )

    def test_controller_configuration(self):
        task = GlucoseControlTask(duration_hrs=0.25)

        task(self.patient)

        expected_basal = (
            self.patient.physiology["u2ss"] * self.patient.physiology["bw"] / 6000
        )

        expected_config = {
            "target": 140,
            "cr": self.patient.controller_params["cr"],
            "cf": self.patient.controller_params["cf"],
            "basal": expected_basal,
            "sample_rate": self.simulator.sample_time,
            "use_cf": True,
            "use_bol": True,
            "cooldown": 180,
            "corrected": True,
            "use_low_lim": True,
            "low_lim": 140,
        }

        self.assertEqual(
            self.controller.config,
            expected_config,
        )

    def test_custom_configuration(self):
        task = GlucoseControlTask(
            root_dir="custom_root",
            duration_hrs=0.25,
            history_hrs=2,
            seed=42,
            reward_fun=mock_custom_reward,
            hist_init=False,
        )

        samples = task(self.patient)

        config = self.simulator.config

        self.assertIs(
            config["reward_fun"],
            mock_custom_reward,
        )

        self.assertEqual(
            config["source_dir"],
            "custom_root",
        )

        self.assertEqual(config["n_hours"], 2)
        self.assertFalse(config["hist_init"])

        self.assertEqual(
            config["seeds"],
            {
                "numpy": 42,
                "sensor": 42,
                "scenario": 42,
            },
        )

        # Two-hour glucose and insulin history.
        self.assertEqual(len(samples[0]["state"]), 48)

    def test_early_termination(self):
        self.termination_step = 2

        task = GlucoseControlTask(duration_hrs=0.25)

        samples = task(self.patient)

        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[-1]["done"], [1.0])
        self.assertEqual(samples[-1]["truncated"], [0.0])

        self.assertEqual(
            len(self.simulator.actions),
            2,
        )

        self.assertEqual(
            len(self.controller.inputs),
            2,
        )

    def test_termination_at_horizon(self):
        self.termination_step = 3

        task = GlucoseControlTask(duration_hrs=0.25)

        samples = task(self.patient)

        self.assertEqual(len(samples), 3)
        self.assertEqual(samples[-1]["done"], [1.0])
        self.assertEqual(samples[-1]["truncated"], [0.0])


if __name__ == "__main__":
    unittest.main()
