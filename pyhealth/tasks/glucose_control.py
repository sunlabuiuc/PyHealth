# Authors:
#   Sushmit Mallik (smallik3@gatech.edu)
#   Joyeeta Sharma (jsharma66@gatech.edu)
#
# Paper: Deep Reinforcement Learning for Closed-Loop Blood Glucose Control
# Fox et al., MLHC 2020
# Paper URL: https://proceedings.mlr.press/v126/fox20a.html
# Source: https://github.com/MLD3/RL4BG

import logging
import os
from collections.abc import Callable
from typing import Any, ClassVar

from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask

logger = logging.getLogger(__name__)


def rl4bg_root() -> str:
    """Return the root directory containing the RL4BG bgp package.

    Locates the simulator installation using the imported RL4BG module.

    Returns:
        str: Absolute path to the directory containing bgp package.

    Examples:
        >>> from pyhealth.tasks.glucose_control import rl4bg_root
        >>> root = rl4bg_root()  # doctest: +SKIP
    """
    from bgp.simglucose.envs import simglucose_gym_env

    rl4bg_simulator_dir = os.path.dirname(simglucose_gym_env.__file__)

    return os.path.abspath(os.path.join(rl4bg_simulator_dir, "..", "..", ".."))


class GlucoseControlTask(BaseTask):
    """Generate expert transitions for reinforcement learning glucose control.

    Uses the RL4BG simulator and a rule-based basal-bolus insulin
    controller to generate expert demonstration RL trajectories for
    virtual patients with type 1 diabetes.

    The expert controller determines insulin doses based on blood
    glucose measurements, carbohydrate intake, and patient-specific
    physiological and controller parameters.

    Each transition contains:

        - state: Current glucose and insulin history.
        - action: Normalized insulin action in the range [0, 1].
        - reward: Reward associated with the transition.
        - next_state: Glucose and insulin history after the action.
        - done: Whether the simulator terminated the episode.
        - truncated: Whether the requested simulation horizon was reached
          without termination.

    With the default four-hour history and five-minute sampling interval,
    as followed by the paper, each state contains 96 values:
    48 glucose measurements and 48 insulin measurements.

    The generated transitions can be used to initialize a replay buffer
    for reinforcement learning algorithms.

    Args:
        root_dir (str | None): Directory containing the RL4BG bgp package.
            If None, the directory is detected automatically.
        duration_hrs (float): Simulation duration in hours.
            Defaults to 24.
        history_hrs (int): State history duration in hours.
            Defaults to 4.
        seed (int): Random seed for the simulator.
            Defaults to 1.
        reward_fun (Callable | None): Simulator reward function.
            If None, the Magni risk-based reward is used per paper.
        hist_init (bool): Whether to initialize the simulator history.
            Defaults to True.
        patient_id (str | None): Identifier of a specific virtual patient.
            If None, transitions are generated for all supplied patients.

    Examples:
        >>> from pyhealth.datasets import SimGlucoseDataset
        >>> from pyhealth.tasks import GlucoseControlTask
        >>> dataset = SimGlucoseDataset()  # doctest: +SKIP
        >>> task = GlucoseControlTask(
        ...     duration_hrs=24,
        ...     patient_id="adult#001",
        ... )
        >>> patient = dataset.get_patient("adult#001")  # doctest: +SKIP
        >>> samples = task(patient)  # doctest: +SKIP

    Note:
        The RL4BG simulator must be installed before generating
        transitions. From the PyHealth repository root, run::

            python examples/glucose_control/setup_rl4bg.py --target .

    """

    task_name = "glucose_control"

    input_schema: ClassVar[dict[str, str]] = {
        "state": "tensor",
        "action": "tensor",
        "reward": "tensor",
        "next_state": "tensor",
        "done": "tensor",
        "truncated": "tensor",
    }

    output_schema: ClassVar[dict[str, str]] = {}

    def __init__(
        self,
        root_dir: str | None = None,
        duration_hrs: float = 24,
        history_hrs: int = 4,
        seed: int = 1,
        reward_fun: Callable[..., float] | None = None,
        hist_init: bool = True,
        patient_id: str | None = None,
    ) -> None:
        super().__init__()

        self.duration_hrs = duration_hrs
        self.history_hrs = history_hrs
        self.seed = seed
        self.root_dir = root_dir
        self.reward_fun = reward_fun
        self.hist_init = hist_init
        self.patient_id = patient_id

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Generate expert transitions for a virtual patient.

        Args:
            patient (Patient): Virtual patient containing physiological
                and basal-bolus controller parameters.

        Returns:
            list[dict[str, Any]]: Expert transitions containing patient
                identifiers, simulation steps, states, actions, rewards,
                and termination flags. Returns an empty list if the
                patient does not match the requested patient ID.
        """
        patient_name = patient.patient_id

        if self.patient_id is not None and patient_name != self.patient_id:
            return []

        # Import optional simulator dependencies only when required.
        from bgp.rl.reward_functions import magni_reward
        from bgp.simglucose.controller.basal_bolus_ctrller import (
            ManualBBController,
        )
        from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv

        reward_fun = self.reward_fun
        root_dir = self.root_dir

        if reward_fun is None:
            reward_fun = magni_reward

        if root_dir is None:
            root_dir = rl4bg_root()

        samples = []

        events_simglucose = patient.get_events(event_type="simglucose")[0]
        events_quest2 = patient.get_events(event_type="quest2")[0]

        # Extract physiological parameters.
        bw = float(events_simglucose.attr_dict["bw"])
        u2ss = float(events_simglucose.attr_dict["u2ss"])

        # Extract controller parameters.
        cr = float(events_quest2.attr_dict["cr"])
        cf = float(events_quest2.attr_dict["cf"])

        # Calculate basal insulin rate.
        basal = u2ss * bw / 6000

        # Create simulator.
        env = DeepSACT1DEnv(
            reward_fun=reward_fun,
            patient_name=patient_name,
            seeds={
                "numpy": self.seed,
                "sensor": self.seed,
                "scenario": self.seed,
            },
            reset_lim={
                "lower_lim": 10,
                "upper_lim": 1000,
            },
            bw_meals=True,
            n_hours=self.history_hrs,
            norm=False,
            action_scale="basal",
            basal_scaling=43.2,
            action_bias=0,
            action_cap=None,
            reward_bias=0,
            termination_penalty=1e5,
            update_seed_on_reset=True,
            hist_init=self.hist_init,
            harrison_benedict=True,
            meal_duration=5,
            source_dir=root_dir,
        )

        # Simulator sampling interval in minutes.
        sample_time = env.sample_time

        # Create basal-bolus expert controller.
        controller = ManualBBController(
            target=140,
            cr=cr,
            cf=cf,
            basal=basal,
            sample_rate=sample_time,
            use_cf=True,
            use_bol=True,
            cooldown=180,
            corrected=True,
            use_low_lim=True,
            low_lim=140,
        )

        # Initialize simulation.
        steps = int(self.duration_hrs * 60 / sample_time)
        state = env.get_state()
        action = controller.manual_bb_policy(carbs=0, glucose=140)

        insulin_scale = env.ideal_basal * env.basal_scaling

        for i in range(steps):
            # Normalize expert insulin action to the SAC action space.
            step_insulin_action_physical = action.basal + action.bolus

            step_insulin_action_normalized = (
                step_insulin_action_physical / insulin_scale
            )

            step_insulin_action = min(1.0, max(0.0, step_insulin_action_normalized))

            next_state, reward, done, info = env.step(action=step_insulin_action)

            # Distinguish episode termination from time-limit truncation.
            truncated = i == steps - 1 and not done

            # Store expert transition.
            samples.append(
                {
                    "patient_id": patient_name,
                    "step": i,
                    "state": state.tolist(),
                    "action": [float(step_insulin_action)],
                    "reward": [float(reward)],
                    "next_state": next_state.tolist(),
                    "done": [float(done)],
                    "truncated": [float(truncated)],
                }
            )

            if done:
                logger.info("Simulation terminated at step: %d", i)
                break

            # Get glucose and carbohydrate information for the next action.
            glucose = env.env.CGM_hist[-1]
            carbs = info["meal"] * sample_time

            action = controller.manual_bb_policy(
                carbs=carbs,
                glucose=glucose,
            )

            state = next_state

        return samples
