"""Shared environment and CSV utilities for glucose control experiments."""

from pathlib import Path
from typing import Any

import pandas as pd

from bgp.rl.reward_functions import magni_reward
from bgp.simglucose.envs.simglucose_gym_env import DeepSACT1DEnv
from pyhealth.tasks.glucose_control import rl4bg_root


def create_env(
    patient_name: str = "adult#001",
    seed: int = 1,
    termination_penalty: float = 1e5,
    reward_bias: float = 0,
) -> DeepSACT1DEnv:
    """Create a simulator with the glucose control experiment settings.

    The observation contains four hours of CGM and insulin history.
    Actions use basal-scaled insulin delivery, and rewards use Magni risk.
    The seed initializes the simulator, sensor, and meal scenario.
    """
    env = DeepSACT1DEnv(
        reward_fun=magni_reward,
        patient_name=patient_name,
        seeds={"numpy": seed, "sensor": seed, "scenario": seed},
        reset_lim={"lower_lim": 10, "upper_lim": 1000},
        bw_meals=True,
        n_hours=4,
        norm=False,
        hist_init=True,
        action_cap=None,
        action_scale="basal",
        basal_scaling=43.2,
        action_bias=0,
        reward_bias=reward_bias,
        termination_penalty=termination_penalty,
        update_seed_on_reset=True,
        harrison_benedict=True,
        meal_duration=5,
        source_dir=rl4bg_root(),
    )

    return env


def append_to_csv(records: list[dict[str, Any]], file_path: str | Path) -> None:
    """Append records to a CSV, writing the header for a new or empty file."""
    if not records:
        return

    file_path = Path(file_path)

    pd.DataFrame(records).to_csv(
        file_path,
        mode="a",
        header=(not file_path.exists() or file_path.stat().st_size == 0),
        index=False,
    )
