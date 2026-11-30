"""Evaluate glucose control policies and record simulation metrics."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike


def calculate_metrics(
    bg_history: ArrayLike, risk_history: ArrayLike
) -> dict[str, float | int | bool]:
    """Calculate glucose control metrics from true simulated BG and risk.

    Time-in-range metrics use percentages of recorded five-minute samples.
    Catastrophic failure denotes a minimum glucose below 5 mg/dL.
    """
    bg = np.asarray(bg_history)
    risk = np.asarray(risk_history)

    return {
        "mean_bg": float(np.mean(bg)),
        "min_bg": float(np.min(bg)),
        "max_bg": float(np.max(bg)),
        "time_in_range": float(np.mean((bg >= 70) & (bg <= 180)) * 100),
        "time_below_range": float(np.mean(bg < 70) * 100),
        "time_above_range": float(np.mean(bg > 180) * 100),
        "magni_risk": float(np.mean(risk)),
        "catastrophic_failure": bool(np.min(bg) < 5),
    }


@torch.no_grad()
def evaluate(
    model: Any,
    env: Any,
    num_steps: int = 2880,
    stop_on_done: bool = True,
    collect_trajectory: bool = True,
    output_dir: str | Path | None = None,
    epoch: int | None = None,
    rollout_id: int | None = None,
    test_seed: int | None = None,
) -> dict[str, float | int | bool]:
    """Run one deterministic evaluation rollout without gradient updates.

    Args:
        model: SACGRU or BB policy exposing select_action(). The returned
            action must support item().
        env: Simulator or BB wrapper exposing reset(), step(), and env histories.
        num_steps: Maximum number of simulation steps.
        stop_on_done: Stop early when the simulator reports termination.
        collect_trajectory: Collect per-step glucose, action, and reward data.
        output_dir: Optional directory for appending the trajectory CSV.
        epoch: Optional training epoch; selects the validation CSV if provided.
        rollout_id: Optional identifier for the evaluation rollout.
        test_seed: Optional seed identifier recorded in the trajectory.

    Returns:
        Glucose control metrics, completion status, total reward, and the
        checkpoint eligibility flag ``safe``. This flag is a simulation
        criterion (30-1000 mg/dL), not a claim of clinically safe glucose control.

    Neural policies are temporarily switched to evaluation mode and their
    original mode is restored afterward. Recorded actions are normalized
    policy outputs; insulin_rate and insulin_units describe actual delivery.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    is_neural_network_model = isinstance(model, torch.nn.Module)

    if is_neural_network_model:
        was_training = model.training
        model.eval()

    bg_history = []
    risk_history = []
    reward_history = []
    trajectory = []

    try:
        state = env.reset()

        for _ in range(num_steps):
            action = model.select_action(state, deterministic=True).item()
            next_state, reward, done, _ = env.step(action)

            bg_history.append(env.env.BG_hist[-1])
            risk_history.append(env.env.magni_risk_hist[-1])
            reward_history.append(reward)

            state = next_state

            if collect_trajectory:
                sample_time = float(env.env.sample_time)
                step_number = len(bg_history)
                insulin_rate = float(env.env.insulin_hist[-1])
                trajectory.append(
                    {
                        "epoch": epoch,
                        "rollout_id": rollout_id,
                        "test_seed": test_seed,
                        "step": step_number,
                        "time_hours": step_number * sample_time / 60,
                        "bg": float(env.env.BG_hist[-1]),
                        "cgm": float(env.env.CGM_hist[-1]),
                        "action": float(action),
                        "insulin_rate": insulin_rate,
                        "insulin_units": insulin_rate * sample_time,
                        "meal_carbs": float(env.env.CHO_hist[-1]) * sample_time,
                        "magni_risk": float(env.env.magni_risk_hist[-1]),
                        "reward": float(reward),
                        "done": bool(done),
                    }
                )

            if done and stop_on_done:
                break

        metrics = calculate_metrics(bg_history, risk_history)
        metrics["steps"] = len(bg_history)
        metrics["completed"] = len(bg_history) == num_steps
        metrics["total_reward"] = float(np.sum(reward_history))

        # Simulation checkpoint eligibility, not clinical safety.
        metrics["safe"] = (
            metrics["completed"]
            and metrics["min_bg"] >= 30
            and metrics["max_bg"] <= 1000
        )

        if collect_trajectory and output_dir is not None and trajectory:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            if epoch is not None:
                trajectory_path = output_dir / "validation_trajectory.csv"
            else:
                trajectory_path = output_dir / "test_trajectory.csv"

            df = pd.DataFrame(trajectory)
            df.to_csv(
                trajectory_path,
                mode="a",
                header=not trajectory_path.exists(),
                index=False,
                float_format="%.6f",
            )

        return metrics

    finally:
        if is_neural_network_model:
            model.train(was_training)
