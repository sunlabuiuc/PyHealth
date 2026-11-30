"""Evaluate the BB demonstration controller with the shared RL test protocol."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate import evaluate
from utils import append_to_csv, create_env

from bgp.simglucose.controller.basal_bolus_ctrller import ManualBBController
from pyhealth.datasets import SimGlucoseDataset
from pyhealth.tasks.glucose_control import rl4bg_root


class BBPolicy:
    """Manual BB controller (expert) RL evaluation interface."""

    def __init__(self, simulator, patient):
        self.simulator = simulator
        physiology = patient.get_events(event_type="simglucose")[0].attr_dict
        controller = patient.get_events(event_type="quest2")[0].attr_dict
        self.basal = float(physiology["u2ss"]) * float(physiology["bw"]) / 6000
        self.cr = float(controller["cr"])
        self.cf = float(controller["cf"])
        self.controller = None
        self.glucose = 140.0
        self.carbs = 0.0

    def reset_controller(self):
        """Reset controller after the evaluator resets the simulator."""
        self.controller = ManualBBController(
            target=140,
            cr=self.cr,
            cf=self.cf,
            basal=self.basal,
            sample_rate=self.simulator.sample_time,
            use_cf=True,
            use_bol=True,
            cooldown=180,
            corrected=True,
            use_low_lim=True,
            low_lim=140,
        )

        self.glucose = 140.0
        self.carbs = 0.0

    def observe(self, info):
        """Store the latest CGM measurement and meal intake for the next action."""
        self.glucose = float(self.simulator.env.CGM_hist[-1])
        self.carbs = float(info["meal"]) * self.simulator.sample_time

    def select_action(self, state, deterministic=True):
        """Return a normalized BB action"""
        if self.controller is None:
            raise RuntimeError("Reset the controller before selecting an action.")
        action = self.controller.manual_bb_policy(
            carbs=self.carbs, glucose=self.glucose
        )
        insulin_scale = self.simulator.ideal_basal * self.simulator.basal_scaling
        normalized_action = (action.basal + action.bolus) / insulin_scale

        # Clip expert actions to the nonnegative physical delivery range.
        clipped_normalized_action = np.float64(np.clip(normalized_action, 0.0, 1.0))

        return clipped_normalized_action


class BBEvaluationEnv:
    """Forward simulator calls and provide BB with the latest meal information."""

    def __init__(self, simulator, policy):
        self.simulator = simulator
        self.policy = policy

    @property
    def env(self):
        """Expose the underlying glucose histories to the existing evaluator."""
        return self.simulator.env

    def reset(self):
        """Reset the actual simulator exactly as in the RL evaluation."""
        state = self.simulator.reset()
        self.policy.reset_controller()
        return state

    def step(self, action):
        """Advance the simulator and update the BB controller inputs."""
        next_state, reward, done, info = self.simulator.step(action)
        self.policy.observe(info)
        return next_state, reward, done, info


def main() -> None:
    """Run matched-seed BB evaluations and save RL-compatible result files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--patient",
        type=str,
        required=True,
        help="Virtual patient ID (e.g., adult#001)",
    )
    parser.add_argument("--num-rollouts", type=int, default=100)
    parser.add_argument("--num-steps", type=int, default=2880)
    parser.add_argument("--base-test-seed", type=int, default=2000001)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args()

    patient_name = args.patient
    num_rollouts = args.num_rollouts
    num_steps = args.num_steps
    base_test_seed = args.base_test_seed
    if num_rollouts <= 0 or num_steps <= 0:
        parser.error("num-rollouts and num-steps must be positive")

    # Load patient-specific parameters once, outside the rollout loop.
    data_dir = Path(rl4bg_root()) / "bgp" / "simglucose" / "params"
    dataset = SimGlucoseDataset(root=str(data_dir))
    patient = dataset.get_patient(patient_name)

    test_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    patient_label = patient_name.replace("#", "")
    run_dir = args.results_root / f"bb_{patient_label}_{test_id}"
    output_dir = run_dir / f"test_{test_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = output_dir / "test_metrics.csv"

    config = {
        "test_id": test_id,
        "policy": "BB",
        "patient_name": patient_name,
        "training_seed": None,
        "base_test_seed": base_test_seed,
        "checkpoint_epoch": None,
        "global_step": 0,
        "checkpoint_path": None,
        "num_rollouts": num_rollouts,
        "num_steps": num_steps,
        "stop_on_done": False,
        "deterministic": True,
        "device": "cpu",
        "meal_information": "previous_step_actual_meal",
    }
    pd.DataFrame([config]).to_csv(output_dir / "test_config.csv", index=False)

    print("Policy: BB")
    print("Patient:", patient_name)
    print("Test rollouts:", num_rollouts)
    print("Steps per rollout:", num_steps)
    print("Results directory:", output_dir, flush=True)

    start_time = time.perf_counter()
    for rollout in range(1, num_rollouts + 1):
        rollout_start_time = time.perf_counter()
        test_seed = base_test_seed + rollout - 1
        np.random.seed(test_seed)
        torch.manual_seed(test_seed)

        # Identical environment factory and reset protocol to RL evaluation.
        simulator = create_env(patient_name=patient_name, seed=test_seed)
        policy = BBPolicy(simulator, patient)
        env = BBEvaluationEnv(simulator, policy)

        metrics = evaluate(
            model=policy,
            env=env,
            num_steps=num_steps,
            stop_on_done=False,
            collect_trajectory=True,
            output_dir=output_dir,
            rollout_id=rollout,
            test_seed=test_seed,
        )
        metrics.update(
            {
                "rollout_id": rollout,
                "test_seed": test_seed,
                "training_seed": None,
                "patient_name": patient_name,
                "checkpoint_epoch": None,
                "global_step": 0,
                "policy": "BB",
                "rollout_time": time.perf_counter() - rollout_start_time,
                "elapsed_time": time.perf_counter() - start_time,
            }
        )
        append_to_csv([metrics], metrics_path)
        print(
            f"Test {rollout:03d}/{num_rollouts} | "
            f"Seed: {test_seed} | "
            f"TIR: {metrics['time_in_range']:.2f}% | "
            f"TBR: {metrics['time_below_range']:.2f}% | "
            f"TAR: {metrics['time_above_range']:.2f}% | "
            f"Risk: {metrics['magni_risk']:.2f} | "
            f"Failure: {metrics['catastrophic_failure']} | "
            f"Time: {metrics['rollout_time']:.1f}s",
            flush=True,
        )

    df = pd.read_csv(metrics_path)
    metric_columns = [
        "magni_risk",
        "time_in_range",
        "time_below_range",
        "time_above_range",
        "mean_bg",
        "min_bg",
        "max_bg",
        "total_reward",
    ]
    summary_records = []
    for column in metric_columns:
        values = df[column]
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        summary_records.append(
            {
                "metric": column,
                "count": int(values.count()),
                "mean": values.mean(),
                "std": values.std(ddof=0),
                "median": values.median(),
                "q1": q1,
                "q3": q3,
                "iqr": q3 - q1,
                "min": values.min(),
                "max": values.max(),
            }
        )
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(output_dir / "test_summary.csv", index=False)

    failure_count = int(df["catastrophic_failure"].sum())
    failure_rate = failure_count / len(df) * 100
    completed_count = int(df["completed"].sum())
    eligible_count = int(df["safe"].sum())
    elapsed_time = time.perf_counter() - start_time
    failure_summary = {
        "policy": "BB",
        "patient_name": patient_name,
        "checkpoint_epoch": None,
        "num_rollouts": len(df),
        "total_simulation_steps": int(df["steps"].sum()),
        "catastrophic_failures": failure_count,
        "catastrophic_failure_rate_pct": failure_rate,
        "completed_rollouts": completed_count,
        "eligible_rollouts": eligible_count,
        "eligible_rollout_rate_pct": eligible_count / len(df) * 100,
        "total_execution_time": elapsed_time,
    }
    pd.DataFrame([failure_summary]).to_csv(
        output_dir / "test_failure_summary.csv", index=False
    )

    print("\n" + "=" * 70)
    print("BB BASELINE EVALUATION COMPLETED")
    print("=" * 70)
    print("Patient:", patient_name)
    print("Test rollouts:", len(df))
    print("Simulation steps:", int(df["steps"].sum()))
    print("\nAggregate performance:\n")
    print(
        summary_df[["metric", "mean", "std", "median", "q1", "q3"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )
    print("\nCatastrophic failures:", failure_count)
    print(f"Catastrophic failure rate: {failure_rate:.2f}%")
    print(f"Completed rollouts: {completed_count}/{num_rollouts}")
    print(f"Eligible rollouts: {eligible_count}/{num_rollouts}")
    print(f"Total execution time: {elapsed_time / 60:.2f} minutes")
    print("\nResults directory:", output_dir)


if __name__ == "__main__":
    main()
