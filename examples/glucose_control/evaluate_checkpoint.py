"""Evaluate a saved best eligible SACGRU checkpoint on independent seeds."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate import evaluate
from utils import append_to_csv, create_env

from pyhealth.models.sac_gru import SACGRU


def main() -> None:
    """Run matched-horizon evaluation and write per-rollout and summary CSVs."""

    # Test configuration
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--num-rollouts", type=int, default=100)
    args = parser.parse_args()

    num_rollouts = args.num_rollouts
    num_steps = 2880

    if num_rollouts <= 0:
        raise ValueError("num_rollouts must be positive.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Locate experiment

    run_dir = args.results_dir.resolve()

    checkpoint_path = run_dir / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print("Loading checkpoint:", checkpoint_path)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    patient_name = checkpoint["patient_name"]
    training_seed = checkpoint["seed"]
    best_epoch = checkpoint["epoch"]
    global_step = checkpoint["global_step"]

    # Load trained model
    model = SACGRU(device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Device:", model.device)
    print("Patient:", patient_name)
    print("Loaded epoch:", best_epoch)
    print("Training steps:", global_step)
    print("Number of test rollouts:", num_rollouts)
    print("Steps per rollout:", num_steps)

    # Create test output directory
    test_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = run_dir / f"test_{test_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = output_dir / "test_metrics.csv"
    print("Test results directory:", output_dir)

    # Save test configuration
    base_test_seed = training_seed + 2000000

    config = {
        "test_id": test_id,
        "patient_name": patient_name,
        "training_seed": training_seed,
        "base_test_seed": base_test_seed,
        "checkpoint_epoch": best_epoch,
        "global_step": global_step,
        "checkpoint_path": str(checkpoint_path),
        "num_rollouts": num_rollouts,
        "num_steps": num_steps,
        "stop_on_done": False,
        "deterministic": True,
        "device": device,
    }

    pd.DataFrame([config]).to_csv(output_dir / "test_config.csv", index=False)

    # Independent test rollouts
    if device == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for rollout in range(1, num_rollouts + 1):
        rollout_start_time = time.perf_counter()

        # Independent seed for each rollout
        test_seed = base_test_seed + rollout - 1

        np.random.seed(test_seed)
        torch.manual_seed(test_seed)

        # Create a new simulation environment for each rollout
        test_env = create_env(patient_name=patient_name, seed=test_seed)

        # Evaluate policy
        metrics = evaluate(
            model=model,
            env=test_env,
            num_steps=num_steps,
            stop_on_done=False,
            collect_trajectory=True,
            output_dir=output_dir,
            rollout_id=rollout,
            test_seed=test_seed,
        )

        if device == "cuda":
            torch.cuda.synchronize()

        # Add experiment identifiers
        metrics["rollout_id"] = rollout
        metrics["test_seed"] = test_seed
        metrics["training_seed"] = training_seed
        metrics["patient_name"] = patient_name
        metrics["checkpoint_epoch"] = best_epoch
        metrics["global_step"] = global_step

        metrics["rollout_time"] = time.perf_counter() - rollout_start_time

        metrics["elapsed_time"] = time.perf_counter() - start_time

        # Append individual rollout metrics
        append_to_csv([metrics], metrics_path)

        # Print
        print(
            f"Test {rollout:03d}/{num_rollouts} | "
            f"Seed: {test_seed} | "
            f"TIR: {metrics['time_in_range']:.2f}% | "
            f"TBR: {metrics['time_below_range']:.2f}% | "
            f"TAR: {metrics['time_above_range']:.2f}% | "
            f"Risk: {metrics['magni_risk']:.2f} | "
            f"Failure: {metrics['catastrophic_failure']} | "
            f"Time: {metrics['rollout_time']:.1f}s"
        )

    # Calculate aggregate test statistics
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

    # Catastrophic failure statistics
    failure_count = int(df["catastrophic_failure"].sum())

    failure_rate = failure_count / len(df) * 100

    completed_count = int(df["completed"].sum())

    eligible_count = int(df["safe"].sum())

    elapsed_time = time.perf_counter() - start_time

    failure_summary = {
        "patient_name": patient_name,
        "checkpoint_epoch": best_epoch,
        "num_rollouts": len(df),
        "total_simulation_steps": int(df["steps"].sum()),
        "catastrophic_failures": failure_count,
        "catastrophic_failure_rate_pct": failure_rate,
        "completed_rollouts": completed_count,
        "eligible_rollouts": eligible_count,
        "eligible_rollout_rate_pct": (eligible_count / len(df) * 100),
        "total_execution_time": elapsed_time,
    }

    pd.DataFrame([failure_summary]).to_csv(
        output_dir / "test_failure_summary.csv", index=False
    )

    # Print final results
    print("\n" + "=" * 70)
    print("INDEPENDENT TEST EVALUATION COMPLETED")
    print("=" * 70)
    print("Patient:", patient_name)
    print("Checkpoint epoch:", best_epoch)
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
