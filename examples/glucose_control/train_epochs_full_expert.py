"""Run the full glucose-control experiment. See README.md and RESULTS.md."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate import evaluate
from expert_replay import initialize_expert_buffer
from replay_buffer import ReplayBuffer
from utils import append_to_csv, create_env

from pyhealth.models.sac_gru import SACGRU


def main() -> None:
    """Train SACGRU and save the lowest-risk eligible validation checkpoint."""

    # Full experiment defaults reproduce the recorded training budget.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default="adult#001")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    patient_name = args.patient
    seed = args.seed
    use_expert = True
    max_expert_duration_hrs = 24 * 100
    expert_seed = seed + 3_000_000
    num_epochs = 300
    steps_per_epoch = 5760
    eval_steps = 2880
    warmup_steps = 5760
    batch_size = 256
    buffer_capacity = 1_000_000
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize training seeds
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Initialize model and replay buffer
    model = SACGRU(device=device)
    buffer = ReplayBuffer(capacity=buffer_capacity)

    # Fill replay buffer in bounded expert trajectories
    num_expert_samples = 0
    expert_generation_time = 0.0
    num_expert_trajectories = 0

    if use_expert:
        current_expert_seed = expert_seed
        expert_start_time = time.perf_counter()

        while len(buffer) < buffer_capacity:
            remaining_samples = buffer_capacity - len(buffer)
            expert_duration_hrs = min(
                max_expert_duration_hrs, (remaining_samples + 0.1) / 12
            )
            num_expert_trajectories += 1
            print(f"\nExpert trajectory: {num_expert_trajectories}")
            print("Expert seed:", current_expert_seed)
            print("Remaining samples:", remaining_samples)
            print("Requested duration (hours):", expert_duration_hrs)
            trajectory_start_time = time.perf_counter()
            previous_size = len(buffer)

            added_samples = initialize_expert_buffer(
                buffer=buffer,
                patient_name=patient_name,
                duration_hrs=expert_duration_hrs,
                seed=current_expert_seed,
                batch_size=batch_size,
            )

            if added_samples <= 0 or len(buffer) - previous_size != added_samples:
                raise RuntimeError("Expert buffer did not grow as expected.")

            num_expert_samples += added_samples
            expert_generation_time = time.perf_counter() - expert_start_time

            print(
                f"Expert buffer: {len(buffer):,}/{buffer_capacity:,} "
                f"({100 * len(buffer) / buffer_capacity:.2f}%)"
            )
            print(
                "Trajectory generation time (seconds):",
                time.perf_counter() - trajectory_start_time,
            )
            print(
                "Cumulative expert generation time (seconds):", expert_generation_time
            )

            current_expert_seed += 1

        assert len(buffer) == buffer_capacity
        assert num_expert_samples == buffer_capacity
        expert_generation_time = time.perf_counter() - expert_start_time
        print("Expert replay buffer is full.")

    # Reset training seeds after expert generation
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Initialize environments
    train_env = create_env(patient_name=patient_name, seed=seed)
    eval_env = create_env(patient_name=patient_name, seed=seed + 1000000)

    print("Training device:", model.device)
    print("Patient:", patient_name)
    print("Number of epochs:", num_epochs)
    print("Steps per epoch:", steps_per_epoch)

    # Experiment output directory
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    if use_expert:
        output_dir = args.results_root / f"rl_expert_full_buffer_{run_id}"
    else:
        output_dir = args.results_root / f"rl_scratch_{run_id}"

    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)
    print("Results directory:", output_dir)

    # Save experiment configuration
    config = {
        "run_id": run_id,
        "patient_name": patient_name,
        "seed": seed,
        "validation_seed": seed + 1000000,
        "num_epochs": num_epochs,
        "steps_per_epoch": steps_per_epoch,
        "eval_steps": eval_steps,
        "warmup_steps": warmup_steps,
        "batch_size": batch_size,
        "buffer_capacity": buffer_capacity,
        "device": device,
        "experiment_name": "rl_expert_full_buffer" if use_expert else "rl_scratch",
        "use_expert": use_expert,
        "expert_seed": expert_seed if use_expert else None,
        "expert_duration_hrs": num_expert_samples / 12,
        "expert_generation_time": expert_generation_time,
        "max_expert_duration_hrs": max_expert_duration_hrs if use_expert else 0,
        "num_expert_trajectories": num_expert_trajectories,
        "num_expert_samples": num_expert_samples,
    }

    pd.DataFrame([config]).to_csv(output_dir / "config.csv", index=False)

    # Initialize training statistics
    best_risk = float("inf")
    best_epoch = None

    global_step = 0
    num_updates = 0

    if device == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    # Start training
    for epoch in range(1, num_epochs + 1):
        epoch_start_time = time.perf_counter()
        model.train()
        state = train_env.reset()
        epoch_reward = 0
        num_terminations = 0

        episode = 1
        episode_step = 0

        # Collect data for the current epoch
        training_trajectory = []
        training_losses = []

        # Online experience collection
        for step in range(steps_per_epoch):
            # Select stochastic action
            action = model.select_action(state, deterministic=False).item()

            # Simulator interaction
            next_state, reward, done, _ = train_env.step(action)

            # Identify time-limit truncation
            truncated = step + 1 == steps_per_epoch and not done

            # Store transition in replay buffer
            buffer.add(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                truncated=truncated,
            )

            epoch_reward += reward
            global_step += 1
            episode_step += 1

            # Record training trajectory
            sim = train_env.env
            sample_time = float(sim.sample_time)
            insulin_rate = float(sim.insulin_hist[-1])
            training_trajectory.append(
                {
                    "epoch": epoch,
                    "step": step + 1,
                    "global_step": global_step,
                    "episode": episode,
                    "episode_step": episode_step,
                    "time_hours": ((step + 1) * sample_time / 60),
                    "episode_time_hours": (episode_step * sample_time / 60),
                    "bg": float(sim.BG_hist[-1]),
                    "cgm": float(sim.CGM_hist[-1]),
                    "action": float(action),
                    "insulin_rate": insulin_rate,
                    "insulin_units": insulin_rate * sample_time,
                    "meal_carbs": (float(sim.CHO_hist[-1]) * sample_time),
                    "magni_risk": float(sim.magni_risk_hist[-1]),
                    "reward": float(reward),
                    "done": bool(done),
                    "truncated": bool(truncated),
                }
            )

            # SAC gradient update
            if global_step >= warmup_steps:
                batch = buffer.sample(batch_size)

                # Convert NumPy arrays to tensors
                batch = {
                    key: torch.as_tensor(
                        value, dtype=torch.float32, device=model.device
                    )
                    for key, value in batch.items()
                }

                results = model.training_step(
                    state=batch["state"],
                    action=batch["action"],
                    reward=batch["reward"],
                    next_state=batch["next_state"],
                    done=batch["done"],
                )

                num_updates += 1

                # Record every gradient update
                training_losses.append(
                    {
                        "epoch": epoch,
                        "step": step + 1,
                        "global_step": global_step,
                        "update": num_updates,
                        "q_loss": results["q_loss"],
                        "value_loss": results["value_loss"],
                        "actor_loss": results["actor_loss"],
                        "alpha_loss": results["alpha_loss"],
                        "alpha": results["alpha"],
                    }
                )

            # Update environment state
            state = next_state

            if done:
                num_terminations += 1
                if step + 1 < steps_per_epoch:
                    state = train_env.reset()
                    episode += 1
                    episode_step = 0

        # Save training data for current epoch
        append_to_csv(training_trajectory, output_dir / "training_trajectory.csv")
        append_to_csv(training_losses, output_dir / "training_losses.csv")

        # Validation
        metrics = evaluate(
            model=model,
            env=eval_env,
            num_steps=eval_steps,
            stop_on_done=True,
            collect_trajectory=True,
            output_dir=output_dir,
            epoch=epoch,
        )

        # Add training statistics
        metrics["epoch"] = epoch
        metrics["global_step"] = global_step
        metrics["num_updates"] = num_updates
        metrics["epoch_reward"] = float(epoch_reward)
        metrics["num_terminations"] = num_terminations
        metrics["buffer_size"] = len(buffer)
        metrics["epoch_updates"] = len(training_losses)

        # Record latest training losses
        if training_losses:
            latest_losses = training_losses[-1]
            metrics["q_loss"] = latest_losses["q_loss"]
            metrics["value_loss"] = latest_losses["value_loss"]
            metrics["actor_loss"] = latest_losses["actor_loss"]
            metrics["alpha_loss"] = latest_losses["alpha_loss"]
            metrics["alpha"] = latest_losses["alpha"]

        else:
            metrics["q_loss"] = float("nan")
            metrics["value_loss"] = float("nan")
            metrics["actor_loss"] = float("nan")
            metrics["alpha_loss"] = float("nan")
            metrics["alpha"] = model.entropy_alpha.item()

        # Record epoch-averaged training losses
        loss_columns = ["q_loss", "value_loss", "actor_loss", "alpha_loss", "alpha"]
        for column in loss_columns:
            values = [record[column] for record in training_losses]
            if values:
                metrics[f"{column}_mean"] = float(np.mean(values))
                metrics[f"{column}_std"] = float(np.std(values))
                metrics[f"{column}_min"] = float(np.min(values))
                metrics[f"{column}_max"] = float(np.max(values))
            else:
                metrics[f"{column}_mean"] = float("nan")
                metrics[f"{column}_std"] = float("nan")
                metrics[f"{column}_min"] = float("nan")
                metrics[f"{column}_max"] = float("nan")

        # Record training trajectory statistics
        training_df = pd.DataFrame(training_trajectory)

        metrics["train_mean_bg"] = float(training_df["bg"].mean())

        metrics["train_min_bg"] = float(training_df["bg"].min())

        metrics["train_max_bg"] = float(training_df["bg"].max())

        metrics["train_magni_risk"] = float(training_df["magni_risk"].mean())

        metrics["train_time_in_range"] = float(
            training_df["bg"].between(70, 180).mean() * 100
        )

        metrics["train_time_below_range"] = float((training_df["bg"] < 70).mean() * 100)

        metrics["train_time_above_range"] = float(
            (training_df["bg"] > 180).mean() * 100
        )

        metrics["train_action_mean"] = float(training_df["action"].mean())

        metrics["train_action_std"] = float(training_df["action"].std(ddof=0))

        metrics["train_action_min"] = float(training_df["action"].min())

        metrics["train_action_max"] = float(training_df["action"].max())

        metrics["train_total_insulin"] = float(training_df["insulin_units"].sum())

        metrics["train_total_carbs"] = float(training_df["meal_carbs"].sum())

        metrics["train_zero_insulin_pct"] = float(
            (training_df["insulin_units"] == 0).mean() * 100
        )

        # Execution time
        if device == "cuda":
            torch.cuda.synchronize()

        metrics["epoch_time"] = time.perf_counter() - epoch_start_time

        metrics["elapsed_time"] = time.perf_counter() - start_time

        metrics["environment_steps_per_sec"] = steps_per_epoch / metrics["epoch_time"]

        metrics["updates_per_sec"] = len(training_losses) / metrics["epoch_time"]

        # Print epoch results
        print("\n" + "=" * 60)
        print(f"Epoch {epoch}/{num_epochs} | Steps: {global_step:,}")
        print("=" * 60)

        print(
            f"Validation | "
            f"TIR: {metrics['time_in_range']:.2f}% | "
            f"TBR: {metrics['time_below_range']:.2f}% | "
            f"TAR: {metrics['time_above_range']:.2f}%"
        )

        print(
            f"Validation | "
            f"Mean BG: {metrics['mean_bg']:.2f} | "
            f"Magni risk: {metrics['magni_risk']:.2f} | "
            f"Eligible: {metrics['safe']}"
        )

        print(
            f"Training   | "
            f"TIR: {metrics['train_time_in_range']:.2f}% | "
            f"TBR: {metrics['train_time_below_range']:.2f}% | "
            f"TAR: {metrics['train_time_above_range']:.2f}%"
        )

        print(
            f"Training   | "
            f"Terminations: {num_terminations} | "
            f"Carbs: {metrics['train_total_carbs']:.1f} g"
        )

        print(
            f"Reward     | "
            f"Train: {metrics['epoch_reward']:,.1f} | "
            f"Validation: {metrics['total_reward']:,.1f}"
        )

        print(
            f"Reward/step| "
            f"Train: {metrics['epoch_reward'] / steps_per_epoch:.2f} | "
            f"Validation: {metrics['total_reward'] / metrics['steps']:.2f}"
        )

        print(
            f"SAC        | "
            f"Q loss: {metrics['q_loss_mean']:.2f} | "
            f"V loss: {metrics['value_loss_mean']:.2f} | "
            f"Alpha: {metrics['alpha']:.4f}"
        )

        print(
            f"Runtime    | "
            f"Epoch: {metrics['epoch_time']:.1f}s | "
            f"Updates/s: {metrics['updates_per_sec']:.1f} | "
            f"Elapsed: {metrics['elapsed_time'] / 3600:.2f}h"
        )

        # Prepare checkpoint
        # Convert NumPy scalars to native Python types
        checkpoint_metrics = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in metrics.items()
        }

        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "num_updates": num_updates,
            "model_state_dict": model.state_dict(),
            "metrics": checkpoint_metrics,
            "patient_name": patient_name,
            "seed": seed,
            "config": config,
        }

        # Save latest checkpoint
        torch.save(checkpoint, output_dir / "latest_model.pt")

        # Save individual epoch checkpoint
        torch.save(checkpoint, checkpoints_dir / f"epoch_{epoch:04d}.pt")

        # Save best eligible checkpoint
        if metrics["safe"] and metrics["magni_risk"] < best_risk:
            best_risk = metrics["magni_risk"]
            best_epoch = epoch

            torch.save(checkpoint, output_dir / "best_model.pt")

            print("\nNew best checkpoint saved!")
            print("Best Magni risk:", best_risk)

        # Append aggregate epoch metrics
        append_to_csv([metrics], output_dir / "metrics.csv")

    # Final training summary
    if device == "cuda":
        torch.cuda.synchronize()

    time_elapsed = time.perf_counter() - start_time

    summary = {
        "patient_name": patient_name,
        "seed": seed,
        "total_epochs": num_epochs,
        "total_environment_steps": global_step,
        "total_gradient_updates": num_updates,
        "total_execution_time": time_elapsed,
        "expert_generation_time": expert_generation_time,
        "num_expert_samples": num_expert_samples,
        "num_expert_trajectories": num_expert_trajectories,
        "environment_steps_per_sec": (global_step / time_elapsed),
        "updates_per_sec": (num_updates / time_elapsed),
        "best_epoch": best_epoch,
        "best_magni_risk": best_risk,
    }

    pd.DataFrame([summary]).to_csv(output_dir / "training_summary.csv", index=False)

    print("\n" + "=" * 50)
    print("Training completed")
    print("=" * 50)

    for key, value in summary.items():
        print(key, ":", value)

    print("Results directory:", output_dir)

    if best_epoch is None:
        print("No checkpoint satisfied validation criteria.")


if __name__ == "__main__":
    main()
