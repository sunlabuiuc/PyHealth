"""Reproduce Temporal-SCL's synthetic experiment and noise extension.

The script is self-contained and uses no patient data. It implements the four
three-step trajectories and ten latent states from Section 4.1 of the paper,
keeps whole trajectories in 60/20/20 train/validation/test splits, and compares
the full model against Simple-SCL. The full model uses the paper's three phases:
nearest-neighbor contrastive pretraining, joint encoder/LSTM training, and a
frozen-encoder outcome predictor.

The proposal's extension uses matched standard-normal angle perturbations at
``sigma = 0.05, 0.10, 0.20`` radians. The paper instead states ``N(0, 8)``
angle noise, interpreted as an 8-degree standard deviation. Keep those runs
separate because the settings are not directly comparable.

Examples:
    # Promised ten-seed matched noise ablation (default settings):
    python examples/synthetic_risk_progression_temporalscl.py

    # Paper-noise reproduction (8 degrees = 0.139626 radians):
    python examples/synthetic_risk_progression_temporalscl.py \
        --noise-stds 0.13962634 --output-dir temporalscl_paper_results

    # Isolate the effect of the temporal objective at the paper's noise level:
    python examples/synthetic_risk_progression_temporalscl.py \
        --temporal-weights 0 10 --output-dir temporalscl_weight_results

    # Fast end-to-end smoke run:
    python examples/synthetic_risk_progression_temporalscl.py \
        --seeds 0 --trajectories-per-pattern 20 --pretrain-epochs 1 \
        --joint-epochs 1 --predictor-epochs 1 --temporal-burnin-epochs 0 \
        --output-dir /tmp/temporalscl_smoke

Outputs are written as per-run CSV, machine-readable JSON, a Markdown summary,
and a PNG figure. Reported metrics use held-out test trajectories only.
No result is embedded in this docstring because results depend on a completed
run; the repository's accompanying results Markdown records the exact command.

Paper:
    https://proceedings.mlr.press/v225/noroozizadeh23a.html
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import shlex
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score

from pyhealth import __version__ as pyhealth_version
from pyhealth.datasets import SampleDataset, create_sample_dataset
from pyhealth.models import TemporalSCL

# Rows are trajectory patterns; columns are time steps. The shared starts at
# 0 and 180 degrees yield ten distinct states rather than twelve.
TRAJECTORY_ANGLES = np.deg2rad(
    np.asarray(
        [
            [0.0, 45.0, 80.0],
            [180.0, 135.0, 100.0],
            [0.0, -45.0, -80.0],
            [180.0, -135.0, -100.0],
        ],
        dtype=np.float64,
    )
)
TRAJECTORY_OUTCOMES = np.asarray([0, 0, 1, 1], dtype=np.int64)
PAPER_NOISE_STD = 0.13962634  # Eight degrees, rounded to eight decimal places.
TRAJECTORY_STATES = np.asarray(
    [[0, 2, 4], [1, 3, 5], [0, 6, 8], [1, 7, 9]],
    dtype=np.int64,
)
METRICS = (
    "roc_auc",
    "pr_auc",
    "silhouette",
    "cluster_accuracy",
    "raw_silhouette",
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Fixed optimization settings for every method and noise level."""

    trajectories_per_pattern: int = 200
    batch_size: int = 32
    pretrain_epochs: int = 5
    joint_epochs: int = 20
    predictor_epochs: int = 20
    temporal_burnin_epochs: int = 2
    encoder_lr: float = 1e-4
    temporal_lr: float = 1e-3
    predictor_lr: float = 1e-3
    temperature: float = 0.1
    temporal_weight: float = 10.0


def synthetic_trajectories(
    seed: int,
    noise_std: float,
    trajectories_per_pattern: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate matched noisy circle trajectories.

    Reusing ``seed`` at another noise level reuses every standard-normal draw;
    only its scale changes, as promised in the proposal.
    """

    if noise_std < 0:
        raise ValueError("noise_std must be nonnegative.")
    if trajectories_per_pattern < 2:
        raise ValueError("trajectories_per_pattern must be at least two.")
    rng = np.random.default_rng(seed)
    pattern = np.repeat(np.arange(4), trajectories_per_pattern)
    standard_noise = rng.standard_normal((pattern.size, 3))
    angles = TRAJECTORY_ANGLES[pattern] + noise_std * standard_noise
    features = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    return (
        features.astype(np.float32),
        TRAJECTORY_OUTCOMES[pattern].copy(),
        TRAJECTORY_STATES[pattern].copy(),
    )


def trajectory_split(
    seed: int,
    trajectories_per_pattern: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a stratified 60/20/20 split at the trajectory level."""

    rng = np.random.default_rng(seed + 10_000)
    train, validation, test = [], [], []
    for pattern in range(4):
        start = pattern * trajectories_per_pattern
        indices = start + rng.permutation(trajectories_per_pattern)
        first = int(0.6 * trajectories_per_pattern)
        second = int(0.8 * trajectories_per_pattern)
        train.extend(indices[:first])
        validation.extend(indices[first:second])
        test.extend(indices[second:])
    return tuple(
        np.asarray(rng.permutation(indices), dtype=np.int64)
        for indices in (train, validation, test)
    )


def make_dataset(features: np.ndarray, outcomes: np.ndarray) -> SampleDataset:
    """Adapt synthetic trajectories to current PyHealth sample schemas."""

    samples = [
        {
            "patient_id": f"synthetic-{index:04d}",
            "record_id": f"trajectory-{index:04d}",
            "trajectory": trajectory.tolist(),
            "times": [0.0, 1.0, 2.0],
            "length": 3.0,
            "label": int(outcomes[index]),
        }
        for index, trajectory in enumerate(features)
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={
            "trajectory": "tensor",
            "times": "tensor",
            "length": "tensor",
        },
        output_schema={"label": "binary"},
        dataset_name="temporalscl_synthetic",
        task_name="static_risk_progression",
    )


def _batches(
    size: int,
    batch_size: int,
    generator: torch.Generator,
):
    """Yield shuffled index tensors without touching global RNG state."""

    permutation = torch.randperm(size, generator=generator)
    for start in range(0, size, batch_size):
        yield permutation[start : start + batch_size]


def _optimize_pretraining(
    model: TemporalSCL,
    features: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    use_nn_pairing: bool,
    generator: torch.Generator,
) -> None:
    """Optimize an encoder with paired Temporal-SCL or label-only Simple-SCL."""

    optimizer = torch.optim.Adam(model.encoder.parameters(), lr=learning_rate)
    for _ in range(epochs):
        for indices in _batches(len(features), batch_size, generator):
            optimizer.zero_grad()
            output = model.pretrain_forward(
                features[indices],
                labels[indices],
                use_nn_pairing=use_nn_pairing,
                generator=generator,
            )
            output["loss"].backward()
            optimizer.step()


def _burn_in_temporal_network(
    model: TemporalSCL,
    trajectories: torch.Tensor,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    generator: torch.Generator,
) -> None:
    """Fit the LSTM briefly while holding encoder embeddings fixed."""

    if epochs == 0:
        return
    parameters = list(model.temporal_network.parameters()) + list(
        model.temporal_output.parameters()
    )
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    times = torch.arange(3, dtype=torch.float32).expand(batch_size, -1)
    for _ in range(epochs):
        for indices in _batches(len(trajectories), batch_size, generator):
            batch = trajectories[indices]
            with torch.no_grad():
                embeddings = model.encode(batch)
            optimizer.zero_grad()
            loss, _ = model.temporal_loss(
                embeddings,
                times=times[: len(batch)],
            )
            loss.backward()
            optimizer.step()


def _optimize_joint_phase(
    model: TemporalSCL,
    trajectories: torch.Tensor,
    outcomes: torch.Tensor,
    config: ExperimentConfig,
    generator: torch.Generator,
) -> None:
    """Jointly optimize nearest-neighbor contrastive and temporal losses."""

    parameters = [
        {"params": model.encoder.parameters(), "lr": config.encoder_lr},
        {"params": model.temporal_network.parameters(), "lr": config.temporal_lr},
        {"params": model.temporal_output.parameters(), "lr": config.temporal_lr},
    ]
    optimizer = torch.optim.Adam(parameters)
    times = torch.arange(3, dtype=torch.float32).expand(config.batch_size, -1)
    for _ in range(config.joint_epochs):
        for indices in _batches(len(trajectories), config.batch_size, generator):
            batch = trajectories[indices]
            optimizer.zero_grad()
            output = model.joint_forward(
                features=batch,
                labels=outcomes[indices],
                times=times[: len(batch)],
                use_nn_pairing=True,
                static_outcome=True,
                generator=generator,
            )
            output["loss"].backward()
            optimizer.step()


def _optimize_predictor(
    model: TemporalSCL,
    trajectories: torch.Tensor,
    outcomes: torch.Tensor,
    config: ExperimentConfig,
    generator: torch.Generator,
) -> None:
    """Freeze the encoder and train the outcome head on every snapshot."""

    features = trajectories.reshape(-1, trajectories.shape[-1])
    labels = outcomes.repeat_interleave(trajectories.shape[1]).reshape(-1, 1)
    model.encoder.requires_grad_(False)
    optimizer = torch.optim.Adam(model.predictor.parameters(), lr=config.predictor_lr)
    for _ in range(config.predictor_epochs):
        for indices in _batches(len(features), config.batch_size, generator):
            optimizer.zero_grad()
            output = model(
                trajectory=features[indices],
                label=labels[indices].float(),
            )
            output["loss"].backward()
            optimizer.step()


def train_model(
    dataset: SampleDataset,
    trajectories: np.ndarray,
    outcomes: np.ndarray,
    method: str,
    seed: int,
    config: ExperimentConfig,
) -> TemporalSCL:
    """Train one full Temporal-SCL or Simple-SCL model."""

    if method not in {"temporal_scl", "simple_scl"}:
        raise ValueError(f"Unknown method {method!r}.")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 20_000)
    model = TemporalSCL(
        dataset=dataset,
        feature_key="trajectory",
        time_key="times",
        length_key="length",
        hidden_dims=(16,),
        embedding_dim=3,
        predictor_hidden_dims=(),
        temporal_hidden_dim=3,
        temporal_layers=1,
        temperature=config.temperature,
        temporal_weight=config.temporal_weight,
    )
    x = torch.from_numpy(trajectories)
    y = torch.from_numpy(outcomes)

    if method == "temporal_scl":
        _optimize_pretraining(
            model,
            x[:, -1],
            y,
            config.pretrain_epochs,
            config.batch_size,
            config.encoder_lr,
            True,
            generator,
        )
        _burn_in_temporal_network(
            model,
            x,
            config.temporal_burnin_epochs,
            config.batch_size,
            config.temporal_lr,
            generator,
        )
        _optimize_joint_phase(model, x, y, config, generator)
    else:
        _optimize_pretraining(
            model,
            x.reshape(-1, x.shape[-1]),
            y.repeat_interleave(x.shape[1]),
            config.pretrain_epochs + config.joint_epochs,
            config.batch_size,
            config.encoder_lr,
            False,
            generator,
        )
    _optimize_predictor(model, x, y, config, generator)
    return model


@torch.no_grad()
def evaluate_model(
    model: TemporalSCL,
    train_x: np.ndarray,
    train_states: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    test_states: np.ndarray,
) -> dict[str, float]:
    """Evaluate outcome prediction and latent-state preservation."""

    model.eval()
    train_flat = torch.from_numpy(train_x.reshape(-1, train_x.shape[-1]))
    test_flat = torch.from_numpy(test_x.reshape(-1, test_x.shape[-1]))
    train_embedding = model.encode(train_flat).cpu().numpy()
    test_embedding = model.encode(test_flat).cpu().numpy()
    test_labels = np.repeat(test_y, test_x.shape[1])
    probability = model(trajectory=test_flat)["y_prob"].cpu().numpy().reshape(-1)

    state_probe = LogisticRegression(max_iter=500, random_state=0)
    state_probe.fit(train_embedding, train_states.reshape(-1))
    cluster_accuracy = state_probe.score(test_embedding, test_states.reshape(-1))
    return {
        "roc_auc": float(roc_auc_score(test_labels, probability)),
        "pr_auc": float(average_precision_score(test_labels, probability)),
        "silhouette": float(silhouette_score(test_embedding, test_states.reshape(-1))),
        "cluster_accuracy": float(cluster_accuracy),
        "raw_silhouette": float(
            silhouette_score(test_x.reshape(-1, 2), test_states.reshape(-1))
        ),
    }


def run_one(
    dataset: SampleDataset,
    seed: int,
    noise_std: float,
    method: str,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Train and evaluate one method with one matched data seed."""

    start = time.perf_counter()
    features, outcomes, states = synthetic_trajectories(
        seed, noise_std, config.trajectories_per_pattern
    )
    train, validation, test = trajectory_split(seed, config.trajectories_per_pattern)
    model = train_model(
        dataset,
        features[train],
        outcomes[train],
        method,
        seed,
        config,
    )
    metrics = evaluate_model(
        model,
        features[train],
        states[train],
        features[test],
        outcomes[test],
        states[test],
    )
    return {
        "seed": seed,
        "noise_std_radians": noise_std,
        "temporal_weight": config.temporal_weight if method == "temporal_scl" else 0.0,
        "method": method,
        "train_trajectories": len(train),
        "validation_trajectories": len(validation),
        "test_trajectories": len(test),
        **metrics,
        "runtime_seconds": time.perf_counter() - start,
    }


def _bootstrap_mean_ci(
    values: np.ndarray,
    seed: int = 6250,
    repetitions: int = 2_000,
) -> tuple[float, float]:
    """Return a percentile bootstrap interval for the mean."""

    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(repetitions, len(values)), replace=True)
    return tuple(np.quantile(samples.mean(axis=1), [0.025, 0.975]))


def summarize(
    rows: list[dict[str, Any]],
    sweep_key: str,
) -> list[dict[str, Any]]:
    """Summarize means, SDs, and seed-paired changes from the first setting."""

    settings = sorted({row[sweep_key] for row in rows})
    baseline = settings[0]
    summaries = []
    for method in dict.fromkeys(row["method"] for row in rows):
        base_by_seed = {
            row["seed"]: row
            for row in rows
            if row["method"] == method and row[sweep_key] == baseline
        }
        for setting in settings:
            selected = [
                row
                for row in rows
                if row["method"] == method and row[sweep_key] == setting
            ]
            summary: dict[str, Any] = {
                "method": method,
                sweep_key: setting,
                "runs": len(selected),
            }
            for metric in METRICS:
                values = np.asarray([row[metric] for row in selected])
                summary[f"{metric}_mean"] = float(values.mean())
                summary[f"{metric}_std"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                )
                differences = np.asarray(
                    [
                        row[metric] - base_by_seed[row["seed"]][metric]
                        for row in selected
                    ]
                )
                low, high = _bootstrap_mean_ci(differences)
                summary[f"{metric}_delta_from_{baseline:g}"] = float(differences.mean())
                summary[f"{metric}_delta_ci_low"] = float(low)
                summary[f"{metric}_delta_ci_high"] = float(high)
            summaries.append(summary)
    return summaries


def markdown_report(
    summaries: list[dict[str, Any]],
    command: str,
    config: ExperimentConfig,
    sweep_key: str,
    noise_stds: list[float],
) -> str:
    """Build a compact auditable Markdown results report."""

    weight_sweep = sweep_key == "temporal_weight"
    setting_title = "Temporal weight" if weight_sweep else "Noise (rad)"
    metric_header = "AUROC | AUPRC | Embedding SI | Linear state acc. | Raw SI |"
    shared_config = asdict(config)
    if weight_sweep:
        del shared_config["temporal_weight"]
    lines = [
        "# Temporal-SCL synthetic results",
        "",
        "Generated by an actual run of `synthetic_risk_progression_temporalscl.py`.",
        "All metrics use held-out trajectories; mean +/- sample SD is across seeds.",
        "",
        f"Command: `{command}`",
        "",
        f"Shared configuration: `{json.dumps(shared_config, sort_keys=True)}`",
        "",
        f"| Method | {setting_title} | {metric_header}",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"temporal_scl": "Temporal-SCL", "simple_scl": "Simple-SCL"}
    for row in summaries:
        cells = [labels[row["method"]], f"{row[sweep_key]:g}"]
        for metric in METRICS:
            cells.append(f"{row[f'{metric}_mean']:.3f} +/- {row[f'{metric}_std']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "The paper reports full Temporal-SCL at 0.95 +/- 0.01 AUROC,",
            "0.95 +/- 0.00 AUPRC, 0.98 +/- 0.00 SI, and 1.00 +/- 0.00 cluster",
            "prediction accuracy using 8-degree angle noise.",
        ]
    )
    if weight_sweep:
        lines.extend(
            [
                f"Angular noise is fixed at {noise_stds[0]:.8g} radians.",
                "The temporal weight scales the joint next-embedding loss. At zero,",
                "the encoder's joint update comes entirely from the contrastive loss.",
                "Both settings use the same nearest-neighbor pairing, pretraining,",
                "LSTM burn-in, splits, initialization, and training schedule.",
                "Data and batch/pair random-number streams are matched within each seed.",
            ]
        )
    elif len(noise_stds) == 1 and math.isclose(
        noise_stds[0], PAPER_NOISE_STD, rel_tol=1e-5
    ):
        lines.append(
            "This run uses that stated paper noise and is the direct reproduction."
        )
    else:
        lines.append(
            "These proposal noise levels are an extension, not a direct numerical "
            "reproduction."
        )
    lines.extend(
        [
            "",
            "Implementation notes: the predictor is linear as specified in the paper;",
            "the released authors' configuration instead lists a six-unit hidden layer.",
            "The temporal module receives elapsed time as described by the paper, while",
            "the released synthetic implementation omits it. The validation split is",
            "reserved, and no hyperparameters are selected on these runs.",
        ]
    )
    if not weight_sweep:
        lines.append("Simple-SCL receives the same number of encoder epochs.")

    baseline = min(row[sweep_key] for row in summaries)
    comparisons = [row for row in summaries if row[sweep_key] > baseline]
    if comparisons:
        paired_header = (
            f"| Method | {setting_title} | Delta AUROC [95% CI] | "
            "Delta AUPRC [95% CI] | Delta SI [95% CI] | "
            "Delta state acc. [95% CI] |"
        )
        lines.extend(
            [
                "",
                f"Paired changes are relative to the baseline ({baseline:g}). Intervals",
                "are percentile bootstrap 95% CIs over matched seeds (2,000 resamples).",
                "",
                paired_header,
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in comparisons:
            cells = [labels[row["method"]], f"{row[sweep_key]:g}"]
            for metric in METRICS[:-1]:
                cells.append(
                    f"{row[f'{metric}_delta_from_{baseline:g}']:+.3f} "
                    f"[{row[f'{metric}_delta_ci_low']:+.3f}, "
                    f"{row[f'{metric}_delta_ci_high']:+.3f}]"
                )
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_summary(
    output_dir: Path, summaries: list[dict[str, Any]], sweep_key: str
) -> None:
    """Save the four primary metrics as a compact ablation figure."""

    import matplotlib.pyplot as plt

    labels = {"temporal_scl": "Temporal-SCL", "simple_scl": "Simple-SCL"}
    colors = {"temporal_scl": "#2563eb", "simple_scl": "#dc2626"}
    weight_sweep = sweep_key == "temporal_weight"
    sweep_name = "temporal weight" if weight_sweep else "noise"
    xlabel = "Temporal loss weight" if weight_sweep else "Angular noise sigma (radians)"
    methods = tuple(dict.fromkeys(row["method"] for row in summaries))
    panels = [
        ("roc_auc", "AUROC"),
        ("pr_auc", "AUPRC"),
        ("silhouette", "Embedding silhouette"),
        ("cluster_accuracy", "Linear state accuracy"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for axis, (metric, title) in zip(axes.flat, panels):
        for method in methods:
            selected = [row for row in summaries if row["method"] == method]
            axis.errorbar(
                [row[sweep_key] for row in selected],
                [row[f"{metric}_mean"] for row in selected],
                yerr=[row[f"{metric}_std"] for row in selected],
                marker="o",
                capsize=3,
                color=colors[method],
                label=labels[method],
            )
        axis.set(title=title, xlabel=xlabel)
        axis.grid(alpha=0.25)
        axis.set_ylim(0.0, 1.02)
    axes[0, 0].legend(frameon=False)
    figure.suptitle(f"Temporal-SCL synthetic {sweep_name} ablation (mean +/- SD)")
    figure.savefig(output_dir / f"{sweep_name.replace(' ', '_')}_ablation.png", dpi=180)
    plt.close(figure)


def save_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    metadata: dict[str, Any],
    report: str,
    sweep_key: str,
) -> None:
    """Save per-run, summary, and environment evidence."""

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "results.json").write_text(
        json.dumps(
            {"metadata": metadata, "runs": rows, "summary": summaries},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "results.md").write_text(report, encoding="utf-8")
    plot_summary(output_dir, summaries, sweep_key)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--noise-stds", type=float, nargs="+")
    parser.add_argument(
        "--temporal-weights",
        type=float,
        nargs="+",
        help="Sweep joint temporal-loss weights at one fixed noise level (default 8°).",
    )
    parser.add_argument("--trajectories-per-pattern", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--joint-epochs", type=int, default=20)
    parser.add_argument("--predictor-epochs", type=int, default=20)
    parser.add_argument("--temporal-burnin-epochs", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.temporal_weights is not None:
        if args.noise_stds is None:
            args.noise_stds = [PAPER_NOISE_STD]
        if len(args.noise_stds) != 1:
            parser.error("--temporal-weights requires a single fixed noise level.")
        weights = set(args.temporal_weights)
        if (
            len(weights) < 2
            or len(weights) != len(args.temporal_weights)
            or any(not math.isfinite(value) or value < 0 for value in weights)
        ):
            parser.error("Supply at least two distinct, finite, nonnegative weights.")
        default_output = Path("temporalscl_weight_results")
    else:
        if args.noise_stds is None:
            args.noise_stds = [0.05, 0.10, 0.20]
        default_output = Path("temporalscl_results")
    if args.output_dir is None:
        args.output_dir = default_output
    return args


def main() -> None:
    """Run every paired method/noise/seed configuration and save evidence."""

    args = parse_args()
    config = ExperimentConfig(
        trajectories_per_pattern=args.trajectories_per_pattern,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        joint_epochs=args.joint_epochs,
        predictor_epochs=args.predictor_epochs,
        temporal_burnin_epochs=args.temporal_burnin_epochs,
    )
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique.")
    if len(set(args.noise_stds)) != len(args.noise_stds):
        raise ValueError("noise standard deviations must be unique.")
    if any(not math.isfinite(value) or value < 0 for value in args.noise_stds):
        raise ValueError("noise standard deviations must be finite and nonnegative.")

    if args.temporal_weights is None:
        sweep_key = "noise_std_radians"
        settings = [
            (noise_std, method, config)
            for noise_std in args.noise_stds
            for method in ("temporal_scl", "simple_scl")
        ]
    else:
        sweep_key = "temporal_weight"
        settings = [
            (
                args.noise_stds[0],
                "temporal_scl",
                replace(config, temporal_weight=weight),
            )
            for weight in args.temporal_weights
        ]

    adapter_x, adapter_y, _ = synthetic_trajectories(
        args.seeds[0], args.noise_stds[0], config.trajectories_per_pattern
    )
    dataset = make_dataset(adapter_x, adapter_y)
    rows: list[dict[str, Any]] = []
    try:
        total = len(args.seeds) * len(settings)
        for seed in args.seeds:
            for noise_std, method, run_config in settings:
                print(
                    f"[{len(rows) + 1}/{total}] seed={seed} "
                    f"sigma={noise_std:g} method={method} "
                    f"temporal_weight={run_config.temporal_weight if method == 'temporal_scl' else 0:g}",
                    flush=True,
                )
                row = run_one(dataset, seed, noise_std, method, run_config)
                rows.append(row)
                print(
                    "  "
                    + ", ".join(f"{metric}={row[metric]:.3f}" for metric in METRICS)
                    + f", seconds={row['runtime_seconds']:.2f}",
                    flush=True,
                )
    finally:
        dataset.close()

    summaries = summarize(rows, sweep_key)
    command_args = [
        "python",
        "examples/synthetic_risk_progression_temporalscl.py",
        "--seeds",
        *(str(seed) for seed in args.seeds),
        "--noise-stds",
        *(str(value) for value in args.noise_stds),
        "--trajectories-per-pattern",
        str(config.trajectories_per_pattern),
        "--batch-size",
        str(config.batch_size),
        "--pretrain-epochs",
        str(config.pretrain_epochs),
        "--joint-epochs",
        str(config.joint_epochs),
        "--predictor-epochs",
        str(config.predictor_epochs),
        "--temporal-burnin-epochs",
        str(config.temporal_burnin_epochs),
        "--output-dir",
        str(args.output_dir),
    ]
    shared_config = asdict(config)
    if args.temporal_weights is not None:
        command_args += ["--temporal-weights", *map(str, args.temporal_weights)]
        del shared_config["temporal_weight"]
    command = shlex.join(command_args)
    metadata = {
        "command": command,
        "config": shared_config,
        "sweep_key": sweep_key,
        "seeds": args.seeds,
        "noise_stds_radians": args.noise_stds,
        "temporal_weights": args.temporal_weights,
        "versions": {
            "python": platform.python_version(),
            "pyhealth": pyhealth_version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "paper_url": "https://proceedings.mlr.press/v225/noroozizadeh23a.html",
        "validation_usage": (
            "Validation trajectories are reserved. All compared settings were fixed "
            "before training and no model selection was performed."
        ),
    }
    report = markdown_report(summaries, command, config, sweep_key, args.noise_stds)
    save_outputs(args.output_dir, rows, summaries, metadata, report, sweep_key)
    print(report)
    print(f"Saved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
