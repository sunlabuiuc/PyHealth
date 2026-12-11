"""Isolate ED/ES difference features in matched four-frame CAMUS models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from examples.camus_ef_samil import (
    FRAME_COLUMNS,
    LABEL_SCHEMA,
    SEEDS,
    Batch,
    configure_model,
    fit_and_evaluate,
    fold_indices,
    load_sequence_cache,
    spatial_cells,
)
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP, SAMIL

PHASE_CONDITIONS = ("zero", "random_order", "ordered")


def phase_differences(cells: torch.Tensor, condition: str) -> torch.Tensor:
    """Preserve difference magnitudes while replacing or randomizing phase order."""
    differences = cells[:, :, 0] - cells[:, :, -1]
    if condition == "zero":
        return torch.zeros_like(differences)
    if condition == "random_order":
        generator = torch.Generator().manual_seed(2031)
        signs = torch.randint(0, 2, differences.shape[:2], generator=generator) * 2 - 1
        return differences * signs.unsqueeze(-1)
    if condition == "ordered":
        return differences
    raise ValueError(f"Unknown phase condition {condition!r}.")


class PhaseSAMIL(nn.Module):
    """Add the same small residual phase-feature head to all SAMIL arms."""

    def __init__(
        self, bag_model: SAMIL, difference_width: int, *, use_images: bool = True
    ) -> None:
        super().__init__()
        self.bag_model = bag_model
        self.use_images = use_images
        self.phase_head = nn.Sequential(
            nn.Linear(difference_width, 32), nn.ReLU(), nn.Linear(32, 2)
        )

    def forward(
        self,
        phase: torch.Tensor,
        image_bag: tuple[torch.Tensor, ...] | None = None,
        outcome: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Add image and phase logits and calculate the shared classification loss."""
        logits = self.phase_head(phase)
        if self.use_images:
            if image_bag is None:
                raise ValueError("Image bags are required for the joint SAMIL arm.")
            logits = self.bag_model(image_bag=image_bag)["logit"] + logits
        processor = self.bag_model.label_processor
        outputs = {"y_prob": processor.activation(logits)}
        if outcome is not None:
            outputs["loss"] = processor.loss(logits, outcome.to(logits.device))
        return outputs


def train_normalize(features: torch.Tensor, fit: np.ndarray) -> torch.Tensor:
    """Standardize using only fitting patients in the current fold."""
    source = features[fit]
    center = source.mean(dim=0)
    scale = source.std(dim=0, unbiased=False).clamp_min(0.02)
    return (features - center) / scale


def configure_arm(
    name: str,
    condition: str,
    frames: torch.Tensor,
    cells: torch.Tensor,
    fit: np.ndarray,
    device: torch.device,
) -> tuple[nn.Module, Batch]:
    differences = phase_differences(cells, condition)
    if name == "mlp":
        summary = torch.cat(
            (cells.mean(dim=2), cells.std(dim=2, unbiased=False), differences),
            dim=-1,
        )
        features = train_normalize(summary.flatten(1), fit)
        schema = create_sample_dataset(
            [{"patient_id": "schema", "features": features[fit[0]], "outcome": 0}],
            input_schema={"features": "tensor"},
            output_schema=LABEL_SCHEMA,
        )
        model = MLP(schema, embedding_dim=32, hidden_dim=32, n_layers=2)

        def mlp_batch(indices: torch.Tensor, _budget: int) -> dict:
            return {"features": features[indices].to(device)}

        return model.to(device), mlp_batch

    phase = train_normalize(differences.flatten(1), fit)
    bag_model, image_batch = configure_model("samil", frames, fit, device)
    use_images = name != "phase_only"
    model = PhaseSAMIL(bag_model, phase.shape[-1], use_images=use_images)

    def samil_batch(indices: torch.Tensor, budget: int) -> dict:
        inputs = {"phase": phase[indices].to(device)}
        if use_images:
            inputs.update(image_batch(indices, budget))
        return inputs

    return model.to(device), samil_batch


def run(args: argparse.Namespace) -> None:
    frames, labels = load_sequence_cache(args.cache)
    cells = spatial_cells(frames[:, :, FRAME_COLUMNS[4]])
    subsets = fold_indices(labels.numpy(), args.fold)
    seed = 71 if args.fold == "official" else SEEDS[int(args.fold) - 1]
    results, held_out = {}, {}
    arms = [("phase_only", "ordered")]
    if not args.phase_only:
        arms = [
            (name, phase) for name in ("mlp", "samil") for phase in PHASE_CONDITIONS
        ]
        arms.append(("phase_only", "ordered"))
    for name, condition in arms:
        torch.manual_seed(seed)
        model, batch = configure_arm(
            name, condition, frames, cells, subsets[0], torch.device(args.device)
        )
        score, private = fit_and_evaluate(
            model, batch, labels, subsets, seed, args.epochs, (4,)
        )
        key = f"{name}_{condition}"
        results[key] = score
        held_out[key] = private
        print(
            f"{args.fold} {key} epoch={score['selected_epoch']} "
            f"AUROC={score['test']['4']['auroc']:.4f}",
            flush=True,
        )
    document = {
        "fold": args.fold,
        "seed": seed,
        "max_epochs": args.epochs,
        "torch": torch.__version__,
        "device": args.device,
        "class_counts": {
            name: labels[subset].bincount().tolist()
            for name, subset in zip(("fit", "validation", "test"), subsets)
        },
        "models": results,
    }
    if args.keep_predictions:
        document["evaluation_rows"] = {
            "indices": subsets[2].tolist(),
            "labels": labels[subsets[2]].tolist(),
            "models": held_out,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf8")
    temporary.replace(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--fold", choices=("1", "2", "3", "4", "5", "official"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--keep-predictions", action="store_true")
    parser.add_argument(
        "--phase-only", action="store_true", help="Run only the control"
    )
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epoch and thread counts must be positive.")
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
