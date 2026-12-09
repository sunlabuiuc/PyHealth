"""Measure the effect of view supervision on synthetic bags and public CAMUS.

Run with no --camus argument for the controlled synthetic benchmark. To run
the CAMUS extension, supply the directory prepared by the accompanying
``examples/fetch_camus.py`` and install nibabel. See
``examples/tmed2_samil_results.md`` for commands and data provenance.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import SAMIL


@dataclass
class Bags:
    """Images, one label per patient, and aligned image-level relevance targets."""

    frames: torch.Tensor
    labels: torch.Tensor
    relevance: torch.Tensor
    valid: torch.Tensor | None = None

    def batch(
        self, indices: torch.Tensor, columns: Sequence[int] | None = None
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        frames = self.frames[indices]
        scores = self.relevance[indices]
        valid = (
            torch.ones_like(scores, dtype=torch.bool)
            if self.valid is None
            else self.valid[indices]
        )
        if columns is not None:
            frames = frames[:, columns]
            scores = scores[:, columns]
            valid = valid[:, columns]
        images = (frames.float() / 255).unsqueeze(2).expand(-1, -1, 3, -1, -1)
        return (images, valid, scores), self.labels[indices]


def simulated_bag(
    rng: np.random.Generator, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Draw aligned pairs of informative and distractor versions of each frame."""
    count = len(labels)
    background = rng.normal(37, 22, (count, 8, 112, 112))
    info = background.copy()
    noise = background
    for patient, label in enumerate(labels):
        for frame in range(8):
            row = 27 + int(rng.integers(-8, 9))
            offset = int(rng.integers(-7, 8))
            intensity = rng.uniform(49, 104)
            pos = 15 + 31 * int(label) + offset
            decoy = 15 + 31 * int(rng.integers(3)) + offset
            info[patient, frame, row : row + 17, pos : pos + 15] += intensity
            noise[patient, frame, row : row + 17, decoy : decoy + 15] += intensity
            marker = rng.uniform(32, 85)
            info[patient, frame, 76:95, 75:94] += marker
    return tuple(np.clip(array, 0, 255).astype(np.uint8) for array in (info, noise))


def synthetic_experiment() -> tuple[Bags, Bags, dict[str, tuple[Bags, None]], int]:
    rng = np.random.default_rng(649)
    cohorts = []
    held_out = {}
    for part, size in (("train", 180), ("val", 60), ("test", 90)):
        labels = rng.permutation(np.tile(np.arange(3), size // 3))
        info, decoy = simulated_bag(rng, labels)
        rank = np.argsort(rng.random((size, 8)), axis=1)
        if part == "test":
            levels = (0, 1, 2, 4, 8)
            for count in levels:
                relevance = rank < count
                frames = np.where(relevance[..., None, None], info, decoy)
                held_out[str(count)] = (
                    Bags(
                        torch.from_numpy(frames),
                        torch.from_numpy(labels),
                        torch.from_numpy(relevance.astype(np.float32)),
                    ),
                    None,
                )
        else:
            counts = rng.permutation(np.tile([1, 2, 4], size // 3))
            relevant = rank < counts[:, None]
            frames = np.where(relevant[..., None, None], info, decoy)
            cohorts.append(
                Bags(
                    torch.from_numpy(frames),
                    torch.from_numpy(labels),
                    torch.from_numpy(relevant.astype(np.float32)),
                )
            )
    return *cohorts, held_out, 3


def camus_experiment(
    root: Path,
) -> tuple[Bags, Bags, dict[str, tuple[Bags, Sequence[int] | None]], int]:
    import nibabel as nib

    splits = json.loads((root / "splits.json").read_text(encoding="utf8"))
    if tuple(len(splits[key]) for key in ("train", "val", "test")) != (400, 50, 50):
        raise ValueError("Expected the official CAMUS 400/50/50 split.")
    patients = [patient for split in splits.values() for patient in split]
    if len(patients) != len(set(patients)):
        raise ValueError("CAMUS split contains overlapping patients.")
    cohorts = {}
    for part in ("train", "val", "test"):
        pixels, labels = [], []
        for patient in splits[part]:
            ef = float((root / f"{patient}_ef.txt").read_text())
            labels.append(int(ef < 50))
            frames = []
            for view in ("2CH", "4CH"):
                for phase in ("ED", "ES"):
                    file = root / f"{patient}_{view}_{phase}.nii.gz"
                    array = nib.load(file).get_fdata(dtype=np.float32).squeeze().T
                    if array.ndim != 2 or not np.isfinite(array).all():
                        raise ValueError(f"Invalid CAMUS frame: {file}")
                    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
                    frames.append(
                        np.asarray(image.resize((112, 112), Image.Resampling.BILINEAR))
                    )
            pixels.append(frames)
        relevance = torch.tensor([0.0, 0.0, 1.0, 1.0]).repeat(len(labels), 1)
        cohorts[part] = Bags(
            torch.from_numpy(np.array(pixels)), torch.tensor(labels), relevance
        )
    test = cohorts["test"]
    return (
        cohorts["train"],
        cohorts["val"],
        {
            "both_views": (test, None),
            "a2c_pair": (test, [0, 1]),
            "a4c_pair": (test, [2, 3]),
            "both_views_ed": (test, [0, 2]),
            "both_views_es": (test, [1, 3]),
        },
        2,
    )


def training_scores(relevance: torch.Tensor, mode: str, seed: int) -> torch.Tensor:
    if mode == "reversed":
        return 1 - relevance
    if mode in {"half_permuted", "permuted"}:
        rng = np.random.default_rng(seed + 184)
        selected = rng.permutation(len(relevance))
        count = len(relevance) // 2 if mode == "half_permuted" else len(relevance)
        result = relevance.clone()
        for row in selected[:count]:
            result[row] = relevance[row, rng.permutation(relevance.shape[1])]
        return result
    return relevance


@torch.inference_mode()
def predict(
    model: SAMIL, cohort: Bags, columns: Sequence[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities = []
    attentions = []
    for indices in torch.arange(len(cohort.labels)).split(16):
        image_bag, _ = cohort.batch(indices, columns)
        result = model(image_bag=image_bag)
        probabilities.append(result["y_prob"].cpu())
        attentions.append(result["attention"].cpu())
    return torch.cat(probabilities).numpy(), torch.cat(attentions).numpy()


def fit(
    model: SAMIL,
    train: Bags,
    val: Bags,
    seed: int,
    epochs: int,
    calibration: bool,
    learning_rate: float = 0.003,
) -> tuple[float, int]:
    rng = torch.Generator().manual_seed(seed)
    weights = torch.bincount(train.labels).float().reciprocal()[train.labels]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_score, best_epoch, best_state = -1.0, 0, {}
    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.multinomial(
            weights, len(weights), replacement=True, generator=rng
        )
        for batch_indices in indices.split(16):
            image_bag, labels = train.batch(batch_indices)
            optimizer.zero_grad(set_to_none=True)
            model(image_bag=image_bag, outcome=labels)["loss"].backward()
            optimizer.step()
        prob, _ = predict(model, val)
        if calibration:
            score = roc_auc_score(val.labels.numpy(), prob[:, 1])
        else:
            score = balanced_accuracy_score(val.labels.numpy(), prob.argmax(axis=1))
        if score > best_score:
            best_score, best_epoch = float(score), epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if epoch - best_epoch >= 6:
            break
    model.load_state_dict(best_state)
    return best_score, best_epoch


def metrics(
    cohort: Bags,
    prob: np.ndarray,
    attention: np.ndarray,
    columns: Sequence[int] | None,
    threshold: float | None = None,
) -> dict:
    labels = cohort.labels.numpy()
    default = prob.argmax(axis=1)
    predicted = default if threshold is None else (prob[:, 1] >= threshold).astype(int)
    scores = cohort.relevance.numpy()
    if columns is not None:
        scores = scores[:, columns]
    known = scores.max(axis=1) > 0
    diagnostic_mass = (scores * attention).sum(axis=1)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "default_argmax_balanced_accuracy": float(
            balanced_accuracy_score(labels, default)
        ),
        "auroc": (
            float(roc_auc_score(labels, prob[:, 1])) if prob.shape[1] == 2 else None
        ),
        "mean_attention_on_marked_frames": (
            float(diagnostic_mass[known].mean()) if known.any() else None
        ),
        "confusion_matrix": confusion_matrix(labels, predicted).tolist(),
        "predicted_classes": predicted.tolist(),
    }


def validation_threshold(labels: np.ndarray, positive: np.ndarray) -> float:
    """Choose the balanced-accuracy threshold from validation predictions."""
    if positive.max() == positive.min():
        return 0.5
    false_positive, true_positive, thresholds = roc_curve(labels, positive)
    scores = true_positive - false_positive
    ties = np.flatnonzero(np.isclose(scores, scores.max()) & np.isfinite(thresholds))
    if not len(ties):
        return 0.5
    return float(thresholds[ties[np.argmin(np.abs(thresholds[ties] - 0.5))]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camus", type=Path)
    parser.add_argument(
        "--argmax-pilot",
        action="store_true",
        help="Use validation balanced accuracy and the default threshold.",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epoch and thread counts must be positive.")
    torch.set_num_threads(args.threads)
    train, val, test, classes = (
        camus_experiment(args.camus) if args.camus else synthetic_experiment()
    )
    calibration = bool(args.camus and not args.argmax_pilot)
    schema = create_sample_dataset(
        [{"patient_id": "schema", "outcome": 0}],
        input_schema={},
        output_schema={"outcome": ("multiclass", {"labels": classes})},
    )
    variants = (
        (
            ("mean", "mean", 0.0),
            ("unsupervised", "dual", 0.0),
            ("a4c_priority", "dual", 0.25),
            ("reversed", "dual", 0.25),
        )
        if args.camus
        else (
            ("unsupervised", "dual", 0.0),
            ("clean", "dual", 0.25),
            ("half_permuted", "dual", 0.25),
            ("permuted", "dual", 0.25),
        )
    )
    results = {
        "dataset": "CAMUS" if args.camus else "synthetic_fixed_bag",
        "seed": args.seed,
        "epochs": args.epochs,
        "validation_selection": "auroc" if calibration else "balanced_accuracy",
        "torch": torch.__version__,
        "train_classes": torch.bincount(train.labels).tolist(),
        "val_classes": torch.bincount(val.labels).tolist(),
        "test_labels": next(iter(test.values()))[0].labels.tolist(),
        "runs": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, pooling, weight in variants:
        torch.manual_seed(args.seed)
        model = SAMIL(
            schema,
            weight,
            0.2,
            pooling,
            channels=(4, 8, 12, 16),
            embedding_dim=32,
            attention_dim=12,
        ).to(args.device)
        targets = training_scores(train.relevance, name, args.seed)
        fit_data = Bags(train.frames, train.labels, targets)
        val_score, epoch = fit(
            model, fit_data, val, args.seed, args.epochs, calibration
        )
        validation_prob, _ = predict(model, val)
        threshold = (
            validation_threshold(val.labels.numpy(), validation_prob[:, 1])
            if calibration
            else None
        )
        val_predicted = (
            (validation_prob[:, 1] >= threshold).astype(int)
            if threshold is not None
            else validation_prob.argmax(axis=1)
        )
        conditions = {}
        for condition, (cohort, columns) in test.items():
            prob, attention = predict(model, cohort, columns)
            conditions[condition] = metrics(cohort, prob, attention, columns, threshold)
        results["runs"][name] = {
            "val_balanced_accuracy": float(
                balanced_accuracy_score(val.labels.numpy(), val_predicted)
            ),
            "validation_selection_score": val_score,
            "classification_threshold": threshold,
            "selected_epoch": epoch,
            "test": conditions,
        }
        stage = args.output.with_suffix(".tmp")
        stage.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
        stage.replace(args.output)
        print(
            f"{name} seed={args.seed} selected_epoch={epoch} "
            + " ".join(
                f"{key}={v['balanced_accuracy']:.3f}" for key, v in conditions.items()
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
