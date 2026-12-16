"""Compare SAMIL and native PyHealth MLP across CAMUS frame budgets.

Prepare original phase images and half sequences with the accompanying
``examples/fetch_camus.py``. Validation selects a checkpoint across the three budgets
and one threshold using the 16-frame prediction. Each fold then evaluates
the same fitted models and threshold at all three input budgets.
"""

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.nn import functional as F

from examples.samil_view_supervision import validation_threshold
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP, SAMIL

VIEWS = ("2CH", "4CH")
FRAME_COLUMNS = {
    4: (0, 7),
    8: (0, 2, 5, 7),
    16: tuple(range(8)),
}
SEEDS = (7, 17, 29, 41, 59)
LABEL_SCHEMA = {"outcome": ("multiclass", {"labels": 2})}


def resize_image(pixels: np.ndarray) -> np.ndarray:
    """Resize an official CAMUS image with its in-plane orientation preserved."""
    if pixels.ndim != 2 or not np.isfinite(pixels).all():
        raise ValueError("Expected a finite two-dimensional CAMUS image.")
    image = Image.fromarray(np.clip(pixels.T, 0, 255).astype(np.uint8))
    return np.asarray(image.resize((112, 112), Image.Resampling.BILINEAR))


def select_intermediate(
    sequence: np.ndarray, ed: np.ndarray, es: np.ndarray
) -> list[np.ndarray]:
    """Pick six spread-out frames, excluding the closest matches to ED and ES."""
    if sequence.ndim != 3 or sequence.shape[:2] != ed.shape or ed.shape != es.shape:
        raise ValueError("The CAMUS sequence and phase-image dimensions disagree.")
    if sequence.shape[-1] < 8:
        raise ValueError("Eight frames per view require at least eight source frames.")
    sampled = sequence[::12, ::12, :]
    ed_distance = np.abs(sampled - ed[::12, ::12, None]).mean(axis=(0, 1))
    es_distance = np.abs(sampled - es[::12, ::12, None]).mean(axis=(0, 1))
    ed_index = int(ed_distance.argmin())
    es_distance[ed_index] = np.inf
    es_index = int(es_distance.argmin())
    order = list(range(sequence.shape[-1]))
    if ed_index > es_index:
        order.reverse()
    candidates = [index for index in order if index not in (ed_index, es_index)]
    selections = np.rint(np.linspace(0, len(candidates) - 1, 6)).astype(int)
    return [sequence[..., candidates[i]] for i in selections]


def prepare_sequences(root: Path, cache: Path, workers: int) -> None:
    """Store a nested frame sample and split membership in an on-disk NumPy cache."""
    import nibabel as nib

    splits = json.loads((root / "splits.json").read_text(encoding="utf8"))
    parts = ("train", "val", "test")
    counts = tuple(len(splits[name]) for name in parts)
    patients = [patient for part in parts for patient in splits[part]]
    if counts != (400, 50, 50) or len(set(patients)) != len(patients):
        raise ValueError("Expected the official disjoint CAMUS 400/50/50 split.")

    def prepare_patient(patient: str) -> tuple[np.ndarray, int]:
        data = []
        for view in VIEWS:
            prefix = root / f"{patient}_{view}"
            ed, es, sequence = (
                nib.load(str(prefix) + f"_{suffix}.nii.gz")
                .get_fdata(dtype=np.float32)
                .squeeze()
                for suffix in ("ED", "ES", "half_sequence")
            )
            intermediate = select_intermediate(sequence, ed, es)
            data.append([resize_image(image) for image in (ed, *intermediate, es)])
        ef = float((root / f"{patient}_ef.txt").read_text(encoding="utf8"))
        if not 0 <= ef <= 100:
            raise ValueError(f"Invalid ejection fraction for {patient}.")
        return np.array(data), int(ef < 50)

    images, labels = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (frames, label) in enumerate(pool.map(prepare_patient, patients), 1):
            images.append(frames)
            labels.append(label)
            if index % 50 == 0:
                print(f"Prepared nested bags for {index}/500 patients", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, images=np.stack(images), labels=labels, split_counts=counts)
    temporary.replace(cache)


def fold_indices(labels: np.ndarray, fold: str) -> tuple[np.ndarray, ...]:
    """Return model-fit, validation, and test patients for one prespecified split."""
    if fold == "official":
        return np.arange(400), np.arange(400, 450), np.arange(450, 500)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=598)
    fit_val, test = list(outer.split(labels[:450], labels[:450]))[int(fold) - 1]
    fit, val = train_test_split(
        fit_val,
        test_size=0.2,
        random_state=SEEDS[int(fold) - 1],
        stratify=labels[fit_val],
    )
    return fit, val, test


def spatial_cells(frames: torch.Tensor) -> torch.Tensor:
    """Average the grayscale pixels in a 16-by-16 spatial grid per frame."""
    n, views, count, height, width = frames.shape
    cells = F.avg_pool2d(frames.reshape(-1, 1, height, width).float(), 7)
    return cells.reshape(n, views, count, -1) / 255


def phase_features(frames: torch.Tensor) -> torch.Tensor:
    """Summarize variation and phase differences within each view."""
    cells = spatial_cells(frames)
    statistics = (
        cells.mean(dim=2),
        cells.std(dim=2, unbiased=False),
        cells[:, :, 0] - cells[:, :, -1],
    )
    return torch.cat(statistics, dim=-1).flatten(1)


Batch = Callable[
    [torch.Tensor, int], dict[str, torch.Tensor | tuple[torch.Tensor, ...]]
]


def configure_model(
    name: str, frames: torch.Tensor, fit: np.ndarray, device: torch.device
) -> tuple[SAMIL | MLP, Batch]:
    if name == "samil":
        schema = create_sample_dataset(
            [{"patient_id": "schema", "outcome": 0}],
            input_schema={},
            output_schema=LABEL_SCHEMA,
        )
        model = SAMIL(
            schema,
            attention_weight=0.0,
            pooling="dual",
            channels=(4, 8, 12, 16),
            embedding_dim=32,
            attention_dim=12,
        )

        def batch(indices: torch.Tensor, budget: int) -> dict:
            pixels = frames[indices][:, :, FRAME_COLUMNS[budget]].flatten(1, 2)
            pixels = (pixels.to(device).float() / 255).unsqueeze(2)
            mask = torch.ones(pixels.shape[:2], dtype=torch.bool, device=device)
            return {"image_bag": (pixels.expand(-1, -1, 3, -1, -1), mask, mask.float())}

        return model.to(device), batch

    features = {
        budget: phase_features(frames[:, :, columns])
        for budget, columns in FRAME_COLUMNS.items()
    }
    training_features = torch.cat([value[fit] for value in features.values()])
    center = training_features.mean(dim=0)
    scale = training_features.std(dim=0, unbiased=False).clamp_min(0.02)
    features = {budget: (value - center) / scale for budget, value in features.items()}
    schema = create_sample_dataset(
        [{"patient_id": "schema", "features": features[4][fit[0]], "outcome": 0}],
        input_schema={"features": "tensor"},
        output_schema=LABEL_SCHEMA,
    )
    model = MLP(schema, embedding_dim=32, hidden_dim=32, n_layers=2)

    def batch(indices: torch.Tensor, budget: int) -> dict:
        return {"features": features[budget][indices].to(device)}

    return model.to(device), batch


@torch.inference_mode()
def probabilities(
    model: torch.nn.Module, batch: Batch, indices: torch.Tensor, budget: int
) -> np.ndarray:
    model.eval()
    return torch.cat(
        [
            model(**batch(rows, budget))["y_prob"][:, 1].cpu()
            for rows in indices.split(16)
        ]
    ).numpy()


def train_and_score(
    frames: torch.Tensor,
    labels: torch.Tensor,
    subsets: tuple[np.ndarray, ...],
    model_name: str,
    seed: int,
    epochs: int,
    device: torch.device,
) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    model, batch = configure_model(model_name, frames, subsets[0], device)
    return fit_and_evaluate(
        model, batch, labels, subsets, seed, epochs, tuple(FRAME_COLUMNS)
    )


def fit_and_evaluate(
    model: torch.nn.Module,
    batch: Batch,
    labels: torch.Tensor,
    subsets: tuple[np.ndarray, ...],
    seed: int,
    epochs: int,
    budgets: tuple[int, ...],
) -> tuple[dict, dict]:
    """Select on validation AUROC and evaluate each budget on held-out patients."""
    fit, val, test = (torch.as_tensor(part) for part in subsets)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    weights = labels[fit].bincount().float().reciprocal()[labels[fit]]
    best_auc, best_epoch, best_state = -1.0, 0, {}
    for epoch in range(1, epochs + 1):
        model.train()
        sampled = fit[torch.multinomial(weights, len(fit), True, generator=generator)]
        for index, rows in enumerate(sampled.split(16)):
            budget = budgets[(epoch + index) % len(budgets)]
            optimizer.zero_grad(set_to_none=True)
            model(**batch(rows, budget), outcome=labels[rows])["loss"].backward()
            optimizer.step()
        validation = [
            roc_auc_score(labels[val], probabilities(model, batch, val, budget))
            for budget in budgets
        ]
        score = float(np.mean(validation))
        if score > best_auc:
            best_auc, best_epoch = score, epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        if epoch - best_epoch >= 4:
            break
    model.load_state_dict(best_state)
    threshold = validation_threshold(
        labels[val].numpy(), probabilities(model, batch, val, budgets[-1])
    )
    expected = labels[test].numpy()
    metrics, private = {}, {}
    for budget in budgets:
        scores = probabilities(model, batch, test, budget)
        predicted = (scores >= threshold).astype(int)
        metrics[str(budget)] = {
            "balanced_accuracy": float(balanced_accuracy_score(expected, predicted)),
            "auroc": float(roc_auc_score(expected, scores)),
            "confusion_matrix": confusion_matrix(
                expected, predicted, labels=[0, 1]
            ).tolist(),
        }
        private[str(budget)] = {
            "scores": scores.tolist(),
            "predicted": predicted.tolist(),
        }
    return {
        "validation_mean_auroc": best_auc,
        "selected_epoch": best_epoch,
        "threshold": threshold,
        "test": metrics,
    }, private


def load_sequence_cache(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a prepared official split with validated patient and image counts."""
    with np.load(path, allow_pickle=False) as cache:
        frames = torch.from_numpy(cache["images"])
        labels = torch.from_numpy(cache["labels"])
        if tuple(cache["split_counts"]) != (400, 50, 50):
            raise ValueError("Incorrect CAMUS frame cache split.")
    if frames.shape != (500, 2, 8, 112, 112) or labels.shape != (500,):
        raise ValueError("Incorrect nested CAMUS frame cache shape.")
    return frames, labels


def run(args: argparse.Namespace) -> None:
    frames, labels = load_sequence_cache(args.cache)
    subsets = fold_indices(labels.numpy(), args.fold)
    seed = 71 if args.fold == "official" else SEEDS[int(args.fold) - 1]
    measurements = {}
    per_patient = {}
    for model in ("mlp", "samil"):
        result, individual = train_and_score(
            frames, labels, subsets, model, seed, args.epochs, torch.device(args.device)
        )
        measurements[model] = result
        per_patient[model] = individual
        aucs = {n: round(row["auroc"], 3) for n, row in result["test"].items()}
        print(
            f"{args.fold} {model} epoch={result['selected_epoch']} AUROC={aucs}",
            flush=True,
        )
    result = {
        "fold": args.fold,
        "seed": seed,
        "max_epochs": args.epochs,
        "torch": torch.__version__,
        "device": args.device,
        "class_counts": {
            name: labels[subset].bincount().tolist()
            for name, subset in zip(("fit", "validation", "test"), subsets)
        },
        "models": measurements,
    }
    if args.keep_predictions:
        result["evaluation_rows"] = {
            "indices": subsets[2].tolist(),
            "labels": labels[subsets[2]].tolist(),
            "models": per_patient,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    temporary.replace(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--prepare", type=Path, help="CAMUS directory with half sequences"
    )
    parser.add_argument("--fold", choices=("1", "2", "3", "4", "5", "official"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--keep-predictions", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.epochs) < 1:
        parser.error("Threads and epochs must be positive.")
    torch.set_num_threads(args.threads)
    if args.prepare is not None:
        prepare_sequences(args.prepare, args.cache, args.threads)
    if args.fold is not None:
        if args.output is None:
            parser.error("A fold needs --output.")
        run(args)
    elif args.prepare is None:
        parser.error("Specify --prepare or --fold.")


if __name__ == "__main__":
    main()
