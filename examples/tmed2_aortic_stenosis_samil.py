"""Train and evaluate SAMIL, or evaluate a released SAMIL checkpoint.

Run without data arguments for a deterministic synthetic sanity check. With
licensed data, use --root, --metadata-dir and the official --split-seed.
In a trained model, keep weights fixed and compare the full test bag against
deterministically sampled bags. For each cap, trials vary only which images
remain. This tests sensitivity to reduced image coverage.

Use --compare-native-mlp to test the same held-out frame caps with PyHealth's
existing MLP. See tmed2_samil_results.md for settings and measured results.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from torch import nn
from torch.nn import functional as F

from pyhealth.datasets import TMED2Dataset, create_sample_dataset, get_dataloader
from pyhealth.models import MLP, SAMIL
from pyhealth.tasks import TMED2AorticStenosis
from pyhealth.tasks.tmed2_as import TMED2ImageBagProcessor


def synthetic_release(root: Path, seed: int = 31) -> None:
    """Create three balanced patient-disjoint cohorts with artificial frames."""
    rng = np.random.default_rng(seed)
    metadata = root / "data_info"
    splits = metadata / "DataPartition/seed0/DEV479/FullyLabeledSet_studies"
    splits.mkdir(parents=True)
    rows = []
    scores = []
    subject = 0
    for name, size in (("train", 72), ("val", 24), ("test", 48)):
        with (splits / f"{name}_studies.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["study"])
            for label in np.tile(np.arange(3), size // 3)[rng.permutation(size)]:
                subject += 1
                study = f"{1000 + subject}s1"
                diagnosis = ("no_AS", "mild_AS", "moderate_AS")[label]
                writer.writerow([study])
                rows.append((study, diagnosis))
                count = int(rng.integers(5, 9))
                relevant = set(rng.choice(count, size=2, replace=False))
                for frame in range(count):
                    informative = frame in relevant
                    part = "labeled" if frame % 2 == 0 else "unlabeled"
                    folder = (
                        root
                        / "view_and_diagnosis_labeled_set"
                        / "structured"
                        / part
                        / study
                    )
                    folder.mkdir(parents=True, exist_ok=True)
                    pixels = rng.normal(33, 15, (112, 112))
                    # A bright lower-right marker carries the simulated view cue.
                    # Three horizontally spaced patches represent the severity.
                    category = int(label) if informative else int(rng.integers(3))
                    column = 10 + 31 * category + int(rng.integers(-3, 4))
                    pixels[24:51, column : column + 20] += 145
                    if informative:
                        pixels[76:99, 76:99] += 160
                    filename = f"{study}_{frame}.png"
                    Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(
                        folder / filename
                    )
                    score = (
                        rng.uniform(0.75, 1) if informative else rng.uniform(0, 0.25)
                    )
                    scores.append((study, filename, score))
    for path, header, data in (
        (
            metadata / "TMED2SummaryTable.csv",
            ("patient_study", "diagnosis_label"),
            rows,
        ),
        (root / "scores.csv", ("study", "image", "relevance"), scores),
    ):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(data)


def read_weights(path: Path, key: str | None = None) -> dict:
    # The published SAMIL checkpoints store NumPy float64 training metrics
    # alongside tensors. Limit extra pickle globals to those objects.
    metric_types = [
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(metric_types):
        state = torch.load(path, map_location="cpu", weights_only=True)
    if key is not None:
        return state[key]
    for candidate in ("ema_state_dict", "state_dict", "model"):
        if candidate in state:
            return state[candidate]
    return state


@torch.inference_mode()
def make_view_scores(
    train, reference: Path, checkpoint: Path, path: Path, device: torch.device
) -> None:
    """Score training frames with the author's frozen PLAX/PSAX classifier."""
    module_path = reference / "src/SAMIL/libml/models/view_classifier.py"
    spec = importlib.util.spec_from_file_location("samil_view_classifier", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classifier = module.build_wideresnet(28, 2, 0.0, 3)
    classifier.load_state_dict(read_weights(checkpoint, "ema_state_dict"))
    classifier.to(device).eval()
    processor = TMED2ImageBagProcessor().image
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("study", "image", "relevance"))
        for sample in train:
            paths = [filename for filename, _ in sample["image_bag"]]
            for start in range(0, len(paths), 16):
                chunk = paths[start : start + 16]
                x = torch.stack([processor.process(filename) for filename in chunk])
                relevance = classifier(x.to(device)).softmax(dim=-1)[:, :2].sum(dim=-1)
                writer.writerows(
                    (sample["record_id"], Path(filename).name, score)
                    for filename, score in zip(chunk, relevance.tolist())
                )


def subset_frames(
    batch: dict, cap: int, trial: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep a repeatable random subset of each study, nested across view caps."""
    images, valid, relevance = batch["image_bag"]
    selected = torch.zeros_like(valid)
    for index, study in enumerate(batch["record_id"]):
        frames = valid[index].nonzero(as_tuple=True)[0].tolist()
        key = hashlib.sha256(f"{trial}/{study}".encode()).digest()
        random.Random(key).shuffle(frames)
        selected[index, frames[:cap]] = True
    return images, selected, relevance


class ImageBagMLP(nn.Module):
    """Classify the mean spatial-cell features of each bag with PyHealth MLP."""

    def __init__(self) -> None:
        super().__init__()
        schema = create_sample_dataset(
            [{"patient_id": "schema", "features": torch.zeros(64), "severity": 0}],
            input_schema={"features": "tensor"},
            output_schema=TMED2AorticStenosis.output_schema,
        )
        self.mlp = MLP(schema, embedding_dim=32, hidden_dim=32, n_layers=2)

    def forward(
        self,
        image_bag: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        severity: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Pool 8 by 8 grayscale summaries over the valid frames of each bag."""
        images, mask, _ = image_bag
        images = images.to(self.mlp.device)
        mask = mask.to(self.mlp.device)
        cells = F.avg_pool2d(images[mask].mean(dim=1, keepdim=True), 14).flatten(1)
        features = cells.new_zeros((*mask.shape, cells.size(1)))
        features[mask] = cells
        pooled = features.sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return self.mlp(features=pooled, severity=severity)


@torch.inference_mode()
def evaluate(model: nn.Module, loader, cap: int = 0, trial: int = 0) -> dict:
    model.eval()
    true, predicted = [], []
    for batch in loader:
        if cap:
            batch["image_bag"] = subset_frames(batch, cap, trial)
        output = model(**batch)
        true.extend(output["y_true"].tolist())
        predicted.extend(output["y_prob"].argmax(dim=1).tolist())
    return {
        "balanced_accuracy": float(balanced_accuracy_score(true, predicted)),
        "confusion_matrix": confusion_matrix(
            true, predicted, labels=[0, 1, 2]
        ).tolist(),
        "n": len(true),
    }


def train_model(
    model: nn.Module, train_loader, val_loader, args: argparse.Namespace
) -> tuple[float, int]:
    if args.root:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_state = None
    best_score = -1.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            model(**batch)["loss"].backward()
            optimizer.step()
        score = evaluate(model, val_loader)["balanced_accuracy"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return best_score, best_epoch


def run(args: argparse.Namespace, scratch: Path, stack: ExitStack) -> dict:
    real = args.root is not None
    device = torch.device(args.device)
    if real:
        root, metadata, scores = args.root, args.metadata_dir, args.relevance_csv
    else:
        root = scratch / "synthetic"
        synthetic_release(root)
        metadata, scores = root / "data_info", root / "scores.csv"
    dataset = TMED2Dataset(root, metadata, scratch, args.split_seed, scores)
    train, val, test = (
        stack.enter_context(part)
        for part in dataset.set_task(split=dataset.official_split)
    )
    if args.view_checkpoint:
        score_file = scratch / "view_scores.csv"
        make_view_scores(
            train, args.reference, args.view_checkpoint, score_file, device
        )
        dataset = TMED2Dataset(root, metadata, scratch, args.split_seed, score_file)
        train, val, test = (
            stack.enter_context(part)
            for part in dataset.set_task(split=dataset.official_split)
        )
    eval_val = get_dataloader(val, batch_size=args.batch_size)
    eval_test = get_dataloader(test, batch_size=args.batch_size)

    configurations = [("samil", "dual", args.attention_weight)]
    if args.compare_pooling:
        configurations += [
            ("mean", "mean", 0.0),
            ("attention", "attention", 0.0),
            ("dual_no_supervision", "dual", 0.0),
        ]
    if args.compare_native_mlp:
        configurations.append(("native_mlp", None, 0.0))
    results = []
    for seed in args.seeds:
        for name, pooling, weight in configurations:
            torch.manual_seed(seed)
            widths = (
                {}
                if real
                else {
                    "channels": (4, 8, 12, 16),
                    "embedding_dim": 32,
                    "attention_dim": 12,
                }
            )
            if pooling is None:
                model = ImageBagMLP().to(device)
            else:
                model = SAMIL(train, weight, args.temperature, pooling, **widths).to(
                    device
                )
            if args.checkpoint:
                model.load_reference_weights(
                    read_weights(args.checkpoint, args.state_key)
                )
                best_score, epoch = evaluate(model, eval_val)["balanced_accuracy"], None
            else:
                if args.moco_checkpoint:
                    model.load_reference_weights(
                        read_weights(args.moco_checkpoint, args.state_key),
                        pretraining=True,
                    )
                loader = get_dataloader(train, args.batch_size, shuffle=True, seed=seed)
                best_score, epoch = train_model(model, loader, eval_val, args)
            row = {
                "seed": seed,
                "model": name,
                "validation_balanced_accuracy": best_score,
                "selected_epoch": epoch,
                "test": evaluate(model, eval_test),
                "view_caps": {},
            }
            for cap in args.caps:
                subsamples = [
                    evaluate(model, eval_test, cap=cap, trial=trial)
                    for trial in range(args.trials)
                ]
                row["view_caps"][str(cap)] = subsamples
            results.append(row)
            print(
                f"{name} seed={seed} epoch={epoch} "
                f"test balanced accuracy={row['test']['balanced_accuracy']:.4f}",
                flush=True,
            )
    return {
        "data": "TMED-2" if real else "synthetic",
        "split_seed": args.split_seed,
        "sizes": dict(
            zip(("train", "validation", "test"), map(len, (train, val, test)))
        ),
        "settings": {
            "device": str(device),
            "torch": torch.__version__,
            "epochs": args.epochs,
            "trial_count": args.trials,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "patience": args.patience,
            "weight_decay": args.weight_decay if real else 0.0,
            "attention_weight": args.attention_weight,
            "temperature": args.temperature,
            "checkpoint_evaluation": bool(args.checkpoint),
            "moco_initialization": bool(args.moco_checkpoint),
        },
        "runs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--metadata-dir", type=Path)
    parser.add_argument("--relevance-csv", type=Path)
    parser.add_argument("--view-checkpoint", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="Author SAMIL repository checkout"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Evaluate released SAMIL weights"
    )
    parser.add_argument(
        "--moco-checkpoint", type=Path, help="Initialize from author MoCo"
    )
    parser.add_argument("--state-key", help="Optional checkpoint state dictionary key")
    parser.add_argument("--split-seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--compare-pooling", action="store_true")
    parser.add_argument("--compare-native-mlp", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--attention-weight", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--caps", type=int, nargs="*", default=[1, 2, 4])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("samil_results.json"))
    args = parser.parse_args()
    if args.root and not args.metadata_dir:
        parser.error("--root requires --metadata-dir")
    if not args.root and (
        args.split_seed
        or args.checkpoint
        or args.moco_checkpoint
        or args.view_checkpoint
        or args.relevance_csv
    ):
        parser.error("Official partitions and weights require --root")
    if args.view_checkpoint and (not args.reference or args.relevance_csv):
        parser.error("--view-checkpoint needs --reference and replaces --relevance-csv")
    if args.checkpoint and (
        args.compare_pooling or args.compare_native_mlp or args.moco_checkpoint
    ):
        parser.error("--checkpoint can only evaluate the released dual-pooling model")
    if args.compare_native_mlp and args.moco_checkpoint:
        parser.error("--compare-native-mlp trains both models from scratch")
    if (
        min(args.epochs, args.patience, args.trials, args.batch_size, args.cpu_threads)
        < 1
    ):
        parser.error("Epoch, patience, trial, batch and thread counts must be positive")
    if any(cap < 1 for cap in args.caps):
        parser.error("Image caps must be positive")
    if args.lr is None:
        args.lr = (0.0008, 0.0005, 0.0005)[args.split_seed] if args.root else 0.003
    if args.attention_weight is None:
        args.attention_weight = (15, 20, 20)[args.split_seed] if args.root else 0.25
    if args.temperature is None:
        args.temperature = (0.1, 0.05, 0.1)[args.split_seed] if args.root else 0.2
    if (
        args.root
        and args.attention_weight
        and not args.checkpoint
        and not (args.relevance_csv or args.view_checkpoint)
    ):
        parser.error("Supervised training needs a --relevance-csv or --view-checkpoint")
    torch.set_num_threads(args.cpu_threads)
    # Windows can hold LitData chunk mappings until process exit. Cleanup of
    # this private scratch directory is best-effort there.
    with tempfile.TemporaryDirectory(
        prefix="pyhealth-tmed2-", ignore_cleanup_errors=os.name == "nt"
    ) as temporary:
        with ExitStack() as stack:
            result = run(args, Path(temporary), stack)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
