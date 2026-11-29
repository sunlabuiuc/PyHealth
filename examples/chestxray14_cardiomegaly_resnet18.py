"""Run a task-configuration ablation with PyHealth's ResNet-18.

Install from the PyHealth checkout with ``pip install -e . matplotlib``.
Smoke-test the complete example without downloading data or model weights::

    python examples/chestxray14_cardiomegaly_resnet18.py --demo

For NIH data, point to a folder with ``Data_Entry_2017_v2020.csv`` and
``images/*.png``. Supply the NIH patient holdout to reproduce the split::

    python examples/chestxray14_cardiomegaly_resnet18.py --root /path/to/nih \
        --test-list /path/to/test_list.txt --epochs 4 --output ablation

Train from the same initialization on the same radiographs and labels with
both bars, age alone, and sex alone. This measures the effect of changing
the task configuration and retraining. The synthetic run demonstrates the
workflow only. See the task documentation for the NIH results.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import torch
from chestxray14_cardiomegaly_barttender import (
    load_tensors,
    loader,
    region_slice,
    split_patients,
    write_csv,
)
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from pyhealth.datasets import ChestXray14Dataset
from pyhealth.models import TorchvisionModel
from pyhealth.tasks import BarttenderChestXray14Classification
from pyhealth.tasks.barttender_encoding import get_layout

CONFIGURATIONS = (("age", "sex"), ("age",), ("sex",))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="ChestX-ray14 data folder")
    source.add_argument("--demo", action="store_true", help="Generate synthetic data")
    parser.add_argument("--test-list", type=Path, help="NIH holdout image filenames")
    parser.add_argument("--output", type=Path, default=Path("barttender_ablation"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-patients-per-split", type=int, default=2500)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 1 if args.demo else 4
    if args.demo and args.test_list:
        parser.error("--test-list is for NIH data only")
    if (
        min(args.epochs, args.threads) < 1
        or args.batch_size < 2
        or args.image_size < 33
        or args.max_patients_per_split < 0
    ):
        parser.error(
            "Use positive epochs and threads, batch size >= 2, and image size >= 33."
        )
    return args


def make_demo_data(root, seed):
    """Generate nonclinical pixels and one record per synthetic patient."""
    fields = (
        "Image Index",
        "Finding Labels",
        "Follow-up #",
        "Patient ID",
        "Patient Age",
        "Patient Sex",
        "View Position",
        "OriginalImage[Width",
        "Height]",
        "OriginalImagePixelSpacing[x",
        "y]",
    )
    rng = np.random.default_rng(seed)
    images = root / "images"
    images.mkdir()
    # Balance each split independently so the example works for every seed.
    patients = np.array(sorted(range(1, 81), key=str))
    rng.shuffle(patients)
    cases = set(patients[::2])
    with (root / "Data_Entry_2017_v2020.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for patient in range(1, 81):
            case = patient in cases
            age = rng.integers(30, 70) + 12 * case
            sex = rng.choice(["F", "M"])
            pixels = rng.integers(15, 95, size=(64, 64), dtype=np.uint8)
            radius = 14 if case else 8
            pixels[32 - radius : 32 + radius, 32 - radius : 32 + radius] += 110
            name = f"{patient:08d}_000.png"
            Image.fromarray(pixels).save(images / name)
            writer.writerow(
                (
                    name,
                    "Cardiomegaly" if case else "No Finding",
                    0,
                    patient,
                    age,
                    sex,
                    "PA",
                    64,
                    64,
                    1.0,
                    1.0,
                )
            )


def train_and_predict(samples, train, test, args, device):
    torch.manual_seed(args.seed)
    model = TorchvisionModel(samples, "resnet18", {"weights": None}).to(device)
    train_labels = train[1]
    weight = (len(train_labels) - train_labels.sum()) / train_labels.sum()
    objective = nn.BCEWithLogitsLoss(pos_weight=weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        model.train()
        for pixels, labels in loader(*train, args, shuffle=True):
            # A one-sample tail is safe at the supported spatial sizes.
            labels = labels.to(device).unsqueeze(1)
            outputs = model(barttender=pixels.float() / 255, label=labels)
            loss = objective(outputs["logit"], labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"  Finished epoch {epoch + 1}/{args.epochs}", flush=True)
    model.eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model(barttender=pixels.float() / 255, label=labels.unsqueeze(1))[
                    "y_prob"
                ]
                .flatten()
                .cpu()
                for pixels, labels in loader(*test, args)
            ]
        ).numpy()


def run(root, args):
    dataset = ChestXray14Dataset(root=str(root), cache_dir=root / ".pyhealth-cache")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for features in CONFIGURATIONS:
        name = " + ".join(("X-ray", *features))
        print(f"Training {name} with PyHealth ResNet-18 ({device})", flush=True)
        task = BarttenderChestXray14Classification(
            "cardiomegaly", features=features, image_size=args.image_size
        )
        samples = dataset.set_task(task)
        indices = split_patients(samples.patient_to_index, args)
        train, test = [load_tensors(samples, part) for part in indices]
        region = region_slice(
            get_layout(list(features), args.image_size, task.bar_fraction)["image"]
        )
        if not rows:
            reference = [
                (pixels[region].clone(), labels) for pixels, labels in (train, test)
            ]
        else:
            for (pixels, labels), (full_pixels, full_labels) in zip(
                (train, test), reference
            ):
                if not torch.equal(labels, full_labels) or not torch.equal(
                    pixels[region], full_pixels
                ):
                    raise ValueError(f"{name} selected different radiographs or labels")
        scores = train_and_predict(samples, train, test, args, device)
        labels = test[1]
        auc = roc_auc_score(labels, scores)
        rows.append(
            {
                "configuration": name,
                "features": ",".join(features),
                "model": "PyHealth TorchvisionModel (ResNet-18)",
                "data": "synthetic" if args.demo else "NIH ChestX-ray14",
                "auroc": auc,
                "average_precision": average_precision_score(labels, scores),
                "auroc_minus_full": auc - rows[0]["auroc"] if rows else 0.0,
                "train_patients": len(train[1]),
                "test_patients": len(labels),
                "test_cases": int(labels.sum()),
                "seed": args.seed,
                "epochs": args.epochs,
                "image_size": args.image_size,
            }
        )
        print(f"  Held-out AUROC: {auc:.4f}", flush=True)
    return rows


def save_results(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "feature_configurations.csv", rows)
    fig, ax = plt.subplots(figsize=(8.8, 4.2), layout="constrained")
    bars = ax.barh(
        [row["configuration"] for row in rows],
        [row["auroc"] for row in rows],
        color=["#17676d", "#496871", "#829499"],
        height=0.54,
    )
    ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=13)
    ax.set(
        xlim=(0, 1.08),
        xticks=np.linspace(0, 1, 6),
        xlabel="Held-out AUROC",
        title=f"PyHealth ResNet-18 task ablation\n{rows[0]['test_patients']:,} held-out patients · {rows[0]['data']}",
    )
    ax.axvline(0.5, color="#738084", linestyle="--", linewidth=1)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=12)
    ax.invert_yaxis()
    fig.savefig(output / "feature_configurations.png", dpi=180)
    plt.close(fig)
    print(f"Saved results to {output.resolve()}", flush=True)


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    if args.demo:
        with TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            make_demo_data(root, args.seed)
            rows = run(root, args)
    else:
        rows = run(args.root.resolve(), args)
    save_results(rows, args.output)


if __name__ == "__main__":
    main()
