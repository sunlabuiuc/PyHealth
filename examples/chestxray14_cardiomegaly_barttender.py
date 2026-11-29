"""Train and compare Image and Blank Barttender on NIH ChestX-ray14.

From the PyHealth checkout, install `pip install -e . matplotlib`, then run:

    python examples/chestxray14_cardiomegaly_barttender.py --root /path/to/chestxray14

The root must contain Data_Entry_2017_v2020.csv and images/*.png. Pass
--test-list /path/to/test_list.txt for the NIH patient holdout, or omit
it for a seeded patient split. Use --download-partial with a new data folder
to fetch the first NIH archive via PyHealth.

This is a ChestX-ray14 example with a small CNN and age/sex features.
It adapts the experiment in Singla et al. (2025), not its reported
CheXpert or MIMIC performance.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyhealth.datasets import ChestXray14Dataset
from pyhealth.tasks import BarttenderChestXray14Classification
from pyhealth.tasks.barttender_encoding import get_layout
from pyhealth.tasks.barttender_giou import giou, summarize

matplotlib.use("Agg")


FEATURES = ("age", "sex")
MODES = ("Image Barttender", "Blank Barttender")
COLORS = ("#17676d", "#a34e2a")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="ChestX-ray14 data folder"
    )
    parser.add_argument("--output", type=Path, default=Path("barttender_results"))
    parser.add_argument(
        "--test-list", type=Path, help="NIH test image filenames, one per line"
    )
    parser.add_argument(
        "--cache-dir", type=Path, help="Defaults to .pyhealth-cache in the data folder."
    )
    parser.add_argument("--download-partial", action="store_true")
    parser.add_argument(
        "--disease", choices=ChestXray14Dataset.classes, default="cardiomegaly"
    )
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--max-patients-per-split",
        type=int,
        default=2500,
        help="Bound memory; use 0 to disable the limit.",
    )
    parser.add_argument("--cohort-name", default="NIH ChestX-ray14")
    args = parser.parse_args()
    if (
        args.image_size < 16
        or min(args.epochs, args.batch_size, args.repeats, args.threads) < 1
        or args.max_patients_per_split < 0
    ):
        parser.error("Use an image size of at least 16 and positive run settings.")
    return args


def split_patients(patient_to_index, args):
    """Use one radiograph per patient to make independent patient permutations."""
    rng = np.random.default_rng(args.seed)
    patients = np.array(sorted(patient_to_index, key=str), dtype=object)
    rng.shuffle(patients)
    if args.test_list:
        test_ids = {
            int(Path(line.strip()).name.split("_", 1)[0])
            for line in args.test_list.read_text().splitlines()
            if line.strip()
        }
        train_ids = [patient for patient in patients if int(patient) not in test_ids]
        heldout_ids = [patient for patient in patients if int(patient) in test_ids]
    else:
        test_count = max(1, round(len(patients) * 0.25))
        train_ids, heldout_ids = patients[test_count:], patients[:test_count]

    cap = args.max_patients_per_split or None
    return [
        [min(patient_to_index[patient]) for patient in part[:cap]]
        for part in (train_ids, heldout_ids)
    ]


def load_tensors(samples, indices):
    if not indices:
        raise ValueError(
            "A split is empty. Check the test list and the available images."
        )
    # Store pixels as uint8 and cast within each batch to bound memory.
    pictures, labels = [], []
    for index in indices:
        row = samples[index]
        pictures.append((row["barttender"] * 255).round().to(torch.uint8))
        labels.append(torch.as_tensor(row["label"]).item())
    labels = torch.tensor(labels, dtype=torch.float32)
    if labels.unique().numel() != 2:
        raise ValueError(
            "Each split needs cases and controls. Use more patients or a different label."
        )
    return torch.stack(pictures), labels


def loader(pictures, labels, args, *, shuffle=False):
    return DataLoader(
        TensorDataset(pictures, labels),
        batch_size=args.batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(args.seed) if shuffle else None,
    )


def train_model(pictures, labels, args, device):
    torch.manual_seed(args.seed)
    model = nn.Sequential(
        nn.Conv2d(3, 12, 5, stride=2, padding=2),
        nn.BatchNorm2d(12),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1),
        nn.BatchNorm2d(24),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, 1),
    ).to(device)
    positive_weight = (len(labels) - labels.sum()) / labels.sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batches = loader(pictures, labels, args, shuffle=True)
    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for pixels, batch_labels in batches:
            logits = model(pixels.to(device).float() / 255).flatten()
            loss = loss_fn(logits, batch_labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(pixels)
        print(
            f"  Epoch {epoch + 1}/{args.epochs}: train loss {loss_sum / len(labels):.4f}",
            flush=True,
        )
    return model.eval()


def predict(model, pictures, labels, args, device):
    with torch.inference_mode():
        return torch.cat(
            [
                model(pixels.to(device).float() / 255).flatten().sigmoid().cpu()
                for pixels, _ in loader(pictures, labels, args)
            ]
        ).numpy()


def paired_auc_gap(labels, image_scores, blank_scores, seed):
    """Stratified paired patient bootstrap on the same held-out cases and controls."""
    labels = labels.numpy()
    cases = np.flatnonzero(labels == 1)
    controls = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(1000):
        sample = np.concatenate(
            (rng.choice(cases, len(cases)), rng.choice(controls, len(controls)))
        )
        gaps.append(
            roc_auc_score(labels[sample], image_scores[sample])
            - roc_auc_score(labels[sample], blank_scores[sample])
        )
    lower, upper = np.quantile(gaps, [0.025, 0.975])
    return {
        "image_minus_blank_auroc": roc_auc_score(labels, image_scores)
        - roc_auc_score(labels, blank_scores),
        "paired_ci_lower": lower,
        "paired_ci_upper": upper,
        "bootstrap_repeats": len(gaps),
    }


def region_slice(box):
    top, bottom, left, right = box
    return np.s_[..., top:bottom, left:right]


def blank_images(pictures, image_box):
    """Equivalent to the task's blank mode: keep the exact same encoded bars."""
    blank = pictures.clone()
    blank[region_slice(image_box)] = 255
    return blank


def score_regions(model, pictures, labels, layout, args, device):
    regional_batches = {region: [] for region in layout}
    for pixels, _ in loader(pictures, labels, args):
        inputs = (pixels.to(device).float() / 255).requires_grad_()
        (gradient,) = torch.autograd.grad(model(inputs).sum(), inputs)
        heatmaps = gradient.abs().amax(dim=1).cpu().numpy()
        for region, values in giou(heatmaps, layout).items():
            regional_batches[region].append(values)
    scores = {
        region: np.concatenate(values) for region, values in regional_batches.items()
    }
    return summarize(scores, labels.numpy())


def permutation_scores(model, pictures, labels, layout, baseline, args, device):
    rng = np.random.default_rng(args.seed)
    rows = []
    for feature in FEATURES:
        box = region_slice(layout[feature])
        for repeat in range(args.repeats):
            shuffled = pictures.clone()
            donors = rng.permutation(len(labels))
            shuffled[box] = pictures[box][donors]
            auc = roc_auc_score(labels, predict(model, shuffled, labels, args, device))
            rows.append(
                {
                    "feature": feature,
                    "repeat": repeat + 1,
                    "shuffled_auroc": auc,
                    "auroc_drop": baseline - auc,
                }
            )
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(
    args, images, labels, predictions, metrics, layout, regional, permutations
):
    plt.rcParams.update(
        {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), layout="constrained")
    demo_image = images[0]
    for ax, pixels, title in zip(
        axes, (demo_image, blank_images(demo_image, layout["image"])), MODES
    ):
        ax.imshow(pixels.permute(1, 2, 0))
        ax.set_title(title)
        ax.axis("off")
        for feature in FEATURES:
            top, bottom, left, right = layout[feature]
            ax.text(
                (left + right - 1) / 2,
                (top + bottom - 1) / 2,
                feature.title(),
                ha="center",
                va="center",
                color="white",
                bbox={"facecolor": "#263238", "edgecolor": "none", "pad": 3},
            )
    fig.suptitle(
        f"Same encoded features, with and without the X-ray\n{args.cohort_name}"
    )
    fig.supxlabel(
        "Image source: NIH Clinical Center · Wang et al., CVPR 2017", fontsize=9
    )
    fig.savefig(args.output / "barttender_inputs.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    for name, predictions_for_mode, row, color in zip(
        MODES, predictions, metrics, COLORS
    ):
        fpr, tpr, _ = roc_curve(labels, predictions_for_mode)
        ax.plot(
            fpr, tpr, label=f"{name} ({row['auroc']:.3f})", color=color, linewidth=2.5
        )
    ax.plot([0, 1], [0, 1], "--", color="#77838a", label="Chance (0.500)")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"Held-out {args.disease} ROC\n{args.cohort_name}, n={len(labels):,} patients",
    )
    ax.legend(title="Model (AUROC)", loc="lower right")
    fig.savefig(args.output / "heldout_roc.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, region in zip(axes, (regional, permutations)):
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        if region is regional:
            names = list(regional)
            bars = ax.barh(
                [name.title() for name in names],
                [regional[name]["all"] for name in names],
                color=COLORS[0],
            )
            ax.bar_label(bars, fmt="%.2g", padding=3, fontsize=9)
            ax.margins(x=0.19)
            ax.set(xlabel="Mean gIoU", title="Attribution by region")
        else:
            drops = [
                [row["auroc_drop"] for row in permutations if row["feature"] == name]
                for name in FEATURES
            ]
            ax.barh(
                [name.title() for name in FEATURES],
                [np.mean(d) for d in drops],
                xerr=[np.std(d, ddof=1) if len(d) > 1 else 0 for d in drops],
                color=COLORS[1],
                capsize=4,
            )
            ax.axvline(0, color="#364047", linewidth=1)
            ax.set(xlabel="AUROC drop after shuffling", title="Permutation importance")
        ax.invert_yaxis()
    fig.suptitle(
        f"Image Barttender on {args.cohort_name}\n"
        f"{args.repeats} shuffles per bar · Error bars show SD across shuffles"
    )
    fig.savefig(args.output / "feature_importance.png", dpi=180)
    plt.close(fig)


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}. Building the ChestX-ray14 task.", flush=True)
    root = args.root.resolve()
    if args.download_partial:
        root.mkdir(parents=True, exist_ok=True)
    dataset = ChestXray14Dataset(
        root=str(root),
        download=args.download_partial,
        partial=True,
        cache_dir=args.cache_dir or root / ".pyhealth-cache",
    )
    task = BarttenderChestXray14Classification(args.disease, image_size=args.image_size)
    samples = dataset.set_task(task)
    train_indices, test_indices = split_patients(samples.patient_to_index, args)
    train_images, train_labels = load_tensors(samples, train_indices)
    test_images, test_labels = load_tensors(samples, test_indices)
    layout = get_layout(list(FEATURES), args.image_size, task.bar_fraction)
    print(
        f"Training: {len(train_labels)} patients, {int(train_labels.sum())} cases. "
        f"Held out: {len(test_labels)} patients, {int(test_labels.sum())} cases.",
        flush=True,
    )

    metrics, predictions = [], []
    for name in MODES:
        print(f"Training {name}", flush=True)
        if name == MODES[0]:
            train, test = train_images, test_images
        else:
            train = blank_images(train_images, layout["image"])
            test = blank_images(test_images, layout["image"])
        model = train_model(train, train_labels, args, device)
        probabilities = predict(model, test, test_labels, args, device)
        auc = roc_auc_score(test_labels, probabilities)
        metrics.append(
            {
                "model": name,
                "auroc": auc,
                "average_precision": average_precision_score(
                    test_labels, probabilities
                ),
                "train_patients": len(train_labels),
                "train_cases": int(train_labels.sum()),
                "test_patients": len(test_labels),
                "test_cases": int(test_labels.sum()),
                "label": args.disease,
                "epochs": args.epochs,
                "image_size": args.image_size,
                "seed": args.seed,
                "split": "NIH test patient list"
                if args.test_list
                else "seeded patient split",
            }
        )
        predictions.append(probabilities)
        print(f"  Held-out AUROC: {auc:.4f}", flush=True)
        if name == MODES[0]:
            regional = score_regions(model, test, test_labels, layout, args, device)
            permutations = permutation_scores(
                model, test, test_labels, layout, auc, args, device
            )

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "metrics.csv", metrics)
    write_csv(
        args.output / "comparison.csv",
        [paired_auc_gap(test_labels, *predictions, args.seed)],
    )
    write_csv(
        args.output / "giou.csv",
        [{"region": region, **values} for region, values in regional.items()],
    )
    write_csv(args.output / "permutations.csv", permutations)
    make_figures(
        args,
        test_images,
        test_labels,
        predictions,
        metrics,
        layout,
        regional,
        permutations,
    )
    print(f"Saved results to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
