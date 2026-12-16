# Author: Sathvik Ganti
# NetID: sgant6
# Paper: In-depth Benchmarking of Deep Neural Network Architectures for ECG Diagnosis
#        (https://proceedings.mlr.press/v149/nonaka21a.html)
# Description: PTB-XL multi-label ECG benchmark comparing ResNet-18 and SE-ResNet-50
#              with maximum versus mean overlapping-window probability aggregation.

"""PTB-XL multi-label ECG benchmark and window-aggregation ablation.

Trains 1D ECGResNet architectures (default: ResNet-18 and SE-ResNet-50) once
per seed using random 2.5-second training crops, selects checkpoints by
validation macro ROC-AUC under maximum window aggregation, and evaluates both
maximum and mean aggregation on identical overlapping test-window predictions.

Examples:
    Run on PTB-XL (500 Hz, superdiagnostic labels):
        python examples/ecg/ptbxl/ptbxl_multilabel_ecg_resnet.py \\
            --root /path/to/ptb-xl/1.0.3 \\
            --label-set superdiagnostic

    Run a fast synthetic smoke test:
        python examples/ecg/ptbxl/ptbxl_multilabel_ecg_resnet.py --synthetic --epochs 2
"""

import argparse
import copy
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset

from pyhealth.datasets import (
    PTBXLDataset,
    SampleDataset,
    create_sample_dataset,
    split_by_strat_fold,
)
from pyhealth.models import ECGResNet
from pyhealth.tasks import PTBXLMultilabelClassification


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_channel_first(signal: torch.Tensor, num_leads: int = 12) -> torch.Tensor:
    """Ensure a single recording tensor has shape (C, L), float32, and finite."""
    signal = torch.as_tensor(signal, dtype=torch.float32)
    if signal.ndim != 2:
        raise ValueError(
            f"Expected 2D recording tensor, got shape {tuple(signal.shape)}."
        )
    if signal.shape[0] != num_leads and signal.shape[1] == num_leads:
        signal = signal.transpose(0, 1)
    if signal.shape[0] != num_leads:
        raise ValueError(
            f"Expected {num_leads} leads, got shape {tuple(signal.shape)}."
        )
    if not torch.isfinite(signal).all():
        raise ValueError("ECG recording contains non-finite values.")
    return signal


def _pad_to_length(signal: torch.Tensor, target_len: int) -> torch.Tensor:
    """Right-pad a (C, L) signal with zeros if shorter than target_len."""
    if signal.shape[1] >= target_len:
        return signal
    pad = torch.zeros(signal.shape[0], target_len - signal.shape[1])
    return torch.cat([signal, pad], dim=1)


def _build_synthetic_dataset(
    sampling_rate: int,
    seed: int = 0,
) -> SampleDataset:
    """Create a small synthetic 12-lead dataset across folds 1-10."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    classes = ["CD", "HYP", "MI", "NORM", "STTC"]
    seq_len = 10 * sampling_rate

    samples = []
    # 2 recordings per patient so recording boundaries remain distinct.
    for fold in range(1, 11):
        for p_idx in range(2):
            patient_id = f"syn_f{fold}_p{p_idx}"
            for r_idx in range(2):
                labels = rng.sample(classes, k=rng.choice([1, 2]))
                samples.append(
                    {
                        "patient_id": patient_id,
                        "record_id": f"{patient_id}_r{r_idx}",
                        "strat_fold": fold,
                        "signal": torch.randn(12, seq_len, generator=gen),
                        "labels": labels,
                    }
                )

    return create_sample_dataset(
        samples=samples,
        input_schema={"signal": "tensor"},
        output_schema={"labels": "multilabel"},
        dataset_name="synthetic_ptbxl",
    )


def load_data(
    root: Optional[str],
    sampling_rate: int = 500,
    label_set: str = "superdiagnostic",
    synthetic: bool = False,
) -> Tuple[SampleDataset, Dict[str, Subset], List[str]]:
    """Load PTB-XL (or synthetic data) and preserve folds 1-8 / 9 / 10."""
    if synthetic:
        sample_dataset = _build_synthetic_dataset(sampling_rate)
    else:
        if not root:
            raise ValueError("--root is required unless --synthetic is set.")
        base_dataset = PTBXLDataset(root=root, sampling_rate=sampling_rate)
        # Keep raw signals so normalization is fit on training folds only.
        task = PTBXLMultilabelClassification(
            scp_statements_path=base_dataset.scp_statements_path,
            label_set=label_set,
            standardize=None,
        )
        sample_dataset = base_dataset.set_task(task)

    train_ds, val_ds, test_ds = split_by_strat_fold(
        sample_dataset, check_patient_disjoint=True
    )
    splits = {"train": train_ds, "val": val_ds, "test": test_ds}

    vocab = sample_dataset.output_processors["labels"].label_vocab
    label_order = [label for label, _ in sorted(vocab.items(), key=lambda x: x[1])]
    return sample_dataset, splits, label_order


def fit_normalization(
    train_ds: Dataset,
    num_leads: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-lead mean and std strictly from training recordings."""
    lead_sum = torch.zeros(num_leads, dtype=torch.float64)
    lead_sq_sum = torch.zeros(num_leads, dtype=torch.float64)
    total_steps = 0

    for idx in range(len(train_ds)):
        signal = _to_channel_first(train_ds[idx]["signal"], num_leads)
        signal64 = signal.to(torch.float64)
        lead_sum += signal64.sum(dim=1)
        lead_sq_sum += (signal64**2).sum(dim=1)
        total_steps += signal.shape[1]

    mean = lead_sum / total_steps
    var = (lead_sq_sum / total_steps) - mean**2
    std = torch.sqrt(torch.clamp(var, min=1e-12))
    return mean.float().view(num_leads, 1), std.float().view(num_leads, 1)


class RandomCropECGDataset(Dataset):
    """Draws a fresh random fixed-length crop on every training access."""

    def __init__(
        self,
        split_ds: Dataset,
        mean: torch.Tensor,
        std: torch.Tensor,
        window_len: int,
    ) -> None:
        self.split_ds = split_ds
        self.mean = mean
        self.std = std
        self.window_len = window_len

    def __len__(self) -> int:
        return len(self.split_ds)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.split_ds[idx]
        signal = (_to_channel_first(sample["signal"]) - self.mean) / self.std
        signal = _pad_to_length(signal, self.window_len)
        start = random.randint(0, signal.shape[1] - self.window_len)
        crop = signal[:, start : start + self.window_len]
        labels = torch.as_tensor(sample["labels"], dtype=torch.float32)
        return {"signal": crop, "labels": labels}


def extract_windows(
    signal: torch.Tensor,
    window_len: int,
    stride: int,
) -> torch.Tensor:
    """Slice a (C, L) recording into overlapping (W, C, window_len) windows."""
    signal = _pad_to_length(signal, window_len)
    starts = range(0, signal.shape[1] - window_len + 1, stride)
    return torch.stack([signal[:, s : s + window_len] for s in starts], dim=0)


def prepare_eval_windows(
    split_ds: Dataset,
    mean: torch.Tensor,
    std: torch.Tensor,
    window_len: int,
    stride: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Normalize and slice recordings into [N, W, C, window_len], [N, L], IDs."""
    all_windows: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    record_ids: List[str] = []

    for idx in range(len(split_ds)):
        sample = split_ds[idx]
        signal = (_to_channel_first(sample["signal"]) - mean) / std
        all_windows.append(extract_windows(signal, window_len, stride))
        all_targets.append(
            torch.as_tensor(sample["labels"], dtype=torch.float32)
        )
        record_ids.append(str(sample.get("record_id", idx)))

    return (
        torch.stack(all_windows, dim=0),
        torch.stack(all_targets, dim=0),
        record_ids,
    )


@torch.inference_mode()
def predict_windows(
    model: ECGResNet,
    eval_windows: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Run inference on [N, W, C, L] windows and return [N, W, labels]."""
    model.eval()
    num_records, num_windows, num_leads, win_len = eval_windows.shape
    flat_windows = eval_windows.reshape(-1, num_leads, win_len)

    probs_chunks: List[torch.Tensor] = []
    for start in range(0, flat_windows.shape[0], batch_size):
        batch_x = flat_windows[start : start + batch_size].to(device)
        probs_chunks.append(model(signal=batch_x)["y_prob"].cpu())

    flat_probs = torch.cat(probs_chunks, dim=0)
    return flat_probs.view(num_records, num_windows, -1)


def _macro_roc_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    label_order: Optional[Sequence[str]] = None,
) -> Tuple[float, List[str], int]:
    """Compute macro ROC-AUC and report any undefined classes."""
    num_classes = y_true.shape[1]
    names = (
        list(label_order)
        if label_order is not None
        else [f"class_{col}" for col in range(num_classes)]
    )
    valid_scores: List[float] = []
    excluded_labels: List[str] = []

    for col in range(num_classes):
        if np.unique(y_true[:, col]).size < 2:
            excluded_labels.append(names[col])
            continue
        valid_scores.append(
            float(roc_auc_score(y_true[:, col], y_score[:, col]))
        )

    if not valid_scores:
        raise ValueError(
            "ROC-AUC is undefined for all classes because none contain "
            f"both positive and negative examples: {excluded_labels}."
        )
    return float(np.mean(valid_scores)), excluded_labels, len(valid_scores)


def aggregate_and_score(
    window_probs: torch.Tensor,
    y_true: torch.Tensor,
    label_order: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Aggregate [recordings, windows, labels] probs and score macro ROC-AUC."""
    max_predictions = window_probs.amax(dim=1)
    mean_predictions = window_probs.mean(dim=1)
    y_true_np = y_true.numpy()

    max_auroc, excluded_labels, num_evaluated = _macro_roc_auc(
        y_true_np, max_predictions.numpy(), label_order=label_order
    )
    mean_auroc, _, _ = _macro_roc_auc(
        y_true_np, mean_predictions.numpy(), label_order=label_order
    )

    return {
        "max_macro_auroc": max_auroc,
        "mean_macro_auroc": mean_auroc,
        "evaluated_label_count": num_evaluated,
        "excluded_labels": excluded_labels,
    }


def train_model(
    sample_dataset: SampleDataset,
    train_ds: Dataset,
    val_windows: torch.Tensor,
    val_true: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    architecture: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    window_len: int,
    device: torch.device,
    label_order: Optional[Sequence[str]] = None,
) -> Tuple[ECGResNet, int, Dict[str, object]]:
    """Train one ECGResNet and keep its best val-max-aggregation checkpoint."""
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}.")
    if batch_size < 2:
        raise ValueError(
            f"batch_size must be at least 2 for BatchNorm1d, got {batch_size}."
        )
    if len(train_ds) < 2:
        raise ValueError(
            f"Training split requires at least 2 recordings, got {len(train_ds)}."
        )

    set_seed(seed)
    crop_ds = RandomCropECGDataset(train_ds, mean, std, window_len)
    train_loader = DataLoader(
        crop_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(crop_ds) > batch_size and len(crop_ds) % batch_size == 1,
    )

    model = ECGResNet(dataset=sample_dataset, architecture=architecture).to(
        device
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_epoch = 0
    best_val_max = -1.0
    best_val_mean = float("nan")
    best_state = copy.deepcopy(model.state_dict())
    val_excluded: List[str] = []
    val_evaluated = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                signal=batch["signal"].to(device),
                labels=batch["labels"].to(device),
            )
            out["loss"].backward()
            optimizer.step()
            running_loss += float(out["loss"].item())

        val_probs = predict_windows(model, val_windows, batch_size, device)
        val_scores = aggregate_and_score(
            val_probs, val_true, label_order=label_order
        )
        val_max = float(val_scores["max_macro_auroc"])
        val_mean = float(val_scores["mean_macro_auroc"])
        val_excluded = list(val_scores["excluded_labels"])
        val_evaluated = int(val_scores["evaluated_label_count"])

        if epoch == 1 and val_excluded:
            print(
                f"[{architecture} | seed={seed}] Validation ROC-AUC evaluated "
                f"{val_evaluated}/{val_true.shape[1]} classes; excluded: {val_excluded}"
            )

        avg_loss = running_loss / max(len(train_loader), 1)
        print(
            f"[{architecture} | seed={seed}] Epoch {epoch:02d}/{epochs:02d} "
            f"- loss={avg_loss:.4f} val_max_auroc={val_max:.4f} "
            f"val_mean_auroc={val_mean:.4f}"
        )

        # Fixed selection rule: validation macro ROC-AUC with max aggregation.
        if val_max > best_val_max:
            best_val_max = val_max
            best_val_mean = val_mean
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return (
        model,
        best_epoch,
        {
            "val_max_macro_auroc": best_val_max,
            "val_mean_macro_auroc": best_val_mean,
            "val_evaluated_label_count": val_evaluated,
            "val_excluded_labels": val_excluded,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PTB-XL ECGResNet benchmark and window-aggregation ablation."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Path to PTB-XL v1.0.3 root directory.",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=500,
        choices=[100, 500],
        help="ECG sampling rate in Hz (default: 500).",
    )
    parser.add_argument(
        "--label-set",
        type=str,
        default="superdiagnostic",
        choices=[
            "all",
            "diagnostic",
            "subdiagnostic",
            "superdiagnostic",
            "form",
            "rhythm",
        ],
        help="PTB-XL label subset (default: superdiagnostic).",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=["resnet18", "se_resnet50"],
        help="ECGResNet architectures to evaluate.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Random seeds to run.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window-sec", type=float, default=2.5)
    parser.add_argument("--stride-sec", type=float, default=1.25)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/ptbxl_ecg_resnet",
        help="Directory for checkpoints, JSON summaries, and window probs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on synthetic data for pipeline verification.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {args.epochs}.")
    if args.batch_size < 2:
        raise ValueError(
            f"batch_size must be at least 2 for BatchNorm1d, got {args.batch_size}."
        )

    device = torch.device(args.device)
    window_len = int(round(args.window_sec * args.sampling_rate))
    stride = int(round(args.stride_sec * args.sampling_rate))

    sample_dataset, splits, label_order = load_data(
        root=args.root,
        sampling_rate=args.sampling_rate,
        label_set=args.label_set,
        synthetic=args.synthetic,
    )
    mean, std = fit_normalization(splits["train"])
    val_windows, val_true, _ = prepare_eval_windows(
        splits["val"], mean, std, window_len, stride
    )
    test_windows, test_true, test_record_ids = prepare_eval_windows(
        splits["test"], mean, std, window_len, stride
    )

    os.makedirs(args.output_dir, exist_ok=True)
    settings = {
        "sampling_rate": args.sampling_rate,
        "label_set": "synthetic" if args.synthetic else args.label_set,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "window_len": window_len,
        "stride": stride,
        "selection_metric": "val_max_macro_auroc",
        "is_synthetic": args.synthetic,
    }

    runs: List[Dict[str, object]] = []
    for arch in args.architectures:
        for seed in args.seeds:
            model, best_epoch, val_summary = train_model(
                sample_dataset=sample_dataset,
                train_ds=splits["train"],
                val_windows=val_windows,
                val_true=val_true,
                mean=mean,
                std=std,
                architecture=arch,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                window_len=window_len,
                device=device,
                label_order=label_order,
            )

            ckpt_path = os.path.join(
                args.output_dir, f"{arch}_seed{seed}_best.pt"
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": arch,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "label_order": label_order,
                    "norm_mean": mean,
                    "norm_std": std,
                },
                ckpt_path,
            )

            test_probs = predict_windows(
                model, test_windows, args.batch_size, device
            )
            test_scores = aggregate_and_score(
                test_probs, test_true, label_order=label_order
            )
            if test_scores["excluded_labels"]:
                print(
                    f"[{arch} | seed={seed}] Test ROC-AUC evaluated "
                    f"{test_scores['evaluated_label_count']}/{len(label_order)} "
                    f"classes; excluded: {test_scores['excluded_labels']}"
                )

            probs_path = os.path.join(
                args.output_dir, f"{arch}_seed{seed}_test_windows.pt"
            )
            torch.save(
                {
                    "window_probs": test_probs,
                    "y_true": test_true,
                    "record_ids": test_record_ids,
                    "label_order": label_order,
                    "architecture": arch,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "is_synthetic": args.synthetic,
                },
                probs_path,
            )

            runs.append(
                {
                    "architecture": arch,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "val_max_macro_auroc": val_summary["val_max_macro_auroc"],
                    "val_mean_macro_auroc": val_summary["val_mean_macro_auroc"],
                    "val_evaluated_label_count": val_summary[
                        "val_evaluated_label_count"
                    ],
                    "val_excluded_labels": val_summary["val_excluded_labels"],
                    "test_max_macro_auroc": test_scores["max_macro_auroc"],
                    "test_mean_macro_auroc": test_scores["mean_macro_auroc"],
                    "test_evaluated_label_count": test_scores[
                        "evaluated_label_count"
                    ],
                    "test_excluded_labels": test_scores["excluded_labels"],
                    "checkpoint_path": ckpt_path,
                    "window_probs_path": probs_path,
                }
            )

    summary = {
        "settings": settings,
        "label_order": label_order,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "runs": runs,
    }
    summary_path = os.path.join(args.output_dir, "results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    title = (
        "Test Macro ROC-AUC (synthetic smoke test):"
        if args.synthetic
        else "Test Macro ROC-AUC Comparison:"
    )
    print(f"\n{title}")
    print(f"{'Architecture':<14} {'Seed':<6} {'BestEp':<7} {'Max':<8} {'Mean':<8}")
    for r in runs:
        print(
            f"{r['architecture']:<14} {r['seed']:<6} {r['best_epoch']:<7} "
            f"{r['test_max_macro_auroc']:<8.4f} {r['test_mean_macro_auroc']:<8.4f}"
        )
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()