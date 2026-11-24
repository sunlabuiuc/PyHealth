"""Train and compare ECG augmentation methods on the public PTB-XL MI task.

Contributor: Yixuan Wang (yixuan41).
Paper: Raghu et al., *Data Augmentation for Electrocardiograms* (CHIL 2022),
https://proceedings.mlr.press/v174/raghu22a.html.

    python examples/ptbxl_mi_taskaug.py --smoke --output /tmp/taskaug-smoke
    python examples/ptbxl_mi_taskaug.py --root /path/to/ptb-xl-1.0.3 \
        --device cpu --seeds 41 42 43 44 45 --output results
    python examples/ptbxl_mi_taskaug.py --root /path/to/ptb-xl-1.0.3 \
        --checkpoints results --device cpu --output cpu-replay

Install PyHealth with the ``ptbxl`` extra. The smoke run uses labeled synthetic
waveforms and is solely an executable check of the training/evaluation path.

Reference run on PTB-XL 1.0.3 with the default settings (800 train, 200
validation, 2,198 test ECGs). Clean test results are mean ± sample standard
deviation over five paired training seeds; AP is average precision.

    Training method      AUROC            AP
    No augmentation      0.776 ± 0.011    0.550 ± 0.023
    Fixed time mask      0.786 ± 0.027    0.574 ± 0.031
    Frozen policy        0.796 ± 0.007    0.580 ± 0.016
    Learned policy       0.804 ± 0.008    0.600 ± 0.019

Zeroing normalized lead II reduced the learned policy's mean AUROC by 0.015.
Zeroing V1 reduced it by 0.009. For seed 45 the learned checkpoint selected
by validation preceded the first policy update and matched the frozen model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from pyhealth.models.taskaug import TaskAug

try:
    from ptbxl_taskaug_data import LEAD_NAMES, ECGSplit, PTBXLMISplits, load_ptbxl_mi
except ModuleNotFoundError:
    from examples.ptbxl_taskaug_data import (
        LEAD_NAMES,
        ECGSplit,
        PTBXLMISplits,
        load_ptbxl_mi,
    )


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def synthetic(seed):
    """Small, disjoint fixture with both labels and unique record/patient IDs."""
    generator = torch.Generator().manual_seed(seed)
    splits = []
    for index, size in enumerate((32, 16, 24)):
        labels = (torch.arange(size) % 2).float()
        signals = torch.randn(size, 12, 128, generator=generator)
        signals[:, 0, :20] += labels[:, None]
        ids = torch.arange(index * 100, index * 100 + size)
        splits.append(ECGSplit(signals, labels, ids, ids.clone()))
    return PTBXLMISplits(
        *splits,
        torch.zeros(12),
        torch.ones(12),
        LEAD_NAMES,
        {"dataset": "synthetic smoke fixture", "seed": seed},
    )


@torch.inference_mode()
def predict_logits(model, signals, batch_size, missing_lead=None):
    model.eval()
    batches = []
    for x in signals.split(batch_size):
        if missing_lead is not None:
            x = x.clone()
            x[:, missing_lead] = 0
        batches.append(model(waveform=x)["logit"].reshape(-1).cpu())
    return torch.cat(batches)


def train_one(data, mode, fraction, seed, args, path):
    """Fit and select a checkpoint using the clean validation loss only."""
    path.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_order = torch.Generator().manual_seed(seed + 1000)
    policy_order = torch.Generator().manual_seed(seed + 2000)
    model = TaskAug(width=args.width, augmentation=mode, mask_fraction=fraction).to(
        args.device
    )
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.lr)
    policy_optimizer = torch.optim.RMSprop(model.policy.parameters(), lr=args.policy_lr)
    train, val = data.train, data.val
    best_loss = math.inf
    best_epoch = 0
    history = []
    step = policy_steps = 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=args.device)
        for indices in torch.randperm(len(train.labels), generator=train_order).split(
            args.batch_size
        ):
            x, y = train.signals[indices], train.labels[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = model(waveform=x, label=y)["loss"]
            loss.backward()
            optimizer.step()
            step += 1
            loss_sum += loss.detach() * len(indices)
            if (
                mode == "learned"
                and epoch > args.warmup
                and step % args.policy_every == 0
            ):
                inner = torch.randperm(len(train.labels), generator=policy_order)[
                    : args.policy_batch
                ]
                outer = torch.randperm(len(val.labels), generator=policy_order)[
                    : args.policy_batch
                ]
                model.policy_step(
                    train.signals[inner],
                    train.labels[inner],
                    val.signals[outer],
                    val.labels[outer],
                    optimizer=policy_optimizer,
                    inner_lr=args.lr,
                )
                policy_steps += 1
        val_logits = predict_logits(model, val.signals, args.batch_size)
        val_loss = F.binary_cross_entropy_with_logits(val_logits, val.labels).item()
        train_loss = loss_sum.item() / len(train.labels)
        if not math.isfinite(val_loss) or not math.isfinite(train_loss):
            raise RuntimeError(f"Nonfinite loss in {path}, epoch {epoch}")
        history.append(
            {
                "epoch": epoch,
                "classifier_steps": step,
                "policy_steps": policy_steps,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "wall_seconds": time.perf_counter() - start,
            }
        )
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            # Save CPU tensors so the checkpoint can also be loaded on a laptop.
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(state, path / "best.pt")
        elif epoch - best_epoch >= args.patience:
            break
    summary = {
        "mode": mode,
        "mask_fraction": fraction if mode == "mask" else None,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_loss": best_loss,
        "epochs": len(history),
        "classifier_steps": step,
        "policy_steps": policy_steps,
        "classifier_parameters": sum(p.numel() for p in model.classifier.parameters()),
        "training_seconds": time.perf_counter() - start,
    }
    write_json(path / "history.json", history)
    write_json(path / "training.json", summary)
    print(
        f"seed={seed} {path.name} trained {len(history)} epochs, best={best_epoch}, "
        f"validation BCE={best_loss:.4f}, {summary['training_seconds']:.1f}s",
        flush=True,
    )
    return summary


def evaluate(data, args, selected, seed_dir):
    """Evaluate the preselected checkpoints on identical clean and masked ECGs."""
    for mode, (path, summary) in selected.items():
        destination = seed_dir / path.name
        destination.mkdir(parents=True, exist_ok=True)
        fraction = summary["mask_fraction"] if mode == "mask" else 0.1
        model = TaskAug(width=args.width, augmentation=mode, mask_fraction=fraction).to(
            args.device
        )
        model.load_state_dict(
            torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        )
        results, predictions = {}, {}
        for condition, index in (
            ("clean", None),
            ("missing_II", data.lead_names.index("II")),
            ("missing_V1", data.lead_names.index("V1")),
        ):
            logits = predict_logits(model, data.test.signals, args.batch_size, index)
            scores = logits.sigmoid().numpy()
            predictions[condition] = scores
            results[condition] = {
                "auroc": float(roc_auc_score(data.test.labels, scores)),
                "auprc": float(average_precision_score(data.test.labels, scores)),
            }
        with (destination / "predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ecg_id", "patient_id", "label", *predictions])
            writer.writerows(
                zip(
                    data.test.ecg_ids.tolist(),
                    data.test.patient_ids.tolist(),
                    data.test.labels.int().tolist(),
                    *predictions.values(),
                )
            )
        if mode in ("learned", "frozen"):
            write_json(
                destination / "policy.json",
                {
                    "operations": list(model.policy.operations),
                    "probabilities": model.policy.logits.detach()
                    .softmax(-1)
                    .cpu()
                    .tolist(),
                    "magnitudes": model.policy.magnitudes.detach()
                    .sigmoid()
                    .cpu()
                    .tolist(),
                },
            )
        write_json(destination / "test_metrics.json", results)
        clean = results["clean"]
        print(
            f"{destination.parent.name} {mode}: clean test AUROC={clean['auroc']:.4f}, "
            f"average precision={clean['auprc']:.4f}",
            flush=True,
        )
    write_json(
        seed_dir / "selected.json",
        {mode: path.name for mode, (path, _) in selected.items()},
    )


def replay(args):
    """Run inference from the fitted checkpoints using the saved normalization."""
    source, output = Path(args.checkpoints).resolve(), Path(args.output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Choose a replay output distinct from the checkpoint tree")
    config = json.loads((source / "config.json").read_text())
    if config["smoke"] != args.smoke:
        raise ValueError("Use the same data source as the fitted checkpoints")
    args.width = config["width"]
    seeds = args.seeds or config["seeds"]
    for seed in seeds:
        fitted = source / f"seed{seed}"
        manifest = json.loads((fitted / "manifest.json").read_text())
        if args.smoke:
            data = synthetic(seed)
        else:
            data = load_ptbxl_mi(
                args.root, seed=seed, cache_dir=args.cache_dir, normalize=False
            )
            if manifest["splits"] != data.metadata["splits"]:
                raise ValueError(
                    f"ECG/patient identifiers or class counts differ for seed {seed}"
                )
            mean = torch.tensor(manifest["training_mean_mv"])[:, None]
            std = torch.tensor(manifest["training_std_mv"])[:, None]
            data.test.signals.sub_(mean).div_(std)
        choices = json.loads((fitted / "selected.json").read_text())
        selected = {}
        for mode, dirname in choices.items():
            path = fitted / dirname
            selected[mode] = (path, json.loads((path / "training.json").read_text()))
        evaluate(data, args, selected, output / f"seed{seed}")
        print(f"Replayed all selected checkpoints for seed {seed}", flush=True)


def run(args):
    torch.set_num_threads(args.threads)
    if args.checkpoints:
        replay(args)
        return
    args.seeds = args.seeds or [41, 42, 43, 44, 45]
    if args.smoke:
        args.seeds, args.width, args.epochs = [41], 2, 2
        args.batch_size, args.policy_batch, args.warmup = 8, 4, 0
        args.mask_fractions = [0.1]
    if args.epochs <= args.warmup or args.epochs < 1 or args.patience < 1:
        raise ValueError("The budget must allow at least one post-warmup epoch")
    if (
        min(
            args.width,
            args.batch_size,
            args.policy_batch,
            args.policy_every,
            args.threads,
        )
        <= 0
    ):
        raise ValueError(
            "Widths, batch sizes, update frequency and threads must be positive"
        )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(
        {k: v for k, v in vars(args).items() if k != "checkpoints"},
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        device_platform=platform.platform(),
        classifier_optimizer="Adam",
        policy_optimizer="RMSprop",
        selection="minimum clean validation BCE",
        auprc_definition="average precision",
        corrupted_leads=["II", "V1"],
    )
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(
            "Output already contains a different configuration. Choose a fresh path."
        )
    write_json(config_path, config)
    for seed in args.seeds:
        seed_dir = output / f"seed{seed}"
        seed_dir.mkdir(exist_ok=True)
        data = (
            synthetic(seed)
            if args.smoke
            else load_ptbxl_mi(args.root, seed=seed, cache_dir=args.cache_dir)
        )
        write_json(seed_dir / "manifest.json", data.metadata)
        selected = {}
        # All model and mask-strength selections finish before any test prediction.
        for mode in ("none", "mask", "frozen", "learned"):
            candidates = []
            for fraction in args.mask_fractions if mode == "mask" else [0.1]:
                name = f"mask_{fraction:g}" if mode == "mask" else mode
                path = seed_dir / name
                if (path / "training.json").is_file() and (path / "best.pt").is_file():
                    summary = json.loads((path / "training.json").read_text())
                else:
                    summary = train_one(data, mode, fraction, seed, args, path)
                candidates.append((path, summary))
            selected[mode] = min(candidates, key=lambda pair: pair[1]["val_loss"])
        evaluate(data, args, selected, seed_dir)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", help="PTB-XL v1.0.3 directory")
    source.add_argument(
        "--smoke", action="store_true", help="exercise the example on a small fixture"
    )
    p.add_argument("--output", required=True)
    p.add_argument(
        "--checkpoints",
        help="fitted results to replay into a separate output directory",
    )
    p.add_argument("--cache-dir", help="optional directory for decoded waveform cache")
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="training defaults to 41–45; replay defaults to all fitted seeds",
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--policy-batch", type=int, default=32)
    p.add_argument("--policy-every", type=int, default=1)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--mask-fractions", nargs="+", type=float, default=[0.1, 0.2, 0.5])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--policy-lr", type=float, default=1e-2)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
