"""Training utilities for the DuETT reproduction example.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from pyhealth.models import DuETT


def _json(path: Path, value: dict | list) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _save_checkpoint(path: Path, payload: dict) -> None:
    """Publish complete checkpoints without replacing a valid file mid-write."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _rng_state(generator: torch.Generator, loaders: dict) -> dict:
    numpy_state = np.random.get_state()
    loader_states = {}
    for name, loader in loaders.items():
        state = {}
        if hasattr(loader, "epoch"):
            state["epoch"] = loader.epoch
        if loader.generator is not None:
            state["generator"] = loader.generator.get_state()
        loader_states[name] = state
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all()
        if generator.device.type == "cuda"
        else [],
        "mask": generator.get_state(),
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "loaders": loader_states,
    }


def _restore_rng(state: dict, generator: torch.Generator, loaders: dict) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if generator.device.type == "cuda":
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    generator.set_state(state["mask"].cpu())
    random.setstate(state["python"])
    raw = state["numpy"]
    np.random.set_state((raw[0], np.asarray(raw[1], dtype=np.uint32), *raw[2:]))
    for name, saved in state["loaders"].items():
        if "epoch" in saved:
            loaders[name].epoch = saved["epoch"]
        if "generator" in saved:
            loaders[name].generator.set_state(saved["generator"].cpu())


def _rank_checkpoints(records: list[dict], keep: int, pretrain: bool) -> list[dict]:
    """Ties prefer earlier epochs; test scores never enter the ranking."""
    return sorted(
        records,
        key=lambda row: (
            row["score"] if pretrain else -row["score"],
            row["epoch"],
        ),
    )[:keep]


def _average_checkpoints(paths: list[Path]) -> dict[str, torch.Tensor]:
    """Average floating parameters/BN stats; keep counters from latest epoch."""
    if not paths:
        raise ValueError("No checkpoints to average")
    payloads = [
        torch.load(path, map_location="cpu", weights_only=True) for path in paths
    ]
    states = [payload["model_state"] for payload in payloads]
    latest = max(payloads, key=lambda payload: payload["epoch"])["model_state"]
    if any(state.keys() != states[0].keys() for state in states):
        raise ValueError("Checkpoint state keys do not match")
    averaged = {}
    for key, first in states[0].items():
        if any(
            state[key].shape != first.shape or state[key].dtype != first.dtype
            for state in states
        ):
            raise ValueError(f"Checkpoint shape/dtype mismatch: {key}")
        if torch.is_floating_point(first):
            total = torch.zeros_like(first, dtype=torch.float64)
            for state in states:
                total.add_(state[key].double())
            averaged[key] = (total / len(states)).to(first.dtype)
        else:
            averaged[key] = latest[key].clone()
    return averaged


def _lr_scale(step: int, warmup_steps: int) -> float:
    """Reference batch-start schedule: the first optimizer update uses LR zero."""
    if not warmup_steps:
        return 1.0
    if step < warmup_steps:
        return step / warmup_steps
    return math.sqrt(warmup_steps / step)


def _stage_warmup(
    args: argparse.Namespace, stage: str, updates: int
) -> tuple[int, str]:
    """Resolve a stage override, common override, or a budget-scaled default."""
    stage_value = getattr(args, f"{stage}_warmup_steps")
    if stage_value is not None:
        return stage_value, "stage_override"
    if args.warmup_steps is not None:
        return args.warmup_steps, "common_override"
    # A single-update smoke run needs a nonzero LR to exercise optimization.
    return min(updates - 1, math.ceil(0.1 * updates)), "auto_10_percent"


@torch.no_grad()
def _evaluate(
    model: DuETT,
    loader: DataLoader,
    seed: int,
    predictions_path: Path | None = None,
) -> dict:
    model.eval()
    # Reset each validation pass: same corruption task for checkpoint selection.
    generator = torch.Generator(device=model.device).manual_seed(seed)
    total, n = {}, 0
    labels, probabilities, patient_ids = [], [], []
    for batch in loader:
        output = model(**batch, generator=generator)
        size = len(batch["mortality"])
        for key, value in output.items():
            if key == "loss" or key.endswith("_loss"):
                total[key] = total.get(key, 0.0) + float(value) * size
        n += size
        if not model.pretrain:
            patient_ids.extend(batch["patient_id"])
            labels.extend(output["y_true"].flatten().cpu().tolist())
            probabilities.extend(output["y_prob"].flatten().cpu().tolist())
    result = {key: value / n for key, value in total.items()}
    if not model.pretrain:
        result.update(
            pr_auc=float(average_precision_score(labels, probabilities)),
            roc_auc=float(roc_auc_score(labels, probabilities)),
        )
    if predictions_path is not None and not model.pretrain:
        np.savez_compressed(
            predictions_path,
            patient_ids=np.asarray(patient_ids, dtype=str),
            y_true=np.asarray(labels, dtype=np.int64),
            y_prob=np.asarray(probabilities, dtype=np.float64),
        )
    return result


def _train(
    model: DuETT,
    loaders: dict,
    epochs: int,
    args: argparse.Namespace,
    preprocessing: dict,
    stage: str,
) -> tuple[dict, Path]:
    """Train/resume a stage, rank by validation, and select its final weights."""
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    learning_rate, weight_decay = (3e-4, 0.1) if model.pretrain else (1e-4, 1e-5)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = len(loaders["train"])
    planned_updates = epochs * steps_per_epoch
    warmup_steps, warmup_policy = _stage_warmup(args, stage, planned_updates)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_scale(step, warmup_steps),
    )
    keep = 1 if model.pretrain else args.top_k
    training_config = {
        "batch_size": args.batch_size,
        "steps_per_epoch": steps_per_epoch,
        "epochs": epochs,
        "planned_optimizer_updates": planned_updates,
        "warmup_steps": warmup_steps,
        "warmup_policy": warmup_policy,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "lr_schedule": "linear_warmup_inverse_sqrt" if warmup_steps else "constant",
        "seed": args.seed,
        "top_k": keep,
        "gradient_clip_norm": 1.0,
        "device": str(model.device),
        "cuda_device": torch.cuda.get_device_name(model.device)
        if model.device.type == "cuda"
        else None,
        "data_fingerprints": getattr(args, "data_fingerprints", {}),
        "source_fingerprints": getattr(args, "source_fingerprints", {}),
        "data_order": "seeded shuffle; each stage starts at epoch 1",
    }
    generator = torch.Generator(device=model.device).manual_seed(args.seed)
    last_path, best_path = (
        args.output_dir / f"{stage}_{kind}.pt" for kind in ("last", "best")
    )
    history, ranked = [], []
    start_epoch, optimizer_updates, elapsed_before = 0, 0, 0.0
    if last_path.is_file():
        if not args.resume:
            raise ValueError(
                f"{last_path} exists; use --resume or a new output directory"
            )
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if (
            saved.get("loop_version") != 2
            or saved.get("architecture_version") != model.architecture_version
            or saved.get("model_config") != model.config
            or saved.get("training_config") != training_config
            or saved.get("preprocessing") != preprocessing
            or saved.get("torch_version") != str(torch.__version__)
        ):
            raise ValueError(
                "Resume configuration/data/version mismatch; use a new output directory"
            )
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        start_epoch, optimizer_updates = saved["epoch"], saved["optimizer_updates"]
        history, ranked = saved["history"], saved["top_checkpoints"]
        elapsed_before = saved["elapsed_seconds"]
        for record in ranked:
            expected = f"{stage}_epoch{record['epoch']:04}.pt"
            if (
                record["filename"] != expected
                or not (args.output_dir / expected).is_file()
            ):
                raise ValueError(
                    f"Missing or invalid retained checkpoint: {record['filename']}"
                )
        _restore_rng(saved["rng_state"], generator, loaders)
        print(
            f"Resuming {stage} at epoch {start_epoch + 1}; "
            f"{optimizer_updates} updates saved",
            flush=True,
        )
    else:
        # A fresh fine-tuning stage must not inherit the SSL loader's epoch count.
        if hasattr(loaders["train"], "epoch"):
            loaders["train"].epoch = 1
    for epoch in range(start_epoch, epochs):
        model.train()
        total, n = {}, 0
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        epoch_started = time.perf_counter()
        first_learning_rate = optimizer.param_groups[0]["lr"]
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch, generator=generator)
            if not torch.isfinite(output["loss"]):
                raise FloatingPointError(f"Nonfinite {stage} training loss")
            output["loss"].backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            last_learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer_updates += 1
            size = len(batch["mortality"])
            for key, value in output.items():
                if key == "loss" or key.endswith("_loss"):
                    total[key] = total.get(key, 0.0) + float(value.detach()) * size
            n += size
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        training_seconds = time.perf_counter() - epoch_started
        validation_started = time.perf_counter()
        validation = _evaluate(model, loaders["val"], args.seed + 17)
        validation_seconds = time.perf_counter() - validation_started
        if not all(math.isfinite(value) for value in validation.values()):
            raise FloatingPointError(f"Nonfinite {stage} validation metrics")
        row = {
            "epoch": epoch + 1,
            "optimizer_updates": optimizer_updates,
            "training_seconds": training_seconds,
            "validation_seconds": validation_seconds,
            "learning_rate_first": first_learning_rate,
            "learning_rate_last": last_learning_rate,
            "train": {key: value / n for key, value in total.items()},
            "validation": validation,
        }
        history.append(row)
        print(json.dumps({"stage": stage, **row}), flush=True)
        candidate = {
            "epoch": epoch + 1,
            "score": validation["loss"] if model.pretrain else validation["pr_auc"],
            "filename": f"{stage}_epoch{epoch + 1:04}.pt",
        }
        previous = ranked
        ranked = _rank_checkpoints([*ranked, candidate], keep, model.pretrain)
        payload = {
            "loop_version": 2,
            "torch_version": str(torch.__version__),
            "stage": stage,
            "epoch": epoch + 1,
            "optimizer_updates": optimizer_updates,
            "model_state": model.state_dict(),
            "model_config": model.config,
            "architecture_version": model.architecture_version,
            "training_config": training_config,
            "preprocessing": preprocessing,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": _rng_state(generator, loaders),
            "validation": validation,
            "history": history,
            "top_checkpoints": ranked,
            "elapsed_seconds": elapsed_before + time.perf_counter() - started,
        }
        if candidate in ranked:
            _save_checkpoint(args.output_dir / candidate["filename"], payload)
        _json(args.output_dir / f"{stage}_history.json", history)
        payload["elapsed_seconds"] = elapsed_before + time.perf_counter() - started
        _save_checkpoint(last_path, payload)
        # Delete evicted files only after the new recovery checkpoint is durable.
        # A crash before that point can still resume from the previous ranking.
        for record in previous:
            if record not in ranked:
                (args.output_dir / record["filename"]).unlink(missing_ok=True)
    if not ranked:
        raise ValueError("No completed epoch is available for checkpoint selection")
    best = torch.load(
        args.output_dir / ranked[0]["filename"], map_location="cpu", weights_only=True
    )
    _save_checkpoint(best_path, best)
    selected_path = best_path
    if model.pretrain:
        model.load_state_dict(best["model_state"], strict=True)
        validation = best["validation"]
        selection = "minimum_ssl_validation_loss"
    else:
        averaged = _average_checkpoints(
            [args.output_dir / row["filename"] for row in ranked]
        )
        model.load_state_dict(averaged, strict=True)
        selected_path = args.output_dir / "finetune_averaged.pt"
        validation = _evaluate(model, loaders["val"], args.seed + 17)
        selection = "uniform_weight_average_of_top_validation_pr_auc"
        _save_checkpoint(
            selected_path,
            {
                "loop_version": 2,
                "model_state": averaged,
                "model_config": model.config,
                "architecture_version": model.architecture_version,
                "preprocessing": preprocessing,
                "training_config": training_config,
                "selected_checkpoints": ranked,
                "selection": selection,
                "validation": validation,
                "inference_only": True,
            },
        )
    result = {
        "best_epoch": best["epoch"],
        "best_validation": best["validation"],
        "validation": validation,
        "selection": selection,
        "selected_checkpoints": ranked,
        "selected_epochs": [row["epoch"] for row in ranked],
        "training_config": training_config,
        "completed_optimizer_updates": optimizer_updates,
        "best_checkpoint_optimizer_updates": best["optimizer_updates"],
        "training_seconds": sum(row["training_seconds"] for row in history),
        "validation_seconds": sum(row["validation_seconds"] for row in history),
        "elapsed_seconds": elapsed_before + time.perf_counter() - started,
    }
    _json(args.output_dir / f"{stage}_summary.json", result)
    return result, selected_path
