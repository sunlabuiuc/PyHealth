"""Reusable PyTorch training for models that return one binary logit per example."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn


@dataclass
class BinaryEpoch:
    loss: float
    labels: np.ndarray
    probabilities: np.ndarray


@dataclass
class BinaryTrainingResult:
    best_epoch: int
    best_metrics: dict
    history: list


def save_checkpoint(payload, path):
    """Write to a temporary file first so an interrupted save leaves the previous file usable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def unpack_binary_batch(batch, device, feature_key="features", label_key="label"):
    """Accept a PyHealth dict of lists or a PyTorch (features, labels) batch."""
    features, labels = (batch[feature_key], batch[label_key]) if isinstance(batch, Mapping) else batch

    def float_tensor(values):
        if isinstance(values, (list, tuple)) and values and torch.is_tensor(values[0]):
            values = torch.stack(values)
        elif isinstance(values, (list, tuple)) and values and isinstance(values[0], np.ndarray):
            values = np.stack(values)
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    return float_tensor(features), float_tensor(labels).reshape(-1)


def run_binary_epoch(
    model, loader, *, device, optimizer=None, max_grad_norm=None, feature_key="features", label_key="label",
):
    """Train when an optimizer is provided. During evaluation also return predictions in loader order."""
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss, examples = 0.0, 0
    labels_out, probabilities = [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            features, labels = unpack_binary_batch(batch, device, feature_key, label_key)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features).reshape(-1)
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite binary cross-entropy loss")
            if training:
                loss.backward()
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
            else:
                labels_out.append(labels.cpu())
                probabilities.append(logits.sigmoid().cpu())
            total_loss += loss.detach().item() * labels.numel()
            examples += labels.numel()

    if not examples:
        raise ValueError("The training or validation loader produced no examples")
    return BinaryEpoch(
        total_loss / examples,
        torch.cat(labels_out).numpy() if labels_out else np.empty(0),
        torch.cat(probabilities).numpy() if probabilities else np.empty(0),
    )


def fit_binary_classifier(
    model, train_loader, val_loader, *, optimizer, epochs, device=None, patience=3, max_grad_norm=1.0,
    checkpoint_path=None, validation_metrics=None, monitor="validation_loss", mode="min",
    feature_key="features", label_key="label",
):
    """Fit a logits model, restoring its best validation weights before returning.

    validation_metrics may map a BinaryEpoch to named scalar metrics. Use a loader in a
    fixed order when the callback needs to group probabilities by stay.
    An optimizer factory can construct the optimizer after the model moves to the device.
    """
    if epochs < 1 or (patience is not None and patience < 1) or mode not in {"min", "max"}:
        raise ValueError("Use positive epochs and patience, and a monitor mode of min or max")
    if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be positive and finite, or None")
    device = next(model.parameters()).device if device is None else torch.device(device)
    model.to(device)
    if callable(optimizer):
        optimizer = optimizer(model.parameters())
    model_parameters = {id(parameter) for parameter in model.parameters()}
    if any(id(parameter) not in model_parameters for group in optimizer.param_groups for parameter in group["params"]):
        raise ValueError("Create the optimizer after moving the model, or pass an optimizer factory")
    history, best, stale = [], None, 0
    for epoch in range(1, epochs + 1):
        train = run_binary_epoch(model, train_loader, device=device, optimizer=optimizer,
                                 max_grad_norm=max_grad_norm, feature_key=feature_key, label_key=label_key)
        validation = run_binary_epoch(model, val_loader, device=device, feature_key=feature_key, label_key=label_key)
        metrics = {"train_loss": train.loss, "validation_loss": validation.loss}
        if validation_metrics is not None:
            metrics.update({key: float(value) for key, value in validation_metrics(validation).items()})
        value = float(metrics[monitor])
        if not isfinite(value):
            raise ValueError(f"Validation monitor {monitor!r} is not finite")
        history.append({"epoch": epoch, **metrics})
        signed = value if mode == "max" else -value
        if best is None or signed > best_signed:
            best_signed = signed
            best = {"epoch": epoch, "metrics": metrics,
                    "model_state_dict": {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}}
            if checkpoint_path is not None:
                save_checkpoint(best, checkpoint_path)
            stale = 0
        else:
            stale += 1
            if patience is not None and stale >= patience:
                break

    model.load_state_dict(best["model_state_dict"])
    model.eval()
    return BinaryTrainingResult(best["epoch"], best["metrics"], history)
