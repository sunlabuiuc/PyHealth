"""Task-dependent ECG augmentation for binary classification (Raghu et al., 2022).

Author: Yixuan Wang (yixuan41).
Paper: Data Augmentation for Electrocardiograms, Raghu et al. (CHIL 2022).
Paper link: https://proceedings.mlr.press/v174/raghu22a.html
This module independently implements the published augmentation method.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.protoecgnet import ResNet1dBackbone


def _time_mask(x: Tensor, fraction: float) -> Tensor:
    """Zero a random contiguous interval across all leads of each recording."""
    length = x.size(-1)
    width = round(length * fraction)
    starts = torch.randint(length - width + 1, (x.size(0), 1, 1), device=x.device)
    time = torch.arange(length, device=x.device)
    return x * ((time < starts) | (time >= starts + width))


def _interpolate(x: Tensor, positions: Tensor) -> Tensor:
    """Sample each lead at shared fractional times, clamping at the ends."""
    positions = positions.clamp(0, x.size(-1) - 1)
    left = positions.floor().long()
    right = (left + 1).clamp(max=x.size(-1) - 1)
    left_values = x.gather(-1, left.expand_as(x))
    right_values = x.gather(-1, right.expand_as(x))
    return left_values + (positions - left) * (right_values - left_values)


class _ECGPolicy(nn.Module):
    """Two independent categorical stages with binary-class-specific magnitudes."""

    operations = ("warp", "wander", "noise", "mask", "shift", "scale", "identity")

    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2, len(self.operations)))
        # Only the five continuous transforms have trainable magnitudes.
        self.magnitudes = nn.Parameter(torch.zeros(2, 5, 2))

    def _transform(self, x: Tensor, op: int, magnitudes: Tensor, y: Tensor) -> Tensor:
        if op == 6:
            return x
        if op == 3:
            return _time_mask(x, 0.10)
        magnitude_index = op if op < 3 else op - 1
        strength = magnitudes[magnitude_index, y].sigmoid().view(-1, 1, 1)
        shape = (x.size(0), 1, 1)
        if op == 0:
            # Positive local speeds produce a monotone, endpoint-preserving warp.
            speeds = x.new_empty((x.size(0), 1, 8)).uniform_(-1, 1)
            speeds = F.interpolate(
                (strength * speeds).exp(),
                size=x.size(-1) - 1,
                mode="linear",
                align_corners=True,
            )
            curve = F.pad(speeds.cumsum(-1), (1, 0))
            return _interpolate(x, curve / curve[..., -1:] * (x.size(-1) - 1))
        if op == 1:
            cycles = x.new_empty(shape).uniform_(1.0, 3.0)
            phase = x.new_empty(shape).uniform_(0, 2 * math.pi)
            t = torch.linspace(0, 1, x.size(-1), device=x.device, dtype=x.dtype)
            return x + 0.25 * strength * (2 * math.pi * cycles * t + phase).sin()
        if op == 2:
            amplitude = x.std(-1, correction=0, keepdim=True).detach()
            return x + 0.25 * strength * amplitude * torch.randn_like(x)
        if op == 4:
            shift = x.new_empty(shape).uniform_(-0.1, 0.1) * strength * x.size(-1)
            return _interpolate(x, torch.arange(x.size(-1), device=x.device) + shift)
        scale = x.new_empty(shape).uniform_(-0.5, 0.5)
        return x * (1.0 + strength * scale)

    def forward(self, x: Tensor, labels: Tensor) -> Tensor:
        """Apply one randomly selected transform in each of two successive stages."""
        y = labels.reshape(-1).long()
        for logits, magnitudes in zip(self.logits, self.magnitudes):
            relaxed = F.gumbel_softmax(logits, tau=0.1, dim=0)
            index = int(relaxed.argmax())
            # Hard choice in the forward pass, reparameterized selection gradient.
            weight = relaxed[index] / relaxed[index].detach()
            x = weight * self._transform(x, index, magnitudes, y)
        return x


class TaskAug(BaseModel):
    """Binary ECG classifier with a validation-learned augmentation policy.

    Args:
        dataset: PyHealth sample dataset with one waveform and one binary
            output. For preprocessed waveform tensors, omit it and use the
            field names ``waveform`` and ``label``.
        num_leads: Number of input ECG leads, in the same order in every batch.
        width: Number of channels in the first residual stage. Later stages
            use 2, 4 and 8 times this width.
        augmentation: Training condition: ``none``, ``mask``, ``frozen``
            (sample from the initial policy), or ``learned`` (call
            :meth:`policy_step` with separate training and validation batches).
        mask_fraction: Fraction of the trace erased in the fixed-mask baseline.

    Examples:
        >>> model = TaskAug(num_leads=12, width=4).eval()
        >>> model(waveform=torch.zeros(2, 12, 128))["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset | None = None,
        *,
        num_leads: int = 12,
        width: int = 16,
        augmentation: str = "learned",
        mask_fraction: float = 0.1,
    ) -> None:
        super().__init__(dataset)
        if num_leads < 1 or width < 1:
            raise ValueError("num_leads and width must be positive")
        if augmentation not in {"none", "mask", "frozen", "learned"}:
            raise ValueError(f"Unknown augmentation condition: {augmentation}")
        if not 0 <= mask_fraction <= 1:
            raise ValueError("mask_fraction must be between 0 and 1")
        if dataset is None:
            self.feature_keys, self.label_keys = ["waveform"], ["label"]
        elif (
            len(self.feature_keys) != 1
            or len(self.label_keys) != 1
            or (self.mode != "binary")
        ):
            raise ValueError("TaskAug needs one waveform input and one binary label")
        self.num_leads = num_leads
        self.augmentation = augmentation
        self.mask_fraction = mask_fraction
        backbone = ResNet1dBackbone(in_channels=num_leads, base_width=width)
        self.classifier = nn.Sequential(
            backbone, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(width * 8, 1)
        )
        self.policy = _ECGPolicy()
        self.policy.requires_grad_(augmentation == "learned")

    def _waveform(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.size(1) != self.num_leads or x.size(-1) < 2:
            raise ValueError(f"Expected (batch, {self.num_leads}, time >= 2)")
        return x.to(self.device, dtype=self.classifier[-1].weight.dtype)

    def _labels(self, y: Tensor, size: int) -> Tensor:
        if y.shape not in {(size,), (size, 1)} or not ((y == 0) | (y == 1)).all():
            raise ValueError("Expected one binary label (0 or 1) per waveform")
        return y.to(self.device, dtype=self.classifier[-1].weight.dtype).reshape(-1, 1)

    def _loss(self, logits: Tensor, y: Tensor) -> Tensor:
        if self.dataset is not None:
            return self.label_processor.loss(logits, y)
        return F.binary_cross_entropy_with_logits(logits, y)

    def forward(self, **kwargs: Tensor) -> dict[str, Tensor]:
        """Classify waveforms, optionally computing binary cross-entropy.

        Args:
            **kwargs: Dataset-named fields or ``waveform`` of shape
                (batch, leads, time) and optional ``label`` of shape (batch,)
                or (batch, 1). Augmentation requires both training mode and
                labels. Call ``eval()`` to use stored normalization statistics.

        Returns:
            Logits and probabilities (batch, 1), plus loss and targets if labeled.
        """
        x = self._waveform(kwargs[self.feature_keys[0]])
        label = kwargs.get(self.label_keys[0])
        y = self._labels(label, x.size(0)) if label is not None else None
        if self.training and y is not None:
            if self.augmentation == "mask":
                x = _time_mask(x, self.mask_fraction)
            elif self.augmentation in {"frozen", "learned"}:
                # Classifier updates never optimize the training-loss policy.
                with torch.no_grad():
                    x = self.policy(x, y)
        logits = self.classifier(x)
        result = {"logit": logits, "y_prob": logits.sigmoid()}
        if y is not None:
            result.update(loss=self._loss(logits, y), y_true=y)
        return result

    def policy_step(
        self,
        train_x: Tensor,
        train_y: Tensor,
        val_x: Tensor,
        val_y: Tensor,
        *,
        optimizer: torch.optim.Optimizer,
        inner_lr: float = 1e-3,
        neumann_terms: int = 1,
    ) -> Tensor:
        """Update only the policy using a truncated implicit hypergradient.

        Args:
            train_x: Training waveform minibatch, (batch, leads, time).
            train_y: Binary training labels.
            val_x: Unaugmented validation waveform minibatch from held-out patients.
            val_y: Binary validation labels.
            optimizer: Optimizer containing only ``model.policy.parameters()``.
            inner_lr: Step size in the inverse-Hessian approximation.
            neumann_terms: Number of correction terms after the initial
                identity term. One matches the authors' default.

        Returns:
            Detached scalar validation loss before the policy update.
        """
        if self.augmentation != "learned" or not self.training:
            raise ValueError("policy_step requires the learned condition in train mode")
        if inner_lr <= 0 or neumann_terms < 0:
            raise ValueError("inner_lr must be positive and neumann_terms nonnegative")
        policy_params = tuple(self.policy.parameters())
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if optimized != {id(p) for p in policy_params}:
            raise ValueError("Use a separate optimizer over model.policy.parameters()")
        train_x, val_x = self._waveform(train_x), self._waveform(val_x)
        train_y = self._labels(train_y, train_x.size(0))
        val_y = self._labels(val_y, val_x.size(0))
        weights = tuple(self.classifier.parameters())
        # Use private batch-norm buffers during the inner training calculation.
        buffers = {k: v.clone() for k, v in self.classifier.named_buffers()}
        augmented = self.policy(train_x, train_y)
        train_logits = torch.func.functional_call(
            self.classifier, buffers, (augmented,)
        )
        train_grad = torch.autograd.grad(
            self._loss(train_logits, train_y),
            weights,
            create_graph=True,
        )
        # Clean validation sees inference-time statistics and leaves buffers intact.
        self.classifier.eval()
        try:
            val_loss = self._loss(self.classifier(val_x), val_y)
            vector = torch.autograd.grad(val_loss, weights)
        finally:
            self.classifier.train()
        # Inverse-Hessian-vector approximation: eta * sum_i (I - eta H)^i v.
        total = vector
        for _ in range(neumann_terms):
            hessian_vector = torch.autograd.grad(
                train_grad,
                weights,
                grad_outputs=vector,
                retain_graph=True,
            )
            vector = tuple(v - inner_lr * h for v, h in zip(vector, hessian_vector))
            total = tuple(s + v for s, v in zip(total, vector))
        hypergrad = torch.autograd.grad(
            train_grad,
            policy_params,
            grad_outputs=total,
            allow_unused=True,
        )
        optimizer.zero_grad(set_to_none=True)
        for parameter, grad in zip(policy_params, hypergrad):
            if grad is not None:
                parameter.grad = -inner_lr * grad
        optimizer.step()
        return val_loss.detach()
