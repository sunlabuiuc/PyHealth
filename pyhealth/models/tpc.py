# Portions of MyBatchNorm1d and TPCLayer mirror the structure of the official TPC implementation
# (https://github.com/EmmaRocheteau/TPC-LoS-prediction), used under the MIT License.
#
# Copyright (c) 2020 Emma Rocheteau
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Temporal Pointwise Convolution (TPC) model for ICU length-of-stay prediction.

Paper:
    Rocheteau, E., Liò, P., & Hyland, S. (2021). Temporal Pointwise
    Convolutional Networks for Length of Stay Prediction in the Intensive Care
    Unit. ACM CHIL 2021. https://doi.org/10.1145/3450439.3451860
    (arXiv:2007.09483)

Original code: https://github.com/EmmaRocheteau/TPC-LoS-prediction
"""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.processors import TensorProcessor

# Prediction bounds from the paper (Appendix A): 30 minutes to 100 days.
MIN_LOS_DAYS = 1.0 / 48.0
MAX_LOS_DAYS = 100.0
TensorInput = torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]


class MyBatchNorm1d(nn.BatchNorm1d):
    """Batch normalization using current batch statistics at evaluation time.

    Mirrors ``MyBatchNorm1d`` from the official TPC implementation
    (``models/tpc_model.py`` in ``EmmaRocheteau/TPC-LoS-prediction``). Unlike
    ``nn.BatchNorm1d``, which switches to accumulated running statistics in
    ``eval()`` mode, ``MyBatchNorm1d`` continues to normalize using the current
    mini-batch statistics whenever ``batch * time > 1`` while freezing running
    statistic updates during evaluation.

    Note:
        For 3D ``(B, C, T)`` sequences, normalizing across both batch and time
        dimensions in ``eval()`` mode means predictions at hour ``t`` depend
        on inputs at later hours ``t' > t`` (breaking strict evaluation-mode
        causality), as well as batch composition and right-padding. When
        ``batch * time == 1``, it falls back to running statistics, so
        ``track_running_stats=False`` raises ``ValueError`` for single-element
        inputs. Use ``batchnorm="default"`` or ``batchnorm="none"`` when strict
        causality and batch-independent inference are required.

    Args:
        num_features: Number of feature channels ``C``.
        eps: Value added to the denominator for numerical stability.
        momentum: Momentum for running mean/variance tracking during training.
        affine: Whether to learn per-channel affine scale and shift.
        track_running_stats: Whether to track running statistics during
            training.

    Examples:
        >>> bn = MyBatchNorm1d(4).eval()
        >>> x = torch.randn(3, 4, 5) + 10.0
        >>> out = bn(x)
        >>> out.shape
        torch.Size([3, 4, 5])
        >>> bool(out.mean().abs() < 1e-5)
        True
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Normalizes a 2D ``(B, C)`` or 3D ``(B, C, T)`` tensor."""
        self._check_input_dim(input)

        if self.momentum is None or not self.training:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if (
            self.track_running_stats
            and self.training
            and self.num_batches_tracked is not None
        ):
            self.num_batches_tracked = self.num_batches_tracked + 1
            if self.momentum is None:
                exponential_average_factor = 1.0 / float(self.num_batches_tracked)
            else:
                exponential_average_factor = self.momentum

        use_batch_stats = (input.numel() // max(input.size(1), 1)) > 1
        if not use_batch_stats and not self.track_running_stats:
            raise ValueError(
                "MyBatchNorm1d with track_running_stats=False requires "
                "batch * time > 1."
            )
        return F.batch_norm(
            input,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=use_batch_stats,
            momentum=exponential_average_factor,
            eps=self.eps,
        )


def _make_batchnorm(mode: str, num_features: int) -> nn.Module:
    """Builds a 1D batch-normalization module for ``mode``."""
    if mode == "default":
        return nn.BatchNorm1d(num_features)
    if mode == "mybatchnorm":
        return MyBatchNorm1d(num_features)
    if mode == "none":
        return nn.Identity()
    raise ValueError("Unknown batchnorm; use 'default', 'mybatchnorm', or 'none'.")


def compute_decay_indicators(
    observed: torch.Tensor, base: float = 0.75
) -> torch.Tensor:
    """Computes decay indicators from an observation mask.

    The indicator is ``base ** j`` where ``j`` is the number of hours since the
    feature was last recorded (Section 4.1 of the paper). Features that have
    never been observed get an indicator of 0.

    Args:
        observed: Float or bool tensor of shape ``(batch, time, features)``
            that is 1 where the feature was actually measured in that hour,
            before forward-filling.
        base: Decay base. The paper uses 0.75.

    Returns:
        Tensor of shape ``(batch, time, features)`` with values in ``[0, 1]``.

    Examples:
        >>> obs = torch.tensor([[[1.0], [0.0], [0.0]]])
        >>> compute_decay_indicators(obs).flatten()
        tensor([1.0000, 0.7500, 0.5625])
    """
    if not 0.0 < base <= 1.0:
        raise ValueError("base must be in (0, 1].")
    if observed.ndim != 3:
        raise ValueError("observed must have shape (batch, time, features).")
    observed = observed.float()
    batch, steps, feats = observed.shape
    out = torch.zeros_like(observed)
    since = torch.full((batch, feats), float("inf"), device=observed.device)
    for t in range(steps):
        since = torch.where(observed[:, t] > 0, torch.zeros_like(since), since + 1.0)
        out[:, t] = torch.where(
            torch.isinf(since), torch.zeros_like(since), base**since
        )
    return out


def prepare_time_series(
    values: torch.Tensor,
    observed: torch.Tensor,
    decay_base: float = 0.75,
    lab_indices: Sequence[int] | None = None,
    forward_fill_labs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepares hourly values and decay without reading future measurements.

    Unobserved values before the first measurement are zero. Vitals are
    forward-filled; labs are either forward-filled or zero at missing hours.
    Missing entries in ``values`` may contain NaNs; observed entries must be finite.

    Args:
        values: Raw values of shape ``(batch, time, features)``.
        observed: Measurement mask with the same shape, before any filling.
        decay_base: Base in ``(0, 1]`` for the decay indicators.
        lab_indices: Lab feature indices; None treats every feature as a lab.
        forward_fill_labs: Whether to forward-fill missing lab measurements.

    Returns:
        Filled values and decay indicators, each with the input shape.

    Raises:
        ValueError: If shapes, lab indices, or observed values are invalid.

    Examples:
        >>> values = torch.tensor([[[2.0], [float("nan")]]])
        >>> filled, decay = prepare_time_series(values, torch.isfinite(values))
        >>> filled.flatten()
        tensor([2., 2.])
        >>> decay.flatten()
        tensor([1.0000, 0.7500])
    """
    if values.ndim != 3 or values.shape != observed.shape:
        raise ValueError("values and observed must share (batch, time, features).")
    mask = observed.to(device=values.device, dtype=torch.bool)
    if not torch.isfinite(values[mask]).all():
        raise ValueError("Observed values must be finite.")
    labs = list(range(values.shape[-1])) if lab_indices is None else list(lab_indices)
    if any(not isinstance(i, int) or not 0 <= i < values.shape[-1] for i in labs):
        raise ValueError("lab_indices must contain valid feature indices.")
    fill = torch.ones(values.shape[-1], dtype=torch.bool, device=values.device)
    if not forward_fill_labs:
        fill[labs] = False
    previous = (
        torch.zeros_like(values[:, 0])
        if values.shape[1]
        else values.new_zeros((values.shape[0], values.shape[2]))
    )
    filled = torch.zeros_like(values)
    for t in range(values.shape[1]):
        previous = torch.where(mask[:, t], values[:, t], previous)
        filled[:, t] = torch.where(mask[:, t] | fill, previous, 0.0)
    return filled, compute_decay_indicators(mask, base=decay_base)


def _log_residual(
    y_pred: torch.Tensor, y_true: torch.Tensor, eps: float
) -> torch.Tensor:
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")
    if y_pred.shape != y_true.shape:
        raise ValueError("Predictions and targets must have identical shapes.")
    return torch.log(y_pred.clamp_min(eps)) - torch.log(y_true.clamp_min(eps))


def msle_loss(
    y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = MIN_LOS_DAYS
) -> torch.Tensor:
    """Mean squared logarithmic error, ``mean((log y_hat - log y) ** 2)``.

    Args:
        y_pred: Predicted LoS in days, any shape.
        y_true: True LoS in days, same shape as ``y_pred``.
        eps: Lower clamp applied before taking logs for stability.

    Returns:
        Scalar loss tensor.

    Examples:
        >>> y = torch.tensor([1.0, 2.0])
        >>> msle_loss(y, y).item()
        0.0
    """
    return _log_residual(y_pred, y_true, eps).square().mean()


def asymmetric_msle_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    underprediction_weight: float = 2.0,
    eps: float = MIN_LOS_DAYS,
) -> torch.Tensor:
    """Computes MSLE with extra weight on underpredictions.

    Args:
        y_pred: Predicted remaining LoS in days.
        y_true: True remaining LoS, with the same shape.
        underprediction_weight: Finite weight at least 1 for negative log errors.
        eps: Positive lower bound before taking logs.

    Returns:
        Scalar weighted log-squared loss. Weight 1 recovers ordinary MSLE.

    Examples:
        >>> target = torch.tensor([2.0])
        >>> under = asymmetric_msle_loss(torch.tensor([1.0]), target)
        >>> over = asymmetric_msle_loss(torch.tensor([4.0]), target)
        >>> bool(torch.isclose(under, 2 * over))
        True
    """
    if not math.isfinite(underprediction_weight) or underprediction_weight < 1:
        raise ValueError("underprediction_weight must be finite and at least 1.")
    residual = _log_residual(y_pred, y_true, eps)
    weight = torch.where(residual < 0, underprediction_weight, 1.0)
    return (weight * residual.square()).mean()


def huber_log_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    delta: float = 1.0,
    eps: float = MIN_LOS_DAYS,
) -> torch.Tensor:
    """Computes Huber loss on log LoS, limiting extreme log-error influence.

    Args:
        y_pred: Predicted remaining LoS in days.
        y_true: True remaining LoS, with the same shape.
        delta: Finite positive quadratic-to-linear transition in log units.
        eps: Positive lower bound before taking logs.

    Returns:
        Scalar Huber log-loss; small errors have half the MSLE scale.

    Examples:
        >>> y = torch.tensor([1.0, 2.0])
        >>> huber_log_loss(y, y).item()
        0.0
    """
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive.")
    residual = _log_residual(y_pred, y_true, eps)
    return F.huber_loss(residual, torch.zeros_like(residual), delta=delta)


def _elementwise_los_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    loss: str = "msle",
    eps: float = MIN_LOS_DAYS,
    underprediction_weight: float = 2.0,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Computes unreduced per-element LoS loss for supported loss types."""
    if loss == "msle":
        return _log_residual(y_pred, y_true, eps).square()
    if loss == "mse":
        if y_pred.shape != y_true.shape:
            raise ValueError("Predictions and targets must have identical shapes.")
        return (y_pred - y_true).square()
    if loss == "asymmetric_msle":
        if not math.isfinite(underprediction_weight) or underprediction_weight < 1:
            raise ValueError("underprediction_weight must be finite and at least 1.")
        residual = _log_residual(y_pred, y_true, eps)
        weight = torch.where(residual < 0, underprediction_weight, 1.0)
        return weight * residual.square()
    if loss == "huber_log":
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("huber_delta must be finite and positive.")
        residual = _log_residual(y_pred, y_true, eps)
        return F.huber_loss(
            residual, torch.zeros_like(residual), delta=huber_delta, reduction="none"
        )
    raise ValueError("Unknown loss; use msle, mse, asymmetric_msle, or huber_log.")


def _resolve_sequence_mask(
    mask: torch.Tensor | None,
    batch: int,
    steps: int,
    min_time: int,
    device: torch.device,
) -> torch.Tensor:
    """Builds a boolean ``(batch, steps)`` mask applying optional warmup."""
    if min_time < 0:
        raise ValueError("min_time must be non-negative.")
    if mask is None:
        valid_mask = torch.ones((batch, steps), dtype=torch.bool, device=device)
    else:
        resolved = mask.to(device=device, dtype=torch.bool)
        if resolved.ndim == 3 and resolved.shape[-1] == 1:
            resolved = resolved.squeeze(-1)
        if resolved.shape != (batch, steps):
            raise ValueError(
                f"mask must have shape {(batch, steps)} or {(batch, steps, 1)}."
            )
        valid_mask = resolved
    if min_time > 0:
        warmup_mask = torch.zeros_like(valid_mask)
        if steps > min_time:
            warmup_mask[:, min_time:] = True
        return valid_mask & warmup_mask
    return valid_mask


def _reduce_per_stay(
    elementwise: torch.Tensor, eval_mask: torch.Tensor
) -> torch.Tensor:
    """Averages ``elementwise`` over valid steps per stay, then across stays."""
    weights = eval_mask.to(dtype=elementwise.dtype)
    counts = weights.sum(dim=1)
    per_stay = (elementwise * weights).sum(dim=1) / counts.clamp(min=1.0)
    valid_stays = counts > 0
    if valid_stays.any():
        return per_stay[valid_stays].mean()
    return per_stay.mean()


def per_stay_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    mask: torch.Tensor | None = None,
    loss: str = "msle",
    eps: float = MIN_LOS_DAYS,
    underprediction_weight: float = 2.0,
    huber_delta: float = 1.0,
    min_time: int = 0,
) -> torch.Tensor:
    """Two-stage per-stay LoS loss (Eq. 6 of Rocheteau et al., 2021).

    Computes the mean error over valid time steps within each stay first, then
    averages equally across valid stays in the batch so longer stays do not
    dominate the objective.

    Args:
        y_pred: Predicted LoS in days, shape ``(batch, time)`` or
            ``(batch, time, 1)``.
        y_true: True LoS in days, matching ``y_pred.shape``.
        mask: Optional boolean or 0/1 validity mask of shape ``(batch, time)``
            or ``(batch, time, 1)``.
        loss: One of ``"msle"``, ``"mse"``, ``"asymmetric_msle"``, or
            ``"huber_log"``.
        eps: Positive lower clamp applied before taking logarithms.
        underprediction_weight: Weight for negative log errors in
            ``"asymmetric_msle"``.
        huber_delta: Huber transition threshold in log units for
            ``"huber_log"``.
        min_time: Number of initial warmup time steps (indices ``< min_time``)
            excluded from the loss. Stays with no valid steps at or after
            ``min_time`` receive zero weight and are excluded from the batch
            mean (returning ``0.0`` if no stay in the batch has valid
            post-warmup steps).

    Returns:
        Scalar loss tensor averaged per stay and then across stays.

    Examples:
        >>> pred = torch.tensor([[2.0, 2.0, 2.0, 2.0], [4.0, 4.0, 4.0, 4.0]])
        >>> true = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
        >>> mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        >>> expected = ((pred[0, 0] - 1) ** 2 + (pred[1, 0] - 1) ** 2) / 2
        >>> bool(torch.isclose(per_stay_loss(pred, true, mask=mask, loss="mse"), expected))
        True
    """
    if y_pred.shape != y_true.shape:
        raise ValueError("Predictions and targets must have identical shapes.")
    if y_pred.ndim not in (2, 3) or (y_pred.ndim == 3 and y_pred.shape[-1] != 1):
        raise ValueError(
            "y_pred and y_true must have shape (batch, time) or (batch, time, 1)."
        )
    pred_2d = y_pred.squeeze(-1) if y_pred.ndim == 3 else y_pred
    true_2d = y_true.squeeze(-1) if y_true.ndim == 3 else y_true
    eval_mask = _resolve_sequence_mask(
        mask, pred_2d.shape[0], pred_2d.shape[1], min_time, pred_2d.device
    )
    elementwise = _elementwise_los_loss(
        pred_2d,
        true_2d,
        loss=loss,
        eps=eps,
        underprediction_weight=underprediction_weight,
        huber_delta=huber_delta,
    )
    return _reduce_per_stay(elementwise, eval_mask)


class TPCLayer(nn.Module):
    """One Temporal Pointwise Convolution layer (Eqs. 1-5 of the paper).

    The layer runs two branches in parallel:

    * a temporal branch: causal, dilated 1-D convolution applied to each
      feature with its own weights (implemented as a grouped convolution);
    * a pointwise branch: a 1x1 convolution that mixes all features at each
      time step.

    Skip connections re-attach the raw values and the earlier pointwise
    outputs, so the feature axis grows by ``pointwise_channels`` per layer.

    As in the official code, the pointwise branch reads the previous layer's
    temporal output, the latest pointwise output, the raw values and decay
    indicators, optional time features, and the static features.

    Args:
        layer_idx: 1-indexed position of this layer. It sets the number of
            input features.
        num_features: Number of raw time-series features ``F``.
        num_static: Number of static features ``S`` (0 for none).
        num_time: Number of per-hour time features (e.g. time in ICU, hour of
            day) that only feed the pointwise branch (0 for none).
        temporal_channels: Temporal output channels per feature ``Y``.
        pointwise_channels: Pointwise output features ``Z``.
        kernel_size: Temporal kernel size ``k``.
        dilation: Temporal dilation ``d``. Left padding is ``d * (k - 1)``.
        temporal_dropout: Dropout after the temporal branch.
        main_dropout: Dropout after the pointwise branch.
        batchnorm: Batch normalization mode: ``"default"``
            (``nn.BatchNorm1d``), ``"mybatchnorm"`` (:class:`MyBatchNorm1d`),
            or ``"none"`` (identity).
        share_weights: If True, share one temporal convolution kernel across all
            ``R`` features in each layer (full-TPC variant of the paper's
            weight-sharing ablation; the official ``TempWeightShare`` script
            pairs weight sharing with a temporal-only architecture).
        use_skip: If True, include skip connections from raw inputs and prior
            pointwise layers. Set to False for the ``TPC (no skip)`` ablation.

    Examples:
        >>> layer = TPCLayer(1, num_features=4, num_static=2)
        >>> h = torch.randn(3, 4, 2, 10)  # (batch, features, channels, time)
        >>> x = torch.randn(3, 4, 10)
        >>> decay = torch.rand(3, 4, 10)
        >>> s = torch.randn(3, 2)
        >>> h_next, z, t = layer(h, x, decay, s, None, [], None)
        >>> h_next.shape  # features grow from 4 to 4 + Z, channels become Y+1
        torch.Size([3, 17, 13, 10])
    """

    def __init__(
        self,
        layer_idx: int,
        num_features: int,
        num_static: int = 0,
        num_time: int = 0,
        temporal_channels: int = 12,
        pointwise_channels: int = 13,
        kernel_size: int = 4,
        dilation: int | None = None,
        temporal_dropout: float = 0.05,
        main_dropout: float = 0.45,
        batchnorm: str = "default",
        share_weights: bool = False,
        use_skip: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.dilation = layer_idx if dilation is None else dilation
        self.kernel_size = kernel_size
        self.pad = self.dilation * (kernel_size - 1)
        self.Y = temporal_channels
        self.Z = pointwise_channels
        self.F = num_features
        self.S = num_static
        self.n_time = num_time
        self.batchnorm = batchnorm
        self.share_weights = share_weights
        self.use_skip = use_skip

        # R^n features, C^n channels entering this layer.
        if use_skip:
            self.R = num_features + pointwise_channels * (layer_idx - 1)
            self.C = 2 if layer_idx == 1 else temporal_channels + 1
        else:
            self.R = num_features
            self.C = 2 if layer_idx == 1 else temporal_channels

        # Temporal branch: groups=R gives every feature its own filter, unless
        # share_weights=True reuses one (C -> Y) filter across all R features.
        if share_weights:
            self.temporal = nn.Conv1d(
                self.C,
                self.Y,
                kernel_size,
                dilation=self.dilation,
                groups=1,
            )
        else:
            self.temporal = nn.Conv1d(
                self.R * self.C,
                self.R * self.Y,
                kernel_size,
                dilation=self.dilation,
                groups=self.R,
            )
        self.temporal_bn = _make_batchnorm(batchnorm, self.R * self.Y)
        self.temporal_drop = nn.Dropout(temporal_dropout)

        # Pointwise input: previous temporal output, latest pointwise output,
        # raw values + decay (2F), time features and static features (or only
        # the previous pointwise output when skip connections are disabled).
        if use_skip or layer_idx == 1:
            point_in = 2 * num_features + num_time + num_static
            if use_skip and layer_idx > 1:
                point_in += (self.R - self.Z) * self.Y + self.Z
        else:
            point_in = pointwise_channels
        self.pointwise = nn.Conv1d(point_in, pointwise_channels, 1)
        self.point_bn = _make_batchnorm(batchnorm, pointwise_channels)
        self.point_drop = nn.Dropout(main_dropout)

    def forward(
        self,
        h: torch.Tensor,
        x_values: torch.Tensor,
        x_decay: torch.Tensor,
        static: torch.Tensor | None,
        time_feats: torch.Tensor | None,
        prev_point: list[torch.Tensor],
        prev_temp: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Applies one TPC layer.

        Args:
            h: Layer input of shape ``(batch, R, C, time)``.
            x_values: Raw (forward-filled) values, ``(batch, F, time)``.
            x_decay: Decay indicators, ``(batch, F, time)``.
            static: Static features ``(batch, S)`` or None.
            time_feats: Per-hour time features ``(batch, n_time, time)`` or
                None.
            prev_point: Pointwise outputs from earlier layers, each
                ``(batch, Z, time)``.
            prev_temp: Previous layer's temporal output
                ``(batch, R_prev * Y, time)``, or None for the first layer.

        Returns:
            A tuple ``(h_next, point_out, temp_out)``. When ``use_skip`` is
            True, ``h_next`` has shape ``(batch, R + Z, Y + 1, time)``; when
            ``use_skip`` is False, ``h_next`` has shape ``(batch, F, Y, time)``.
            ``point_out`` is ``(batch, Z, time)`` and ``temp_out`` is
            ``(batch, R * Y, time)``.
        """
        batch, _, _, steps = h.shape

        # Temporal branch with left padding so no future data leaks.
        if self.share_weights:
            h_ws = h.reshape(batch * self.R, self.C, steps)
            temp = self.temporal(F.pad(h_ws, (self.pad, 0))).reshape(
                batch, self.R * self.Y, steps
            )
        else:
            flat = h.reshape(batch, self.R * self.C, steps)
            temp = self.temporal(F.pad(flat, (self.pad, 0)))
        temp = self.temporal_drop(self.temporal_bn(temp))
        temp_out = temp
        temp = temp.view(batch, self.R, self.Y, steps)

        # Pointwise branch.
        if self.use_skip or self.layer_idx == 1:
            parts = [x_values, x_decay]
            if self.use_skip and prev_temp is not None:
                parts.append(prev_temp)
            if self.use_skip and prev_point:
                parts.append(prev_point[-1])
            if time_feats is not None and self.n_time > 0:
                parts.append(time_feats)
            if static is not None and self.S > 0:
                parts.append(static.unsqueeze(-1).expand(-1, -1, steps))
        else:
            parts = [prev_point[-1]]
        point = self.pointwise(torch.cat(parts, dim=1))
        point = self.point_drop(self.point_bn(point))

        if not self.use_skip:
            return F.relu(temp), F.relu(point), temp_out

        # Skip connections: raw values and earlier pointwise outputs. The skip
        # channel goes first, as in the official code.
        skip = torch.cat([x_values] + prev_point, dim=1).unsqueeze(2)
        r = torch.cat([skip, temp], dim=2)  # (batch, R, Y+1, time)
        broadcast = point.unsqueeze(2).expand(-1, -1, self.Y + 1, -1)
        h_next = F.relu(torch.cat([r, broadcast], dim=1))
        return h_next, point, temp_out


class TPC(BaseModel):
    """Temporal Pointwise Convolution network for remaining LoS prediction.

    Implements the model of Rocheteau et al. (CHIL 2021). The network stacks
    :class:`TPCLayer` blocks, then applies two pointwise layers, an
    exponential and a HardTanh clip to produce a LoS in days.

    The wrapper expects dense, fixed-length hourly windows. ``forward``
    returns the prediction at the last time step so that it fits PyHealth's
    scalar ``"regression"`` label. Use :meth:`forward_sequence` to get the
    per-hour predictions the paper trains on.

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` with a single
            ``"regression"`` LoS label (remaining LoS in days), or a
            ``"tensor"`` LoS output schema (``(time,)`` per sample) when
            ``loss_reduction="per_stay"``. Optional binary mortality labels may
            be included via ``mortality_key``.
        value_key: Input key holding time series of shape ``(time, F)``.
            Without ``observed_key``, supply finite, already forward-filled
            values. With ``observed_key``, supply raw values; unobserved entries
            may contain NaNs, but observed entries must be finite. The model
            fills missing values internally according to ``forward_fill_labs``.
        decay_key: Input key holding decay indicators ``(time, F)`` when
            ``observed_key`` is not set. If both keys are None, zeros are used
            (the paper's "no decay" ablation). With ``observed_key``, decay is
            recomputed internally instead of using this input.
        static_key: Optional input key with static features ``(S,)``.
        diag_key: Optional input key with multi-hot diagnoses ``(D,)``.
        time_key: Optional input key with per-hour time features
            ``(time, n_time)`` such as time in ICU and hour of day. They only
            feed the pointwise branch, as in the official code.
        temporal_channels: Temporal channels per feature ``Y``.
        pointwise_channels: Pointwise features per layer ``Z``.
        num_layers: Number of TPC layers ``N``.
        kernel_size: Temporal kernel size ``k``.
        temporal_dropout: Dropout in the temporal branch.
        main_dropout: Dropout in the pointwise parts of the model.
        diag_embedding_size: Size ``D*`` of the diagnosis embedding.
        final_fc_size: Width ``X`` of the first final pointwise layer.
        loss: ``"msle"`` (paper default), ``"mse"``, ``"asymmetric_msle"``,
            or ``"huber_log"``.
        dilation_schedule: ``"official"`` uses the released code's schedule
            (``d = 1`` for layer 1, then ``d = (n - 1) * (k - 1)``); with
            more than one layer it requires ``kernel_size >= 2``.
            ``"paper"`` and ``"linear"`` use ``d = n``; ``"constant"`` uses
            ``d = 1``; ``"exponential"`` uses ``d = 2 ** (n - 1)``.
            Linear is an alias of paper, not a distinct architectural novelty.
        underprediction_weight: Weight for asymmetric MSLE (at least 1).
        huber_delta: Positive Huber transition in log units.
        observed_key: Optional key containing the pre-fill measurement mask.
            If set, values are prepared internally and decay is recomputed;
            set ``decay_key=None`` to omit a separate decay input.
        decay_base: Decay base for internal preparation, default 0.75.
        lab_indices: Lab indices for internal preparation; None means all.
        forward_fill_labs: Whether internal preparation forward-fills labs.
        batchnorm: Batch normalization mode across layers: ``"default"``
            (``nn.BatchNorm1d``, causal at evaluation), ``"mybatchnorm"``
            (:class:`MyBatchNorm1d`, pools statistics over batch and time at
            evaluation, breaking strict causality), or ``"none"`` (identity,
            causal at evaluation).
        share_weights: If True, share one temporal convolution kernel across
            all features per layer (full-TPC temporal weight sharing; the
            official ``TempWeightShare`` script pairs ``share_weights=True``
            with a temporal-only architecture).
        use_skip: If True, include skip connections from raw values and prior
            pointwise layers. Set to False for the ``TPC (no skip)`` ablation.
        loss_reduction: ``"mean"`` (default scalar/elementwise mean at the
            final step) or ``"per_stay"`` (Eq. 6 two-stage per-stay mean over
            sequence targets). With ``loss_reduction="per_stay"``, the dataset
            may use a ``"tensor"`` LoS output schema (``(time,)`` per sample,
            batched to ``(batch, time)``) for end-to-end ``DataLoader`` /
            ``Trainer`` sequence training, or fall back to final-step scalar
            ``"regression"`` labels.
        mask_key: Optional input key holding boolean or 0/1 validity masks of
            shape ``(batch, time)`` or ``(batch, time, 1)`` for
            ``loss_reduction="per_stay"``. Has no effect in the scalar
            fallback.
        min_time: Number of initial warmup hours (indices ``< min_time``)
            excluded per stay from ``loss_reduction="per_stay"``. Stays with no
            valid steps at or after ``min_time`` receive zero weight and are
            excluded from the batch mean (returning ``0.0`` if no stay has valid
            post-warmup steps). Has no effect in the scalar fallback.
        mortality_key: Optional binary mortality target key in the dataset
            schema enabling the parallel mortality multitask head.
        mortality_loss_weight: Weight applied to the auxiliary mortality BCE
            loss (``alpha`` in Rocheteau et al., Appendix C). Default: 100.0.

    Note:
        Defaults follow the paper's best eICU configuration. Smaller values
        are recommended for CPU runs and unit tests.

        Optional extensions beyond the scalar baseline:

        * ``batchnorm="mybatchnorm"`` enables the official implementation's
          :class:`MyBatchNorm1d` (batch statistics in eval mode). Because it
          pools statistics across batch and time at evaluation, it breaks
          strict evaluation-mode causality (future hours affect earlier
          predictions), unlike ``batchnorm="default"`` or ``"none"``.
        * ``loss_reduction="per_stay"`` with ``mask_key`` and ``min_time``
          scores per-hour sequences (from a ``"tensor"`` LoS output schema or
          custom sequence batch) using Equation (6) of Rocheteau et al.
          Indices ``< min_time`` are always masked per stay; stays with no
          valid steps at or after ``min_time`` are excluded from the batch
          mean (returning ``0.0`` if none remain), independent of batch
          composition. When stay-level scalar targets ``(batch,)`` or
          ``(batch, 1)`` are supplied, ``forward`` falls back to scoring only
          the final step, and ``mask_key`` and ``min_time`` have no effect.
        * ``mortality_key`` adds the parallel mortality prediction head and
          weighted multitask loss.
        * ``share_weights=True`` (temporal weight sharing across features in
          each layer) and ``use_skip=False`` (``TPC (no skip)``) enable the
          weight-sharing and no-skip ablation options.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": f"p{i}", "visit_id": f"v{i}",
        ...      "ts": torch.rand(6, 3).tolist(),
        ...      "decay": torch.rand(6, 3).tolist(), "los": 2.0}
        ...     for i in range(4)
        ... ]
        >>> ds = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"ts": "tensor", "decay": "tensor"},
        ...     output_schema={"los": "regression"},
        ...     dataset_name="tpc_doc",
        ... )
        >>> model = TPC(ds, value_key="ts", decay_key="decay",
        ...             num_layers=2, temporal_channels=4, pointwise_channels=4)
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> out = model(**batch)
        >>> out["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        value_key: str = "time_series",
        decay_key: str | None = "decay",
        static_key: str | None = None,
        diag_key: str | None = None,
        time_key: str | None = None,
        temporal_channels: int = 12,
        pointwise_channels: int = 13,
        num_layers: int = 9,
        kernel_size: int = 4,
        temporal_dropout: float = 0.05,
        main_dropout: float = 0.45,
        diag_embedding_size: int = 64,
        final_fc_size: int = 17,
        loss: str = "msle",
        dilation_schedule: str = "official",
        underprediction_weight: float = 2.0,
        huber_delta: float = 1.0,
        observed_key: str | None = None,
        decay_base: float = 0.75,
        lab_indices: Sequence[int] | None = None,
        forward_fill_labs: bool = True,
        batchnorm: str = "default",
        share_weights: bool = False,
        use_skip: bool = True,
        loss_reduction: str = "mean",
        mask_key: str | None = None,
        min_time: int = 0,
        mortality_key: str | None = None,
        mortality_loss_weight: float = 100.0,
    ) -> None:
        """Initializes the TPC layers and day-valued output head."""
        super().__init__(dataset=dataset)
        if batchnorm not in ("default", "mybatchnorm", "none"):
            raise ValueError(
                "Unknown batchnorm; use 'default', 'mybatchnorm', or 'none'."
            )
        if loss_reduction not in ("mean", "per_stay"):
            raise ValueError("Unknown loss_reduction; use 'mean' or 'per_stay'.")
        if min_time < 0:
            raise ValueError("min_time must be non-negative.")
        if not math.isfinite(mortality_loss_weight) or mortality_loss_weight < 0:
            raise ValueError(
                "mortality_loss_weight must be finite and non-negative."
            )
        if mortality_key is None and mortality_loss_weight != 100.0:
            raise ValueError("mortality_loss_weight requires mortality_key.")

        if mortality_key is None:
            if len(self.label_keys) != 1:
                raise ValueError("TPC supports a single label key.")
            self.label_key = self.label_keys[0]
        else:
            if (
                mortality_key not in self.label_keys
                and mortality_key not in self.feature_keys
            ):
                raise ValueError(
                    f"'{mortality_key}' is not in the dataset schema."
                )
            if (
                mortality_key in self.label_processors
                and self.label_processors[mortality_key].mode != "binary"
            ):
                raise ValueError(
                    "mortality_key must use a 'binary' label processor."
                )
            primary_keys = [k for k in self.label_keys if k != mortality_key]
            if len(primary_keys) != 1:
                raise ValueError("TPC supports a single primary LoS label key.")
            self.label_key = primary_keys[0]

        los_proc = self.label_processors.get(self.label_key)
        if los_proc is not None:
            if los_proc.mode != "regression":
                raise ValueError(
                    f"TPC needs a 'regression' label, got mode={los_proc.mode!r}."
                )
            if los_proc.normalization is not None:
                raise ValueError(
                    "TPC requires unnormalized remaining-LoS labels in days."
                )
        elif not (
            loss_reduction == "per_stay"
            and isinstance(
                dataset.output_processors.get(self.label_key), TensorProcessor
            )
        ):
            raise ValueError(
                "TPC needs a 'regression' label (or a 'tensor' output "
                "processor when loss_reduction='per_stay')."
            )

        if loss not in ("msle", "mse", "asymmetric_msle", "huber_log"):
            raise ValueError(
                "Unknown loss; use msle, mse, asymmetric_msle, or huber_log."
            )
        if dilation_schedule not in (
            "official",
            "paper",
            "constant",
            "linear",
            "exponential",
        ):
            raise ValueError("Unknown dilation_schedule.")
        if min(num_layers, kernel_size, temporal_channels, pointwise_channels) < 1:
            raise ValueError("Layer count, kernel size, and channels must be positive.")
        if dilation_schedule == "official" and num_layers > 1 and kernel_size < 2:
            raise ValueError(
                "The official dilation schedule requires kernel_size >= 2 "
                "when num_layers > 1."
            )
        if not math.isfinite(underprediction_weight) or underprediction_weight < 1:
            raise ValueError("underprediction_weight must be finite and at least 1.")
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("huber_delta must be finite and positive.")
        if not 0 < decay_base <= 1:
            raise ValueError("decay_base must be in (0, 1].")
        if observed_key is None and (
            decay_base != 0.75 or lab_indices is not None or not forward_fill_labs
        ):
            raise ValueError("Preprocessing options require observed_key.")
        for key in (
            value_key,
            decay_key,
            static_key,
            diag_key,
            time_key,
            observed_key,
            mask_key,
        ):
            if key is not None and key not in self.feature_keys:
                raise ValueError(f"'{key}' is not in the dataset input_schema.")

        self.value_key = value_key
        self.decay_key = decay_key
        self.static_key = static_key
        self.diag_key = diag_key
        self.time_key = time_key
        self.loss_type = loss
        self.underprediction_weight = underprediction_weight
        self.huber_delta = huber_delta
        self.observed_key = observed_key
        self.decay_base = decay_base
        self.lab_indices = lab_indices
        self.forward_fill_labs = forward_fill_labs
        self.batchnorm = batchnorm
        self.share_weights = share_weights
        self.use_skip = use_skip
        self.loss_reduction = loss_reduction
        self.mask_key = mask_key
        self.min_time = min_time
        self.mortality_key = mortality_key
        self.mortality_loss_weight = mortality_loss_weight

        procs = dataset.input_processors
        num_features = procs[value_key].size()
        num_static = procs[static_key].size() if static_key else 0
        num_diag = procs[diag_key].size() if diag_key else 0
        num_time = procs[time_key].size() if time_key else 0

        def dilation(n: int) -> int:
            if dilation_schedule == "paper":
                return n
            if dilation_schedule == "linear":
                return n
            if dilation_schedule == "constant":
                return 1
            if dilation_schedule == "exponential":
                return 2 ** (n - 1)
            return 1 if n == 1 else (n - 1) * (kernel_size - 1)

        self.layers = nn.ModuleList(
            [
                TPCLayer(
                    layer_idx=n,
                    num_features=num_features,
                    num_static=num_static,
                    num_time=num_time,
                    temporal_channels=temporal_channels,
                    pointwise_channels=pointwise_channels,
                    kernel_size=kernel_size,
                    dilation=dilation(n),
                    temporal_dropout=temporal_dropout,
                    main_dropout=main_dropout,
                    batchnorm=batchnorm,
                    share_weights=share_weights,
                    use_skip=use_skip,
                )
                for n in range(1, num_layers + 1)
            ]
        )

        # Diagnosis encoder (eICU only in the paper).
        self.diag_encoder = None
        diag_out = 0
        if diag_key:
            diag_out = diag_embedding_size
            self.diag_encoder = nn.Sequential(
                nn.Linear(num_diag, diag_out),
                nn.LayerNorm(diag_out),
                nn.Dropout(main_dropout),
                nn.ReLU(),
            )

        # Final two pointwise layers (Appendix A, Eq. 8).
        if use_skip:
            r_final = num_features + pointwise_channels * num_layers
            final_ts = r_final * (temporal_channels + 1)
        else:
            final_ts = num_features * temporal_channels + pointwise_channels
        final_in = final_ts + num_static + diag_out
        self.final1 = nn.Conv1d(final_in, final_fc_size, 1)
        self.final_bn = _make_batchnorm(batchnorm, final_fc_size)
        self.final_drop = nn.Dropout(main_dropout)
        self.final2 = nn.Conv1d(final_fc_size, 1, 1)

        # Optional parallel mortality prediction head (Appendix C multitask).
        if mortality_key is not None:
            self.mortality_head1: nn.Conv1d | None = nn.Conv1d(
                final_in, final_fc_size, 1
            )
            self.mortality_bn: nn.Module | None = _make_batchnorm(
                batchnorm, final_fc_size
            )
            self.mortality_drop: nn.Dropout | None = nn.Dropout(main_dropout)
            self.mortality_head2: nn.Conv1d | None = nn.Conv1d(
                final_fc_size, 1, 1
            )
        else:
            self.mortality_head1 = None
            self.mortality_bn = None
            self.mortality_drop = None
            self.mortality_head2 = None

    @staticmethod
    def _tensor(feature: TensorInput) -> torch.Tensor:
        """Extracts the value tensor from a processor output."""
        return feature[0] if isinstance(feature, (tuple, list)) else feature

    def _encode_sequence(self, **kwargs: TensorInput) -> torch.Tensor:
        """Encodes a batch into final per-hour representations."""
        x = self._tensor(kwargs[self.value_key]).float().to(self.device)
        prepared_decay = None
        if self.observed_key:
            observed = self._tensor(kwargs[self.observed_key]).to(self.device)
            x, prepared_decay = prepare_time_series(
                x, observed, self.decay_base, self.lab_indices, self.forward_fill_labs
            )
        x = x.permute(0, 2, 1)  # (batch, F, time)
        batch, _, steps = x.shape

        if prepared_decay is not None:
            decay = prepared_decay.permute(0, 2, 1)
        elif self.decay_key:
            decay = self._tensor(kwargs[self.decay_key]).float().to(self.device)
            decay = decay.permute(0, 2, 1)
        else:
            decay = torch.zeros_like(x)

        static = None
        if self.static_key:
            static = self._tensor(kwargs[self.static_key]).float().to(self.device)

        time_feats = None
        if self.time_key:
            time_feats = self._tensor(kwargs[self.time_key]).float().to(self.device)
            time_feats = time_feats.permute(0, 2, 1)  # (batch, n_time, time)

        # First layer input: values and decay as two channels per feature.
        h = torch.stack([x, decay], dim=2)  # (batch, F, 2, time)
        prev_point: list[torch.Tensor] = []
        prev_temp = None
        for layer in self.layers:
            h, point, prev_temp = layer(
                h, x, decay, static, time_feats, prev_point, prev_temp
            )
            prev_point.append(point)

        parts = [h.reshape(batch, -1, steps)]
        if not self.use_skip:
            parts.append(prev_point[-1])
        if static is not None:
            parts.append(static.unsqueeze(-1).expand(-1, -1, steps))
        if self.diag_encoder is not None:
            diag = self._tensor(kwargs[self.diag_key]).float().to(self.device)
            parts.append(self.diag_encoder(diag).unsqueeze(-1).expand(-1, -1, steps))
        return torch.cat(parts, dim=1)

    def _predict_los_from_features(self, features: torch.Tensor) -> torch.Tensor:
        """Applies the LoS head to encoded sequence features."""
        z = self.final_drop(self.final_bn(self.final1(features)))
        z = self.final2(F.relu(z)).squeeze(1)  # (batch, time)
        return torch.exp(z.clamp(math.log(MIN_LOS_DAYS), math.log(MAX_LOS_DAYS))).clamp(
            MIN_LOS_DAYS, MAX_LOS_DAYS
        )

    def _predict_mortality_from_features(
        self, features: torch.Tensor
    ) -> torch.Tensor:
        """Applies the mortality multitask head to encoded sequence features."""
        if (
            self.mortality_head1 is None
            or self.mortality_bn is None
            or self.mortality_drop is None
            or self.mortality_head2 is None
        ):
            raise ValueError(
                "Mortality head is not enabled; set mortality_key in TPC.__init__."
            )
        z = self.mortality_drop(self.mortality_bn(self.mortality_head1(features)))
        return self.mortality_head2(F.relu(z)).squeeze(1)  # (batch, time)

    def forward_sequence(self, **kwargs: TensorInput) -> torch.Tensor:
        """Predicts remaining LoS at every hour.

        Args:
            **kwargs: Batch of features keyed like the dataset input schema.

        Returns:
            Tensor of shape ``(batch, time)`` with LoS in days, clipped to
            ``[1/48, 100]``.
        """
        return self._predict_los_from_features(self._encode_sequence(**kwargs))

    def forward_mortality_sequence(self, **kwargs: TensorInput) -> torch.Tensor:
        """Predicts hourly mortality logits when ``mortality_key`` is configured.

        Args:
            **kwargs: Batch of features keyed like the dataset input schema.

        Returns:
            Tensor of mortality logits with shape ``(batch, time)``.

        Examples:
            >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
            >>> samples = [
            ...     {"patient_id": f"p{i}", "visit_id": f"v{i}",
            ...      "ts": torch.rand(6, 3).tolist(), "los": 2.0, "mort": i % 2}
            ...     for i in range(4)
            ... ]
            >>> ds = create_sample_dataset(
            ...     samples=samples,
            ...     input_schema={"ts": "tensor"},
            ...     output_schema={"los": "regression", "mort": "binary"},
            ...     dataset_name="tpc_mort_doc",
            ... )
            >>> model = TPC(ds, value_key="ts", decay_key=None,
            ...             mortality_key="mort", num_layers=1,
            ...             temporal_channels=2, pointwise_channels=2)
            >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
            >>> model.forward_mortality_sequence(**batch).shape
            torch.Size([2, 6])
        """
        return self._predict_mortality_from_features(self._encode_sequence(**kwargs))

    def forward(self, **kwargs: TensorInput) -> dict[str, torch.Tensor]:
        """Forward pass for LoS and optional mortality multitask prediction.

        By default (or with scalar targets), predicts the final time step with
        shape ``(batch, 1)`` (in this scalar fallback, ``mask_key`` and
        ``min_time`` have no effect). When ``loss_reduction="per_stay"`` and
        sequence targets of shape ``(batch, time)`` or ``(batch, time, 1)``
        (e.g. from a ``"tensor"`` LoS output schema) are passed (with
        ``time > 1``), computes the two-stage per-stay loss (Eq. 6) over all
        valid hours.

        Args:
            **kwargs: Batch features and, optionally, label/mask keys.

        Returns:
            Dictionary with ``logit`` and ``y_prob`` (remaining LoS in days),
            plus ``loss``, ``y_true``, ``mask``, and mortality multitask keys
            (``mortality_logit``, ``mortality_prob``, ``mortality_true``,
            ``mortality_loss``, ``los_loss``) when configured/present.
        """
        features = self._encode_sequence(**kwargs)
        seq_pred = self._predict_los_from_features(features)  # (batch, time)
        batch, steps = seq_pred.shape

        raw_mask = kwargs.get(self.mask_key) if self.mask_key else None
        mask = (
            self._tensor(raw_mask).to(self.device) if raw_mask is not None else None
        )

        y_true_raw = (
            self._tensor(kwargs[self.label_key]).float().to(self.device)
            if self.label_key in kwargs
            else None
        )
        is_seq_target = (
            self.loss_reduction == "per_stay"
            and y_true_raw is not None
            and steps > 1
            and y_true_raw.shape in ((batch, steps), (batch, steps, 1))
        )

        results: dict[str, torch.Tensor] = {}
        if is_seq_target:
            assert y_true_raw is not None
            y_true_seq = (
                y_true_raw.squeeze(-1) if y_true_raw.ndim == 3 else y_true_raw
            )
            pred_out = seq_pred
            y_true_out = y_true_seq
            eval_mask = _resolve_sequence_mask(
                mask, batch, steps, self.min_time, self.device
            )
            results["logit"] = pred_out
            results["y_prob"] = pred_out
            results["y_true"] = y_true_out
            if mask is not None:
                results["mask"] = eval_mask
            results["loss"] = per_stay_loss(
                pred_out,
                y_true_out,
                mask=mask,
                loss=self.loss_type,
                underprediction_weight=self.underprediction_weight,
                huber_delta=self.huber_delta,
                min_time=self.min_time,
            )
        else:
            pred_out = seq_pred[:, -1:]  # (batch, 1)
            # Regression: the prediction itself is the output (no sigmoid/softmax).
            results["logit"] = pred_out
            results["y_prob"] = pred_out
            if y_true_raw is not None:
                y_true_out = y_true_raw.view_as(pred_out)
                results["y_true"] = y_true_out
                if self.loss_reduction == "per_stay":
                    results["loss"] = per_stay_loss(
                        pred_out,
                        y_true_out,
                        loss=self.loss_type,
                        underprediction_weight=self.underprediction_weight,
                        huber_delta=self.huber_delta,
                    )
                else:
                    results["loss"] = _elementwise_los_loss(
                        pred_out,
                        y_true_out,
                        loss=self.loss_type,
                        underprediction_weight=self.underprediction_weight,
                        huber_delta=self.huber_delta,
                    ).mean()

        if self.mortality_head1 is not None:
            mort_logit_seq = self._predict_mortality_from_features(features)
            mort_logit = mort_logit_seq if is_seq_target else mort_logit_seq[:, -1:]
            results["mortality_logit"] = mort_logit
            results["mortality_prob"] = torch.sigmoid(mort_logit)

            if self.mortality_key is not None and self.mortality_key in kwargs:
                mort_raw = (
                    self._tensor(kwargs[self.mortality_key]).float().to(self.device)
                )
                if is_seq_target:
                    if mort_raw.shape == (batch,):
                        mort_true = mort_raw.unsqueeze(1).expand(batch, steps)
                    elif mort_raw.shape == (batch, 1):
                        mort_true = mort_raw.expand(batch, steps)
                    elif mort_raw.shape == (batch, steps, 1):
                        mort_true = mort_raw.squeeze(-1)
                    elif mort_raw.shape == (batch, steps):
                        mort_true = mort_raw
                    else:
                        raise ValueError(
                            f"Mortality target shape {tuple(mort_raw.shape)} is "
                            f"incompatible with {(batch, steps)}."
                        )
                    eval_mask = _resolve_sequence_mask(
                        mask, batch, steps, self.min_time, self.device
                    )
                    bce_elem = F.binary_cross_entropy_with_logits(
                        mort_logit, mort_true, reduction="none"
                    )
                    mort_loss = _reduce_per_stay(bce_elem, eval_mask)
                else:
                    mort_true = mort_raw.view_as(mort_logit)
                    mort_loss = F.binary_cross_entropy_with_logits(
                        mort_logit, mort_true
                    )
                results["mortality_true"] = mort_true
                results["mortality_loss"] = mort_loss
                if "loss" in results:
                    results["los_loss"] = results["loss"]
                    results["loss"] = (
                        results["los_loss"] + self.mortality_loss_weight * mort_loss
                    )
                else:
                    results["loss"] = mort_loss

        return results
