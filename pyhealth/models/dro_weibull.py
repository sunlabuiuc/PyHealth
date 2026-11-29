# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Extends Hu and Chen, Distributionally Robust Survival Analysis: A Novel
# Fairness Loss Without Demographics, 2022. https://arxiv.org/abs/2211.10508
"""DRO for a Weibull accelerated failure time (AFT) model.

A Cox loss compares each patient with a risk set, which breaks the assumption
behind distributionally robust optimization (DRO) that each loss depends on one
patient. A parametric likelihood has no risk set, so the DRO objective of
:func:`~pyhealth.models.chi_square_dro_loss` applies directly, without
splitting the training data.

The model is

.. math::

    \\log T = \\mu(x) + \\sigma(x) W

where ``W`` has the standard minimum extreme value distribution, so ``T`` is
Weibull with scale :math:`e^{\\mu}` and shape :math:`1 / \\sigma`. With
:math:`z = (\\log y - \\mu) / \\sigma` and event indicator :math:`\\delta`, one
patient's negative log-likelihood is

.. math::

    \\ell = e^{z} - \\delta (z - \\log \\sigma).

This is the likelihood of :math:`\\log T`. It differs from the likelihood of
``T`` by :math:`\\delta \\log y`, which does not change gradients of an average
loss but would change which patients DRO treats as worst, depending on the unit
of time. The form used here gives the same losses in days or years.
"""

import math
from typing import Any

import torch
from torch import Tensor, nn

from ..datasets import SampleDataset
from .base_model import BaseModel
from .dro_cox import _dro_loss

# Bounds that keep the exponentials finite; ordinary fits stay well inside.
_LOG_SIGMA_RANGE = (-5.0, 3.0)
_MAX_Z = 30.0


def _exp_linearized(z: Tensor) -> Tensor:
    """``exp(z)`` up to ``_MAX_Z``, then its tangent line.

    A patient with extreme features can reach a very large ``z``. The tangent
    avoids overflow while keeping a gradient that pulls the patient back.

    Args:
        z: Any tensor.

    Returns:
        Tensor of the same shape.

    Example:
        >>> _exp_linearized(torch.zeros(2))
        tensor([1., 1.])
    """
    return torch.exp(z.clamp(max=_MAX_Z)) * (1.0 + (z - _MAX_Z).clamp_min(0.0))


def weibull_individual_losses(
    log_scale: Tensor,
    log_sigma: Tensor,
    duration: Tensor,
    event: Tensor,
) -> Tensor:
    """Per-patient Weibull negative log-likelihood of ``log T``.

    Each value depends only on that patient's inputs. Above ``z = 30`` the
    exponential continues along its tangent line to avoid overflow.

    Args:
        log_scale: :math:`\\mu`, the log of the Weibull scale, shape ``[n]``.
        log_sigma: :math:`\\log \\sigma`, minus the log of the Weibull shape,
            shape ``[n]`` or a scalar.
        duration: Positive observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.

    Returns:
        Losses of shape ``[n]``. They can be negative.

    Raises:
        ValueError: If a duration is not positive.

    Examples:
        >>> import torch
        >>> from pyhealth.models import weibull_individual_losses
        >>> zero = torch.zeros(2)
        >>> weibull_individual_losses(
        ...     zero, zero, torch.ones(2), torch.tensor([1.0, 0.0])
        ... ).tolist()
        [1.0, 1.0]
    """
    if not bool((duration > 0).all()):
        raise ValueError("durations must be positive")
    z = (duration.log() - log_scale) * torch.exp(-log_sigma)
    return _exp_linearized(z) - event * (z - log_sigma)


def weibull_time_scale(
    duration: Tensor, event: Tensor, min_duration: float = 0.5
) -> float:
    """Total follow-up time divided by the number of events.

    This is the maximum likelihood mean of an exponential model. Pass the value
    computed on the **training** patients as ``time_scale`` of
    :class:`DROWeibullAFT`, so that training starts near the right time range
    whatever the unit of time.

    Args:
        duration: Observed times.
        event: Event indicators of the same shape.
        min_duration: Shorter times are raised to this value.

    Returns:
        A positive number in the unit of ``duration``.

    Examples:
        >>> import torch
        >>> from pyhealth.models import weibull_time_scale
        >>> weibull_time_scale(torch.tensor([2.0, 4.0]), torch.tensor([1.0, 0.0]))
        6.0
    """
    duration = torch.as_tensor(duration, dtype=torch.float64).clamp_min(min_duration)
    events = torch.as_tensor(event, dtype=torch.float64).sum().clamp_min(1.0)
    return float(duration.sum() / events)


class DROWeibullAFT(BaseModel):
    """Linear or MLP Weibull survival model with an average or DRO loss.

    ``alpha=None`` is maximum likelihood (the baseline). Otherwise the DRO
    objective is applied to the per-patient losses. Like
    :class:`~pyhealth.models.DROCox`, the loss never reads sensitive
    attributes, and :func:`~pyhealth.models.fit_dro_cox` trains the model.

    Training starts from the same exponential model for every patient: the
    output layer is initialized to zero.

    By default the network outputs both :math:`\\mu(x)` and
    :math:`\\log \\sigma(x)`. With ``shared_shape=True`` all patients share one
    learned :math:`\\sigma`, which is the classic AFT model.

    The returned ``logit`` is a risk score, minus the log of the predicted
    median survival time, so higher means earlier events. It is not a Cox log
    hazard ratio: use it for ranking metrics (c-index, concordance imparity),
    not for :func:`~pyhealth.metrics.survival.group_fairness`.

    Args:
        dataset: SampleDataset with a dense feature vector, a duration and an
            event indicator.
        alpha: Assumed smallest group share, or ``None``.
        hidden_dim: Hidden units, or ``None`` for a linear model.
        shared_shape: Learn one shape for everyone.
        time_scale: Time unit used inside the model, ideally
            :func:`weibull_time_scale` of the training patients. It changes only
            the starting point of training.
        min_duration: Observed times below this are raised to it, because the
            Weibull likelihood needs positive times. FLC has deaths on day 0.
        feature_key: Batch key of the features.
        duration_key: Batch key of the observed times.
        event_key: Batch key of the event indicators.

    Raises:
        ValueError: For invalid arguments or missing dataset keys.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import DROWeibullAFT
        >>> samples = [
        ...     {"patient_id": str(i), "features": [float(i), 1.0],
        ...      "duration": [float(i + 1)], "event": [float(i % 2)]}
        ...     for i in range(8)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"features": "tensor"},
        ...     output_schema={"duration": "tensor", "event": "tensor"},
        ... )
        >>> model = DROWeibullAFT(dataset, alpha=0.5, time_scale=4.0)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=8)))
        >>> output = model(**batch)
        >>> tuple(output["logit"].shape), output["loss"].ndim
        ((8, 1), 0)
        >>> model.survival(batch["features"], torch.tensor([1.0, 5.0])).shape
        torch.Size([8, 2])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        alpha: float | None = 0.15,
        hidden_dim: int | None = None,
        shared_shape: bool = False,
        time_scale: float = 1.0,
        min_duration: float = 0.5,
        feature_key: str = "features",
        duration_key: str = "duration",
        event_key: str = "event",
    ) -> None:
        """Validate the options and build the network. See the class docstring.

        Args:
            dataset: Sample dataset with a feature input and the duration and
                event outputs.
            alpha: DRO level in (0, 1), or None for maximum likelihood.
            hidden_dim: Hidden units of a two-layer network, or None for linear.
            shared_shape: Whether all patients share one shape parameter.
            time_scale: Typical time, in the unit of the data.
            min_duration: Floor applied to observed times.
            feature_key: Input key of the features.
            duration_key: Output key of the observed times.
            event_key: Output key of the event indicators.

        Example:
            >>> model = DROWeibullAFT(dataset, alpha=0.5, time_scale=3.0)
        """
        super().__init__(dataset)
        if alpha is not None and not 0 < alpha < 1:
            raise ValueError("alpha must be None or strictly between 0 and 1")
        if hidden_dim is not None and hidden_dim < 1:
            raise ValueError("hidden_dim must be None or positive")
        if not (time_scale > 0 and math.isfinite(time_scale)):
            raise ValueError("time_scale must be positive and finite")
        if not min_duration > 0:
            raise ValueError("min_duration must be positive")
        if feature_key not in self.feature_keys:
            raise ValueError(f"dataset has no input {feature_key!r}")
        for key in (duration_key, event_key):
            if key not in self.label_keys:
                raise ValueError(f"dataset has no output {key!r}")
        self.alpha = alpha
        self.shared_shape = shared_shape
        self.min_duration = min_duration
        self.feature_key = feature_key
        self.duration_key = duration_key
        self.event_key = event_key
        self.register_buffer("log_time_scale", torch.tensor(math.log(time_scale)))
        width = dataset[0][feature_key].numel()
        outputs = 1 if shared_shape else 2
        if hidden_dim is None:
            self.network = nn.Linear(width, outputs)
            last = self.network
        else:
            last = nn.Linear(hidden_dim, outputs)
            self.network = nn.Sequential(nn.Linear(width, hidden_dim), nn.ReLU(), last)
        # Start every patient at mu = log(time_scale) and sigma = 1. Random
        # output weights times extreme features can make the first losses huge.
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if shared_shape:
            self.log_sigma = nn.Parameter(torch.zeros(()))

    def weibull_parameters(self, features: Tensor) -> tuple[Tensor, Tensor]:
        r"""Return :math:`\mu` and :math:`\log \sigma` for each patient.

        Args:
            features: Shape ``[n, d]``.

        Returns:
            Two tensors of shape ``[n]``; ``mu`` is in the unit of the
            observed times.

        Raises:
            ValueError: For non-finite features.

        Example:
            >>> model = DROWeibullAFT(dataset)
            >>> mu, log_sigma = model.weibull_parameters(batch["features"])
            >>> mu.shape
            torch.Size([5])
        """
        features = features.to(self.device).float()
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite; impute missing values first")
        output = self.network(features)
        log_scale = output[:, 0] + self.log_time_scale
        if self.shared_shape:
            log_sigma = self.log_sigma.expand_as(log_scale)
        else:
            log_sigma = output[:, 1]
        return log_scale, log_sigma.clamp(*_LOG_SIGMA_RANGE)

    def survival(self, features: Tensor, times: Tensor) -> Tensor:
        """Predicted probability of surviving beyond each time.

        Args:
            features: Shape ``[n, d]``.
            times: Positive times, shape ``[t]``, in the unit of the data.

        Returns:
            Probabilities of shape ``[n, t]``.

        Raises:
            ValueError: If a time is not positive.

        Example:
            >>> model = DROWeibullAFT(dataset)
            >>> model.survival(batch["features"], torch.tensor([1.0, 2.0])).shape
            torch.Size([5, 2])
        """
        times = times.to(self.device).float().reshape(-1)
        if not bool((times > 0).all()):
            raise ValueError("times must be positive")
        log_scale, log_sigma = self.weibull_parameters(features)
        z = (times.log()[None, :] - log_scale[:, None]) * torch.exp(-log_sigma)[:, None]
        return torch.exp(-torch.exp(z.clamp(max=_MAX_Z)))

    def forward(self, **kwargs: Any) -> dict[str, Tensor]:
        """Score a batch and, when labels are present, compute the loss.

        Args:
            **kwargs: Batch holding the features ``[n, d]`` and optionally the
                durations and events ``[n, 1]``.

        Returns:
            ``logit`` and ``y_prob``, both the risk score ``[n, 1]`` (higher
            means earlier events; not a probability). With labels also
            ``loss`` and ``y_true`` ``[n, 2]`` holding duration and event.

        Raises:
            ValueError: For non-finite features, negative durations or only one
                label.

        Example:
            >>> output = DROWeibullAFT(dataset, alpha=0.5)(**batch)
            >>> output["logit"].shape
            torch.Size([5, 1])
        """
        log_scale, log_sigma = self.weibull_parameters(kwargs[self.feature_key])
        # Log of the median: mu + sigma * log(log 2).
        risk = -(log_scale + torch.exp(log_sigma) * math.log(math.log(2.0)))
        output = {"logit": risk[:, None], "y_prob": risk[:, None]}
        has_time, has_event = self.duration_key in kwargs, self.event_key in kwargs
        if not has_time and not has_event:
            return output
        if not (has_time and has_event):
            raise ValueError("Give both duration and event, or neither")
        duration = kwargs[self.duration_key].to(self.device).float().reshape(-1)
        event = kwargs[self.event_key].to(self.device).float().reshape(-1)
        if not bool((duration >= 0).all()):
            raise ValueError("durations must be finite and not negative")
        losses = weibull_individual_losses(
            log_scale, log_sigma, duration.clamp_min(self.min_duration), event
        )
        if self.alpha is None:
            output["loss"] = losses.mean()
        else:
            output["loss"] = _dro_loss(losses, self.alpha, self.training)
        output["y_true"] = torch.stack([duration, event], dim=1)
        return output
