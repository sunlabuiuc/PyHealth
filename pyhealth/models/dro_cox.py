# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Hu and Chen, Distributionally Robust Survival Analysis: A Novel Fairness Loss
# Without Demographics, 2022. https://arxiv.org/abs/2211.10508
"""DRO-COX and DRO-COX (SPLIT): Cox models trained for worst-case groups.

An ordinary Cox model minimizes an average loss, which can hide poor results
for a small group. These models minimize the chi-square distributionally robust
(DRO) upper bound on the loss of any group whose share is at least ``alpha``,
without being told what the groups are (equation numbers follow the paper):

.. math::

    L(\\theta, \\eta) = C \\sqrt{\\frac{1}{n} \\sum_i [\\ell_i(\\theta) - \\eta]_+^2}
    + \\eta, \\qquad C = \\sqrt{2 (1/\\alpha - 1)^2 + 1}

* **DRO-COX** uses the usual per-patient Cox loss (eq. 3). Each loss depends on
  the patient's whole risk set, so the DRO guarantee does not formally apply.
* **DRO-COX (SPLIT)** splits training patients into D1 and D2. A patient's risk
  set is that patient plus the other half (eq. 8), and the two directions are
  added, each with its own ``eta`` (eq. 9).
"""

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from sklearn.model_selection import train_test_split
from torch import Tensor, nn

from ..datasets import SampleDataset
from ..metrics.survival import concordance_index
from .base_model import BaseModel


def cox_individual_losses(
    risk: Tensor,
    duration: Tensor,
    event: Tensor,
    reference_risk: Tensor | None = None,
    reference_duration: Tensor | None = None,
) -> Tensor:
    """Negative log partial likelihood of each patient.

    Without a reference set, patient ``i`` is compared with every patient in
    the batch observed for at least as long, including ties and ``i`` (eq. 3).
    With a reference set, the risk set is ``i`` plus the reference patients
    observed for at least as long (eq. 8). Censored patients have loss 0.

    Args:
        risk: Log hazard ratios, shape ``[n]``.
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        reference_risk: Optional log hazard ratios of the other half, ``[m]``.
        reference_duration: Its observed times, ``[m]``.

    Returns:
        Per-patient losses, shape ``[n]``, in the input order.

    Raises:
        ValueError: If only one reference argument is given.

    Examples:
        >>> import torch
        >>> from pyhealth.models import cox_individual_losses
        >>> losses = cox_individual_losses(
        ...     torch.zeros(3), torch.tensor([1.0, 2.0, 3.0]), torch.ones(3))
        >>> [round(x, 4) for x in losses.tolist()]  # log 3, log 2, log 1
        [1.0986, 0.6931, 0.0]
    """
    if (reference_risk is None) != (reference_duration is None):
        raise ValueError("Give both reference_risk and reference_duration, or neither")
    risk = risk.reshape(-1)
    duration = duration.reshape(-1)
    event = event.reshape(-1).to(risk.dtype)
    split = reference_risk is not None
    pool_risk = reference_risk.reshape(-1) if split else risk
    pool_time = reference_duration.reshape(-1) if split else duration

    # Sort the pool from longest to shortest time: every risk set is a prefix.
    order = torch.argsort(pool_time, descending=True)
    prefix = torch.logcumsumexp(pool_risk[order], dim=0)
    # Size of each patient's prefix, counting every tied time.
    size = torch.searchsorted(
        -pool_time[order].contiguous(), -duration.contiguous(), right=True
    )
    if split:
        # Index 0 stands for an empty reference risk set, log(0).
        prefix = torch.cat([prefix.new_full((1,), -math.inf), prefix])
        log_denominator = torch.logsumexp(torch.stack([risk, prefix[size]]), dim=0)
    else:
        log_denominator = prefix[size - 1]
    return (log_denominator - risk) * event


def chi_square_dro_loss(losses: Tensor, alpha: float) -> Tensor:
    """Worst-case risk of per-sample losses over a chi-square ball (eq. 7).

    The inner minimization over ``eta`` is convex and solved by bisection.
    ``eta`` is then held fixed, so the gradient flows only through losses above
    it. Smaller ``alpha`` concentrates the objective on fewer, larger losses.

    When the share of samples tied at the largest loss is at least ``1 / C**2``,
    the minimum is that largest loss. This happens for any batch of at most
    ``C**2`` samples (163 at ``alpha=0.1``), so train on large batches.

    Args:
        losses: Non-empty per-sample losses, shape ``[n]``.
        alpha: Assumed smallest group share, strictly between 0 and 1.

    Returns:
        Scalar loss, never below the mean of ``losses``.

    Raises:
        ValueError: For an empty input or ``alpha`` outside (0, 1).

    Examples:
        >>> import torch
        >>> from pyhealth.models import chi_square_dro_loss
        >>> losses = torch.tensor([0.0, 0.0, 0.0, 4.0])
        >>> chi_square_dro_loss(losses, alpha=0.5).item() > losses.mean().item()
        True
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    losses = losses.reshape(-1)
    if losses.numel() == 0:
        raise ValueError("losses must not be empty")
    c = math.sqrt(2 * (1 / alpha - 1) ** 2 + 1)

    with torch.no_grad():
        values = losses.double()
        high = values.max().item()
        tied = values == high
        at_maximum = c * c * tied.double().mean().item() >= 1
    if at_maximum:
        # Outside no_grad: the gradient is shared by the tied largest losses.
        return losses[tied].mean()

    with torch.no_grad():
        # Below `low` the objective is still decreasing in eta.
        spread = values.std(unbiased=False).item() / math.sqrt(c * c - 1)
        low = min(values.min().item(), values.mean().item() - spread) - 1.0
        for _ in range(100):
            eta = (low + high) / 2
            excess = torch.relu(values - eta)
            rms = excess.square().mean().sqrt().item()
            if rms > 0 and 1 - c * excess.mean().item() / rms < 0:
                low = eta
            else:
                high = eta
        eta = (low + high) / 2

    excess = torch.relu(losses - eta)
    return c * torch.linalg.vector_norm(excess) / math.sqrt(losses.numel()) + eta


def _dro_loss(losses: Tensor, alpha: float, training: bool) -> Tensor:
    """DRO loss that warns when a training batch is too small for ``alpha``.

    Args:
        losses: Per-patient losses, shape ``[n]``.
        alpha: DRO level in (0, 1).
        training: Whether to warn about a small batch.

    Returns:
        Scalar DRO loss.

    Example:
        >>> _dro_loss(torch.tensor([1.0, 3.0]), 0.5, training=False).item() >= 2.0
        True
    """
    c_squared = 2 * (1 / alpha - 1) ** 2 + 1
    if training and losses.numel() <= c_squared:
        warnings.warn(
            f"{losses.numel()} samples at alpha={alpha} reduce the DRO "
            "loss to the single largest loss; use a larger batch",
            stacklevel=3,
        )
    return chi_square_dro_loss(losses, alpha)


def dro_cox_split_ids(
    train_ids: Sequence[str], events: Sequence[float], seed: int = 7
) -> tuple[list[str], list[str]]:
    """Halve the training patients into D1 and D2, stratified on the event.

    Args:
        train_ids: Unique training patient identifiers.
        events: Matching event indicators.
        seed: Random seed. Input order does not matter.

    Returns:
        ``(d1_ids, d2_ids)``. With an odd count D2 gets the extra patient.

    Raises:
        ValueError: For duplicate IDs, mismatched lengths, or classes too
            small to stratify.

    Examples:
        >>> from pyhealth.models import dro_cox_split_ids
        >>> d1, d2 = dro_cox_split_ids([str(i) for i in range(10)], [0, 1] * 5)
        >>> len(d1), len(d2), set(d1) & set(d2)
        (5, 5, set())
    """
    ids = [str(i) for i in train_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("train_ids must be unique")
    if len(events) != len(ids):
        raise ValueError("events must match train_ids in length")
    pairs = sorted(zip(ids, (int(e) for e in events)))
    d1, d2 = train_test_split(
        [p[0] for p in pairs],
        test_size=0.5,
        stratify=[p[1] for p in pairs],
        random_state=seed,
    )
    return d1, d2


class DROCox(BaseModel):
    """Linear or MLP Cox model with an average, DRO or split DRO loss.

    =================  ==========  =========
    Method             ``alpha``   ``d1_ids``
    =================  ==========  =========
    Cox (baseline)     ``None``    ``None``
    DRO-COX            in (0, 1)   ``None``
    DRO-COX (SPLIT)    in (0, 1)   D1 IDs
    =================  ==========  =========

    ``hidden_dim=None`` gives a linear score without intercept. An integer
    gives the paper's two-layer ReLU network (24 units for DeepSurv).

    The paper trains on the **full training set in one batch** with Adam for 500
    iterations: use :func:`fit_dro_cox`, or ``Trainer`` with
    ``batch_size=len(train_dataset)`` and ``epochs=500``. Smaller batches change
    both the Cox risk sets and the DRO objective.

    The dataset's output processors are plain tensors, so :attr:`mode` is
    ``None`` and ``Trainer`` reports only the loss. Score the returned risks
    with :mod:`pyhealth.metrics.survival`.

    With ``d1_ids``, batch patients listed there form D1 and all others D2. A
    training batch needs both. In evaluation mode, a batch lacking either half
    (such as validation data) is scored with the unsplit DRO-COX loss, which is
    not comparable with the training loss.

    Sensitive attributes are never read by the loss. Extra batch fields such as
    ``age_group`` are ignored.

    Args:
        dataset: SampleDataset with a dense feature vector, a duration and an
            event indicator, for example from
            :class:`~pyhealth.tasks.SurvivalFairnessFLC`.
        alpha: Assumed smallest group share, or ``None`` for ordinary Cox. The
            paper tunes over 0.1, 0.15, 0.2, 0.3, 0.4 and 0.5.
        hidden_dim: Hidden units, or ``None`` for a linear model.
        d1_ids: Patient IDs in D1; supplying them selects the split method. See
            :func:`dro_cox_split_ids`.
        feature_key: Batch key of the features.
        duration_key: Batch key of the observed times.
        event_key: Batch key of the event indicators.
        l2: Strength of a ridge penalty, ``l2 * sum(w ** 2)`` over the weight
            matrices (not the biases), added to the loss. 0 (default) adds
            nothing. With ``alpha=None`` this gives L2-penalized Cox, a control
            for how much of DRO-COX's effect is shrinkage.

    Raises:
        ValueError: For invalid arguments or missing dataset keys.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import DROCox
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
        >>> model = DROCox(dataset, alpha=0.5, hidden_dim=24)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=8)))
        >>> output = model(**batch)
        >>> tuple(output["logit"].shape), output["loss"].ndim
        ((8, 1), 0)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        alpha: float | None = 0.15,
        hidden_dim: int | None = None,
        d1_ids: Iterable[str] | None = None,
        feature_key: str = "features",
        duration_key: str = "duration",
        event_key: str = "event",
        l2: float = 0.0,
    ) -> None:
        """Validate the options and build the network. See the class docstring.

        Args:
            dataset: Sample dataset with a feature input and the duration and
                event outputs.
            alpha: DRO level in (0, 1), or None for the average Cox loss.
            hidden_dim: Hidden units of a two-layer network, or None for linear.
            d1_ids: Patient IDs of D1, which selects the split method.
            feature_key: Input key of the features.
            duration_key: Output key of the observed times.
            event_key: Output key of the event indicators.
            l2: Ridge penalty on the weights.

        Example:
            >>> model = DROCox(dataset, alpha=0.5)
        """
        super().__init__(dataset)
        if alpha is not None and not 0 < alpha < 1:
            raise ValueError("alpha must be None or strictly between 0 and 1")
        if hidden_dim is not None and hidden_dim < 1:
            raise ValueError("hidden_dim must be None or positive")
        if d1_ids is not None and alpha is None:
            raise ValueError("The split method needs an alpha")
        if not 0 <= l2 < math.inf:
            raise ValueError("l2 must be a non-negative number")
        if feature_key not in self.feature_keys:
            raise ValueError(f"dataset has no input {feature_key!r}")
        for key in (duration_key, event_key):
            if key not in self.label_keys:
                raise ValueError(f"dataset has no output {key!r}")
        self.alpha = alpha
        self.l2 = float(l2)
        self.d1_ids = None if d1_ids is None else frozenset(str(i) for i in d1_ids)
        if self.d1_ids is not None and not self.d1_ids:
            raise ValueError("d1_ids must not be empty")
        self.feature_key = feature_key
        self.duration_key = duration_key
        self.event_key = event_key
        width = dataset[0][feature_key].numel()
        if hidden_dim is None:
            self.network = nn.Linear(width, 1, bias=False)
        else:
            self.network = nn.Sequential(
                nn.Linear(width, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
            )

    def forward(self, **kwargs: Any) -> dict[str, Tensor]:
        """Score a batch and, when labels are present, compute the loss.

        Args:
            **kwargs: Batch holding the features ``[n, d]``, optionally the
                durations and events ``[n, 1]``, and ``patient_id`` for the
                split method.

        Returns:
            ``logit`` and ``y_prob``, both the log hazard ratio ``[n, 1]``
            (higher means earlier events; not a probability). With labels also
            ``loss`` and ``y_true`` ``[n, 2]`` holding duration and event.

        Raises:
            ValueError: For non-finite features, only one label, or a split
                training batch without both D1 and D2 patients.

        Example:
            >>> output = DROCox(dataset, alpha=0.5)(**batch)
            >>> sorted(output)
            ['logit', 'loss', 'y_prob', 'y_true']
        """
        features = kwargs[self.feature_key].to(self.device).float()
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite; impute missing values first")
        logit = self.network(features)
        output = {"logit": logit, "y_prob": logit}
        has_time, has_event = self.duration_key in kwargs, self.event_key in kwargs
        if not has_time and not has_event:
            return output
        if not (has_time and has_event):
            raise ValueError("Give both duration and event, or neither")
        duration = kwargs[self.duration_key].to(self.device).float().reshape(-1)
        event = kwargs[self.event_key].to(self.device).float().reshape(-1)
        output["loss"] = self._loss(
            logit.reshape(-1), duration, event, kwargs.get("patient_id")
        )
        if self.l2:
            output["loss"] = output["loss"] + self.l2 * sum(
                p.square().sum() for p in self.network.parameters() if p.dim() > 1
            )
        output["y_true"] = torch.stack([duration, event], dim=1)
        return output

    def _loss(
        self,
        risk: Tensor,
        duration: Tensor,
        event: Tensor,
        patient_ids: Sequence | None,
    ) -> Tensor:
        """Average, DRO or split DRO loss of one batch, without the penalty.

        Args:
            risk: Log hazard ratios, shape ``[n]``.
            duration: Observed times, shape ``[n]``.
            event: Event indicators, shape ``[n]``.
            patient_ids: Patient IDs, needed only by the split method.

        Returns:
            Scalar loss.

        Example:
            >>> model = DROCox(dataset, alpha=None)
            >>> risk = model(features=batch["features"])["logit"].reshape(-1)
            >>> time, event = batch["duration"].reshape(-1), batch["event"].reshape(-1)
            >>> model._loss(risk, time, event, None).ndim
            0
        """
        if self.d1_ids is not None:
            if patient_ids is None:
                raise ValueError("The split method needs patient_id in the batch")
            first = torch.tensor(
                [str(i) in self.d1_ids for i in patient_ids], device=risk.device
            )
            if first.any() and not first.all():
                total = risk.new_zeros(())
                for own, other in ((first, ~first), (~first, first)):
                    losses = cox_individual_losses(
                        risk[own],
                        duration[own],
                        event[own],
                        risk[other],
                        duration[other],
                    )
                    total = total + self._dro(losses)
                return total
            if self.training:
                raise ValueError(
                    "A split training batch needs patients from both D1 and D2; "
                    "use one batch holding the whole training set"
                )
        losses = cox_individual_losses(risk, duration, event)
        if self.alpha is None:
            # Ordinary Cox: average over observed events.
            return losses.sum() / event.sum().clamp_min(1.0)
        return self._dro(losses)

    def _dro(self, losses: Tensor) -> Tensor:
        """DRO loss of per-patient losses at this model's ``alpha``.

        Args:
            losses: Per-patient losses, shape ``[n]``.

        Returns:
            Scalar DRO loss.

        Example:
            >>> DROCox(dataset, alpha=0.5)._dro(torch.ones(5)).item()
            1.0
        """
        return _dro_loss(losses, self.alpha, self.training)


def fit_dro_cox(
    model: BaseModel,
    train_batch: Mapping,
    lr: float = 0.01,
    iterations: int = 500,
    val_batch: Mapping | None = None,
    eval_every: int = 10,
) -> list[dict]:
    """Train a DRO survival model with full-batch Adam.

    Works with :class:`DROCox` and
    :class:`~pyhealth.models.DROWeibullAFT`.

    Every iteration is one Adam step on the loss of the whole training batch,
    as in the paper. There is no early stopping and no weight decay, and the
    model keeps the weights of the last iteration. ``val_batch`` is only
    monitored: it never changes the training.

    Set the random seed (``torch.manual_seed``) before building the model to
    make the initial weights, and so the run, repeatable.

    Args:
        model: Model to train in place.
        train_batch: The whole training set as one batch holding the features,
            durations and events, plus ``patient_id`` for the split method.
        lr: Adam learning rate. The paper tunes over 0.01, 0.001 and 0.0001.
        iterations: Number of Adam steps.
        val_batch: Optional validation batch with the same keys, for tracking
            the c-index.
        eval_every: With ``val_batch``, score it every this many iterations and
            after the last one.

    Returns:
        One record per iteration with ``iteration`` (from 1) and ``loss``, the
        training loss before that iteration's update. Evaluated iterations also
        have ``val_c_index``, measured after the update. The model is left in
        evaluation mode.

    Raises:
        ValueError: For invalid arguments or a batch without labels.
        RuntimeError: If the loss stops being finite.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import DROCox, fit_dro_cox
        >>> samples = [
        ...     {"patient_id": str(i), "features": [float(i) / 8, 1.0],
        ...      "duration": [float(8 - i)], "event": [1.0]}
        ...     for i in range(8)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"features": "tensor"},
        ...     output_schema={"duration": "tensor", "event": "tensor"},
        ... )
        >>> batch = next(iter(get_dataloader(dataset, batch_size=8)))
        >>> _ = torch.manual_seed(0)
        >>> model = DROCox(dataset, alpha=0.5)
        >>> history = fit_dro_cox(model, batch, iterations=20, val_batch=batch)
        >>> len(history), history[-1]["loss"] < history[0]["loss"]
        (20, True)
        >>> history[-1]["val_c_index"]
        1.0
    """
    if not lr > 0:
        raise ValueError("lr must be positive")
    if iterations < 1 or eval_every < 1:
        raise ValueError("iterations and eval_every must be at least 1")
    for batch in (train_batch, val_batch):
        if batch is None:
            continue
        for key in (model.duration_key, model.event_key):
            if key not in batch:
                raise ValueError(f"each batch needs {key!r}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    model.train()
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad()
        loss = model(**train_batch)["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"loss is {loss.item()} at iteration {iteration}; "
                "try a smaller learning rate"
            )
        loss.backward()
        optimizer.step()
        record = {"iteration": iteration, "loss": loss.item()}
        if val_batch is not None and (
            iteration % eval_every == 0 or iteration == iterations
        ):
            record["val_c_index"] = _batch_c_index(model, val_batch)
            model.train()
        history.append(record)
    model.eval()
    return history


def _batch_c_index(model: BaseModel, batch: Mapping) -> float:
    """C-index of the model's risks on a labeled batch.

    Args:
        model: Model with ``feature_key``, ``duration_key`` and ``event_key``.
        batch: Labeled batch.

    Returns:
        Concordance index of the predicted risks.

    Example:
        >>> 0.0 <= _batch_c_index(DROCox(dataset), batch) <= 1.0
        True
    """
    model.eval()
    with torch.no_grad():
        risk = model(**{model.feature_key: batch[model.feature_key]})["logit"]
    return concordance_index(
        batch[model.duration_key].cpu().numpy(),
        batch[model.event_key].cpu().numpy(),
        risk.reshape(-1).cpu().numpy(),
    )
