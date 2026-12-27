"""FedWeight: federated learning that re-weights patients toward a target site.

Hospitals see different patients, so a model averaged over source hospitals
can fit a target hospital poorly. FedWeight trains a density estimator at the
target and sends it to each source. A source weights each of its patients by
how likely the patient is at the target compared with at the source, and
trains on that weighted loss; the target averages the sources' models as in
FedAvg. Only model parameters cross sites, never patient data.

Paper:
    Zhu H., Bai J., Li N., et al. FedWeight: mitigating covariate shift of
    federated learning on electronic health records data through patients
    re-weighting. npj Digital Medicine 8, 286 (2025).
    https://doi.org/10.1038/s41746-025-01661-8

Written from the paper's Methods (Eqs. 1-3). The authors' code
(https://github.com/li-lab-mcgill/FedWeight) has no license, so none of it is
copied; where the paper leaves a choice open, the docstrings say which one the
code makes and whether this follows it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn

from pyhealth.datasets import SampleDataset, get_dataloader
from pyhealth.processors import MultiHotProcessor, TensorProcessor

from .base_model import BaseModel


@contextmanager
def _seeded(seed: int | None) -> Iterator[None]:
    """Seeds torch inside the block and restores every generator after it.

    ``torch.manual_seed`` also seeds the CUDA and MPS generators, so their
    states are saved and put back too, not only the CPU's.
    """
    if seed is None:
        yield
        return
    with ExitStack() as stack:
        stack.enter_context(torch.random.fork_rng(devices=[]))
        if torch.cuda.is_available():
            stack.enter_context(
                torch.random.fork_rng(
                    devices=range(torch.cuda.device_count()), device_type="cuda"
                )
            )
        if torch.backends.mps.is_available():
            stack.callback(torch.mps.set_rng_state, torch.mps.get_rng_state())
        torch.manual_seed(seed)
        yield


def _mlp(sizes: Sequence[int]) -> nn.Sequential:
    """Linear layers with ReLU between them, none after the last."""
    layers: list[nn.Module] = []
    for i, (width_in, width_out) in enumerate(pairwise(sizes)):
        if i:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(width_in, width_out))
    return nn.Sequential(*layers)


class FedWeight(BaseModel):
    """FedWeight's predictor: an MLP over a patient's feature vector.

    The features are the dataset's ``multi_hot`` fields (binary columns)
    followed by its ``tensor`` fields (continuous columns), concatenated. The
    density estimators of :class:`DensityVAE` read the same vector, from
    :meth:`features`. The default hidden sizes are the paper's mortality model.

    :meth:`forward` takes an optional ``sample_weight`` per sample and returns
    the batch mean of weight times binary cross-entropy, the paper's local
    objective (Eq. 2). Without it, it is an ordinary classifier that trains
    with :class:`~pyhealth.trainer.Trainer`. Federated training is
    :func:`train_fedweight`.

    Build it, and the sites, from one dataset (split it with
    ``dataset.subset``), so that every site has the same features. The paper
    gets the same effect by mapping every hospital's drugs to a shared panel.

    Args:
        dataset: A dataset with a binary label and only ``multi_hot`` and
            ``tensor`` inputs, such as one from
            :class:`~pyhealth.tasks.FedWeightMortalityEICU`.
        hidden_dims: Hidden layer sizes.

    Raises:
        ValueError: If the label is not binary, there are no inputs, or a
            hidden size is not positive.
        TypeError: If an input is neither ``multi_hot`` nor ``tensor``.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import FedWeight
        >>> samples = [
        ...     {"patient_id": f"p{i}", "codes": ["a", "b"][: i % 2 + 1],
        ...      "labs": [float(i), 1.0], "label": i % 2}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples,
        ...     input_schema={"codes": "multi_hot", "labs": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = FedWeight(dataset, hidden_dims=(8,))
        >>> model.n_binary, model.n_features
        (2, 4)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> model(**batch)["y_prob"].shape
        torch.Size([4, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dims: Sequence[int] = (16, 16),
    ) -> None:
        super().__init__(dataset=dataset)
        if self.mode != "binary":
            raise ValueError(
                f"FedWeight predicts a binary label, but the dataset's is {self.mode}."
            )
        if any(width < 1 for width in hidden_dims):
            raise ValueError(f"hidden_dims must be positive, got {list(hidden_dims)}.")
        self.binary_keys: list[str] = []
        self.continuous_keys: list[str] = []
        widths: dict[str, int] = {}
        for key in self.feature_keys:
            processor = dataset.input_processors[key]
            if isinstance(processor, MultiHotProcessor):
                self.binary_keys.append(key)
                widths[key] = processor.size()
            elif isinstance(processor, TensorProcessor):
                self.continuous_keys.append(key)
                widths[key] = int(dataset[0][key].numel())
            else:
                raise TypeError(
                    f"FedWeight reads 'multi_hot' and 'tensor' inputs; {key!r} "
                    f"has {type(processor).__name__}."
                )
        self.n_binary = sum(widths[key] for key in self.binary_keys)
        self.n_features = self.n_binary + sum(
            widths[key] for key in self.continuous_keys
        )
        if self.n_features == 0:
            raise ValueError("FedWeight needs at least one input feature.")
        self.label_key = self.label_keys[0]
        self.mlp = _mlp([self.n_features, *hidden_dims, 1])
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def features(self, **kwargs: Any) -> torch.Tensor:
        """Concatenates a batch's inputs, binary columns first.

        Args:
            **kwargs: A batch with the dataset's input fields.

        Returns:
            The feature matrix, ``[B, n_features]``.
        """
        parts = [
            kwargs[key]
            .to(self.device, dtype=torch.float32)
            .reshape(len(kwargs[key]), -1)
            for key in (*self.binary_keys, *self.continuous_keys)
        ]
        x = torch.cat(parts, dim=1)
        if x.size(1) != self.n_features:
            raise ValueError(
                f"The batch gives {x.size(1)} features, not the {self.n_features} "
                "the model was built with; every input must have a fixed width."
            )
        return x

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the logits of a feature matrix, ``[B, 1]``."""
        return self.mlp(x)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Computes the (optionally weighted) loss and probabilities.

        Args:
            **kwargs: A batch, optionally with ``sample_weight`` of shape
                ``[B]``.

        Returns:
            A dictionary with ``loss``, ``y_prob``, ``y_true`` and ``logit``.
        """
        logit = self.logits(self.features(**kwargs))
        results = {"y_prob": torch.sigmoid(logit), "logit": logit}
        # Inference batches may come without labels; loss needs them.
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device, dtype=torch.float32)
            y_true = y_true.reshape(logit.shape)
            weight = kwargs.get("sample_weight")
            if weight is not None:
                weight = weight.to(self.device, dtype=torch.float32).reshape(logit.shape)
            results["loss"] = weighted_bce(logit, y_true, weight)
            results["y_true"] = y_true
        return results


def weighted_bce(
    logit: torch.Tensor, y_true: torch.Tensor, weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Batch mean of weight times binary cross-entropy (the paper's Eq. 2).

    As in the authors' code, it divides by the batch size, not by the sum of
    the weights.

    Args:
        logit: Logits.
        y_true: Labels, 0 or 1, shaped like ``logit``.
        weight: Per-sample weights shaped like ``logit``, or ``None`` for 1.

    Returns:
        The loss, a scalar.

    Examples:
        >>> import torch
        >>> from pyhealth.models.fedweight import weighted_bce
        >>> logit = torch.zeros(2, 1)
        >>> y = torch.tensor([[1.0], [0.0]])
        >>> round(weighted_bce(logit, y, torch.tensor([[2.0], [0.0]])).item(), 4)
        0.6931
    """
    loss = F.binary_cross_entropy_with_logits(logit, y_true, reduction="none")
    if weight is not None:
        loss = loss * weight
    return loss.mean()


class DensityVAE(nn.Module):
    """A VAE that scores how likely a feature vector is, for FedWeight.

    The paper estimates each site's density with a VAE, MADE or VQ-VAE and
    takes the evidence lower bound as the VAE's log density. This is the VAE.
    As in the authors' code, binary columns are scored with cross-entropy and
    continuous ones with squared error, each averaged over its columns, plus
    the KL term averaged over the latent dimensions. The averages temper the
    density ratio, which a sum over hundreds of columns would make extreme.
    The default sizes are those of the authors' eICU runs.

    Args:
        n_binary: Number of binary columns, which come first.
        n_continuous: Number of continuous columns.
        hidden_dims: Hidden layer sizes of the encoder; the decoder mirrors
            them.
        latent_dim: Latent size.

    Raises:
        ValueError: If there are no columns or a size is not positive.

    Examples:
        >>> import torch
        >>> from pyhealth.models import DensityVAE
        >>> x = torch.cat([torch.randint(0, 2, (32, 5)).float(),
        ...                torch.randn(32, 2)], dim=1)
        >>> vae = DensityVAE(n_binary=5, n_continuous=2, latent_dim=2)
        >>> _ = vae.fit(x, epochs=2, seed=0)
        >>> vae.log_density(x).shape
        torch.Size([32])
    """

    def __init__(
        self,
        n_binary: int,
        n_continuous: int,
        hidden_dims: Sequence[int] = (16, 16),
        latent_dim: int = 8,
    ) -> None:
        super().__init__()
        if n_binary < 0 or n_continuous < 0 or n_binary + n_continuous == 0:
            raise ValueError(
                f"Need some columns, got {n_binary} binary and {n_continuous} "
                "continuous."
            )
        if latent_dim < 1 or any(width < 1 for width in hidden_dims):
            raise ValueError("hidden_dims and latent_dim must be positive.")
        self.n_binary = n_binary
        self.n_continuous = n_continuous
        width = n_binary + n_continuous
        self.encoder = _mlp([width, *hidden_dims])
        last = hidden_dims[-1] if hidden_dims else width
        self.mu = nn.Linear(last, latent_dim)
        self.logvar = nn.Linear(last, latent_dim)
        self.decoder = _mlp([latent_dim, *reversed(hidden_dims), width])

    def _hidden(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(x)
        return F.relu(hidden) if len(self.encoder) else hidden

    def _terms(
        self, x: torch.Tensor, sample: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample reconstruction error and KL term."""
        hidden = self._hidden(x)
        mu, logvar = self.mu(hidden), self.logvar(hidden)
        z = mu
        if sample:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        out = self.decoder(z)
        error = x.new_zeros(len(x))
        if self.n_binary:
            error = error + F.binary_cross_entropy_with_logits(
                out[:, : self.n_binary], x[:, : self.n_binary], reduction="none"
            ).mean(dim=1)
        if self.n_continuous:
            error = error + F.mse_loss(
                out[:, self.n_binary :], x[:, self.n_binary :], reduction="none"
            ).mean(dim=1)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=1)
        return error, kl

    def fit(
        self,
        x: torch.Tensor,
        epochs: int = 100,
        lr: float = 5e-5,
        weight_decay: float = 1e-3,
        batch_size: int = 64,
        seed: int | None = None,
    ) -> list[float]:
        """Trains on feature vectors, as in the authors' code.

        Adam, with the learning rate cut tenfold every 45 epochs and the KL
        weight raised by 0.001 per epoch up to 1.

        Args:
            x: Feature vectors, ``[N, n_binary + n_continuous]``.
            epochs: Passes over ``x``.
            lr: Learning rate.
            weight_decay: Adam weight decay.
            batch_size: Batch size.
            seed: Seed for the shuffling and sampling, leaving the global
                random state as it was.

        Returns:
            The mean loss of each epoch.

        Raises:
            ValueError: If ``x`` is empty or has the wrong width, or an
                argument is out of range.
        """
        if (
            x.dim() != 2
            or len(x) == 0
            or x.size(1) != self.n_binary + self.n_continuous
        ):
            raise ValueError(
                f"x must be [N, {self.n_binary + self.n_continuous}] with N > 0, "
                f"got {list(x.shape)}."
            )
        if epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("epochs, batch_size and lr must be positive.")
        device = next(self.parameters()).device
        x = x.to(device, dtype=torch.float32)
        optimizer = torch.optim.Adam(
            self.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=45, gamma=0.1)
        losses = []
        self.train()
        with _seeded(seed):
            for epoch in range(epochs):
                beta = min(0.001 * epoch, 1.0)
                order = torch.randperm(len(x), device=device)
                total = 0.0
                for start in range(0, len(x), batch_size):
                    batch = x[order[start : start + batch_size]]
                    error, kl = self._terms(batch, sample=True)
                    loss = (error + beta * kl).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(batch)
                scheduler.step()
                losses.append(total / len(x))
        self.eval()
        return losses

    @torch.no_grad()
    def log_density(self, x: torch.Tensor) -> torch.Tensor:
        """Returns each row's log-density score, ``[N]``.

        That is minus the averaged reconstruction error and KL term described
        in the class docstring, which stands in for the evidence lower bound.

        It decodes the posterior mean rather than a sample, so the same
        patient always gets the same weight.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        error, kl = self._terms(x.to(device, dtype=torch.float32), sample=False)
        self.train(was_training)
        return -(error + kl)


def density_ratio_weights(
    target: DensityVAE,
    source: DensityVAE,
    x: torch.Tensor,
    lam: float = 1.0,
    max_log_weight: float = 10.0,
) -> torch.Tensor:
    """Weights source patients by their target-to-source density ratio.

    The paper's Eq. 3, ``(p_target(x) / p_source(x)) ** lam``, from the two
    estimators' log densities. The log weight is clipped to
    ``[-max_log_weight, max_log_weight]`` so that one patient cannot overflow
    the loss; the authors' code does not clip.

    Args:
        target: The target site's estimator.
        source: The source site's estimator, trained on ``x``'s site.
        x: The source site's feature vectors.
        lam: The paper's lambda, how strongly to re-weight; 0 gives FedAvg.
        max_log_weight: Clip on the absolute log weight.

    Returns:
        One weight per row of ``x``.

    Raises:
        ValueError: If ``lam`` is negative or ``max_log_weight`` is not
            positive.

    Examples:
        >>> import torch
        >>> from pyhealth.models import DensityVAE
        >>> from pyhealth.models.fedweight import density_ratio_weights
        >>> vae = DensityVAE(n_binary=3, n_continuous=0, latent_dim=2)
        >>> x = torch.randint(0, 2, (4, 3)).float()
        >>> density_ratio_weights(vae, vae, x).tolist()
        [1.0, 1.0, 1.0, 1.0]
    """
    if lam < 0:
        raise ValueError(f"lam must be non-negative, got {lam}.")
    if max_log_weight <= 0:
        raise ValueError(f"max_log_weight must be positive, got {max_log_weight}.")
    log_ratio = target.log_density(x) - source.log_density(x)
    log_weight = (lam * log_ratio).clamp(-max_log_weight, max_log_weight)
    return torch.exp(log_weight)


def fedavg(
    states: Sequence[Mapping[str, torch.Tensor]], sizes: Sequence[int]
) -> dict[str, torch.Tensor]:
    """Averages model states weighted by each site's sample count (Eq. 1).

    Args:
        states: ``state_dict`` of each site's model, all with the same keys.
        sizes: Number of training samples at each site.

    Returns:
        The averaged state.

    Raises:
        ValueError: If there are no states, the counts do not match them, a
            count is negative, or they sum to zero.

    Examples:
        >>> import torch
        >>> from pyhealth.models.fedweight import fedavg
        >>> fedavg([{"w": torch.tensor([0.0])}, {"w": torch.tensor([3.0])}], [2, 1])
        {'w': tensor([1.])}
    """
    if not states or len(states) != len(sizes):
        raise ValueError(
            f"Need one size per state, got {len(states)} states and {len(sizes)} sizes."
        )
    if any(size < 0 for size in sizes) or sum(sizes) == 0:
        raise ValueError(
            f"sizes must be non-negative with a positive sum, got {sizes}."
        )
    total = sum(sizes)
    averaged = {}
    for key, value in states[0].items():
        if not value.is_floating_point():
            averaged[key] = value.clone()
            continue
        # In float64 on the CPU: MPS has no float64.
        averaged[key] = sum(
            state[key].detach().to("cpu", torch.float64) * (size / total)
            for state, size in zip(states, sizes)
        ).to(value.device, value.dtype)
    return averaged


@torch.no_grad()
def _matrix(
    model: FedWeight, dataset: SampleDataset, labels: bool = True
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Features, and labels if asked for, of every sample in index order."""
    xs, ys = [], []
    for batch in get_dataloader(dataset, batch_size=256, shuffle=False):
        xs.append(model.features(**batch))
        if labels:
            ys.append(batch[model.label_key].reshape(-1, 1).to(xs[-1]))
    if not xs:
        empty = torch.empty(0, model.n_features, device=model.device)
        return empty, empty[:, :1] if labels else None
    x = torch.cat(xs)
    if not torch.isfinite(x).all():
        raise ValueError(
            "The features have NaN or infinite values; impute them, e.g. with "
            "the tensor processor's impute_strategy='zero'."
        )
    return x, torch.cat(ys) if labels else None


@torch.no_grad()
def _validate(
    model: FedWeight, x: torch.Tensor, y: torch.Tensor
) -> tuple[float, float]:
    """Average precision and loss on validation features."""
    model.eval()
    logit = model.logits(x)
    loss = weighted_bce(logit, y).item()
    auprc = average_precision_score(y.cpu().numpy(), torch.sigmoid(logit).cpu().numpy())
    return float(auprc), loss


def train_fedweight(
    model: FedWeight,
    sources: Mapping[str, SampleDataset],
    target: SampleDataset,
    val: SampleDataset,
    rounds: int = 100,
    local_epochs: int = 5,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    patience: int = 10,
    reweight: bool = True,
    lam: float = 1.0,
    max_log_weight: float = 10.0,
    vae_kwargs: Mapping[str, Any] | None = None,
    vae_fit_kwargs: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Trains ``model`` across source sites for a target site, as in the paper.

    1. The target fits a :class:`DensityVAE` on ``target``'s features (no
       labels needed) and sends it to the sources. Each source fits its own
       and weights its patients with :func:`density_ratio_weights`.
    2. Each round, every source starts from the global model, trains
       ``local_epochs`` epochs on its weighted loss with a fresh Adam
       optimizer, and sends its model back; the target averages them with
       :func:`fedavg`.
    3. Training stops when the average precision on ``val`` (labelled target
       patients) has not improved for ``patience`` rounds, and ``model`` ends
       with the best round's parameters.

    With ``reweight=False`` every weight is 1 and no density is estimated:
    that is the FedAvg baseline. The defaults are the authors' eICU mortality
    settings, except ``rounds``: their mortality runs allowed 500.

    The sites are simulated in one process; nothing here sends data anywhere.

    Args:
        model: The global model, built on the dataset the sites come from.
        sources: Each source site's training samples, by site name.
        target: The target site's samples, for its density estimator.
        val: Labelled target samples, for early stopping. Need both classes.
        rounds: Most communication rounds.
        local_epochs: Epochs per source per round.
        lr: Learning rate of the local Adam optimizers.
        weight_decay: Their weight decay.
        batch_size: Local batch size.
        patience: Rounds without improvement before stopping.
        reweight: Whether to weight patients (FedWeight) or not (FedAvg).
        lam: The paper's lambda; see :func:`density_ratio_weights`. Because
            :class:`DensityVAE` averages over columns, its log density
            ratios can be several times smaller than the true ones (as in
            ``examples/fedweight_simulation.py``), so 1 can leave the weights
            near 1; :func:`tune_lam` picks it on ``val``.
        max_log_weight: Clip on the absolute log weight.
        vae_kwargs: Arguments of every :class:`DensityVAE`.
        vae_fit_kwargs: Arguments of :meth:`DensityVAE.fit`.
        seed: Seed for the estimators and local training, leaving the global
            random state as it was.

    Returns:
        A dictionary with ``history`` (per round: ``round``, ``val_auprc``,
        ``val_loss``), ``best_round`` and ``weights`` (per source, its
        patients' weights in index order).

    Raises:
        ValueError: If there are no sources, a source or ``target`` is empty,
            ``val`` lacks a class, or an argument is out of range.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import FedWeight
        >>> from pyhealth.models.fedweight import train_fedweight
        >>> samples = [
        ...     {"patient_id": f"p{i}", "codes": ["a", "b", "c"][i % 3 :],
        ...      "label": int(i % 3 == 0)}
        ...     for i in range(18)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, input_schema={"codes": "multi_hot"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = FedWeight(dataset, hidden_dims=(4,))
        >>> sources = {"a": dataset.subset(range(6)), "b": dataset.subset(range(6, 12))}
        >>> target = dataset.subset(range(12, 18))
        >>> result = train_fedweight(
        ...     model, sources, target, val=target, rounds=2,
        ...     vae_fit_kwargs={"epochs": 2},
        ... )
        >>> len(result["history"]), sorted(result["weights"])
        (2, ['a', 'b'])
    """
    if not sources:
        raise ValueError("train_fedweight needs at least one source site.")
    if min(rounds, local_epochs, batch_size, patience) < 1 or lr <= 0:
        raise ValueError(
            "rounds, local_epochs, batch_size, patience and lr must be positive."
        )
    vae_kwargs = dict(vae_kwargs or {})
    vae_fit_kwargs = {"seed": seed, **(vae_fit_kwargs or {})}
    with _seeded(seed):
        site_data = {name: _matrix(model, data) for name, data in sources.items()}
        for name, (x, _) in site_data.items():
            if len(x) == 0:
                raise ValueError(f"Source site {name!r} has no samples.")
        val_x, val_y = _matrix(model, val)
        if len(torch.unique(val_y)) < 2:
            raise ValueError("val needs both classes to compute average precision.")
        if reweight:
            weights = _site_weights(
                model,
                site_data,
                target,
                lam,
                max_log_weight,
                vae_kwargs,
                vae_fit_kwargs,
            )
        else:
            weights = {
                name: torch.ones(len(x), device=x.device)
                for name, (x, _) in site_data.items()
            }
        # Local training starts from the same random state whether or not the
        # estimators were fitted, so FedAvg and FedWeight differ only in the
        # weights.
        torch.manual_seed(seed)
        history, best_round = _federated_rounds(
            model,
            site_data,
            weights,
            val_x,
            val_y,
            rounds,
            local_epochs,
            lr,
            weight_decay,
            batch_size,
            patience,
        )
    return {
        "history": history,
        "best_round": best_round,
        "weights": {name: weight.cpu() for name, weight in weights.items()},
    }


def tune_lam(
    model_fn: Callable[[], FedWeight],
    sources: Mapping[str, SampleDataset],
    target: SampleDataset,
    val: SampleDataset,
    lams: Sequence[float] = (1.0, 4.0, 16.0, 64.0),
    seed: int = 0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Runs :func:`train_fedweight` at several ``lam`` and keeps the best on ``val``.

    :class:`DensityVAE` averages its terms over columns, as the authors'
    code does, which can shrink the log density ratios: on a simulation with a
    known covariate shift (``examples/fedweight_simulation.py``) the
    estimated log ratios track the true ones but are several times smaller,
    so the paper's ``lam = 1`` leaves the weights near 1 and FedWeight close to
    FedAvg. A larger ``lam`` recovers the re-weighting, but too large a one
    concentrates the loss on a few patients and costs accuracy when the sites
    barely differ. This picks ``lam`` on the labelled target patients that
    already pick the stopping round, so it needs no other data.

    Each ``lam`` gets a fresh model from ``model_fn``, built under ``seed``
    so that every run starts from the same parameters, and its own call to
    :func:`train_fedweight`, which fits the density estimators again with the
    same seed. The fits come out the same for every ``lam``, so trying ``k``
    values costs about ``k`` times one run's density training. Ties keep the
    earlier ``lam``. Put ``0`` in ``lams`` to let the choice fall back to
    unweighted training.

    Args:
        model_fn: Builds the global model, e.g.
            ``lambda: FedWeight(dataset)``.
        sources: Each source site's training samples, by site name.
        target: The target site's samples, for its density estimator.
        val: Labelled target samples; their best-round average precision
            picks ``lam``.
        lams: The values of ``lam`` to try, in order.
        seed: Seed of the model initialization and of every run, leaving the
            global random state as it was.
        **kwargs: Other arguments of :func:`train_fedweight`, except
            ``reweight`` and ``lam``.

    Returns:
        A dictionary with ``lam`` (the one kept), ``model`` (trained with
        it), ``result`` (its :func:`train_fedweight` result) and
        ``val_auprc`` (each ``lam``'s best validation average precision).
        These scores are optimistic, because ``val`` picks both the stopping
        round and ``lam``; evaluate the kept model on separate test patients.

    Raises:
        ValueError: If ``lams`` is empty or has a negative value, or
            ``kwargs`` sets ``reweight`` or ``lam``.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import FedWeight
        >>> from pyhealth.models.fedweight import tune_lam
        >>> samples = [
        ...     {"patient_id": f"p{i}", "codes": ["a", "b", "c"][i % 3 :],
        ...      "label": int(i % 3 == 0)}
        ...     for i in range(18)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, input_schema={"codes": "multi_hot"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> sources = {"a": dataset.subset(range(6)), "b": dataset.subset(range(6, 12))}
        >>> target = dataset.subset(range(12, 18))
        >>> tuned = tune_lam(
        ...     lambda: FedWeight(dataset, hidden_dims=(4,)), sources, target,
        ...     val=target, lams=(1.0, 8.0), rounds=2,
        ...     vae_fit_kwargs={"epochs": 2},
        ... )
        >>> tuned["lam"] in (1.0, 8.0), sorted(tuned["val_auprc"])
        (True, [1.0, 8.0])
    """
    if not lams:
        raise ValueError("lams needs at least one value.")
    if any(lam < 0 for lam in lams):
        raise ValueError(f"lams must be non-negative, got {list(lams)}.")
    fixed = sorted({"reweight", "lam"} & set(kwargs))
    if fixed:
        raise ValueError(f"tune_lam sets {fixed} itself; pass lams instead.")
    scores: dict[float, float] = {}
    best: dict[str, Any] = {}
    for lam in lams:
        with _seeded(seed):
            model = model_fn()
        result = train_fedweight(
            model, sources, target, val, lam=lam, seed=seed, **kwargs
        )
        score = result["history"][result["best_round"] - 1]["val_auprc"]
        if not best or score > max(scores.values()):
            best = {"lam": float(lam), "model": model, "result": result}
        scores[float(lam)] = score
    return {**best, "val_auprc": scores}


def _site_weights(
    model: FedWeight,
    site_data: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    target: SampleDataset,
    lam: float,
    max_log_weight: float,
    vae_kwargs: Mapping[str, Any],
    vae_fit_kwargs: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Fits the target's and each source's estimator, and weights the sources."""
    target_x, _ = _matrix(model, target, labels=False)
    if len(target_x) == 0:
        raise ValueError("target has no samples.")
    n_continuous = model.n_features - model.n_binary
    target_vae = DensityVAE(model.n_binary, n_continuous, **vae_kwargs)
    target_vae.to(model.device).fit(target_x, **vae_fit_kwargs)
    weights = {}
    for name, (x, _) in site_data.items():
        source_vae = DensityVAE(model.n_binary, n_continuous, **vae_kwargs)
        source_vae.to(model.device).fit(x, **vae_fit_kwargs)
        weights[name] = density_ratio_weights(
            target_vae, source_vae, x, lam=lam, max_log_weight=max_log_weight
        )
    return weights


def _local_update(
    local: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    local_epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    """Trains a source's copy of the MLP on its weighted loss."""
    local.train()
    optimizer = torch.optim.Adam(local.parameters(), lr=lr, weight_decay=weight_decay)
    weight = weight.reshape(-1, 1)
    for _ in range(local_epochs):
        order = torch.randperm(len(x), device=x.device)
        for start in range(0, len(x), batch_size):
            rows = order[start : start + batch_size]
            loss = weighted_bce(local(x[rows]), y[rows], weight[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return copy.deepcopy(local.state_dict())


def _federated_rounds(
    model: FedWeight,
    site_data: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    weights: Mapping[str, torch.Tensor],
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    rounds: int,
    local_epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    patience: int,
) -> tuple[list[dict[str, float]], int]:
    """Runs the rounds with early stopping; leaves the best round in ``model``."""
    # Only the MLP is trained and averaged; copying the model would also copy
    # the dataset it holds.
    local = copy.deepcopy(model.mlp)
    sizes = [len(x) for x, _ in site_data.values()]
    history: list[dict[str, float]] = []
    best_auprc, best_round = -math.inf, 0
    best_state = copy.deepcopy(model.mlp.state_dict())
    was_training = model.training
    for round_index in range(1, rounds + 1):
        states = []
        for name, (x, y) in site_data.items():
            local.load_state_dict(model.mlp.state_dict())
            states.append(
                _local_update(
                    local,
                    x,
                    y,
                    weights[name],
                    local_epochs,
                    lr,
                    weight_decay,
                    batch_size,
                )
            )
        model.mlp.load_state_dict(fedavg(states, sizes))
        auprc, loss = _validate(model, val_x, val_y)
        history.append({"round": round_index, "val_auprc": auprc, "val_loss": loss})
        if auprc > best_auprc:
            best_auprc, best_round = auprc, round_index
            best_state = copy.deepcopy(model.mlp.state_dict())
        elif round_index - best_round >= patience:
            break
    model.mlp.load_state_dict(best_state)
    model.train(was_training)
    return history, best_round
