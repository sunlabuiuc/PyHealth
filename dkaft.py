"""Deep Kernel Accelerated Failure Time (DKAFT) model for PyHealth.

Authors: <your name(s)> (<NetID(s) if applicable>)

Paper: Wu et al., "Uncertainty-Aware Time-to-Event Prediction using Deep Kernel
Accelerated Failure Time Models", arXiv:2107.12250.
Original code: https://github.com/ZhiliangWu/DKAFT (MIT License,
Copyright (c) Siemens AG, 2021). ``SVGPLayer`` below is taken from its
``gp_layer.py``; keep this notice.

A recurrent feature extractor built from PyHealth layers (``EmbeddingModel`` and
``RNNLayer``) feeds a variational Gaussian process that models the *log* time to
event (accelerated failure time). Two GP objectives are available:

* ``gp_head="svgp"``: SVGP (Hensman et al., 2013), expected log-likelihood ELBO.
* ``gp_head="ppgp"``: PPGP (Jankowiak et al., 2020), the same variational GP trained
  with the predictive log-likelihood (GPyTorch's ``PredictiveLogLikelihood``).

Right-censored samples (``event == 0``) contribute the survival probability
``log S(z | x) = log(1 - Phi((log z - mu) / std))`` instead of the density; set
``event_key=None`` to treat every sample as observed (the original code's setting).
"""
import math
from typing import Dict, List, Optional

import gpytorch
import torch
import torch.nn as nn
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.models import ApproximateGP
from gpytorch.variational import (
    CholeskyVariationalDistribution,
    VariationalStrategy,
)

from pyhealth.models import BaseModel, RNNLayer
from pyhealth.models.embedding import EmbeddingModel  # VERIFY import path


class SVGPLayer(ApproximateGP):
    """Variational GP output layer with an RBF kernel (original ``gp_layer.py``).

    Used by both heads: SVGP and PPGP differ only in the training objective.

    Args:
        inducing_points: Initial inducing points, shape ``(m, d)``.
    """

    def __init__(self, inducing_points: torch.Tensor):
        variational_distribution = CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel())

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def predictive_std(
    var_f: torch.Tensor, noise: torch.Tensor, mode: str = "paper"
) -> torch.Tensor:
    """Std of the predictive log-time used in the censored (survival) term.

    Args:
        var_f: GP posterior function variance, shape ``(B,)``.
        noise: Observation noise variance ``sigma_obs^2``.
        mode: ``"paper"`` uses ``sigma_f + sigma_obs`` as printed in the paper;
            ``"exact"`` uses ``sqrt(sigma_f^2 + sigma_obs^2)``, the true
            predictive std.

    Returns:
        Tensor of shape ``(B,)``.
    """
    s2 = noise.reshape(-1)[0]
    if mode == "paper":
        return var_f.clamp_min(1e-12).sqrt() + s2.sqrt()
    if mode == "exact":
        return (var_f + s2).sqrt()
    raise ValueError("censor_std must be 'paper' or 'exact'")


def dkaft_loss(
    mu: torch.Tensor,
    var_f: torch.Tensor,
    noise: torch.Tensor,
    y: torch.Tensor,
    event: torch.Tensor,
    kl: torch.Tensor,
    num_data: float,
    head: str = "svgp",
    censor_std: str = "paper",
    beta: float = 1.0,
) -> torch.Tensor:
    """Negative objective per sample, with right-censoring.

    Observed samples (``event == 1``):
        * svgp: ``E_q[log N(y | f, s2)] = log N(y | mu, s2) - var_f / (2 s2)``
        * ppgp: ``log N(y | mu, var_f + s2)`` (GPyTorch ``log_marginal``)
    Censored samples (``event == 0``), both heads: ``log(1 - Phi(z))`` with
    ``z = (y - mu) / std``.
    With all events observed this equals GPyTorch's ``VariationalELBO`` (svgp) or
    ``PredictiveLogLikelihood`` (ppgp): ``-mean(ll) + beta * KL / num_data``.

    Args:
        mu: GP posterior mean of the (log) target, shape ``(B,)``.
        var_f: GP posterior function variance, shape ``(B,)``.
        noise: Observation noise variance (GaussianLikelihood.noise).
        y: (Log) observed or censoring time, shape ``(B,)``.
        event: 1 if the event was observed, 0 if right-censored, shape ``(B,)``.
        kl: KL(q(u) || p(u)), scalar.
        num_data: Number of training samples (scales the KL term).
        head: ``"svgp"`` or ``"ppgp"``.
        censor_std: See :func:`predictive_std`.
        beta: Weight of the KL term (GPyTorch's PPGPR example uses 0.01).

    Returns:
        Scalar loss.
    """
    s2 = noise.reshape(-1)[0]
    if head == "svgp":
        ll_obs = -0.5 * (
            torch.log(2 * math.pi * s2) + ((y - mu) ** 2 + var_f) / s2
        )
    elif head == "ppgp":
        total = (var_f + s2).clamp_min(1e-8)
        ll_obs = -0.5 * (torch.log(2 * math.pi * total) + (y - mu) ** 2 / total)
    else:
        raise ValueError("gp_head must be 'svgp' or 'ppgp'")

    z = (y - mu) / predictive_std(var_f, noise, censor_std)
    log_surv = torch.special.log_ndtr(-z)  # log(1 - Phi(z)), numerically stable
    ll = torch.where(event > 0.5, ll_obs, log_surv)
    return -ll.mean() + beta * kl / num_data


class DKAFT(BaseModel):
    """RNN feature extractor (PyHealth layers) + variational GP (SVGP or PPGP).

    Defaults are the original MIMIC-III length-of-stay settings (4 static units,
    64 sequential units, 64-d embeddings, one GRU layer, no dropout).

    The GP is built in ``__init__`` with ``num_inducing`` placeholder inducing
    points so that ``state_dict`` round-trips. Call :meth:`init_gp` once before
    training to set them from the (pre-trained) feature extractor.

    Args:
        dataset: SampleDataset returned by ``dataset.set_task(...)``.
        seq_keys: ``input_schema`` keys holding sequences (embedding -> RNN).
        static_keys: ``input_schema`` keys holding static features.
        time_key: ``output_schema`` key of the time to event / to censoring (> 0).
        event_key: ``output_schema`` key of the event indicator (1 observed,
            0 right-censored). ``None`` treats every sample as observed.
        embedding_dim: Embedding size (paper's ``n_embedding_temp``).
        n_sta_repr: Static representation size (``n_hidden_sta``).
        n_seq_repr: RNN hidden size (``n_hidden_temp``).
        rnn_type: ``"GRU"`` or ``"LSTM"``.
        num_layers: Number of RNN layers.
        rnn_dropout: RNN dropout.
        num_inducing: Number of inducing points. The original code uses
            ``num_batches * batch_size`` (e.g. 4 x 256 = 1024 on MIMIC-III).
        gp_head: ``"svgp"`` or ``"ppgp"``.
        censor_std: ``"paper"`` or ``"exact"``, see :func:`predictive_std`.
        kl_beta: Weight of the KL term in the objective.
        log_target: Take ``log`` of the time inside the model. Set ``False`` if
            the stored target is already log-time.
        mask_mode: ``"none"`` (all steps valid, e.g. fixed 48h MIMIC windows) or
            ``"auto"`` (all-zero step / id 0 counts as padding).
        num_train: Training-set size for the KL scaling. Defaults to
            ``len(dataset)``; :meth:`init_gp` overrides it with the loader's size.

    Examples:
        >>> model = DKAFT(dataset, ["seq"], ["static"], num_inducing=128,
        ...               gp_head="ppgp")
        >>> model.init_gp(train_loader)
        >>> out = model(**next(iter(train_loader)))
        >>> out["loss"].backward()
    """

    def __init__(
        self,
        dataset,
        seq_keys: List[str],
        static_keys: List[str],
        time_key: str = "time",
        event_key: Optional[str] = "event",
        embedding_dim: int = 64,
        n_sta_repr: int = 4,
        n_seq_repr: int = 64,
        rnn_type: str = "GRU",
        num_layers: int = 1,
        rnn_dropout: float = 0.0,
        num_inducing: int = 1024,
        gp_head: str = "svgp",
        censor_std: str = "paper",
        kl_beta: float = 1.0,
        log_target: bool = True,
        mask_mode: str = "none",
        num_train: Optional[int] = None,
    ):
        super().__init__(dataset)
        assert gp_head in ("svgp", "ppgp"), "gp_head must be 'svgp' or 'ppgp'"
        assert mask_mode in ("none", "auto"), "mask_mode must be 'none' or 'auto'"
        assert censor_std in ("paper", "exact")
        self.seq_keys, self.static_keys = list(seq_keys), list(static_keys)
        self.time_key, self.event_key = time_key, event_key
        self.gp_head, self.censor_std, self.kl_beta = gp_head, censor_std, kl_beta
        self.log_target, self.mask_mode = log_target, mask_mode
        self.num_inducing = num_inducing

        # --- reused PyHealth pieces ---------------------------------------
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)
        self.rnn = nn.ModuleDict(
            {
                k: RNNLayer(
                    input_size=embedding_dim,
                    hidden_size=n_seq_repr,
                    rnn_type=rnn_type,
                    num_layers=num_layers,
                    dropout=rnn_dropout,
                )
                for k in self.seq_keys
            }
        )
        self.static_proj = nn.ModuleDict(
            {k: nn.Linear(embedding_dim, n_sta_repr) for k in self.static_keys}
        )
        self.repr_dim = (
            len(self.static_keys) * n_sta_repr + len(self.seq_keys) * n_seq_repr
        )

        # --- GP head: sized now, filled from data in init_gp --------------
        self.gp = SVGPLayer(torch.randn(num_inducing, self.repr_dim))
        self.likelihood = GaussianLikelihood()
        if num_train is None:
            try:
                num_train = len(dataset)
            except TypeError:
                num_train = 1
        self.register_buffer("num_train", torch.tensor(float(num_train)))
        self.register_buffer("gp_ready", torch.tensor(False))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _primary(feature):
        """Some processors return tuples such as (time, values); take the values."""
        return feature[-1] if isinstance(feature, (tuple, list)) else feature

    def _to_device(self, x):
        if isinstance(x, (tuple, list)):
            return type(x)(self._to_device(i) for i in x)
        return x.to(self.device) if torch.is_tensor(x) else x

    def _mask(self, raw: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Padding mask ``(B, T)``; see ``mask_mode``."""
        full = torch.ones(emb.shape[:2], dtype=torch.bool, device=emb.device)
        if self.mask_mode == "none":
            return full
        if raw.dim() == 3:
            mask = raw.abs().sum(-1) > 0
        elif raw.dim() == 2:
            mask = raw != 0
        else:
            return full
        if mask.shape != emb.shape[:2]:
            return full
        mask = mask.clone()
        mask[:, 0] = True  # RNNLayer needs length >= 1
        return mask

    def feature_parameters(self) -> List[nn.Parameter]:
        """Parameters of the feature extractor: every non-empty parameter that is
        not part of the GP head (so nothing registered by ``BaseModel`` is missed)."""
        gp_ids = {id(p) for p in self.gp_parameters()}
        return [
            p for p in self.parameters() if id(p) not in gp_ids and p.numel() > 0
        ]

    def gp_parameters(self) -> List[nn.Parameter]:
        """Parameters of the GP layer and the Gaussian likelihood."""
        return list(self.gp.parameters()) + list(self.likelihood.parameters())

    def get_time(self, batch: Dict) -> torch.Tensor:
        """Raw time to event / censoring, shape ``(B,)``."""
        return batch[self.time_key].to(self.device).float().view(-1)

    def get_target(self, batch: Dict) -> torch.Tensor:
        """Regression target ``y`` (log-time unless ``log_target=False``)."""
        t = self.get_time(batch)
        return torch.log(t.clamp_min(1e-6)) if self.log_target else t

    def get_event(self, batch: Dict) -> torch.Tensor:
        """Event indicator (1 observed, 0 censored); all ones if no ``event_key``."""
        if self.event_key is None:
            return torch.ones_like(self.get_time(batch))
        return batch[self.event_key].to(self.device).float().view(-1)

    def observed_mask(self, batch: Dict) -> torch.Tensor:
        """Boolean mask of samples whose event was observed."""
        return self.get_event(batch) > 0.5

    # ------------------------------------------------------------------
    # feature extractor f_Phi(x_sta, X_seq) -> h
    # ------------------------------------------------------------------
    def encode(self, **kwargs) -> torch.Tensor:
        """Map a batch to the GP input representation ``(B, repr_dim)``."""
        inputs = {k: self._to_device(kwargs[k]) for k in self.feature_keys}
        embedded: Dict[str, torch.Tensor] = self.embedding_model(inputs)  # VERIFY

        parts = []
        for k in self.static_keys:
            e = embedded[k]
            if e.dim() == 3:
                e = e.mean(dim=1)
            parts.append(torch.tanh(self.static_proj[k](e)))
        for k in self.seq_keys:
            e = torch.tanh(embedded[k])
            _, last = self.rnn[k](e, self._mask(self._primary(inputs[k]), e))
            parts.append(last)
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def init_gp(self, dataloader, num_train: Optional[int] = None) -> None:
        """Set the inducing points from the (pre-trained) feature extractor.

        Draws fresh batches (``next(iter(dataloader))``, as the original code does)
        until ``num_inducing`` representations are available, then keeps a random
        subset of that size. Use a shuffling training loader. Safe to call after
        the optimizer is built: the points are overwritten in place.

        Args:
            dataloader: Shuffling training dataloader.
            num_train: Training-set size for the KL scaling. Defaults to
                ``len(dataloader.dataset)``.
        """
        was_training = self.training
        self.eval()
        chunks, n = [], 0
        while n < self.num_inducing:
            h = self.encode(**next(iter(dataloader)))
            chunks.append(h)
            n += h.size(0)
        z = torch.cat(chunks)
        idx = torch.randperm(z.size(0), device=z.device)[: self.num_inducing]
        strategy = self.gp.variational_strategy
        strategy.inducing_points.data.copy_(z[idx])
        if hasattr(strategy, "variational_params_initialized"):
            # re-initialise q(u) from the prior at the new inducing points
            strategy.variational_params_initialized.zero_()
        if num_train is None:
            num_train = len(dataloader.dataset)
        self.num_train.fill_(float(num_train))
        self.gp_ready.fill_(True)
        self.train(was_training)

    # ------------------------------------------------------------------
    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Compute the loss and predictions for a batch.

        Returns:
            Dict with ``loss``, ``y_prob`` (predicted median time), ``y_true`` (raw
            time), ``logit`` (predicted mean of the target), ``log_time_var``
            (predictive variance) and ``event``.
        """
        if not bool(self.gp_ready):
            raise RuntimeError("Call model.init_gp(train_loader) before use.")
        f = self.gp(self.encode(**kwargs))
        mu, var_f = f.mean, f.variance
        loss = dkaft_loss(
            mu,
            var_f,
            self.likelihood.noise,
            self.get_target(kwargs),
            self.get_event(kwargs),
            self.gp.variational_strategy.kl_divergence(),
            float(self.num_train),
            head=self.gp_head,
            censor_std=self.censor_std,
            beta=self.kl_beta,
        )
        return {
            "loss": loss,
            "y_prob": torch.exp(mu) if self.log_target else mu,
            "y_true": self.get_time(kwargs),
            "logit": mu,
            "log_time_var": var_f + self.likelihood.noise,
            "event": self.get_event(kwargs),
        }

    @torch.no_grad()
    def survival_function(self, times: torch.Tensor, **kwargs) -> torch.Tensor:
        """Survival probability ``S(t | x)`` for each sample and each time.

        Args:
            times: Times (raw scale), shape ``(K,)``.
            **kwargs: A batch of input features.

        Returns:
            Tensor of shape ``(B, K)``.
        """
        self.eval()
        f = self.gp(self.encode(**kwargs))
        mu, var_f = f.mean, f.variance
        std = predictive_std(var_f, self.likelihood.noise, self.censor_std)
        t = times.to(mu.device).float()
        t = torch.log(t.clamp_min(1e-6)) if self.log_target else t
        z = (t.unsqueeze(0) - mu.unsqueeze(1)) / std.unsqueeze(1)
        return torch.special.ndtr(-z)
