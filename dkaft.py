"""DKAFT (SVGP version) for PyHealth, aligned to the original repo (no censoring).

Paper: Wu et al., arXiv:2107.12250. Original code: ZhiliangWu/DKAFT
(model_utils.py, gp_layer.py, run_exp_gp_los_metric.py).

Reused from PyHealth: BaseModel, EmbeddingModel, RNNLayer, task/processor/dataloader stack.
Taken from the original repo: SVGPLayer (unchanged), GaussianLikelihood, VariationalELBO,
inducing-point initialisation from a fresh batches of the (pre-trained) extractor.

The target is log(time); the loss is -VariationalELBO(likelihood, gp, num_data=n)(f(h), log_time),
exactly as in the original `create_dkl_trainer`.
"""
from typing import Dict, List, Optional

import gpytorch
import torch
import torch.nn as nn
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy

from pyhealth.models import BaseModel, RNNLayer
from pyhealth.models.embedding import EmbeddingModel  # VERIFY import path in your checkout


class SVGPLayer(ApproximateGP):
    """Identical to gp_layer.SVGPLayer in the original repo."""

    def __init__(self, inducing_points):
        variational_distribution = CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel())

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


class DKAFT(BaseModel):
    """RNN feature extractor (PyHealth layers) + SVGP output layer.

    Defaults are the original MIMIC-III LoS settings (n_hidden_sta=4, n_hidden_temp=64,
    n_embedding_temp=64, GRU, single layer, no dropout).

    The GP layer is built lazily by `init_gp(...)` because, as in the original code, the
    number of inducing points (num_batches x batch_size) and their initial values come
    from the extractor. Call it before creating the optimizer.
    """

    def __init__(
        self,
        dataset,
        seq_keys: List[str],
        static_keys: List[str],
        time_key: str = "time",
        embedding_dim: int = 64,   # n_embedding_temp
        n_sta_repr: int = 4,       # n_hidden_sta
        n_seq_repr: int = 64,      # n_hidden_temp
        rnn_type: str = "GRU",
        num_layers: int = 1,
        rnn_dropout: float = 0.0,
        log_target: bool = True,   # set False if your stored target is already log-time
        mask_mode: str = "none",   # "none": all steps valid (fixed length, e.g. MIMIC 48h)
                                   # "auto": infer padding (all-zero step / id 0)
    ):
        super().__init__(dataset)
        self.seq_keys, self.static_keys = list(seq_keys), list(static_keys)
        self.time_key, self.log_target = time_key, log_target
        assert mask_mode in ("none", "auto")
        self.mask_mode = mask_mode

        # --- reused PyHealth pieces -------------------------------------- #
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)
        self.rnn = nn.ModuleDict(
            {
                k: RNNLayer(
                    input_size=embedding_dim, hidden_size=n_seq_repr, rnn_type=rnn_type,
                    num_layers=num_layers, dropout=rnn_dropout,
                )
                for k in self.seq_keys
            }
        )
        self.static_proj = nn.ModuleDict(
            {k: nn.Linear(embedding_dim, n_sta_repr) for k in self.static_keys}
        )
        self.repr_dim = len(self.static_keys) * n_sta_repr + len(self.seq_keys) * n_seq_repr

        # --- GP head (built in init_gp) ----------------------------------- #
        self.gp: Optional[SVGPLayer] = None
        self.likelihood = GaussianLikelihood()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _primary(feature):
        """Some PyHealth processors return tuples (e.g. (time, values)); take the values."""
        return feature[-1] if isinstance(feature, (tuple, list)) else feature

    def _to_device(self, x):
        if isinstance(x, (tuple, list)):
            return type(x)(self._to_device(i) for i in x)
        return x.to(self.device) if torch.is_tensor(x) else x

    def _mask(self, raw: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Padding mask (B, T). "none": every step is valid (the original SequenceFeature has no
        mask). "auto": all-zero step / pad-id 0 is padding. Beware "auto" on imputed+normalised
        data, where a fully-imputed step can legitimately be all zeros."""
        if self.mask_mode == "none":
            return torch.ones(emb.shape[:2], dtype=torch.bool, device=emb.device)
        if raw.dim() == 3:
            mask = raw.abs().sum(-1) > 0
        elif raw.dim() == 2:
            mask = raw != 0
        else:
            mask = torch.ones(emb.shape[:2], dtype=torch.bool, device=emb.device)
        if mask.shape != emb.shape[:2]:
            mask = torch.ones(emb.shape[:2], dtype=torch.bool, device=emb.device)
        mask = mask.clone()
        mask[:, 0] = True
        return mask

    def feature_parameters(self):
        mods = [self.embedding_model, self.rnn, self.static_proj]
        return [p for m in mods for p in m.parameters()]

    def gp_parameters(self):
        return list(self.gp.parameters()) + list(self.likelihood.parameters())

    def get_target(self, batch) -> torch.Tensor:
        t = batch[self.time_key].to(self.device).float().view(-1)
        return torch.log(t.clamp_min(1e-6)) if self.log_target else t

    # ------------------------------------------------------------------ #
    # feature extractor f_Phi(x_sta, X_seq) -> h
    # ------------------------------------------------------------------ #
    def encode(self, **kwargs) -> torch.Tensor:
        inputs = {k: self._to_device(kwargs[k]) for k in self.feature_keys}
        embedded: Dict[str, torch.Tensor] = self.embedding_model(inputs)  # VERIFY signature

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

    # ------------------------------------------------------------------ #
    def init_gp(self, dataloader, num_batches: int = 4, num_train: Optional[int] = None):
        """Mirror of get_initial_inducing_points_seq + SVGPLayer + VariationalELBO.

        Draws `num_batches` fresh batches (next(iter(loader)) each time, as in the original),
        so there are num_batches x batch_size inducing points. Use a shuffling train loader.
        """
        was_training = self.training
        self.eval()
        with torch.no_grad():
            Z = torch.cat([self.encode(**next(iter(dataloader))) for _ in range(num_batches)])
        self.gp = SVGPLayer(inducing_points=Z.detach()).to(self.device)
        self.likelihood.to(self.device)
        n = num_train if num_train is not None else len(dataloader.dataset)
        # kept out of _modules so state_dict() has no duplicated gp/likelihood entries
        self.__dict__["_mll"] = gpytorch.mlls.VariationalELBO(self.likelihood, self.gp, num_data=n)
        self.train(was_training)

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        if self.gp is None:
            raise RuntimeError("Call model.init_gp(train_loader) before training/inference.")
        f = self.gp(self.encode(**kwargs))          # MultivariateNormal over the batch
        y = self.get_target(kwargs)
        mu, var_f = f.mean, f.variance
        raw = kwargs[self.time_key].to(self.device).float().view(-1)
        return {
            "loss": -self._mll(f, y),                # negative ELBO, as in create_dkl_trainer
            "y_prob": torch.exp(mu) if self.log_target else mu,   # predicted time (median)
            "y_true": raw,
            "logit": mu,                              # predicted mean of the (log) target
            "log_time_var": var_f + self.likelihood.noise,        # predictive variance
        }
