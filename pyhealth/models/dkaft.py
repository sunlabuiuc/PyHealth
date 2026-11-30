"""Deep Kernel Accelerated Failure Time (DKAFT) model for PyHealth.

Authors: Gayatri Gopavajhala and Abhinav Pasula

Paper: Wu et al., "Uncertainty-Aware Time-to-Event Prediction using Deep Kernel
Accelerated Failure Time Models", MLHC 2021.
https://proceedings.mlr.press/v149/wu21a.html
Original code: https://github.com/ZhiliangWu/DKAFT (MIT License,
Copyright (c) Siemens AG, 2021).

An RNN feature extractor (paper Sec. 3.1) embeds static and sequential features
into a patient representation ``h``. An output head then models the *log* time
to event ``y = log z`` as Gaussian (accelerated failure time, Sec. 3.2):

* ``head="svgp"``: variational GP trained with the SVGP ELBO (Eq. 3).
* ``head="ppgp"``: the same variational GP trained with the PPGP predictive
  log-likelihood (Eq. 5).
* ``head="linear"``: the RNN+AFT baseline, ``y ~ N(beta^T h + b, sigma_obs^2)``.
  With ``mc_dropout > 0`` it is the MC Dropout baseline (Sec. 5.3).

Right-censored samples contribute through the log-normal survival function.
"""

import copy
import math

import torch
from torch import nn
from torch.utils.data import DataLoader

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.rnn import RNNLayer
from pyhealth.processors import LabelProcessor

Feature = torch.Tensor | tuple[torch.Tensor, ...]

HEADS = ("svgp", "ppgp", "linear")
CENSOR_STDS = ("sum", "sqrt")


def _value_tensor(value: Feature) -> torch.Tensor:
    """Primary tensor of a processor output (the first one of a tuple)."""
    return value[0] if isinstance(value, (tuple, list)) else torch.as_tensor(value)


def _series_roles(dataset: SampleDataset, key: str) -> dict[str, int]:
    """Positions of ``values`` / ``mask`` / ``offsets`` in a batched series field.

    Single-tensor processors (e.g. ``"tensor"``) return ``{}``. Jagged series
    processors (e.g. YAIB's ``"sequence_v2"``) name their tensors in
    ``schema()``; their collate appends the record offsets after them.
    """
    processor = dataset.input_processors.get(key)
    schema = getattr(processor, "schema", None)
    if not callable(schema):
        return {}
    entries = schema()
    if any(isinstance(entry, tuple) and entry[0] != 0 for entry in entries):
        raise ValueError(
            f"{key!r} has more than one level; DKAFT reads a single-level series "
            "(one record per time step)"
        )
    roles: dict[str, int] = {}
    for index, entry in enumerate(entries):
        role = entry[1] if isinstance(entry, tuple) else entry
        roles.setdefault("values" if role == "value" else role, index)
    if any(isinstance(entry, tuple) for entry in entries):
        roles.setdefault("offsets", len(entries))
    return roles if "offsets" in roles else {}


def _positive(raw: torch.Tensor) -> torch.Tensor:
    """Softplus map to a positive value (GPyTorch's default constraint)."""
    return nn.functional.softplus(raw)


def _cholesky(matrix: torch.Tensor) -> torch.Tensor:
    """Cholesky factor, adding diagonal jitter until it succeeds."""
    eye = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
    for jitter in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        factor, info = torch.linalg.cholesky_ex(matrix + jitter * eye)
        if not bool(info.any()):
            return factor
    raise RuntimeError("Kernel matrix is not positive definite")


class SparseGPLayer(nn.Module):
    """Sparse variational GP (Hensman et al., 2013) with an RBF kernel.

    Plain-PyTorch version of the output layer in the original DKAFT code
    (GPyTorch ``ApproximateGP`` with a whitened ``VariationalStrategy``,
    ``CholeskyVariationalDistribution``, ``ConstantMean`` and
    ``ScaleKernel(RBFKernel())``). With ``u = L v``, ``L L^T = K_uu`` and
    ``q(v) = N(m, S S^T)``, the predictive distribution at ``x`` is
    ``mu = c + a^T m`` and ``sigma_f^2 = k_xx - a^T a + ||S^T a||^2`` with
    ``a = L^{-1} k_ux`` (paper Eq. 4). SVGP and PPGP share this layer and
    differ only in the objective (see :func:`dkaft_loss`).

    Args:
        inducing_points: Initial inducing inputs, shape ``(m, d)``.

    Examples:
        >>> layer = SparseGPLayer(torch.randn(8, 4))
        >>> mean, var = layer(torch.randn(3, 4))
        >>> mean.shape, bool((var > 0).all())
        (torch.Size([3]), True)
    """

    def __init__(self, inducing_points: torch.Tensor) -> None:
        super().__init__()
        m = inducing_points.shape[0]
        self.inducing_points = nn.Parameter(inducing_points.detach().clone())
        self.variational_mean = nn.Parameter(torch.zeros(m))
        self.variational_chol = nn.Parameter(torch.eye(m))
        self.constant_mean = nn.Parameter(torch.zeros(()))
        self.raw_lengthscale = nn.Parameter(torch.zeros(()))
        self.raw_outputscale = nn.Parameter(torch.zeros(()))

    @property
    def lengthscale(self) -> torch.Tensor:
        """RBF length scale."""
        return _positive(self.raw_lengthscale)

    @property
    def outputscale(self) -> torch.Tensor:
        """Kernel signal variance."""
        return _positive(self.raw_outputscale)

    def kernel(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Scaled RBF kernel matrix ``s * exp(-||x1 - x2||^2 / (2 l^2))``."""
        x1, x2 = x1 / self.lengthscale, x2 / self.lengthscale
        sq = (
            x1.pow(2).sum(-1, keepdim=True)
            + x2.pow(2).sum(-1)[None, :]
            - 2 * x1 @ x2.T
        ).clamp_min(0.0)
        return self.outputscale * torch.exp(-0.5 * sq)

    def _chol_s(self) -> torch.Tensor:
        """Lower-triangular factor ``S`` of the variational covariance."""
        return torch.tril(self.variational_chol)

    def reset_variational(self) -> None:
        """Reset ``q(v)`` to the whitened prior ``N(0, I)``."""
        with torch.no_grad():
            self.variational_mean.zero_()
            self.variational_chol.copy_(torch.eye(self.variational_mean.numel()))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predictive mean and function variance at ``x``, each ``(B,)``."""
        z = self.inducing_points
        chol_uu = _cholesky(self.kernel(z, z))
        a = torch.linalg.solve_triangular(chol_uu, self.kernel(z, x), upper=False)
        mean = self.constant_mean + a.T @ self.variational_mean
        sa = self._chol_s().T @ a
        var = self.outputscale - a.pow(2).sum(0) + sa.pow(2).sum(0)
        return mean, var.clamp_min(1e-10)

    def kl_divergence(self) -> torch.Tensor:
        """``KL(q(v) || N(0, I))`` of the whitened inducing variables."""
        chol_s = self._chol_s()
        diag = torch.diagonal(chol_s).abs().clamp_min(1e-10)
        return 0.5 * (
            chol_s.pow(2).sum()
            + self.variational_mean.pow(2).sum()
            - self.variational_mean.numel()
            - 2 * torch.log(diag).sum()
        )


def dkaft_loss(
    mu: torch.Tensor,
    var_f: torch.Tensor,
    noise: torch.Tensor,
    y: torch.Tensor,
    event: torch.Tensor,
    kl: torch.Tensor,
    num_data: float,
    objective: str = "svgp",
    beta: float = 1.0,
    censor_std: str = "sum",
) -> torch.Tensor:
    """Negative DKAFT objective averaged over a batch, with right-censoring.

    Observed samples use Eq. 3 (``"svgp"``) or Eq. 5 (``"ppgp"``). Censored
    samples use ``log S = log(1 - Phi((y - mu) / sigma))``, where ``sigma`` is
    ``sigma_f + sigma_obs`` (the paper's formula, ``"sum"``) or
    ``sqrt(sigma_f^2 + sigma_obs^2)`` (the predictive std, ``"sqrt"``).

    Args:
        mu: Predicted mean of the (log) target, shape ``(B,)``.
        var_f: Function variance ``sigma_f^2``, shape ``(B,)``; zeros for the
            linear head.
        noise: Observation noise variance ``sigma_obs^2``, a scalar tensor.
        y: (Log) event or censoring time, shape ``(B,)``.
        event: 1 if the event was observed, 0 if right-censored, shape ``(B,)``.
        kl: ``KL(q(u) || p(u))``, a scalar tensor (zero for the linear head).
        num_data: Number of training samples, which scales the KL term.
        objective: ``"svgp"`` or ``"ppgp"``.
        beta: Weight of the KL term.
        censor_std: ``"sum"`` or ``"sqrt"``.

    Returns:
        Scalar loss.

    Examples:
        >>> mu, var_f = torch.zeros(2), torch.ones(2)
        >>> y, event = torch.tensor([0.5, 1.0]), torch.tensor([1.0, 0.0])
        >>> loss = dkaft_loss(mu, var_f, torch.tensor(0.1), y, event,
        ...                   torch.tensor(0.0), 100, objective="ppgp")
        >>> loss.shape
        torch.Size([])
    """
    if objective not in ("svgp", "ppgp"):
        raise ValueError("objective must be 'svgp' or 'ppgp'")
    if censor_std not in CENSOR_STDS:
        raise ValueError(f"censor_std must be one of {CENSOR_STDS}")
    s2 = noise.reshape(-1)[0].clamp_min(1e-8)
    var_f = var_f.clamp_min(0.0)
    if objective == "svgp":
        ll_obs = -0.5 * (torch.log(2 * math.pi * s2) + ((y - mu) ** 2 + var_f) / s2)
    else:
        total = var_f + s2
        ll_obs = -0.5 * (torch.log(2 * math.pi * total) + (y - mu) ** 2 / total)

    if censor_std == "sum":
        std = var_f.clamp_min(1e-12).sqrt() + s2.sqrt()
    else:
        std = (var_f + s2).sqrt()
    log_surv = torch.special.log_ndtr(-(y - mu) / std)
    ll = torch.where(event > 0.5, ll_obs, log_surv)
    return -ll.mean() + beta * kl / num_data


def snr_distance(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Signal-to-noise ratio distance (Yuan et al., 2019) between embeddings.

    ``d(a, b) = Var(a - b) / Var(a)`` over the embedding dimensions, on
    L2-normalized embeddings, as ``pytorch_metric_learning.SNRDistance`` used
    by the original DKAFT code. It is not symmetric.

    Args:
        query: Embeddings, shape ``(n, d)``.
        reference: Embeddings, shape ``(k, d)``.

    Returns:
        Distance matrix, shape ``(n, k)``.

    Examples:
        >>> snr_distance(torch.randn(3, 4), torch.randn(5, 4)).shape
        torch.Size([3, 5])
    """
    query = nn.functional.normalize(query, dim=-1)
    reference = nn.functional.normalize(reference, dim=-1)
    diff_var = torch.var(query[:, None, :] - reference[None, :, :], dim=-1)
    return diff_var / torch.var(query, dim=-1).clamp_min(1e-12)[:, None]


def semihard_triplets(
    dist: torch.Tensor, labels: torch.Tensor, margin: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Indices of semihard triplets, as ``TripletMarginMiner("semihard")``.

    A triplet ``(a, p, n)`` has ``labels[a] == labels[p]``, ``a != p`` and
    ``labels[a] != labels[n]``; it is semihard when
    ``0 < d(a, n) - d(a, p) <= margin``.

    Args:
        dist: Distance matrix of a batch, shape ``(n, n)``.
        labels: Class labels, shape ``(n,)``.
        margin: Triplet margin.

    Returns:
        Anchor, positive and negative index tensors.

    Examples:
        >>> dist = torch.tensor([[0.0, 0.1, 0.25], [0.1, 0.0, 0.2],
        ...                      [0.25, 0.2, 0.0]])
        >>> a, p, n = semihard_triplets(dist, torch.tensor([0, 0, 1]), 0.2)
        >>> a.tolist(), p.tolist(), n.tolist()
        ([0], [1], [2])
    """
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = same & ~eye
    negative = ~same
    gap = dist[:, None, :] - dist[:, :, None]  # [a, p, n] = d(a, n) - d(a, p)
    valid = positive[:, :, None] & negative[:, None, :] & (gap > 0) & (gap <= margin)
    return valid.nonzero(as_tuple=True)


def mean_average_precision_at_r(
    embeddings: torch.Tensor, labels: torch.Tensor
) -> float:
    """MAP@R (Musgrave et al., 2020) with Euclidean nearest neighbours.

    For each sample with ``R > 0`` other samples of its class, the ``R``
    nearest other samples are retrieved and ``AP@R = (1/R) sum_i P(i) rel(i)``.
    The result is the mean over those samples.

    Args:
        embeddings: Embeddings, shape ``(n, d)``.
        labels: Class labels, shape ``(n,)``.

    Returns:
        MAP@R in ``[0, 1]``; ``nan`` if no class has two samples.

    Examples:
        >>> emb = torch.tensor([[0.0], [0.1], [5.0], [5.1]])
        >>> mean_average_precision_at_r(emb, torch.tensor([0, 0, 1, 1]))
        1.0
    """
    n = embeddings.shape[0]
    dist = torch.cdist(embeddings, embeddings)
    dist.fill_diagonal_(float("inf"))
    same = labels[:, None] == labels[None, :]
    counts = same.sum(1) - 1
    keep = counts > 0
    if not bool(keep.any()) or n < 2:
        return float("nan")
    max_r = int(counts.max())
    order = dist.argsort(dim=1)[:, :max_r]
    rel = torch.gather(same, 1, order).float()
    ranks = torch.arange(1, max_r + 1, device=embeddings.device)
    within_r = ranks[None, :] <= counts[:, None]
    precision = torch.cumsum(rel, dim=1) / ranks[None, :]
    ap = (precision * rel * within_r).sum(1) / counts.clamp_min(1)
    return float(ap[keep].mean())


class DKAFT(BaseModel):
    """Deep Kernel Accelerated Failure Time model (Wu et al., MLHC 2021).

    Each static feature is embedded as ``tanh(A x)``. Each numeric series
    ``[T, F]`` is embedded per step as ``tanh(X B)`` and encoded by a GRU or
    LSTM, whose last hidden state is kept. The concatenation ``h`` feeds the
    output head, which predicts ``log`` time to event as ``N(mu, sigma^2)``.

    Inputs can be dense tensors (``"tensor"`` processor, ``[T, F]`` per sample)
    or single-level jagged series such as the ``dynamic`` field of PyHealth's
    YAIB MIMIC tasks (``"sequence_v2"``); padded steps are masked in the RNN.
    Static inputs can be vectors or a ``"sequence_v2"`` field with one record
    per sample (YAIB MIMIC-III ``static``). When a processor provides a
    missing-value mask and ``use_missing_indicators`` is set, the mask is
    appended to the values.

    GP heads need their inducing points set from the encoder before training
    (the paper reports that random inducing points make training fail): call
    :meth:`initialize_inducing_points` with a shuffled training loader.

    Args:
        dataset: Sample dataset from ``dataset.set_task(...)``.
        seq_keys: Input keys of numeric series (embedding -> RNN).
        static_keys: Input keys of static feature vectors.
        duration_key: Output key of the event / censoring time (> 0).
        event_key: Output key of the event indicator (1 observed, 0
            right-censored). ``None`` treats every sample as observed.
        embedding_dim: Size of the series embedding (``n_seq_emb``).
        n_sta_repr: Size of each static representation (``n_sta_repr``).
        n_seq_repr: RNN hidden size (``n_seq_repr``).
        rnn_type: ``"GRU"`` or ``"LSTM"``.
        num_layers: Number of RNN layers.
        rnn_dropout: Dropout between RNN layers.
        head: ``"svgp"``, ``"ppgp"`` or ``"linear"``.
        num_inducing: Number of inducing points (GP heads).
        kl_beta: Weight of the KL term (GP heads).
        censor_std: Std of censored samples' survival term: ``"sum"``
            (``sigma_f + sigma_obs``, paper) or ``"sqrt"``
            (``sqrt(sigma_f^2 + sigma_obs^2)``).
        mc_dropout: Dropout rate before every weight layer of the linear head
            (MC Dropout baseline, paper uses 0.2). ``0`` disables it.
        use_missing_indicators: Append a field's missing-value mask, when its
            processor provides one, to the values.
        log_target: Model ``log`` of the time. Set ``False`` if the stored
            time is already on the log scale.
        num_train: Training-set size for the KL scaling. Defaults to
            ``len(dataset)``; :meth:`initialize_inducing_points` resets it.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": f"p{i}", "seq": [[0.1 * i, 1.0]] * 4,
        ...      "static": [float(i)], "duration": 1.0 + i, "event": i % 2}
        ...     for i in range(8)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"seq": "tensor", "static": "tensor"},
        ...     {"duration": "tensor", "event": "tensor"})
        >>> model = DKAFT(dataset, ["seq"], ["static"], head="ppgp",
        ...               num_inducing=4)
        >>> loader = get_dataloader(dataset, batch_size=4, shuffle=True)
        >>> model.initialize_inducing_points(loader)
        >>> out = model(**next(iter(loader)))
        >>> out["loss"].backward()
        >>> out["variance"].shape
        torch.Size([4])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        seq_keys: list[str],
        static_keys: list[str] | None = None,
        duration_key: str = "duration",
        event_key: str | None = "event",
        embedding_dim: int = 64,
        n_sta_repr: int = 4,
        n_seq_repr: int = 64,
        rnn_type: str = "GRU",
        num_layers: int = 1,
        rnn_dropout: float = 0.0,
        head: str = "svgp",
        num_inducing: int = 1024,
        kl_beta: float = 1.0,
        censor_std: str = "sum",
        mc_dropout: float = 0.0,
        use_missing_indicators: bool = True,
        log_target: bool = True,
        num_train: int | None = None,
    ) -> None:
        super().__init__(dataset)
        static_keys = list(static_keys or [])
        seq_keys = list(seq_keys)
        if not seq_keys and not static_keys:
            raise ValueError("DKAFT needs at least one seq_key or static_key")
        for key in seq_keys + static_keys:
            if key not in dataset.input_schema:
                raise ValueError(f"{key!r} is not in dataset.input_schema")
        for key in (duration_key, event_key):
            if key is not None and key not in dataset.output_schema:
                raise ValueError(f"{key!r} is not in dataset.output_schema")
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        if censor_std not in CENSOR_STDS:
            raise ValueError(f"censor_std must be one of {CENSOR_STDS}")
        if not 0.0 <= mc_dropout < 1.0:
            raise ValueError("mc_dropout must be in [0, 1)")
        if mc_dropout > 0 and head != "linear":
            raise ValueError("mc_dropout is the baseline for head='linear' only")
        if num_inducing < 1:
            raise ValueError("num_inducing must be positive")

        self.seq_keys, self.static_keys = seq_keys, static_keys
        self.duration_key, self.event_key = duration_key, event_key
        self.head, self.kl_beta, self.censor_std = head, kl_beta, censor_std
        self.mc_dropout = mc_dropout
        self.use_missing_indicators = use_missing_indicators
        self.log_target = log_target
        self.num_inducing = num_inducing

        sample = dataset[0]
        self._roles = {k: _series_roles(dataset, k) for k in seq_keys + static_keys}
        self.static_proj = nn.ModuleDict(
            {
                k: nn.Linear(self._static_input_dim(k, sample[k]), n_sta_repr)
                for k in static_keys
            }
        )
        self.seq_embed = nn.ModuleDict(
            {k: nn.Linear(self._seq_input_dim(k, sample[k]), embedding_dim)
             for k in seq_keys}
        )
        self.rnn = nn.ModuleDict(
            {
                k: RNNLayer(
                    input_size=embedding_dim,
                    hidden_size=n_seq_repr,
                    rnn_type=rnn_type,
                    num_layers=num_layers,
                    dropout=rnn_dropout,
                )
                for k in seq_keys
            }
        )
        self.dropout = nn.Dropout(mc_dropout)
        self.repr_dim = len(static_keys) * n_sta_repr + len(seq_keys) * n_seq_repr

        if head == "linear":
            self.aft = nn.Linear(self.repr_dim, 1)
        else:
            self.gp = SparseGPLayer(torch.randn(num_inducing, self.repr_dim))
        # sigma_obs^2 = 1e-4 + softplus(raw), as GPyTorch's GaussianLikelihood.
        self.raw_noise = nn.Parameter(torch.zeros(()))
        if num_train is None:
            num_train = len(dataset)
        self.register_buffer("num_train", torch.tensor(float(num_train)))
        self.register_buffer("inducing_initialized", torch.tensor(head == "linear"))

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """None: the survival outputs are scored by the model, so the Trainer
        reports only the loss."""
        return {}

    # ------------------------------------------------------------ input
    def _seq_input_dim(self, key: str, value: Feature) -> int:
        """Width of a series' per-step input (values and optional mask)."""
        roles = self._roles[key]
        if roles:
            n_features = torch.as_tensor(value[roles["values"]]).shape[-1]
            return int(n_features) * (2 if self._has_mask(key) else 1)
        return int(torch.as_tensor(_value_tensor(value)).shape[-1])

    def _has_mask(self, key: str) -> bool:
        return "mask" in self._roles[key] and self.use_missing_indicators

    def _static_input_dim(self, key: str, value: Feature) -> int:
        """Width of a static input (values and optional mask)."""
        roles = self._roles[key]
        if not roles:
            return _value_tensor(value).numel()
        n_values = torch.as_tensor(value[roles["values"]]).numel()
        return n_values * (2 if self._has_mask(key) else 1)

    def _static(self, key: str, value: Feature) -> torch.Tensor:
        """Batch field to a ``[B, F]`` static matrix (with the mask, if any)."""
        roles = self._roles[key]
        if not roles:
            x = _value_tensor(value).to(self.device, torch.float32)
            return x.reshape(x.shape[0], -1)
        offsets = value[roles["offsets"]]
        if bool(((offsets[1:] - offsets[:-1]) != 1).any()):
            raise ValueError(f"{key!r}: DKAFT needs one static record per sample")
        x = value[roles["values"]].to(self.device, torch.float32)
        x = x.reshape(x.shape[0], -1)
        if self._has_mask(key):
            mask = value[roles["mask"]].to(self.device, torch.float32)
            x = torch.cat([x, mask.reshape(mask.shape[0], -1)], dim=-1)
        return x

    def _dense(
        self, key: str, value: Feature
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Batch field to ``values [B, T, F]``, missing mask or None, lengths."""
        roles = self._roles[key]
        if not roles:
            values = _value_tensor(value).to(self.device, torch.float32)
            if values.dim() == 2:
                values = values.unsqueeze(-1)
            lengths = torch.full(
                (values.shape[0],), values.shape[1], device=self.device
            )
            return values, None, lengths
        flat = value[roles["values"]].to(self.device, torch.float32)
        flat = flat.reshape(flat.shape[0], -1)
        offsets = value[roles["offsets"]].to(self.device)
        lengths = offsets[1:] - offsets[:-1]
        if len(lengths) == 0 or bool((lengths == 0).any()):
            raise ValueError(f"{key!r}: DKAFT needs at least one record per series")
        steps = int(lengths.max().item())
        position = torch.arange(steps, device=self.device)
        index = offsets[:-1, None] + torch.minimum(
            position[None, :], (lengths - 1)[:, None]
        )
        missing = None
        if "mask" in roles:
            mask = value[roles["mask"]].to(self.device)
            missing = mask.reshape(mask.shape[0], -1)[index].to(torch.float32)
        return flat[index], missing, lengths

    # ------------------------------------------------------------ model
    def encode(self, **kwargs: Feature) -> torch.Tensor:
        """Patient representation ``h`` (paper Sec. 3.1), shape ``(B, repr_dim)``.

        Args:
            **kwargs: Batch fields from the PyHealth dataloader.

        Returns:
            Concatenated static and sequential representations.

        Examples:
            >>> model.encode(**batch).shape  # doctest: +SKIP
            torch.Size([4, 68])
        """
        parts = []
        for k in self.static_keys:
            x = self.dropout(self._static(k, kwargs[k]))
            parts.append(torch.tanh(self.static_proj[k](x)))
        for k in self.seq_keys:
            values, missing, lengths = self._dense(k, kwargs[k])
            if missing is not None and self.use_missing_indicators:
                values = torch.cat([values, missing], dim=-1)
            emb = torch.tanh(self.seq_embed[k](self.dropout(values)))
            steps = torch.arange(emb.shape[1], device=self.device)
            mask = steps[None, :] < lengths[:, None]
            _, last = self.rnn[k](self.dropout(emb), mask)
            parts.append(last)
        return torch.cat(parts, dim=-1)

    def _predict(
        self, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Head output: mean, function variance and KL term."""
        if self.head == "linear":
            mu = self.aft(self.dropout(h)).squeeze(-1)
            return mu, torch.zeros_like(mu), mu.new_zeros(())
        mean, var_f = self.gp(h)
        return mean, var_f, self.gp.kl_divergence()

    def noise_variance(self) -> torch.Tensor:
        """Observation noise variance ``sigma_obs^2``, a scalar tensor."""
        return 1e-4 + _positive(self.raw_noise)

    def target(self, duration: torch.Tensor) -> torch.Tensor:
        """Regression target ``y`` (log time unless ``log_target=False``)."""
        duration = duration.to(self.device, torch.float32).reshape(-1)
        return torch.log(duration.clamp_min(1e-6)) if self.log_target else duration

    def get_target(self, batch: dict) -> torch.Tensor:
        """Regression target ``y`` of a batch, shape ``(B,)``."""
        return self.target(_value_tensor(batch[self.duration_key]))

    def get_event(self, batch: dict) -> torch.Tensor:
        """Event indicator of a batch; all ones without ``event_key``."""
        duration = _value_tensor(batch[self.duration_key]).reshape(-1)
        if self.event_key is None or self.event_key not in batch:
            return torch.ones_like(duration, dtype=torch.float32).to(self.device)
        event = _value_tensor(batch[self.event_key])
        return event.to(self.device, torch.float32).reshape(-1)

    def observed_mask(self, batch: dict) -> torch.Tensor:
        """Boolean mask of samples whose event was observed, shape ``(B,)``."""
        return self.get_event(batch) > 0.5

    def feature_parameters(self) -> list[nn.Parameter]:
        """Parameters of the feature extractor."""
        modules = [self.static_proj, self.seq_embed, self.rnn]
        return [p for m in modules for p in m.parameters()]

    def head_parameters(self) -> list[nn.Parameter]:
        """Parameters of the output head and the observation noise."""
        head = self.aft if self.head == "linear" else self.gp
        return list(head.parameters()) + [self.raw_noise]

    @torch.no_grad()
    def initialize_inducing_points(
        self, dataloader: DataLoader, num_train: int | None = None
    ) -> None:
        """Set the inducing inputs to encoder outputs of training patients.

        Encodes batches of one pass over ``dataloader`` until ``num_inducing``
        representations are available and keeps a random subset of that size
        (paper Sec. 3.3). For ``head="linear"`` only ``num_train`` is set.

        Args:
            dataloader: Shuffled training dataloader.
            num_train: Training-set size for the KL scaling. Defaults to
                ``len(dataloader.dataset)``.

        Raises:
            ValueError: If the loader has fewer than ``num_inducing`` samples.

        Examples:
            >>> model.initialize_inducing_points(train_loader)  # doctest: +SKIP
        """
        if num_train is None:
            num_train = len(dataloader.dataset)
        self.num_train.fill_(float(num_train))
        if self.head == "linear":
            return
        was_training = self.training
        self.eval()
        chunks, n = [], 0
        for batch in dataloader:
            chunks.append(self.encode(**batch))
            n += chunks[-1].shape[0]
            if n >= self.num_inducing:
                break
        self.train(was_training)
        if n < self.num_inducing:
            raise ValueError(
                f"num_inducing={self.num_inducing} but the loader has only {n} "
                "samples; lower num_inducing"
            )
        z = torch.cat(chunks)
        z = z[torch.randperm(z.shape[0], device=z.device)[: self.num_inducing]]
        self.gp.inducing_points.data.copy_(z)
        self.gp.reset_variational()
        self.inducing_initialized.fill_(True)

    @torch.no_grad()
    def _bin_edges(self, dataloader: DataLoader, n_bins: int) -> torch.Tensor:
        """Interior edges of equal-width histogram bins of the observed targets."""
        ys = [self.get_target(b)[self.observed_mask(b)] for b in dataloader]
        y = torch.cat(ys)
        if y.numel() == 0:
            raise ValueError("pretrain_encoder needs samples with observed events")
        edges = torch.linspace(float(y.min()), float(y.max()), n_bins + 1)
        return edges[1:-1].to(self.device)

    def _dml_batch(
        self, batch: dict, edges: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embeddings and bin labels of a batch's observed samples."""
        keep = self.observed_mask(batch)
        labels = torch.bucketize(self.get_target(batch), edges)
        return self.encode(**batch)[keep], labels[keep]

    def pretrain_encoder(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        n_bins: int = 10,
        margin: float = 0.2,
        lr: float = 3e-4,
        weight_decay: float = 1e-3,
        epochs: int = 200,
        patience: int = 15,
        restore_best: bool = True,
        verbose: bool = False,
    ) -> list[float]:
        """Deep metric learning pre-training of the encoder (paper Sec. 3.3).

        Follows the original code: the observed (log) targets are split into
        equal-width histogram bins that act as classes; the encoder is trained
        with a triplet margin loss on the SNR distance over semihard triplets
        mined in each batch, and stops early when the validation MAP@R has not
        improved for ``patience`` epochs. Right-censored samples are left out,
        since their bin is unknown. Call it before
        :meth:`initialize_inducing_points`; only the encoder is updated.

        Args:
            train_loader: Training dataloader.
            val_loader: Validation dataloader for early stopping; ``None``
                trains for ``epochs`` epochs.
            n_bins: Number of histogram bins (classes).
            margin: Triplet margin.
            lr: Adam learning rate.
            weight_decay: Adam weight decay.
            epochs: Maximum number of epochs.
            patience: Epochs without a better validation MAP@R before stopping.
            restore_best: Reload the encoder of the best validation epoch. The
                original code keeps the last epoch (``False``).
            verbose: Print the loss and MAP@R of each epoch.

        Returns:
            Validation MAP@R per epoch (empty without ``val_loader``).

        Examples:
            >>> history = model.pretrain_encoder(train_loader, val_loader,
            ...                                  epochs=5)  # doctest: +SKIP
            >>> model.initialize_inducing_points(train_loader)  # doctest: +SKIP
        """
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        edges = self._bin_edges(train_loader, n_bins)
        params = self.feature_parameters()
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        modules = [self.static_proj, self.seq_embed, self.rnn]
        history: list[float] = []
        best, best_state, bad = -float("inf"), None, 0
        for epoch in range(epochs):
            self.train()
            losses = []
            for batch in train_loader:
                emb, labels = self._dml_batch(batch, edges)
                if emb.shape[0] < 3:
                    continue
                dist = snr_distance(emb, emb)
                with torch.no_grad():
                    a, p, n = semihard_triplets(dist, labels, margin)
                if a.numel() == 0:
                    continue
                loss = torch.relu(dist[a, p] - dist[a, n] + margin).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            if val_loader is None:
                continue
            self.eval()
            with torch.no_grad():
                pairs = [self._dml_batch(b, edges) for b in val_loader]
                emb = torch.cat([e for e, _ in pairs])
                labels = torch.cat([y for _, y in pairs])
                score = mean_average_precision_at_r(
                    nn.functional.normalize(emb, dim=1), labels
                )
            history.append(score)
            if verbose:
                mean_loss = sum(losses) / max(len(losses), 1)
                print(f"[DML] epoch {epoch} loss={mean_loss:.4f} MAP@R={score:.4f}")
            if score > best:
                best, bad = score, 0
                best_state = [copy.deepcopy(m.state_dict()) for m in modules]
            else:
                bad += 1
                if bad >= patience:
                    break
        if restore_best and best_state is not None:
            for module, state in zip(modules, best_state):
                module.load_state_dict(state)
        self.eval()
        return history

    def forward(self, **kwargs: Feature) -> dict[str, torch.Tensor]:
        """Predict a batch and, if it has labels, compute the loss.

        Args:
            **kwargs: Batch fields from the PyHealth dataloader; labels are
                optional at inference.

        Returns:
            ``mean`` (predicted mean of the log time), ``function_variance``
            (``sigma_f^2``), ``variance`` (``sigma_f^2 + sigma_obs^2``),
            ``logit`` (same as ``mean``) and ``y_prob`` (predicted median time).
            With labels also ``loss`` and ``y_true`` (``[duration, event]``).

        Raises:
            RuntimeError: If a GP head's inducing points were not initialized.

        Examples:
            >>> out = model(**batch)  # doctest: +SKIP
            >>> sorted(out)  # doctest: +SKIP
            ['function_variance', 'logit', 'loss', 'mean', 'variance', ...]
        """
        if not bool(self.inducing_initialized):
            raise RuntimeError(
                "Call model.initialize_inducing_points(train_loader) first."
            )
        mu, var_f, kl = self._predict(self.encode(**kwargs))
        noise = self.noise_variance()
        out = {
            "mean": mu,
            "function_variance": var_f,
            "variance": var_f + noise,
            "logit": mu,
            "y_prob": torch.exp(mu) if self.log_target else mu,
        }
        if self.duration_key in kwargs:
            duration = _value_tensor(kwargs[self.duration_key])
            duration = duration.to(self.device, torch.float32).reshape(-1)
            event = self.get_event(kwargs)
            out["loss"] = dkaft_loss(
                mu,
                var_f,
                noise,
                self.target(duration),
                event,
                kl,
                float(self.num_train),
                objective="svgp" if self.head == "svgp" else "ppgp",
                beta=self.kl_beta,
                censor_std=self.censor_std,
            )
            out["y_true"] = torch.stack([duration, event], dim=-1)
        return out

    @torch.no_grad()
    def predict_distribution(
        self, mc_samples: int = 50, **kwargs: Feature
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predictive mean and variance of the log time, each ``(B,)``.

        GP heads use the analytical predictive distribution. With
        ``mc_dropout > 0``, dropout stays on for ``mc_samples`` stochastic
        passes; the variance is that of the passes' means plus the noise.

        Args:
            mc_samples: Number of stochastic passes (MC Dropout only).
            **kwargs: A batch of input features.

        Returns:
            ``(mean, variance)``.

        Examples:
            >>> mean, var = model.predict_distribution(**batch)  # doctest: +SKIP
        """
        was_training = self.training
        self.eval()
        noise = self.noise_variance()
        if self.mc_dropout > 0:
            for module in self.modules():
                if isinstance(module, nn.Dropout):
                    module.train()
            means = torch.stack(
                [self._predict(self.encode(**kwargs))[0] for _ in range(mc_samples)]
            )
            self.eval()
            mean, variance = means.mean(0), means.var(0, unbiased=False) + noise
        else:
            mean, var_f, _ = self._predict(self.encode(**kwargs))
            variance = var_f + noise
        self.train(was_training)
        return mean, variance

    @torch.no_grad()
    def survival_function(
        self, times: torch.Tensor, **kwargs: Feature
    ) -> torch.Tensor:
        """Survival probability ``S(t | x)`` for each sample and time.

        Uses the same standard deviation as the censored loss
        (``censor_std``).

        Args:
            times: Times on the raw scale, shape ``(K,)``.
            **kwargs: A batch of input features.

        Returns:
            Tensor of shape ``(B, K)``.

        Examples:
            >>> model.survival_function(torch.tensor([1.0, 5.0]),
            ...                         **batch).shape  # doctest: +SKIP
            torch.Size([4, 2])
        """
        was_training = self.training
        self.eval()
        mu, var_f, _ = self._predict(self.encode(**kwargs))
        s2 = self.noise_variance()
        if self.censor_std == "sum":
            std = var_f.clamp_min(1e-12).sqrt() + s2.sqrt()
        else:
            std = (var_f + s2).sqrt()
        t = self.target(times.reshape(-1))
        z = (t[None, :] - mu[:, None]) / std[:, None]
        self.train(was_training)
        return torch.special.ndtr(-z)
