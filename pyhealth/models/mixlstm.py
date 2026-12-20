"""mixLSTM: relaxed parameter sharing over time for clinical time series.

Contributors: Taz Vongpatarakul (NetID: nv21), Gus Suksathien (NetID: ys60)

Paper: Oh, J., Wang, J., Tang, S., Sjoding, M. W. and Wiens, J. (2019).
    "Relaxed Parameter Sharing: Effectively Modeling Time-Varying Relationships
    in Clinical Time-Series." Proceedings of the 4th Machine Learning for
    Healthcare Conference, PMLR 106:27-52.
Paper link: https://proceedings.mlr.press/v106/oh19a.html

Description:
    An LSTM shares one set of parameters across all time steps, which makes it
    hard to learn relationships between inputs and outcome that change during
    an ICU stay (temporal conditional shift). mixLSTM-K learns K independent
    LSTM cells and, at each step t, uses their convex combination: every
    weight and bias of the LSTM and of the output layer is
    ``sum_k lambda_t[k] * W_k``, with mixing coefficients ``lambda_t`` on the
    simplex. shiftLSTM-K (a new cell every ``ceil(T / K)`` steps) is the case
    of one-hot coefficients, and K = 1 is a standard LSTM. Besides the paper's
    learned per-step coefficients, :class:`MixLSTMLayer` implements two
    extensions: coefficients from a small network of time (smooth and defined
    for any sequence length) and of the previous hidden state and time.

    The module also has the paper's baselines that are not LSTMs with a time
    input: :class:`HyperLSTM` (an LSTM whose weights a smaller LSTM rescales
    at every step) and :class:`HourlyMLP` (the per-hour NN and NN+t). All
    models predict at every step, are trained with target replication and
    score a stay by its highest hourly risk.

    No code is copied from the authors' repository
    (https://github.com/MLD3/MLHC2019_Relaxed_Parameter_Sharing, MIT license);
    it was consulted for details the paper leaves out (softmax-parameterized
    coefficients, initialization).
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel

MIXING_MODES: tuple[str, ...] = ("mix", "shift", "parametric", "state")
INIT_SCHEMES: tuple[str, ...] = ("pytorch", "orthogonal")
AGGREGATIONS: tuple[str, ...] = ("max", "last", "mean")
_LAYER_NORM_EPS = 1e-3


def mixing_smoothness(
    weights: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Smoothness penalty on the mixing coefficients of consecutive steps.

    Oh et al. (2019, Sec. 5.3) regularize mixLSTM with ``-alpha * sum_t s_t``,
    where ``s_t`` is the cosine similarity of ``lambda_t`` and
    ``lambda_{t+1}``. This returns ``sum_t (1 - s_t)``, averaged over the
    batch, which has the same gradient and is 0 for constant coefficients.

    Args:
        weights: Mixing coefficients, shape ``(batch, time, cells)``.
        mask: Optional ``(batch, time)`` mask of valid steps; pairs with a
            padded step are ignored.

    Returns:
        torch.Tensor: Scalar penalty.

    Examples:
        >>> import torch
        >>> constant = torch.full((2, 5, 3), 1 / 3)
        >>> float(mixing_smoothness(constant))
        0.0
        >>> switch = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        >>> float(mixing_smoothness(switch))
        1.0
    """
    if weights.dim() != 3:
        raise ValueError(f"weights must be (batch, time, cells), got {weights.shape}.")
    if weights.size(1) < 2:
        return weights.new_zeros(())
    similarity = F.cosine_similarity(weights[:, 1:], weights[:, :-1], dim=-1)
    similarity = similarity.clamp(max=1.0)  # rounding can exceed 1
    pairs = torch.ones_like(similarity)
    if mask is not None:
        mask = mask.to(torch.bool)
        pairs = (mask[:, 1:] & mask[:, :-1]).to(similarity.dtype)
    return ((1.0 - similarity) * pairs).sum(dim=1).mean()


class MixedLinear(nn.Module):
    """A linear layer whose weights are a per-step mixture of K linear layers.

    ``y = sum_k lambda[k] * (W_k x + b_k)``, which equals a linear layer with
    the mixed weights ``sum_k lambda[k] W_k`` and bias ``sum_k lambda[k] b_k``.
    It is the output layer of mixLSTM.

    Args:
        in_features: Size of each input.
        out_features: Size of each output.
        num_cells: Number K of linear layers mixed. Default 1 (a plain linear
            layer).

    Examples:
        >>> import torch
        >>> layer = MixedLinear(8, 1, num_cells=2)
        >>> x = torch.randn(4, 6, 8)  # (batch, time, features)
        >>> weights = torch.softmax(torch.randn(4, 6, 2), dim=-1)
        >>> layer(x, weights).shape
        torch.Size([4, 6, 1])
    """

    def __init__(self, in_features: int, out_features: int, num_cells: int = 1) -> None:
        super().__init__()
        if min(in_features, out_features, num_cells) < 1:
            raise ValueError("in_features, out_features and num_cells must be >= 1.")
        self.in_features = in_features
        self.out_features = out_features
        self.num_cells = num_cells
        self.weight = nn.Parameter(torch.empty(num_cells, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(num_cells, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initializes every cell like ``torch.nn.Linear``."""
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Applies the mixed linear layer.

        Args:
            x: Inputs of shape ``(..., in_features)``.
            weights: Mixing coefficients of shape ``(..., num_cells)``,
                broadcastable to ``x``'s leading shape. Optional when
                ``num_cells == 1``.

        Returns:
            torch.Tensor: Outputs of shape ``(..., out_features)``.
        """
        if self.num_cells == 1:
            return F.linear(x, self.weight[0], self.bias[0])
        if weights is None:
            raise ValueError("weights are required when num_cells > 1.")
        per_cell = torch.einsum("...i,koi->...ko", x, self.weight) + self.bias
        return torch.einsum("...ko,...k->...o", per_cell, weights)

    def extra_repr(self) -> str:
        """Summary shown by ``print(module)``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"num_cells={self.num_cells}"
        )


class MixLSTMLayer(nn.Module):
    """An LSTM layer whose parameters are a per-step mixture of K LSTM cells.

    At step ``t`` the layer runs an LSTM cell with weights
    ``W_t = sum_k lambda_t[k] W_k`` and bias ``b_t = sum_k lambda_t[k] b_k``
    (Oh et al., 2019). The K cells are stored as stacked tensors. The
    coefficients ``lambda_t`` (on the simplex) depend on ``mixing``:

    - ``"mix"`` (mixLSTM): a learned ``max_len x num_cells`` table of logits;
      ``lambda_t`` is the softmax of row ``t``. Steps beyond ``max_len`` use
      the last row.
    - ``"shift"`` (shiftLSTM): fixed one-hot coefficients, a new cell every
      ``ceil(max_len / num_cells)`` steps; ``num_cells = max_len`` gives every
      step its own parameters.
    - ``"parametric"``: ``softmax(g(t / max_len))`` with ``g`` a small MLP,
      smooth by construction and defined for any length.
    - ``"state"``: ``softmax(g([h_{t-1}, t / max_len]))``, which can depend on
      the patient's state as well as time.

    With ``num_cells = 1`` every mode is a standard LSTM.

    Args:
        input_size: Size of each input vector.
        hidden_size: Size of the hidden state.
        num_cells: Number K of LSTM cells. Default 2.
        max_len: Number of steps with their own coefficients (``"mix"``) or
            that the cells are spread over (``"shift"``); the time scale of
            ``"parametric"`` and ``"state"``. Default 48.
        mixing: ``"mix"``, ``"shift"``, ``"parametric"`` or ``"state"``.
        layer_norm: Layer-normalize each gate's pre-activation and the cell
            state before the output ``tanh`` (no learned gain), as the LSTM
            baselines of the authors' code do. Default False.
        init: ``"pytorch"`` (uniform in ``+-1/sqrt(hidden_size)`` like
            ``torch.nn.LSTM`` and the authors' mixLSTM) or ``"orthogonal"``
            (Xavier input weights, orthogonal recurrent weights per gate).
        mixer_hidden_dim: Hidden size of the ``"parametric"`` and ``"state"``
            networks. Default 16.
        dropout: Dropout on the inputs. Default 0.
        mixing_scale: ``"mix"`` only. The logit table is stored divided by
            this factor (with the same initial logits), which multiplies the
            optimizer's effective step on the logits by it. Default 1 (the
            paper). With the paper's budget the coefficients barely leave
            their random initialization; 10 lets them adapt.

    Examples:
        >>> import torch
        >>> layer = MixLSTMLayer(input_size=5, hidden_size=8, num_cells=2, max_len=6)
        >>> x = torch.randn(3, 6, 5)  # (batch, time, features)
        >>> outputs, last, weights = layer(x)
        >>> outputs.shape, last.shape, weights.shape
        (torch.Size([3, 6, 8]), torch.Size([3, 8]), torch.Size([3, 6, 2]))
        >>> MixLSTMLayer(5, 8, num_cells=3, max_len=6, mixing="shift").time_weights(6)
        tensor([[1., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0., 0., 1.]])
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_cells: int = 2,
        max_len: int = 48,
        mixing: str = "mix",
        layer_norm: bool = False,
        init: str = "pytorch",
        mixer_hidden_dim: int = 16,
        dropout: float = 0.0,
        mixing_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if min(input_size, hidden_size, num_cells, max_len, mixer_hidden_dim) < 1:
            raise ValueError(
                "input_size, hidden_size, num_cells, max_len and mixer_hidden_dim "
                "must be positive."
            )
        if mixing not in MIXING_MODES:
            raise ValueError(f"mixing must be one of {MIXING_MODES}, got {mixing!r}.")
        if init not in INIT_SCHEMES:
            raise ValueError(f"init must be one of {INIT_SCHEMES}, got {init!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        if not mixing_scale > 0:
            raise ValueError(f"mixing_scale must be positive, got {mixing_scale}.")
        if mixing == "shift" and num_cells > max_len:
            raise ValueError(
                f"shift mixing needs num_cells <= max_len, got {num_cells} > {max_len}."
            )
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_cells = num_cells
        self.max_len = max_len
        self.mixing = mixing
        self.layer_norm = layer_norm
        self.init = init
        self.mixer_hidden_dim = mixer_hidden_dim
        self.mixing_scale = float(mixing_scale)

        gates = 4 * hidden_size  # input, forget, cell and output gates
        self.weight_ih = nn.Parameter(torch.empty(num_cells, gates, input_size))
        self.weight_hh = nn.Parameter(torch.empty(num_cells, gates, hidden_size))
        self.bias = nn.Parameter(torch.empty(num_cells, gates))
        self.mixing_logits: nn.Parameter | None = None
        self.mixer: nn.Module | None = None
        if num_cells > 1 and mixing == "mix":
            self.mixing_logits = nn.Parameter(torch.empty(max_len, num_cells))
        elif num_cells > 1 and mixing in ("parametric", "state"):
            extra = hidden_size if mixing == "state" else 0
            self.mixer = nn.Sequential(
                nn.Linear(1 + extra, mixer_hidden_dim),
                nn.Tanh(),
                nn.Linear(mixer_hidden_dim, num_cells),
            )
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initializes each cell independently (see ``init``)."""
        bound = 1.0 / math.sqrt(self.hidden_size)
        for weight in (self.weight_ih, self.weight_hh, self.bias):
            nn.init.uniform_(weight, -bound, bound)
        if self.init == "orthogonal":
            hidden = self.hidden_size
            with torch.no_grad():
                for k in range(self.num_cells):
                    nn.init.xavier_uniform_(self.weight_ih[k])
                    for gate in range(4):
                        nn.init.orthogonal_(
                            self.weight_hh[k, gate * hidden : (gate + 1) * hidden]
                        )
        if self.mixing_logits is not None:
            # Random logits in [0, 1], as in the authors' code (stored divided
            # by mixing_scale).
            nn.init.uniform_(self.mixing_logits, 0.0, 1.0 / self.mixing_scale)
        if self.mixer is not None:
            for module in self.mixer.modules():
                if isinstance(module, nn.Linear):
                    module.reset_parameters()

    @property
    def time_dependent_only(self) -> bool:
        """Whether the coefficients depend on time alone (not on the state)."""
        return self.num_cells == 1 or self.mixing != "state"

    def time_weights(
        self,
        seq_len: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Mixing coefficients of steps ``0 .. seq_len - 1``.

        Args:
            seq_len: Number of steps.
            device: Device of the result. Defaults to the parameters' device.
            dtype: Floating dtype of the result. Defaults to the parameters'.

        Returns:
            torch.Tensor: ``(seq_len, num_cells)`` coefficients; each row sums
            to 1.

        Raises:
            ValueError: For ``mixing="state"`` with more than one cell, whose
                coefficients depend on the hidden state.
        """
        device = self.bias.device if device is None else device
        dtype = self.bias.dtype if dtype is None else dtype
        steps = torch.arange(seq_len, device=device)
        if self.num_cells == 1:
            return torch.ones(seq_len, 1, device=device, dtype=dtype)
        if self.mixing == "mix":
            assert self.mixing_logits is not None
            rows = self.mixing_logits[steps.clamp(max=self.max_len - 1)]
            logits = rows * self.mixing_scale
            return torch.softmax(logits, dim=-1).to(dtype)
        if self.mixing == "shift":
            segment = math.ceil(self.max_len / self.num_cells)
            cells = torch.div(steps, segment, rounding_mode="floor")
            cells = cells.clamp(max=self.num_cells - 1)
            return F.one_hot(cells, self.num_cells).to(dtype)
        if self.mixing == "parametric":
            assert self.mixer is not None
            time = (steps.to(dtype) / self.max_len).unsqueeze(-1)
            return torch.softmax(self.mixer(time), dim=-1)
        raise ValueError(
            "mixing='state' coefficients depend on the hidden state; read them "
            "from the third output of forward()."
        )

    def _cell(
        self,
        gates: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One LSTM update from gate pre-activations; padded steps keep the state."""
        hidden = self.hidden_size
        if self.layer_norm:
            gates = F.layer_norm(
                gates.view(-1, 4, hidden), (hidden,), eps=_LAYER_NORM_EPS
            ).view(-1, 4 * hidden)
        i, f, g, o = gates.chunk(4, dim=-1)
        c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        c_out = (
            F.layer_norm(c_new, (hidden,), eps=_LAYER_NORM_EPS)
            if self.layer_norm
            else c_new
        )
        h_new = torch.sigmoid(o) * torch.tanh(c_out)
        valid = valid.unsqueeze(-1)
        return torch.where(valid, h_new, h), torch.where(valid, c_new, c)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs the layer over a batch of sequences.

        Args:
            x: Inputs of shape ``(batch, time, input_size)``.
            mask: Optional ``(batch, time)`` mask, 1 for valid steps. At a
                padded step the hidden and cell states are carried over
                unchanged.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ``outputs`` ``(batch, time, hidden_size)``, the hidden state at
            each step; ``last_outputs`` ``(batch, hidden_size)``, the hidden
            state after the last valid step; and ``weights``
            ``(batch, time, num_cells)``, the mixing coefficients used at each
            step.
        """
        if x.dim() != 3 or x.size(-1) != self.input_size:
            raise ValueError(
                f"x must be (batch, time, {self.input_size}), got {tuple(x.shape)}."
            )
        batch, steps, _ = x.shape
        if mask is None:
            mask = torch.ones(batch, steps, dtype=torch.bool, device=x.device)
        mask = mask.to(device=x.device, dtype=torch.bool)
        x = self.dropout(x)
        h = x.new_zeros(batch, self.hidden_size)
        c = x.new_zeros(batch, self.hidden_size)
        outputs = []

        if not self.time_dependent_only:  # state-dependent coefficients
            assert self.mixer is not None
            projected = torch.einsum("btd,kgd->btkg", x, self.weight_ih) + self.bias
            weights = []
            for t in range(steps):
                time = x.new_full((batch, 1), t / self.max_len)
                lam = torch.softmax(self.mixer(torch.cat([h, time], dim=-1)), dim=-1)
                recurrent = torch.einsum("bh,kgh->bkg", h, self.weight_hh)
                gates = torch.einsum("bkg,bk->bg", projected[:, t] + recurrent, lam)
                h, c = self._cell(gates, h, c, mask[:, t])
                outputs.append(h)
                weights.append(lam)
            return torch.stack(outputs, dim=1), h, torch.stack(weights, dim=1)

        lam = self.time_weights(steps, device=x.device, dtype=x.dtype)
        if self.num_cells == 1:
            gates_x = F.linear(x, self.weight_ih[0], self.bias[0])
            recurrent_weights = [self.weight_hh[0]] * steps
        elif self.mixing == "shift":
            cells = lam.argmax(dim=-1)
            gates_x = torch.einsum("btd,tgd->btg", x, self.weight_ih[cells])
            gates_x = gates_x + self.bias[cells]
            recurrent_weights = [self.weight_hh[k] for k in cells.tolist()]
        else:
            mixed_ih = torch.einsum("tk,kgd->tgd", lam, self.weight_ih)
            gates_x = torch.einsum("btd,tgd->btg", x, mixed_ih) + lam @ self.bias
            recurrent_weights = [
                torch.einsum("k,kgh->gh", lam[t], self.weight_hh) for t in range(steps)
            ]
        for t in range(steps):
            gates = gates_x[:, t] + h @ recurrent_weights[t].T
            h, c = self._cell(gates, h, c, mask[:, t])
            outputs.append(h)
        weights = lam.unsqueeze(0).expand(batch, steps, self.num_cells)
        return torch.stack(outputs, dim=1), h, weights

    def extra_repr(self) -> str:
        """Summary shown by ``print(module)``."""
        return (
            f"input_size={self.input_size}, hidden_size={self.hidden_size}, "
            f"num_cells={self.num_cells}, max_len={self.max_len}, "
            f"mixing={self.mixing!r}, layer_norm={self.layer_norm}, init={self.init!r}"
        )


def _feature_value(
    feature: Any, schema: Sequence[str], model_name: str = "MixLSTM"
) -> torch.Tensor:
    """The ``value`` tensor of a feature that may come as a tuple."""
    if isinstance(feature, (tuple, list)):
        if "value" not in schema:
            raise ValueError(f"{model_name} needs features with a 'value' tensor.")
        feature = feature[schema.index("value")]
    return torch.as_tensor(feature)


def _feature_shapes(
    dataset: SampleDataset, feature_keys: Sequence[str], model_name: str = "MixLSTM"
) -> tuple[dict[str, int], int]:
    """Width of each time-series feature and the length of the sequences.

    The length comes from the processors when they record a fixed input
    shape (``TensorProcessor``), otherwise from the first sample.
    """
    processors: Mapping[str, Any] = dataset.input_processors
    first = None
    for sample in dataset:
        first = sample
        break
    if first is None:
        raise ValueError(
            f"{model_name} needs a non-empty dataset to infer input sizes."
        )
    widths: dict[str, int] = {}
    lengths: list[int] = []
    for key in feature_keys:
        processor = processors[key]
        if getattr(processor, "is_token", lambda: False)():
            raise ValueError(
                f"{model_name} reads dense time series; feature {key!r} holds "
                f"tokens ({type(processor).__name__}). Use 'tensor' or "
                "'timeseries' fields."
            )
        value = _feature_value(first[key], processor.schema(), model_name)
        if value.dim() == 1:
            value = value.unsqueeze(-1)
        if value.dim() != 2:
            raise ValueError(
                f"{model_name} expects each sample's {key!r} to be (time, "
                f"features), got shape {tuple(value.shape)}."
            )
        widths[key] = int(value.shape[-1])
        shape = getattr(processor, "_shape", None)
        known = shape is not None and len(shape) == 2 and shape[0] is not None
        lengths.append(int(shape[0]) if known else int(value.shape[0]))
    return widths, max(lengths)


class _StepwiseModel(BaseModel):
    """Shared machinery of the models that predict at every step.

    Concatenates the dataset's time-series features, finds padded steps
    (all features zero), trains with target replication (the label
    processor's loss over every valid step) and aggregates the step logits
    into the sample's logit (``"max"``: highest hourly risk). Subclasses
    implement :meth:`_step_outputs`.
    """

    def __init__(
        self, dataset: SampleDataset, aggregate: str = "max", dropout: float = 0.0
    ) -> None:
        super().__init__(dataset=dataset)
        name = type(self).__name__
        if len(self.label_keys) != 1:
            raise ValueError(
                f"{name} supports exactly one label, got {self.label_keys}."
            )
        self.label_key = self.label_keys[0]
        mode = self.mode
        if mode not in ("binary", "multilabel", "multiclass", "regression"):
            raise ValueError(
                f"{name} supports binary, multilabel, multiclass and regression "
                f"labels (one per sample), got {mode!r}."
            )
        if aggregate not in AGGREGATIONS:
            raise ValueError(
                f"aggregate must be one of {AGGREGATIONS}, got {aggregate!r}."
            )
        if aggregate == "max" and mode not in ("binary", "multilabel"):
            raise ValueError(
                f"aggregate='max' is defined for binary and multilabel labels; use "
                f"'last' or 'mean' for {mode!r} labels."
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        self.feature_widths, self.data_len = _feature_shapes(
            dataset, self.feature_keys, name
        )
        self.input_size = sum(self.feature_widths.values())
        self.aggregate = aggregate
        self.dropout = nn.Dropout(dropout)

    def _inputs(self, kwargs: Mapping[str, Any]) -> torch.Tensor:
        """Concatenates the features into a ``(batch, time, input_size)`` tensor."""
        parts = []
        for key in self.feature_keys:
            schema = self.dataset.input_processors[key].schema()
            value = _feature_value(kwargs[key], schema, type(self).__name__)
            value = value.to(self.device).float()
            if value.dim() == 2:
                value = value.unsqueeze(-1)
            if value.dim() != 3:
                raise ValueError(
                    f"Feature {key!r} must be (batch, time, features), got "
                    f"{tuple(value.shape)}."
                )
            parts.append(value)
        lengths = {part.size(1) for part in parts}
        if len(lengths) > 1:
            raise ValueError(
                f"All features must have the same number of steps, got {lengths}."
            )
        x = torch.cat(parts, dim=-1)
        if x.size(-1) != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} input features, got {x.size(-1)}."
            )
        return x

    @staticmethod
    def _last_step(mask: torch.Tensor) -> torch.Tensor:
        """Index of the last valid step of each sample."""
        steps = torch.arange(1, mask.size(1) + 1, device=mask.device)
        return (mask.long() * steps).argmax(dim=1)

    def _aggregate(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Sample-level logits from step logits ``(batch, time, outputs)``."""
        valid = mask.unsqueeze(-1)
        if self.aggregate == "max":
            return logits.masked_fill(~valid, float("-inf")).amax(dim=1)
        if self.aggregate == "mean":
            total = (logits * valid).sum(dim=1)
            return total / mask.sum(dim=1, keepdim=True).clamp(min=1)
        last = self._last_step(mask)
        return logits[torch.arange(logits.size(0), device=logits.device), last]

    def _replicated_loss(
        self, logits: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """The label processor's loss over all valid steps (target replication)."""
        steps = mask.sum(dim=1)
        targets = y_true.repeat_interleave(steps, dim=0)
        return self.label_processor.loss(logits[mask], targets)

    def _step_outputs(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step logits ``(batch, time, outputs)``, an embedding ``(batch, dim)``
        and extra outputs."""
        raise NotImplementedError

    def _penalty(
        self, extras: Mapping[str, torch.Tensor], mask: torch.Tensor
    ) -> torch.Tensor | None:
        """A regularization term added to the loss (none by default)."""
        return None

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Forward propagation.

        Args:
            **kwargs: A batch from :func:`~pyhealth.datasets.get_dataloader`:
                every feature key and, optionally, the label key. Pass
                ``embed=True`` to also return an embedding of each sample.

        Returns:
            dict[str, torch.Tensor]: ``logit`` and ``y_prob`` (sample level,
            ``(batch, outputs)``); ``logit_steps`` ``(batch, time, outputs)``;
            ``loss`` and ``y_true`` when the label is given; ``embed`` if
            requested; and model-specific outputs.
        """
        x = self._inputs(kwargs)
        mask = x.abs().sum(dim=-1) > 0
        mask[~mask.any(dim=1), 0] = True  # an all-padding sample keeps one step
        step_logits, embedding, extras = self._step_outputs(x, mask)
        logits = self._aggregate(step_logits, mask)
        results = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
            "logit_steps": step_logits,
            **extras,
        }
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            loss = self._replicated_loss(step_logits, y_true, mask)
            penalty = self._penalty(extras, mask)
            if penalty is not None:
                loss = loss + penalty
            results["loss"] = loss
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = embedding
        return results


class MixLSTM(_StepwiseModel):
    """mixLSTM for clinical time series (Oh et al., MLHC 2019).

    The model of "Relaxed Parameter Sharing: Effectively Modeling
    Time-Varying Relationships in Clinical Time-Series"
    (https://proceedings.mlr.press/v106/oh19a.html). It concatenates the
    dataset's time-series features on the last axis (every feature must be
    ``(time, features)`` per sample, with the same number of steps), runs a
    :class:`MixLSTMLayer` and applies a :class:`MixedLinear` output layer with
    the same mixing coefficients at every step.

    As in the paper, the model predicts at every step and is trained with
    target replication: the loss averages the label processor's loss (binary
    cross-entropy for binary labels) over all valid steps, each with the
    sample's label. The sample-level prediction aggregates the step logits;
    with the default ``aggregate="max"`` a stay's risk is its highest hourly
    risk ("flagged if any hour crosses the threshold"), so PyHealth's
    :class:`~pyhealth.trainer.Trainer` and binary metrics give the paper's
    AUROC and AUPR. Steps whose features are all zero are padding (the
    convention of :class:`~pyhealth.models.RNN`); they are skipped by the loss
    and the aggregation.

    Variants (all with matched implementation, so they differ only in how
    parameters are shared over time):

    - LSTM: ``num_cells=1``.
    - shiftLSTM-K: ``mixing="shift"``, ``num_cells=K``.
    - mixLSTM-K: ``mixing="mix"`` (default), ``num_cells=K``.
    - Extensions: ``mixing="parametric"`` or ``mixing="state"``.
    - LSTM+t and LSTM+TE: ``num_cells=1`` with the ``time_feature`` option of
      :class:`~pyhealth.tasks.ICUOutcomePredictionMIMIC3`.

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` with dense
            time-series inputs (e.g. ``"tensor"`` fields) and one binary,
            multilabel, multiclass or regression label.
        hidden_dim: Hidden size of the LSTM cells. Default 100.
        num_cells: Number K of LSTM cells. Default 2.
        mixing: ``"mix"``, ``"shift"``, ``"parametric"`` or ``"state"``; see
            :class:`MixLSTMLayer`.
        max_len: Steps covered by the mixing table / shift schedule. Defaults
            to the sequence length of the dataset.
        layer_norm: See :class:`MixLSTMLayer`. Default False.
        init: ``"pytorch"`` or ``"orthogonal"``; see :class:`MixLSTMLayer`.
        mixer_hidden_dim: Hidden size of the mixing network of the
            ``"parametric"`` and ``"state"`` modes. Default 16.
        dropout: Dropout on the hidden states before the output layer.
            Default 0.
        aggregate: How step logits become the sample's logit: ``"max"``
            (paper; binary and multilabel only), ``"last"`` or ``"mean"``.
        smoothness: Weight ``alpha`` of :func:`mixing_smoothness` in the loss.
            Default 0.
        mixing_scale: Speeds up learning of the ``"mix"`` coefficients; see
            :class:`MixLSTMLayer`. Default 1 (the paper).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> rng = np.random.default_rng(0)
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "vitals": rng.normal(size=(6, 4)).astype("float32"),
        ...         "label": i % 2,
        ...     }
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"vitals": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = MixLSTM(dataset, hidden_dim=8, num_cells=2)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> out = model(**batch)
        >>> out["y_prob"].shape, out["logit_steps"].shape, out["mixing_weights"].shape
        (torch.Size([4, 1]), torch.Size([4, 6, 1]), torch.Size([4, 6, 2]))
        >>> out["loss"].backward()
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dim: int = 100,
        num_cells: int = 2,
        mixing: str = "mix",
        max_len: int | None = None,
        layer_norm: bool = False,
        init: str = "pytorch",
        mixer_hidden_dim: int = 16,
        dropout: float = 0.0,
        aggregate: str = "max",
        smoothness: float = 0.0,
        mixing_scale: float = 1.0,
    ) -> None:
        if smoothness < 0:
            raise ValueError(f"smoothness must be non-negative, got {smoothness}.")
        super().__init__(dataset, aggregate=aggregate, dropout=dropout)
        self.hidden_dim = hidden_dim
        self.num_cells = num_cells
        self.mixing = mixing
        self.max_len = int(max_len) if max_len is not None else self.data_len
        self.smoothness = float(smoothness)

        self.mixlstm = MixLSTMLayer(
            input_size=self.input_size,
            hidden_size=hidden_dim,
            num_cells=num_cells,
            max_len=self.max_len,
            mixing=mixing,
            layer_norm=layer_norm,
            init=init,
            mixer_hidden_dim=mixer_hidden_dim,
            mixing_scale=mixing_scale,
        )
        self.fc = MixedLinear(
            hidden_dim, self.label_processor.output_size(), num_cells=num_cells
        )

    def mixing_weights(self, seq_len: int | None = None) -> torch.Tensor:
        """The mixing coefficients of each step, for time-only mixing.

        Args:
            seq_len: Number of steps. Defaults to ``max_len``.

        Returns:
            torch.Tensor: ``(seq_len, num_cells)`` coefficients.

        Raises:
            ValueError: For ``mixing="state"``; use ``forward()["mixing_weights"]``.
        """
        with torch.no_grad():
            return self.mixlstm.time_weights(seq_len or self.max_len).cpu()

    def _step_outputs(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step logits, the embedding and extra outputs; see the base class."""
        outputs, last, weights = self.mixlstm(x, mask)
        step_logits = self.fc(self.dropout(outputs), weights)
        return step_logits, last, {"mixing_weights": weights}

    def _penalty(
        self, extras: Mapping[str, torch.Tensor], mask: torch.Tensor
    ) -> torch.Tensor | None:
        """The smoothness penalty on the mixing coefficients, if enabled."""
        weights = extras["mixing_weights"]
        if self.smoothness > 0 and weights.requires_grad:
            return self.smoothness * mixing_smoothness(weights, mask)
        return None

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Forward propagation.

        Args:
            **kwargs: A batch from :func:`~pyhealth.datasets.get_dataloader`:
                every feature key and, optionally, the label key. Pass
                ``embed=True`` to also return the final hidden states.

        Returns:
            dict[str, torch.Tensor]: ``logit`` and ``y_prob`` (sample level,
            ``(batch, outputs)``); ``logit_steps`` ``(batch, time, outputs)``;
            ``mixing_weights`` ``(batch, time, num_cells)``; ``loss`` and
            ``y_true`` when the label is given; ``embed`` ``(batch,
            hidden_dim)`` if requested.
        """
        return super().forward(**kwargs)


class HyperLSTMLayer(nn.Module):
    """An LSTM whose weights a smaller LSTM rescales at every step (HyperLSTM).

    The HyperLSTM baseline of Oh et al. (2019), after Ha, Dai and Le (2017),
    "HyperNetworks" (ICLR), Sec. 3.2, in its memory-efficient weight-scaling
    form. An auxiliary LSTM reads ``[x_t, h_{t-1}]``; from its hidden state it
    computes small embeddings ``z_x, z_h, z_b`` (one per gate), which give the
    main LSTM's gate pre-activations

    ``d_x(z_x) * (W_x x_t) + d_h(z_h) * (W_h h_{t-1}) + b_0 + b(z_b)``,

    where ``d_x``, ``d_h`` and ``b`` are linear in the embeddings: each row of
    the main weights is scaled by a step-specific scalar. The scales start at 1
    and the bias shift at 0, so at initialization the layer computes an LSTM
    with weights ``W_x``, ``W_h`` and bias ``b_0``. Unlike mixLSTM, the
    weights change through a scalar per row, driven by the patient's state.

    Args:
        input_size: Size of each input vector.
        hidden_size: Hidden size of the main LSTM.
        hyper_hidden_size: Hidden size of the auxiliary LSTM. Default 16.
        embedding_size: Size of each embedding ``z`` (per gate). Default 4.
        layer_norm: Layer-normalize the main LSTM's gate pre-activations and
            cell state (as :class:`MixLSTMLayer`). Default False.
        init: ``"pytorch"`` or ``"orthogonal"`` for the main LSTM weights;
            see :class:`MixLSTMLayer`.
        dropout: Dropout on the inputs. Default 0.

    Examples:
        >>> import torch
        >>> layer = HyperLSTMLayer(input_size=5, hidden_size=8, hyper_hidden_size=4)
        >>> outputs, last = layer(torch.randn(3, 6, 5))
        >>> outputs.shape, last.shape
        (torch.Size([3, 6, 8]), torch.Size([3, 8]))
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        hyper_hidden_size: int = 16,
        embedding_size: int = 4,
        layer_norm: bool = False,
        init: str = "pytorch",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(input_size, hidden_size, hyper_hidden_size, embedding_size) < 1:
            raise ValueError(
                "input_size, hidden_size, hyper_hidden_size and embedding_size "
                "must be positive."
            )
        if init not in INIT_SCHEMES:
            raise ValueError(f"init must be one of {INIT_SCHEMES}, got {init!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.hyper_hidden_size = hyper_hidden_size
        self.embedding_size = embedding_size
        self.layer_norm = layer_norm
        self.init = init
        gates = 4 * hidden_size
        self.weight_ih = nn.Parameter(torch.empty(gates, input_size))
        self.weight_hh = nn.Parameter(torch.empty(gates, hidden_size))
        self.bias = nn.Parameter(torch.empty(gates))
        self.hyper_cell = nn.LSTMCell(input_size + hidden_size, hyper_hidden_size)
        self.embed_x = nn.Linear(hyper_hidden_size, 4 * embedding_size)
        self.embed_h = nn.Linear(hyper_hidden_size, 4 * embedding_size)
        self.embed_b = nn.Linear(hyper_hidden_size, 4 * embedding_size, bias=False)
        self.scale_x = nn.Parameter(torch.empty(4, hidden_size, embedding_size))
        self.scale_h = nn.Parameter(torch.empty(4, hidden_size, embedding_size))
        self.shift_b = nn.Parameter(torch.empty(4, hidden_size, embedding_size))
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Main LSTM as :class:`MixLSTMLayer`; scales 1 and shift 0 at start."""
        bound = 1.0 / math.sqrt(self.hidden_size)
        for weight in (self.weight_ih, self.weight_hh, self.bias):
            nn.init.uniform_(weight, -bound, bound)
        if self.init == "orthogonal":
            hidden = self.hidden_size
            with torch.no_grad():
                nn.init.xavier_uniform_(self.weight_ih)
                for gate in range(4):
                    nn.init.orthogonal_(
                        self.weight_hh[gate * hidden : (gate + 1) * hidden]
                    )
        self.hyper_cell.reset_parameters()
        for embed in (self.embed_x, self.embed_h):
            nn.init.zeros_(embed.weight)  # z = 1 at the start ...
            nn.init.ones_(embed.bias)
        for scale in (self.scale_x, self.scale_h):
            nn.init.constant_(scale, 1.0 / self.embedding_size)  # ... so d = 1
        nn.init.normal_(self.embed_b.weight, std=0.01)
        nn.init.zeros_(self.shift_b)  # no bias shift at the start

    def _cell(
        self,
        gates: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One LSTM update from gate pre-activations."""
        hidden = self.hidden_size
        if self.layer_norm:
            gates = F.layer_norm(
                gates.view(-1, 4, hidden), (hidden,), eps=_LAYER_NORM_EPS
            ).view(-1, 4 * hidden)
        i, f, g, o = gates.chunk(4, dim=-1)
        c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        c_out = (
            F.layer_norm(c_new, (hidden,), eps=_LAYER_NORM_EPS)
            if self.layer_norm
            else c_new
        )
        return torch.sigmoid(o) * torch.tanh(c_out), c_new

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs the layer over a batch of sequences.

        Args:
            x: Inputs of shape ``(batch, time, input_size)``.
            mask: Optional ``(batch, time)`` mask, 1 for valid steps. At a
                padded step every state is carried over unchanged.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``outputs`` ``(batch, time,
            hidden_size)`` and the hidden state after the last valid step
            ``(batch, hidden_size)``.
        """
        if x.dim() != 3 or x.size(-1) != self.input_size:
            raise ValueError(
                f"x must be (batch, time, {self.input_size}), got {tuple(x.shape)}."
            )
        batch, steps, _ = x.shape
        if mask is None:
            mask = torch.ones(batch, steps, dtype=torch.bool, device=x.device)
        mask = mask.to(device=x.device, dtype=torch.bool)
        x = self.dropout(x)
        gates_x = F.linear(x, self.weight_ih)  # (batch, time, 4 * hidden)
        h = x.new_zeros(batch, self.hidden_size)
        c = x.new_zeros(batch, self.hidden_size)
        hyper_h = x.new_zeros(batch, self.hyper_hidden_size)
        hyper_c = x.new_zeros(batch, self.hyper_hidden_size)
        size = self.embedding_size
        outputs = []
        for t in range(steps):
            valid = mask[:, t].unsqueeze(-1)
            new_hyper_h, new_hyper_c = self.hyper_cell(
                torch.cat([x[:, t], h], dim=-1), (hyper_h, hyper_c)
            )
            z_x = self.embed_x(new_hyper_h).view(batch, 4, size)
            z_h = self.embed_h(new_hyper_h).view(batch, 4, size)
            z_b = self.embed_b(new_hyper_h).view(batch, 4, size)
            d_x = torch.einsum("bgz,ghz->bgh", z_x, self.scale_x).reshape(batch, -1)
            d_h = torch.einsum("bgz,ghz->bgh", z_h, self.scale_h).reshape(batch, -1)
            b_t = torch.einsum("bgz,ghz->bgh", z_b, self.shift_b).reshape(batch, -1)
            gates = (
                d_x * gates_x[:, t] + d_h * (h @ self.weight_hh.T) + self.bias + b_t
            )
            new_h, new_c = self._cell(gates, h, c)
            h = torch.where(valid, new_h, h)
            c = torch.where(valid, new_c, c)
            hyper_h = torch.where(valid, new_hyper_h, hyper_h)
            hyper_c = torch.where(valid, new_hyper_c, hyper_c)
            outputs.append(h)
        return torch.stack(outputs, dim=1), h

    def extra_repr(self) -> str:
        """Summary shown by ``print(module)``."""
        return (
            f"input_size={self.input_size}, hidden_size={self.hidden_size}, "
            f"hyper_hidden_size={self.hyper_hidden_size}, "
            f"embedding_size={self.embedding_size}, layer_norm={self.layer_norm}, "
            f"init={self.init!r}"
        )


class HyperLSTM(_StepwiseModel):
    """HyperLSTM baseline for clinical time series (Oh et al., 2019).

    A :class:`HyperLSTMLayer` (an LSTM whose weights a smaller LSTM rescales
    at every step; Ha et al., 2017) with a linear output layer, trained and
    scored exactly like :class:`MixLSTM`: target replication over all valid
    steps and, by default, the maximum step risk as the sample's prediction.
    Oh et al. (2019) use it as the strongest baseline that adapts parameters
    over time without separate cells.

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` with dense
            time-series inputs and one label (see :class:`MixLSTM`).
        hidden_dim: Hidden size of the main LSTM. Default 100.
        hyper_hidden_dim: Hidden size of the auxiliary LSTM (the paper's
            "auxiliary size", searched over 25-150). Default 32.
        embedding_dim: Size of the per-gate embeddings. Default 4.
        layer_norm: See :class:`HyperLSTMLayer`. Default False.
        init: ``"pytorch"`` or ``"orthogonal"``. Default ``"pytorch"``.
        dropout: Dropout on the hidden states before the output layer.
            Default 0.
        aggregate: ``"max"`` (paper), ``"last"`` or ``"mean"``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> rng = np.random.default_rng(0)
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "vitals": rng.normal(size=(6, 4)).astype("float32"),
        ...         "label": i % 2,
        ...     }
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"vitals": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = HyperLSTM(dataset, hidden_dim=8, hyper_hidden_dim=4)
        >>> out = model(**next(iter(get_dataloader(dataset, batch_size=4))))
        >>> out["y_prob"].shape, out["logit_steps"].shape
        (torch.Size([4, 1]), torch.Size([4, 6, 1]))
        >>> out["loss"].backward()
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dim: int = 100,
        hyper_hidden_dim: int = 32,
        embedding_dim: int = 4,
        layer_norm: bool = False,
        init: str = "pytorch",
        dropout: float = 0.0,
        aggregate: str = "max",
    ) -> None:
        super().__init__(dataset, aggregate=aggregate, dropout=dropout)
        self.hidden_dim = hidden_dim
        self.hyperlstm = HyperLSTMLayer(
            input_size=self.input_size,
            hidden_size=hidden_dim,
            hyper_hidden_size=hyper_hidden_dim,
            embedding_size=embedding_dim,
            layer_norm=layer_norm,
            init=init,
        )
        self.fc = nn.Linear(hidden_dim, self.label_processor.output_size())

    def _step_outputs(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step logits, the embedding and extra outputs; see the base class."""
        outputs, last = self.hyperlstm(x, mask)
        return self.fc(self.dropout(outputs)), last, {}


class HourlyMLP(_StepwiseModel):
    """Per-step feed-forward network: the NN and NN+t baselines of Oh et al.

    The same one-hidden-layer ReLU network is applied independently at every
    step, so the prediction at hour ``t`` sees only that hour's features (with
    carry-forward imputation, the latest value of each variable). With the
    relative time ``t / T`` among the inputs (``time_feature="relative"`` of
    :class:`~pyhealth.tasks.ICUOutcomePredictionMIMIC3`) it is NN+t. Training
    and scoring are those of :class:`MixLSTM` (target replication; maximum
    step risk).

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` with dense
            time-series inputs and one label (see :class:`MixLSTM`).
        hidden_dim: Hidden units (the paper searched 25-1000). Default 100.
        dropout: Dropout on the hidden units. Default 0.
        aggregate: ``"max"`` (paper), ``"last"`` or ``"mean"``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> rng = np.random.default_rng(0)
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "vitals": rng.normal(size=(6, 4)).astype("float32"),
        ...         "label": i % 2,
        ...     }
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"vitals": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = HourlyMLP(dataset, hidden_dim=8)
        >>> out = model(**next(iter(get_dataloader(dataset, batch_size=4))))
        >>> out["y_prob"].shape, out["logit_steps"].shape
        (torch.Size([4, 1]), torch.Size([4, 6, 1]))
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dim: int = 100,
        dropout: float = 0.0,
        aggregate: str = "max",
    ) -> None:
        super().__init__(dataset, aggregate=aggregate, dropout=dropout)
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        self.hidden_dim = hidden_dim
        self.hidden = nn.Linear(self.input_size, hidden_dim)
        self.fc = nn.Linear(hidden_dim, self.label_processor.output_size())

    def _step_outputs(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Step logits, the embedding and extra outputs; see the base class."""
        hidden = torch.relu(self.hidden(x))
        last = hidden[torch.arange(x.size(0), device=x.device), self._last_step(mask)]
        return self.fc(self.dropout(hidden)), last, {}
