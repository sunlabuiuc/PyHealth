"""Relaxed parameter sharing for clinical time series (mixLSTM).

Contributor: Tejna Dasari (tejnad2@illinois.edu)

Paper: Jeeheh Oh, Jiaxuan Wang, Shengpu Tang, Michael W. Sjoding, and
    Jenna Wiens. "Relaxed Parameter Sharing: Effectively Modeling
    Time-Varying Relationships in Clinical Time-Series." Proceedings of the
    4th Machine Learning for Healthcare Conference (MLHC), PMLR 106:27-52,
    2019.
Paper link: https://proceedings.mlr.press/v106/oh19a.html

Description: A standard recurrent network applies one set of weights at
every time step. The paper argues that this *full* parameter sharing hurts
when the relationship between inputs and outcome changes over the course of
a hospital stay (temporal conditional shift). mixLSTM keeps ``K``
independent copies of the recurrent weights and, at each step, applies a
convex combination of them whose mixing weights are learned. ``K = 1`` is a
plain LSTM; a one-hot schedule over contiguous blocks of steps is the
paper's shiftLSTM baseline.

This module adds :class:`MixLSTMLayer`, the recurrent layer, and
:class:`MixLSTM`, a drop-in alternative to :class:`pyhealth.models.RNN` that
works on any single-label PyHealth task with sequence or time-series inputs.
Beyond the paper, the layer also supports a GRU cell and three mixing
schemes whose weights are not tied to the absolute step index, including one
driven by the real elapsed time between visits.
"""

import math
import warnings
from typing import Literal

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel
from pyhealth.processors import StageNetTensorProcessor, TimeseriesLabelProcessor

from .embedding import EmbeddingModel
from .utils import mask_lengths

MixingMode = Literal["free", "hard", "input", "positional", "time"]
TimeKind = Literal["gap", "offset"]
CellType = Literal["LSTM", "GRU"]

_MIXING_MODES = ("free", "hard", "input", "positional", "time")
_TIME_KINDS = ("gap", "offset")
_FEATURE_TIME_KINDS = ("gap", "offset", "ignore")
_CELL_TYPES = ("LSTM", "GRU")


def _sinusoidal_encoding(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Transformer-style sinusoidal encoding of arbitrary non-negative values.

    Args:
        values: tensor of any shape holding the quantities to encode
            (step indices, or log-scaled elapsed times).
        dim: encoding dimension (even).

    Returns:
        A tensor of shape ``values.shape + (dim,)``.
    """
    half = dim // 2
    div_term = torch.exp(
        torch.arange(half, device=values.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half, 1))
    )
    angles = values.to(torch.float32).unsqueeze(-1) * div_term
    encoding = torch.zeros(*values.shape, dim, device=values.device)
    encoding[..., 0::2] = torch.sin(angles)
    encoding[..., 1::2] = torch.cos(angles)
    return encoding


def _time_features(
    times: torch.Tensor, dim: int, kind: TimeKind = "gap"
) -> torch.Tensor:
    """Features for the ``"time"`` mixing mode from per-step times.

    Encodes both the gap since the previous step and the elapsed time since
    the start, each on a ``log1p`` scale so hours and days share one range.

    Args:
        times: tensor of shape ``[batch size, sequence len]``. With
            ``kind="gap"`` each entry is the time since the previous step
            (the first entry is the time since the start) and elapsed time is
            their cumulative sum. With ``kind="offset"`` each entry is the
            time since a reference start (e.g. hours since admission) and
            gaps are the differences between consecutive entries; a drop in
            the offset (a new admission) gives a gap of zero. A new admission
            is only recognised by such a drop: if it starts at a larger offset
            than the previous one ended, the interval between the two is read
            as an ordinary in-admission gap. Negative values are clamped to
            zero.
        dim: size of each of the two sinusoidal encodings.
        kind: ``"gap"`` or ``"offset"``.

    Returns:
        A tensor of shape ``[batch size, sequence len, 2 * dim]``.
    """
    if kind not in _TIME_KINDS:
        raise ValueError(f"kind must be one of {_TIME_KINDS}, got {kind}")
    values = torch.clamp(times.to(torch.float32), min=0.0)
    if kind == "gap":
        gaps = values
        elapsed = torch.cumsum(gaps, dim=1)
    else:
        elapsed = values
        previous = torch.cat([torch.zeros_like(values[:, :1]), values[:, :-1]], 1)
        gaps = torch.clamp(values - previous, min=0.0)
    return torch.cat(
        [
            _sinusoidal_encoding(torch.log1p(gaps), dim),
            _sinusoidal_encoding(torch.log1p(elapsed), dim),
        ],
        dim=-1,
    )


class MixLSTMLayer(nn.Module):
    """Recurrent layer with relaxed parameter sharing over time (mixLSTM).

    The layer holds ``num_mixtures`` (``K``) independent sets of recurrent
    weights. At step ``t`` it applies the convex combination
    ``W_t = sum_k lambda_t[k] * W_k`` to the gates and biases, where the
    mixing weights ``lambda_t`` are non-negative and sum to one. How
    ``lambda_t`` is obtained is controlled by ``mixing``:

    - ``"free"`` (paper): one learnable vector per step index, stored as a
      table of ``max_steps`` logits. Steps past ``max_steps`` reuse the last
      row. This is the mixLSTM of Oh et al. (2019).
    - ``"hard"``: a fixed one-hot schedule that assigns each contiguous block
      of about ``max_steps / K`` steps to its own weight set. This is the
      paper's shiftLSTM-K baseline (``K = max_steps`` is no sharing at all).
    - ``"input"`` (extension): ``lambda_t = softmax(W [x_t; h_{t-1}])``, a
      gate conditioned on the current input and hidden state, so it works for
      sequences of any length.
    - ``"positional"`` (extension): ``lambda_t = softmax(W pe(t))`` where
      ``pe`` is a sinusoidal encoding of the step index, so the schedule is a
      smooth function of time that extends past ``max_steps``.
    - ``"time"`` (extension): ``lambda_t = softmax(W [pe(gap_t); pe(elapsed_t)])``
      from the *real* time since the previous step and since the start,
      passed to :meth:`forward` as ``time`` (``[batch size, sequence len]``).
      Handles irregularly spaced visits; with no ``time`` given it falls back
      to unit intervals, i.e. the step index.

    With ``num_mixtures=1`` every mode reduces to a standard LSTM or GRU.
    Padded steps (``mask == 0``) leave the hidden state unchanged, so the
    layer can be used exactly like :class:`pyhealth.models.RNNLayer`.

    Args:
        input_size: input feature size.
        hidden_size: hidden feature size.
        num_mixtures: number of weight sets ``K``. Default is 2.
        mixing: one of ``"free"``, ``"hard"``, ``"input"``, ``"positional"``,
            ``"time"``. Default is ``"free"``.
        max_steps: length of the learned (``"free"``) or fixed (``"hard"``)
            schedule, e.g. 48 for hourly ICU data over two days. Default 48.
        cell: ``"LSTM"`` or ``"GRU"``. Default is ``"LSTM"``.
        dropout: dropout applied to the input before the recurrence.
            Default is 0.5.
        positional_dim: size of the sinusoidal encoding used by the
            ``"positional"`` and ``"time"`` modes. Default is 16.
        time_kind: what the ``time`` tensor passed to :meth:`forward` holds
            in the ``"time"`` mode: ``"gap"`` (time since the previous step,
            the default) or ``"offset"`` (time since a reference start, such
            as hours since admission). See :func:`_time_features`.

    Examples:
        >>> import torch
        >>> from pyhealth.models import MixLSTMLayer
        >>> x = torch.randn(3, 48, 5)  # [batch size, sequence len, input_size]
        >>> layer = MixLSTMLayer(5, 64, num_mixtures=3, mixing="free")
        >>> outputs, last_outputs = layer(x)
        >>> outputs.shape
        torch.Size([3, 48, 64])
        >>> last_outputs.shape
        torch.Size([3, 64])
        >>> layer.mixing_schedule(48).shape  # lambda_t for t = 0..47
        torch.Size([48, 3])
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_mixtures: int = 2,
        mixing: MixingMode = "free",
        max_steps: int = 48,
        cell: CellType = "LSTM",
        dropout: float = 0.5,
        positional_dim: int = 16,
        time_kind: TimeKind = "gap",
    ):
        super().__init__()
        if num_mixtures < 1:
            raise ValueError("num_mixtures must be at least 1")
        if mixing not in _MIXING_MODES:
            raise ValueError(f"mixing must be one of {_MIXING_MODES}, got {mixing}")
        if time_kind not in _TIME_KINDS:
            raise ValueError(
                f"time_kind must be one of {_TIME_KINDS}, got {time_kind}"
            )
        if cell not in _CELL_TYPES:
            raise ValueError(f"cell must be one of {_CELL_TYPES}, got {cell}")
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if positional_dim < 2 or positional_dim % 2:
            raise ValueError("positional_dim must be an even number >= 2")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_mixtures = num_mixtures
        self.mixing = mixing
        self.max_steps = max_steps
        self.cell = cell
        self.dropout = dropout
        self.positional_dim = positional_dim
        self.time_kind = time_kind
        self.num_gates = 4 if cell == "LSTM" else 3

        gate_size = self.num_gates * hidden_size
        self.dropout_layer = nn.Dropout(dropout)
        # One set of (PyTorch-ordered) gate weights per mixture component.
        self.weight_ih = nn.Parameter(torch.empty(num_mixtures, gate_size, input_size))
        self.weight_hh = nn.Parameter(
            torch.empty(num_mixtures, gate_size, hidden_size)
        )
        self.bias_ih = nn.Parameter(torch.empty(num_mixtures, gate_size))
        self.bias_hh = nn.Parameter(torch.empty(num_mixtures, gate_size))

        if mixing == "free":
            # Randomly initialised, one logit vector per step (Oh et al., 2019).
            self.mixing_logits = nn.Parameter(torch.randn(max_steps, num_mixtures))
        elif mixing == "hard":
            steps = torch.arange(max_steps)
            block = torch.clamp(steps * num_mixtures // max_steps, max=num_mixtures - 1)
            one_hot = torch.nn.functional.one_hot(block, num_mixtures).float()
            self.register_buffer("block_assignment", one_hot)
        elif mixing == "input":
            self.mixing_gate = nn.Linear(input_size + hidden_size, num_mixtures)
        elif mixing == "positional":
            self.mixing_gate = nn.Linear(positional_dim, num_mixtures)
        else:  # time: gap-since-previous-step and elapsed-time encodings
            self.mixing_gate = nn.Linear(2 * positional_dim, num_mixtures)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise recurrent weights like ``torch.nn.LSTM`` / ``GRU``."""
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for name, param in self.named_parameters():
            if name.startswith(("weight_", "bias_")):
                nn.init.uniform_(param, -stdv, stdv)

    def _mixing_weights(
        self,
        step: int,
        x_t: torch.Tensor,
        h: torch.Tensor,
        encoding: torch.Tensor | None,
    ) -> torch.Tensor:
        """Mixing weights ``lambda_t`` for one step.

        Args:
            step: step index ``t``.
            x_t: input at this step, shape ``[batch size, input size]``.
            h: previous hidden state, shape ``[batch size, hidden size]``.
            encoding: sinusoidal encodings for the ``"positional"`` mode
                (``[T, positional_dim]``) or the ``"time"`` mode
                (``[batch size, T, 2 * positional_dim]``), otherwise ``None``.

        Returns:
            A tensor of shape ``[batch size, num_mixtures]`` whose rows are
            non-negative and sum to one.
        """
        batch_size = x_t.size(0)
        if self.mixing == "free":
            row = min(step, self.max_steps - 1)
            lam = torch.softmax(self.mixing_logits[row], dim=-1)
            return lam.unsqueeze(0).expand(batch_size, -1)
        if self.mixing == "hard":
            row = min(step, self.max_steps - 1)
            return self.block_assignment[row].unsqueeze(0).expand(batch_size, -1)
        if self.mixing == "input":
            return torch.softmax(self.mixing_gate(torch.cat([x_t, h], dim=-1)), -1)
        if self.mixing == "time":
            return torch.softmax(self.mixing_gate(encoding[:, step]), dim=-1)
        lam = torch.softmax(self.mixing_gate(encoding[step]), dim=-1)
        return lam.unsqueeze(0).expand(batch_size, -1)

    def _encoding(
        self,
        batch_size: int,
        num_steps: int,
        time: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Precomputed encodings for the ``"positional"`` / ``"time"`` modes.

        Args:
            batch_size: batch size ``B``.
            num_steps: sequence length ``T``.
            time: per-step intervals ``[B, T]`` for the ``"time"`` mode, or
                ``None`` for unit intervals.
            device: device of the returned tensor.

        Returns:
            ``[T, positional_dim]`` for ``"positional"``,
            ``[B, T, 2 * positional_dim]`` for ``"time"``, otherwise ``None``.
        """
        if self.mixing == "positional":
            steps = torch.arange(num_steps, device=device)
            return _sinusoidal_encoding(steps, self.positional_dim)
        if self.mixing == "time":
            if time is None:
                time = torch.ones(batch_size, num_steps, device=device)
            return _time_features(
                time.to(device), self.positional_dim, self.time_kind
            )
        return None

    def mixing_schedule(
        self, num_steps: int, time: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The input-independent mixing schedule ``lambda_t`` for ``t < T``.

        Useful for inspecting what the model learned, as in Fig. 5 of the
        paper. Defined for the ``"free"``, ``"hard"``, ``"positional"`` and
        ``"time"`` modes; ``"input"`` depends on the data.

        Args:
            num_steps: number of steps ``T`` to return.
            time: for the ``"time"`` mode, the intervals of one sequence,
                shape ``[T]`` or ``[1, T]``; defaults to unit intervals.

        Returns:
            A tensor of shape ``[T, num_mixtures]``.
        """
        if self.mixing == "input":
            raise ValueError(
                "mixing='input' has no fixed schedule; it depends on the inputs"
            )
        device = self.weight_ih.device
        if time is not None:
            time = time.reshape(1, -1)
        encoding = self._encoding(1, num_steps, time, device)
        dummy = torch.zeros(1, self.input_size, device=device)
        hidden = torch.zeros(1, self.hidden_size, device=device)
        with torch.no_grad():
            rows = [
                self._mixing_weights(t, dummy, hidden, encoding)[0]
                for t in range(num_steps)
            ]
        return torch.stack(rows, dim=0)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward propagation.

        Args:
            x: a tensor of shape [batch size, sequence len, input size].
            mask: an optional tensor of shape [batch size, sequence len], where
                1 indicates valid and 0 indicates invalid. Padded steps leave
                the hidden state unchanged. Samples with all-zero masks are
                treated as length 1.
            time: an optional tensor of shape [batch size, sequence len] with
                the time of each step: the gap since the previous step (e.g.
                hours between visits) when ``time_kind="gap"``, or the time
                since a reference start when ``time_kind="offset"``. Used only
                by the ``"time"`` mixing mode.

        Returns:
            outputs: a tensor of shape [batch size, sequence len, hidden size],
                containing the hidden state after each time step.
            last_outputs: a tensor of shape [batch size, hidden size], containing
                the hidden state after the last valid time step.
        """
        x = self.dropout_layer(x)
        batch_size, num_steps, _ = x.shape
        device = x.device
        if mask is None:
            lengths = torch.full((batch_size,), num_steps, device=device)
            step_mask = torch.ones(batch_size, num_steps, device=device)
        else:
            lengths = torch.clamp(mask_lengths(mask).to(device), min=1)
            step_mask = (mask != 0).to(x.dtype)

        # Pre-activations of every weight set for every step, mixed per step.
        # sum_k lam_k (W_k x + b_k) == (sum_k lam_k W_k) x + sum_k lam_k b_k,
        # so mixing the pre-activations equals mixing the weights.
        input_pre = torch.einsum("bti,kgi->btkg", x, self.weight_ih)
        input_pre = input_pre + self.bias_ih
        encoding = self._encoding(batch_size, num_steps, time, device)

        h = x.new_zeros(batch_size, self.hidden_size)
        c = x.new_zeros(batch_size, self.hidden_size)
        outputs = []
        for t in range(num_steps):
            lam = self._mixing_weights(t, x[:, t], h, encoding)
            hidden_pre = torch.einsum("bh,kgh->bkg", h, self.weight_hh)
            hidden_pre = hidden_pre + self.bias_hh
            if self.cell == "LSTM":
                gates = torch.einsum("bk,bkg->bg", lam, input_pre[:, t] + hidden_pre)
                i_g, f_g, g_g, o_g = gates.chunk(4, dim=-1)
                c_new = torch.sigmoid(f_g) * c + torch.sigmoid(i_g) * torch.tanh(g_g)
                h_new = torch.sigmoid(o_g) * torch.tanh(c_new)
            else:
                x_pre = torch.einsum("bk,bkg->bg", lam, input_pre[:, t])
                h_pre = torch.einsum("bk,bkg->bg", lam, hidden_pre)
                x_r, x_z, x_n = x_pre.chunk(3, dim=-1)
                h_r, h_z, h_n = h_pre.chunk(3, dim=-1)
                r_g = torch.sigmoid(x_r + h_r)
                z_g = torch.sigmoid(x_z + h_z)
                n_g = torch.tanh(x_n + r_g * h_n)
                h_new = (1.0 - z_g) * n_g + z_g * h
                c_new = c
            m = step_mask[:, t].unsqueeze(-1)
            h = m * h_new + (1.0 - m) * h
            c = m * c_new + (1.0 - m) * c
            outputs.append(h)

        outputs = torch.stack(outputs, dim=1)
        last_outputs = outputs[torch.arange(batch_size, device=device), lengths - 1]
        return outputs, last_outputs


class MixLSTM(BaseModel):
    """mixLSTM model with relaxed parameter sharing (Oh et al., MLHC 2019).

    A drop-in alternative to :class:`pyhealth.models.RNN`: one
    :class:`MixLSTMLayer` per feature, final hidden states concatenated and
    passed to a linear output head. It supports the same inputs as ``RNN``:

    - Sequences of codes, e.g. diagnoses per visit, shape
      ``(batch_size, sequence_length)``; each step is a visit.
    - Time series, e.g. hourly labs, shape
      ``(batch_size, sequence_length, num_features)``; each step is one
      sampling interval, matching the paper's 48-hour ICU setting.

    Differences from ``RNN``: the model is a single recurrent layer in one
    direction, so ``num_layers`` and ``bidirectional`` are not accepted, and
    the cell is chosen with ``cell`` (``rnn_type`` is accepted as an alias).
    For numeric inputs (``timeseries``, ``stagenet_tensor``, ``tensor``)
    whose processor provides no mask, padded steps are detected from the raw
    values before embedding, so right-padding never changes a result. A step
    whose values are all zero therefore counts as padding; to keep such a
    step, pass a boolean ``<feature_key>_mask`` of shape ``[B, T]``
    (right-padded) to ``forward``, as with ``RNN``.

    Time conventions for ``mixing="time"``: each feature whose processor
    provides a ``time`` tensor uses it, and ``time_kind`` says what it holds.
    ``StageNetProcessor`` (``stagenet``, e.g. the ``icd_codes`` of
    :class:`~pyhealth.tasks.MortalityPredictionStageNetMIMIC4`) gives the gap
    since the previous visit, so ``"gap"`` is right. The ``labs`` of the same
    task come from ``StageNetTensorProcessor`` with hours since the start of
    each admission, so they need ``"offset"``; with offsets, a new admission
    is recognised only when the offset drops, so an admission that starts at
    a larger offset than the previous one ended reads as one long gap. A
    feature with no ``time`` tensor, or one set to ``"ignore"``, uses unit
    intervals, i.e. the step
    index. Leaving a ``StageNetTensorProcessor`` feature on the default
    ``"gap"`` with ``mixing="time"`` raises a ``UserWarning``.

    Args:
        dataset (SampleDataset): the dataset to train the model. It is used to
            query certain information such as the set of all tokens.
        embedding_dim (int): the embedding dimension. Default is 128.
        hidden_dim (int): the hidden dimension. Default is 128.
        num_mixtures (int): number of weight sets ``K``; 1 is a plain LSTM.
            Default is 2.
        mixing (str): ``"free"`` (paper), ``"hard"`` (shiftLSTM baseline),
            ``"input"``, ``"positional"`` or ``"time"``. ``"time"`` uses the
            feature's ``time`` tensor when its processor provides one (e.g.
            the ``stagenet`` processors). Default is ``"free"``.
        max_steps (int): length of the ``"free"`` / ``"hard"`` schedule.
            Default is 48.
        cell (str): ``"LSTM"`` or ``"GRU"``. Default is ``"LSTM"``.
        dropout (float): input dropout of each layer. Default is 0.5.
        time_kind (str or dict): for ``mixing="time"``, what each feature's
            ``time`` tensor holds: ``"gap"`` (since the previous step),
            ``"offset"`` (since a reference start) or ``"ignore"``. A string
            applies to every feature; a dict maps feature keys to kinds, with
            ``"gap"`` for keys left out. Default is ``"gap"``.
        rnn_type (str, optional): alias of ``cell`` for drop-in use in place
            of ``RNN``. Default is None.
        **kwargs: other parameters for :class:`MixLSTMLayer`
            (e.g. ``positional_dim``).

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [
        ...     {
        ...         "patient_id": "patient-0",
        ...         "visit_id": "visit-0",
        ...         "conditions": ["cond-33", "cond-86", "cond-80"],
        ...         "procedures": ["proc-12", "proc-45"],
        ...         "label": 1,
        ...     },
        ...     {
        ...         "patient_id": "patient-1",
        ...         "visit_id": "visit-1",
        ...         "conditions": ["cond-12", "cond-52"],
        ...         "procedures": ["proc-23"],
        ...         "label": 0,
        ...     },
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"conditions": "sequence", "procedures": "sequence"},
        ...     output_schema={"label": "binary"},
        ...     dataset_name="test",
        ... )
        >>>
        >>> from pyhealth.datasets import get_dataloader
        >>> train_loader = get_dataloader(dataset, batch_size=2, shuffle=True)
        >>>
        >>> from pyhealth.models import MixLSTM
        >>> model = MixLSTM(
        ...     dataset=dataset, embedding_dim=32, hidden_dim=16, num_mixtures=3
        ... )
        >>>
        >>> data_batch = next(iter(train_loader))
        >>>
        >>> ret = model(**data_batch)
        >>> sorted(ret.keys())
        ['logit', 'loss', 'y_prob', 'y_true']
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_mixtures: int = 2,
        mixing: MixingMode = "free",
        max_steps: int = 48,
        cell: CellType = "LSTM",
        dropout: float = 0.5,
        time_kind: str | dict[str, str] = "gap",
        rnn_type: str | None = None,
        **kwargs,
    ):
        super().__init__(dataset=dataset)
        if rnn_type is not None:
            cell = rnn_type
        for name in ("num_layers", "bidirectional"):
            if name in kwargs:
                raise ValueError(
                    f"MixLSTM does not support {name}: it is a single "
                    "recurrent layer in one direction"
                )
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_mixtures = num_mixtures
        self.mixing = mixing
        self.max_steps = max_steps
        self.cell = cell
        self.dropout = dropout
        if "input_size" in kwargs:
            raise ValueError("input_size is determined by embedding_dim")
        if "hidden_size" in kwargs:
            raise ValueError("hidden_size is determined by hidden_dim")
        assert len(self.label_keys) == 1, "Only one label key is supported"
        self.label_key = self.label_keys[0]
        if isinstance(self.label_processor, TimeseriesLabelProcessor):
            raise TypeError(
                "MixLSTM does not support per-step (timeseries_*) labels"
            )

        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        explicit_kinds = set(time_kind) if isinstance(time_kind, dict) else set()
        if isinstance(time_kind, str):
            time_kind = dict.fromkeys(self.dataset.input_processors, time_kind)
        self.time_kind: dict[str, str] = {
            key: time_kind.get(key, "gap") for key in self.dataset.input_processors
        }
        for key, kind in self.time_kind.items():
            if kind not in _FEATURE_TIME_KINDS:
                raise ValueError(
                    f"time_kind for '{key}' must be one of "
                    f"{_FEATURE_TIME_KINDS}, got {kind}"
                )
        if mixing == "time":
            # StageNetTensorProcessor stamps each step with the time since the
            # start of its admission, which the default "gap" would misread.
            unset = [
                key
                for key, processor in self.dataset.input_processors.items()
                if isinstance(processor, StageNetTensorProcessor)
                and key not in explicit_kinds
                and self.time_kind[key] == "gap"
            ]
            if unset:
                warnings.warn(
                    f"mixing='time' reads the time stamps of {unset} as gaps "
                    "since the previous step, but StageNetTensorProcessor "
                    "provides the time since the start of each admission. Pass "
                    "time_kind={key: 'offset'} for these features (or 'gap' "
                    "explicitly if the stamps really are gaps).",
                    UserWarning,
                    stacklevel=2,
                )

        self.mixlstm = nn.ModuleDict()
        for feature_key in self.dataset.input_processors:
            kind = self.time_kind[feature_key]
            self.mixlstm[feature_key] = MixLSTMLayer(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_mixtures=num_mixtures,
                mixing=mixing,
                max_steps=max_steps,
                cell=cell,
                dropout=dropout,
                time_kind="offset" if kind == "offset" else "gap",
                **kwargs,
            )
        output_size = self.label_processor.output_size()
        self.fc = nn.Linear(len(self.feature_keys) * self.hidden_dim, output_size)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation.

        The label ``kwargs[self.label_key]`` is a list of labels for each patient.

        Args:
            **kwargs: keyword arguments for the model. The keys must contain
                all the feature keys and, for training, the label key. A
                numeric feature may come with ``<feature_key>_mask``, a
                right-padded boolean tensor of shape ``[B, T]`` marking its
                valid steps; without it, all-zero steps count as padding.

        Returns:
            dict[str, torch.Tensor]: A dictionary with the following keys:
                - loss: a scalar tensor representing the loss (if label given).
                - y_prob: a tensor representing the predicted probabilities.
                - y_true: a tensor representing the true labels (if label given).
                - logit: a tensor representing the logits.
                - embed (optional): the patient embeddings if ``embed=True``.
        """
        inputs = {}
        masks = {}
        times = {}
        for feature_key in self.feature_keys:
            feature = kwargs[feature_key]
            if isinstance(feature, torch.Tensor):
                feature = (feature,)
            schema = self.dataset.input_processors[feature_key].schema()
            if "value" not in schema:
                raise ValueError(
                    f"Feature '{feature_key}' must contain 'value' in the schema."
                )
            value = feature[schema.index("value")]
            inputs[feature_key] = value
            mask_key = f"{feature_key}_mask"
            if "mask" in schema:
                masks[feature_key] = feature[schema.index("mask")]
            elif mask_key in kwargs:
                mask = torch.as_tensor(
                    kwargs[mask_key], device=value.device, dtype=torch.bool
                )
                if value.dim() != 3 or mask.shape != value.shape[:2]:
                    raise ValueError(f"{mask_key} must have shape [B, T]")
                if ((~mask[:, :-1]) & mask[:, 1:]).any():
                    raise ValueError(f"{mask_key} must be right-padded")
                masks[feature_key] = mask
            elif value.dim() >= 3 and value.is_floating_point():
                # Numeric inputs are embedded by a biased linear layer, which
                # maps zero padding to a nonzero vector, so read the padding
                # off the raw values instead of the embedding.
                masks[feature_key] = value.ne(0).any(dim=-1)
            if (
                "time" in schema
                and feature[schema.index("time")] is not None
                and self.time_kind[feature_key] != "ignore"
            ):
                times[feature_key] = feature[schema.index("time")].to(self.device)

        embedded = self.embedding_model(inputs, masks=masks)

        patient_emb = []
        for feature_key in self.feature_keys:
            x = embedded[feature_key]
            if x.dim() >= 4:
                # nested codes: sum-pool the code dimension(s) to (B, T, D).
                while x.dim() > 3:
                    x = x.sum(dim=2)
                if feature_key in masks:
                    mask = masks[feature_key].to(self.device)
                    while mask.dim() > 2:
                        mask = mask.sum(dim=-1)
                    mask = (mask > 0).int()
                else:
                    mask = (torch.abs(x).sum(dim=-1) != 0).int()
            elif x.dim() == 2:
                x = x.unsqueeze(1)
                mask = None
            else:
                if feature_key in masks:
                    mask = masks[feature_key].to(self.device).int()
                    if mask.dim() == 3:
                        mask = (mask.sum(dim=-1) > 0).int()
                else:
                    mask = (torch.abs(x).sum(dim=-1) != 0).int()
            time = times.get(feature_key)
            if time is not None and time.dim() == 1:
                time = time.unsqueeze(0)
            _, last = self.mixlstm[feature_key](x, mask, time=time)
            patient_emb.append(last)

        patient_emb = torch.cat(patient_emb, dim=1)
        logits = self.fc(patient_emb)
        y_prob = self.label_processor.activation(logits)
        results = {"y_prob": y_prob, "logit": logits}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = patient_emb
        return results
