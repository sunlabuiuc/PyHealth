"""Time-delta GRU baseline for irregular clinical event sequences.

Stage 2 of BTY-73: independently implements the time-delta concatenation
GRU architecture from Barbieri et al. (*Scientific Reports*, 2020) using
pure PyTorch and existing PyHealth 2.0 interfaces.

Paper:
    Sebastiano Barbieri, James Kemp, Oscar Perez-Concha, Sradha Kotwal,
    Martin Gallagher, Angus Ritchie, and Louisa Jorm.
    "Benchmarking Deep Learning Architectures for Predicting Readmission to
    the ICU and Describing Patients-at-Risk."
    Scientific Reports 10, 1111 (2020).
    https://www.nature.com/articles/s41598-020-58053-z
"""

from typing import Literal

import torch
from torch import nn

from ..datasets import SampleDataset
from ..processors import TensorProcessor
from .base_model import BaseModel
from .embedding import EmbeddingModel


def elapsed_time_to_delta(
    times: torch.Tensor,
    mask: torch.Tensor | None = None,
    time_mode: Literal[
        "elapsed_before_end", "elapsed_since_start"
    ] = "elapsed_before_end",
) -> torch.Tensor:
    """Convert event timestamps into non-negative inter-event time gaps.

    For chronologically ordered events:
    - Under ``"elapsed_before_end"`` (e.g. days/hours before ICU discharge,
      decreasing over time), the gap at step ``k`` is
      ``clamp(t_prev_valid - t[k], min=0)``.
    - Under ``"elapsed_since_start"`` (increasing over time), the gap at
      step ``k`` is ``clamp(t[k] - t_prev_valid, min=0)``.

    The first valid event in each sequence receives ``0.0``, repeated
    timestamps yield ``0.0``, and masked/padded positions always yield ``0.0``
    without updating ``t_prev_valid``.

    Args:
        times: Tensor of shape ``(batch, seq_len)``.
        mask: Optional boolean/numeric mask of shape ``(batch, seq_len)``
            where truthy/non-zero marks valid events.
        time_mode: Timestamp convention, either ``"elapsed_before_end"``
            (default) or ``"elapsed_since_start"``.

    Returns:
        Tensor of shape ``(batch, seq_len)`` with non-negative time deltas.

    Examples:
        >>> import torch
        >>> t = torch.tensor([[48.0, 24.0, 24.0, 0.0]])
        >>> m = torch.tensor([[True, True, True, False]])
        >>> elapsed_time_to_delta(t, m).tolist()
        [[0.0, 24.0, 0.0, 0.0]]
    """
    if time_mode not in ("elapsed_before_end", "elapsed_since_start"):
        raise ValueError(
            f"Unsupported time_mode={time_mode!r}; expected "
            "'elapsed_before_end' or 'elapsed_since_start'."
        )

    times_f = times.float()
    batch_size, seq_len = times_f.shape
    if seq_len == 0:
        return torch.zeros_like(times_f)

    if mask is None:
        valid_mask = torch.ones_like(times_f, dtype=torch.bool)
    else:
        valid_mask = mask.bool()

    deltas = torch.zeros_like(times_f)
    prev_t = torch.zeros(
        batch_size, dtype=times_f.dtype, device=times_f.device
    )
    has_prev = torch.zeros(
        batch_size, dtype=torch.bool, device=times_f.device
    )

    for step in range(seq_len):
        curr_t = times_f[:, step]
        curr_valid = valid_mask[:, step] & torch.isfinite(curr_t)

        if time_mode == "elapsed_before_end":
            raw_gap = prev_t - curr_t
        else:
            raw_gap = curr_t - prev_t

        step_delta = torch.where(
            curr_valid & has_prev,
            torch.clamp(raw_gap, min=0.0),
            torch.zeros_like(curr_t),
        )
        deltas[:, step] = step_delta

        prev_t = torch.where(curr_valid, curr_t, prev_t)
        has_prev = has_prev | curr_valid

    return deltas


class TimeDeltaGRULayer(nn.Module):
    """Bidirectional or unidirectional GRU over ``concat(x_t, delta_t)``.

    Uses ``pack_padded_sequence`` so trailing padding never alters forward or
    backward hidden states, and returns zeros for fully masked or empty
    sequences.

    Args:
        input_size: Embedding dimension ``D`` of event representations.
        hidden_size: GRU hidden size ``H`` per direction.
        num_layers: Number of stacked GRU layers. Default is 1.
        bidirectional: Whether to use a bidirectional GRU. Default is True.
        dropout: Dropout probability applied to GRU inputs (and between
            GRU layers when ``num_layers > 1``). Default is 0.5.
        time_mode: Timestamp convention passed to
            :func:`elapsed_time_to_delta`. Default is ``"elapsed_before_end"``.

    Examples:
        >>> import torch
        >>> layer = TimeDeltaGRULayer(input_size=4, hidden_size=4, dropout=0.0)
        >>> x = torch.randn(2, 3, 4)
        >>> t = torch.tensor([[10.0, 5.0, 0.0], [8.0, 0.0, 0.0]])
        >>> m = torch.tensor([[True, True, True], [True, False, False]])
        >>> outputs, pooled = layer(x, t, m)
        >>> outputs.shape, pooled.shape
        (torch.Size([2, 3, 8]), torch.Size([2, 8]))
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.5,
        time_mode: Literal[
            "elapsed_before_end", "elapsed_since_start"
        ] = "elapsed_before_end",
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.output_size = hidden_size * self.num_directions
        self.time_mode = time_mode

        self.dropout = nn.Dropout(p=dropout)
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru_fw = nn.GRU(
            input_size=input_size + 1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=gru_dropout,
        )
        self.gru_bw = (
            nn.GRU(
                input_size=input_size + 1,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=False,
                dropout=gru_dropout,
            )
            if bidirectional
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        times: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of ``TimeDeltaGRULayer``.

        Args:
            x: Embedded event sequence of shape ``(batch, seq_len, input_size)``.
            times: Optional timestamps of shape ``(batch, seq_len)``. If None,
                zero time gaps are used.
            mask: Optional valid-event mask of shape ``(batch, seq_len)``.

        Returns:
            Tuple ``(outputs, pooled)`` where ``outputs`` has shape
            ``(batch, seq_len, output_size)`` and ``pooled`` has shape
            ``(batch, output_size)``.
        """
        batch_size, seq_len, _ = x.shape
        if seq_len == 0:
            empty_out = x.new_zeros((batch_size, 0, self.output_size))
            empty_pool = x.new_zeros((batch_size, self.output_size))
            return empty_out, empty_pool

        if mask is None:
            valid_mask = torch.ones(
                (batch_size, seq_len), dtype=torch.bool, device=x.device
            )
        else:
            valid_mask = mask.bool()

        lengths = valid_mask.long().sum(dim=1)
        has_valid = lengths > 0
        safe_lengths = lengths.clamp(min=1).cpu()

        # Compact valid tokens to the left so padding never enters GRU cells.
        compacted_x = x.new_zeros(x.shape)
        compacted_t = (
            x.new_zeros((batch_size, seq_len))
            if times is None
            else times.to(device=x.device, dtype=torch.float)
        )
        compacted_t_buf = x.new_zeros((batch_size, seq_len))
        compacted_mask = (
            torch.arange(seq_len, device=x.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        needs_compaction = not torch.equal(valid_mask, compacted_mask)

        if needs_compaction:
            for idx in range(batch_size):
                cnt = int(lengths[idx].item())
                if cnt > 0:
                    pos = valid_mask[idx]
                    compacted_x[idx, :cnt] = x[idx, pos]
                    if times is not None:
                        compacted_t_buf[idx, :cnt] = compacted_t[idx, pos]
        else:
            # Packing clamps empty rows to length one. Ensure that placeholder
            # is zero before recurrence; masking outputs cannot undo NaN gradients.
            compacted_x = x.masked_fill(~has_valid[:, None, None], 0)
            if times is not None:
                compacted_t_buf = compacted_t

        deltas_fw = (
            x.new_zeros((batch_size, seq_len))
            if times is None
            else elapsed_time_to_delta(
                compacted_t_buf, mask=compacted_mask, time_mode=self.time_mode
            )
        )

        gru_in_fw = torch.cat(
            [self.dropout(compacted_x), deltas_fw.unsqueeze(-1)], dim=-1
        )
        packed_fw = nn.utils.rnn.pack_padded_sequence(
            gru_in_fw, safe_lengths, batch_first=True, enforce_sorted=False
        )
        packed_out_fw, h_fw = self.gru_fw(packed_fw)
        out_fw, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out_fw, batch_first=True, total_length=seq_len
        )
        pool_fw = h_fw[-1]

        if self.gru_bw is not None:
            # Reverse valid prefixes so backward GRU sees true backward gaps.
            rev_x = compacted_x.new_zeros(compacted_x.shape)
            rev_t = compacted_t_buf.new_zeros(compacted_t_buf.shape)
            for idx in range(batch_size):
                cnt = int(lengths[idx].item())
                if cnt > 0:
                    rev_x[idx, :cnt] = compacted_x[idx, :cnt].flip(0)
                    if times is not None:
                        rev_t[idx, :cnt] = compacted_t_buf[idx, :cnt].flip(0)

            bw_mode: Literal["elapsed_before_end", "elapsed_since_start"] = (
                "elapsed_since_start"
                if self.time_mode == "elapsed_before_end"
                else "elapsed_before_end"
            )
            deltas_bw = (
                x.new_zeros((batch_size, seq_len))
                if times is None
                else elapsed_time_to_delta(
                    rev_t, mask=compacted_mask, time_mode=bw_mode
                )
            )
            gru_in_bw = torch.cat(
                [self.dropout(rev_x), deltas_bw.unsqueeze(-1)], dim=-1
            )
            packed_bw = nn.utils.rnn.pack_padded_sequence(
                gru_in_bw, safe_lengths, batch_first=True, enforce_sorted=False
            )
            packed_out_bw, h_bw = self.gru_bw(packed_bw)
            out_bw_rev, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out_bw, batch_first=True, total_length=seq_len
            )
            out_bw = out_bw_rev.new_zeros(out_bw_rev.shape)
            for idx in range(batch_size):
                cnt = int(lengths[idx].item())
                if cnt > 0:
                    out_bw[idx, :cnt] = out_bw_rev[idx, :cnt].flip(0)
            outputs = torch.cat([out_fw, out_bw], dim=-1)
            pooled = torch.cat([pool_fw, h_bw[-1]], dim=-1)
        else:
            outputs = out_fw
            pooled = pool_fw

        # Zero out padded positions and fully masked samples
        valid_float = has_valid.to(pooled.dtype).unsqueeze(-1)
        pooled = pooled * valid_float
        if needs_compaction:
            restored = outputs.new_zeros(outputs.shape)
            for idx in range(batch_size):
                cnt = int(lengths[idx].item())
                if cnt > 0:
                    restored[idx, valid_mask[idx]] = outputs[idx, :cnt]
            outputs = restored
        outputs = outputs * valid_mask.to(outputs.dtype).unsqueeze(-1)
        return outputs, pooled


class TimeDeltaGRU(BaseModel):
    """Time-delta concatenation GRU model for multi-stream clinical prediction.

    Independently implements the ``RNN (concatenated Δtime)`` baseline from
    Barbieri et al. (*Scientific Reports*, 2020) within PyHealth's
    :class:`~pyhealth.models.BaseModel` API.

    Architecture:
        - Each sequential/temporal feature stream (e.g. ``dp``, ``cp`` with
          ``StageNetProcessor``) is embedded via :class:`EmbeddingModel`,
          concatenated with inter-event time deltas ``delta_t``, encoded by
          :class:`TimeDeltaGRULayer`, and linearly projected to a stream score
          (default ``stream_proj_dim=1``).
        - Fixed-width static ``TensorProcessor`` features (e.g. ``stat``) are
          concatenated directly with the stream scores and passed to the final
          linear classification head.

    Deviations from Paper:
        - Supports configurable ``embedding_dim`` and ``hidden_size`` rather
          than fixing ``ceil(|V|^{1/4}) + 1``.
        - Supports raw static vectors without mandatory rare-category
          thresholding; assumes chronological event order per stream.

    Args:
        dataset: :class:`~pyhealth.datasets.SampleDataset` defining feature
            processors and label processor.
        embedding_dim: Event embedding dimension. Default is 64.
        hidden_size: GRU hidden dimension per direction (defaults to
            ``embedding_dim``).
        num_layers: Number of GRU layers. Default is 1.
        bidirectional: Whether to use bidirectional GRUs. Default is True.
            Provide only events available at the prediction cutoff; this model
            encodes the entire supplied sequence.
        dropout: Dropout probability. Default is 0.5.
        stream_proj_dim: Output dimension of each temporal stream's linear
            projection before final fusion (``1`` matches the paper).
            Default is 1.
        time_mode: Timestamp convention for inter-event deltas. Use
            ``"elapsed_before_end"`` (default) for decreasing offsets to
            a common endpoint, such as ICU discharge, or
            ``"elapsed_since_start"`` for increasing offsets from a common
            origin. ``StageNetProcessor`` preserves the values it receives;
            this model expects timestamps, not precomputed per-event gaps.
            For StageNet inputs containing gaps such as ``[0, 2, 1.3]``,
            take the cumulative sum (``[0, 2, 3.3]``) before creating
            the dataset and select ``"elapsed_since_start"``.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import TimeDeltaGRU
        >>> samples = [
        ...     {
        ...         "patient_id": "p1",
        ...         "visit_id": "v1",
        ...         "dp": ([10.0, 2.0], ["DIAG_4019", "PROC_3893"]),
        ...         "cp": ([24.0, 4.0], ["MED_0001", "CHART_211"]),
        ...         "stat": [65.0, 1.0],
        ...         "readmission": 1,
        ...     },
        ...     {
        ...         "patient_id": "p2",
        ...         "visit_id": "v2",
        ...         "dp": ([0.0], []),
        ...         "cp": ([5.0], ["MED_0002"]),
        ...         "stat": [50.0, 0.0],
        ...         "readmission": 0,
        ...     },
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"dp": "stagenet", "cp": "stagenet", "stat": "tensor"},
        ...     output_schema={"readmission": "binary"},
        ...     dataset_name="test_time_delta_gru",
        ... )
        >>> model = TimeDeltaGRU(dataset=dataset, embedding_dim=8, hidden_size=8)
        >>> batch = {
        ...     "dp": (torch.tensor([[10.0, 2.0], [0.0, 0.0]]), torch.tensor([[2, 3], [0, 0]])),
        ...     "cp": (torch.tensor([[24.0, 4.0], [5.0, 0.0]]), torch.tensor([[2, 3], [4, 0]])),
        ...     "stat": torch.tensor([[65.0, 1.0], [50.0, 0.0]]),
        ...     "readmission": torch.tensor([[1.0], [0.0]]),
        ... }
        >>> out = model(**batch)
        >>> sorted(out.keys())
        ['logit', 'loss', 'y_prob', 'y_true']
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 64,
        hidden_size: int | None = None,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.5,
        stream_proj_dim: int = 1,
        time_mode: Literal[
            "elapsed_before_end", "elapsed_since_start"
        ] = "elapsed_before_end",
    ) -> None:
        super().__init__(dataset=dataset)
        assert len(self.label_keys) == 1, "Only one label key is supported"
        self.label_key = self.label_keys[0]
        self.embedding_dim = embedding_dim
        self.hidden_size = (
            hidden_size if hidden_size is not None else embedding_dim
        )
        self.stream_proj_dim = stream_proj_dim
        self.time_mode = time_mode

        self.embedding_model = EmbeddingModel(dataset, embedding_dim)
        self.gru_layers = nn.ModuleDict()
        self.stream_projs = nn.ModuleDict()
        self.static_keys: list[str] = []
        self.temporal_keys: list[str] = []

        fusion_dim = 0
        for key in self.feature_keys:
            processor = dataset.input_processors[key]
            if isinstance(processor, TensorProcessor):
                self.static_keys.append(key)
                if key in self.embedding_model.embedding_layers:
                    del self.embedding_model.embedding_layers[key]
                static_dim = self._infer_tensor_width(dataset, key, processor)
                fusion_dim += static_dim
            else:
                self.temporal_keys.append(key)
                gru_layer = TimeDeltaGRULayer(
                    input_size=embedding_dim,
                    hidden_size=self.hidden_size,
                    num_layers=num_layers,
                    bidirectional=bidirectional,
                    dropout=dropout,
                    time_mode=time_mode,
                )
                self.gru_layers[key] = gru_layer
                self.stream_projs[key] = nn.Linear(
                    gru_layer.output_size, stream_proj_dim
                )
                fusion_dim += stream_proj_dim

        self.head_dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(fusion_dim, self.label_processor.output_size())

    @staticmethod
    def _infer_tensor_width(
        dataset: SampleDataset, key: str, processor: TensorProcessor
    ) -> int:
        """Infer feature width of a static TensorProcessor field."""
        for sample in dataset:
            if key in sample:
                val = torch.as_tensor(sample[key])
                return int(val.shape[-1]) if val.dim() > 0 else 1
        size = processor.size()
        if size is None:
            raise ValueError(
                f"Cannot infer static feature width for field {key!r}."
            )
        return int(size)

    def forward_from_embedding(
        self,
        **kwargs: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> dict[str, torch.Tensor]:
        """Forward pass starting from embedded temporal streams and static tensors."""
        fused_parts: list[torch.Tensor] = []

        for key in self.static_keys:
            stat = kwargs[key]
            if isinstance(stat, tuple):
                stat = stat[-1]
            stat = stat.to(self.device).float()
            if stat.dim() == 1:
                stat = stat.unsqueeze(-1)
            fused_parts.append(stat)

        for key in self.temporal_keys:
            feature = kwargs[key]
            if isinstance(feature, torch.Tensor):
                emb = feature.to(self.device)
                times = None
                mask = (emb.abs().sum(dim=-1) > 0)
            else:
                schema = self.dataset.input_processors[key].schema()
                emb = feature[schema.index("value")].to(self.device)
                times = (
                    feature[schema.index("time")].to(self.device)
                    if "time" in schema
                    and feature[schema.index("time")] is not None
                    else None
                )
                if len(feature) > len(schema):
                    mask = feature[-1].to(self.device).bool()
                else:
                    mask = emb.abs().sum(dim=-1) > 0

            _, pooled = self.gru_layers[key](emb, times=times, mask=mask)
            score = self.stream_projs[key](self.head_dropout(pooled))
            fused_parts.append(score)

        fused = torch.cat(fused_parts, dim=-1)
        logits = self.fc(self.head_dropout(fused))
        y_prob = self.label_processor.activation(logits)

        results: dict[str, torch.Tensor] = {
            "logit": logits,
            "y_prob": y_prob,
        }
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = fused
        return results

    def forward(
        self, **kwargs: torch.Tensor | tuple[torch.Tensor, ...]
    ) -> dict[str, torch.Tensor]:
        """Forward propagation from raw processor outputs."""
        forwarded = dict(kwargs)
        for key in self.temporal_keys:
            feature = kwargs[key]
            processor = self.dataset.input_processors[key]
            schema = processor.schema()
            if isinstance(feature, torch.Tensor):
                raw_val = feature.to(self.device)
                mask = (
                    raw_val != 0
                    if hasattr(processor, "code_vocab")
                    else raw_val.abs().sum(dim=-1) > 0
                    if raw_val.dim() == 3
                    else raw_val != 0
                )
                emb = self.embedding_model({key: raw_val})[key]
                forwarded[key] = (emb, mask) if "time" not in schema else (
                    None,
                    emb,
                    mask,
                )
            else:
                val_idx = schema.index("value")
                raw_val = feature[val_idx].to(self.device)
                mask = (
                    raw_val != 0
                    if hasattr(processor, "code_vocab")
                    else raw_val.abs().sum(dim=-1) > 0
                    if raw_val.dim() == 3
                    else raw_val != 0
                )
                emb = self.embedding_model({key: raw_val})[key]
                forwarded[key] = (
                    feature[:val_idx]
                    + (emb,)
                    + feature[val_idx + 1 :]
                    + (mask,)
                )
        return self.forward_from_embedding(**forwarded)
