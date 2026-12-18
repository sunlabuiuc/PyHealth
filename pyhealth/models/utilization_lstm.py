"""LSTM for next-year healthcare utilization.

Contributor: Chinmayee Kelkar (ckelkar2), Raahul Rajah (rrajah2)
Paper: Yogesh Kumar, Henri Salo, Tuomo Nieminen, Kristian Vepsalainen,
Sangita Kulathinal, and Pekka Marttinen. Predicting utilization of
healthcare services from individual disease trajectories using RNNs
with multi-headed attention. Proceedings of Machine Learning Research,
116:93-111, 2020.
https://proceedings.mlr.press/v116/kumar20a.html

The public implementation is archived at
https://github.com/aalto-ml4h/pummel-regression (MIT). This module
reimplements that architecture against PyHealth ``SampleDataset``
batches. The AvoHilmo register used in the paper is not public.
"""

from typing import Any, Literal

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel
from pyhealth.processors import NestedSequenceProcessor, SequenceProcessor

from .embedding import EmbeddingModel

PoolName = Literal["max", "mean"]
CombineName = Literal["sum", "gate"]


class EmbeddingConvolution(nn.Module):
    """1x1 convolutional aggregator for codes recorded in one visit.

    Three convolutions mix the intra-visit code axis. Batch norm and PReLU
    sit between them, and a skip connection adds the first block to the
    input of the third. Treating code slots as channels keeps visit order
    and the embedding axis unchanged, then collapses every visit to one
    vector. This replaces a sum over codes, which drops code order.

    Args:
        in_channels: Maximum number of codes in a visit.
        inter_channels: Width of the first two convolutions.
        dropout: Channel dropout applied inside each block.

    Examples:
        >>> layer = EmbeddingConvolution(in_channels=4, inter_channels=8)
        >>> visits = torch.randn(2, 4, 3, 16)  # batch, codes, time, dim
        >>> layer(visits).shape
        torch.Size([2, 3, 16])
    """

    def __init__(
        self,
        in_channels: int,
        inter_channels: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be positive, got {in_channels}.")
        if inter_channels < 1:
            raise ValueError(f"inter_channels must be positive, got {inter_channels}.")
        self.in_channels = in_channels
        self.inter_channels = inter_channels
        self.in_cnn = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1),
            nn.BatchNorm2d(inter_channels),
            nn.PReLU(),
            nn.Dropout2d(dropout),
        )
        self.mid_cnn = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, kernel_size=1),
            nn.BatchNorm2d(inter_channels),
            nn.PReLU(),
            nn.Dropout2d(dropout),
        )
        self.out_cnn = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.PReLU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate codes inside each visit.

        Args:
            x: Visit embeddings of shape ``(batch, codes, time, dim)``.

        Returns:
            One vector per visit, shape ``(batch, time, dim)``.
        """
        if x.size(1) != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} code slots, got {x.size(1)}."
            )
        skip = self.in_cnn(x)
        return self.out_cnn(self.mid_cnn(skip) + skip).squeeze(1)


class UtilizationLSTM(BaseModel):
    """Predict a numeric outcome from a sequence of coded visits.

    The published model predicts how many in-person healthcare visits a
    patient will have next year. Each visit may contain several diagnosis
    and procedure codes. Codes are embedded, mixed with the convolutional
    aggregator above (or summed), and read by a stacked LSTM. Multi-head
    self-attention reads every LSTM state so early visits are not lost.
    The attention output is max- or mean-pooled over time and joined with
    the last real LSTM state, then two fully connected layers predict the
    label.

    Reported training settings in the paper are embedding size 300, LSTM
    width 800, 8 attention heads, dropout 0.3, Adam at ``3e-4`` with weight
    decay ``1e-4``, and a non-negative output (ReLU) because the label is a
    visit count. Those values are expensive for unit tests, so the defaults
    here follow other PyHealth sequence models. Set ``nonnegative=True``
    when the label is a count.

    The released repository trains a one-layer LSTM even though the paper
    describes two layers, and it mixes the attention pool with the last
    state through a learned gate rather than a plain sum. ``num_layers``,
    ``combine``, and ``pool`` expose those choices. ``robust_loss`` swaps
    mean squared error for Smooth L1 on regression labels. The paper uses
    squared error and notes that visit counts are skewed; Smooth L1 is not
    in the paper.

    Only sequence and nested-sequence code features are accepted. A nested
    sequence is a list of visits, each a list of codes. A flat sequence is
    one code per step and skips the intra-visit aggregator. Each feature
    gets its own LSTM and attention module. The patient vectors are
    concatenated before the fully connected layers.

    Args:
        dataset: Fitted sample dataset. Its input schema supplies the code
            features and its output schema supplies the single label.
        embedding_dim: Code embedding size.
        hidden_dim: LSTM hidden size. Must be divisible by ``num_heads``.
        num_layers: Stacked LSTM layers. The paper uses 2.
        dropout: Dropout on the LSTM stack (when ``num_layers > 1``),
            attention, and the fully connected block.
        num_heads: Parallel attention heads. The paper uses 8.
        use_conv: Mix codes inside a visit with ``EmbeddingConvolution``.
            When False, those embeddings are summed.
        use_attention: Attend over LSTM states. When False, the prediction
            uses only the last real LSTM state.
        pool: Reduce attention states with ``"max"`` or ``"mean"``.
        combine: Join the pooled attention vector and the last LSTM state
            by ``"gate"`` (released code) or ``"sum"`` (paper text).
        fc_dim: Width of the first fully connected layer. Defaults to
            ``hidden_dim // 2``. The released config uses width 8.
        conv_channels: Intermediate width of the visit convolution.
        use_layernorm: Layer-normalize the first fully connected output.
        nonnegative: Apply ReLU so regression outputs cannot be negative.
            Valid only for a regression label.
        robust_loss: Use Smooth L1 instead of the label processor's loss
            when the label is regression.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {
        ...         "patient_id": "p0",
        ...         "visits": [["E11", "I10"], ["E11"]],
        ...         "visit_count": 4.0,
        ...     },
        ...     {
        ...         "patient_id": "p1",
        ...         "visits": [["I10"], ["E11", "N18"], ["I10"]],
        ...         "visit_count": 7.0,
        ...     },
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples,
        ...     {"visits": "nested_sequence"},
        ...     {"visit_count": "regression"},
        ...     dataset_name="demo",
        ... )
        >>> model = UtilizationLSTM(
        ...     dataset, embedding_dim=16, hidden_dim=16, num_heads=4
        ... )
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> out = model(**batch)
        >>> out["logit"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_heads: int = 8,
        use_conv: bool = True,
        use_attention: bool = True,
        pool: PoolName = "max",
        combine: CombineName = "gate",
        fc_dim: int | None = None,
        conv_channels: int = 16,
        use_layernorm: bool = True,
        nonnegative: bool = False,
        robust_loss: bool = False,
    ) -> None:
        super().__init__(dataset=dataset)
        self._validate_init(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            num_heads=num_heads,
            pool=pool,
            combine=combine,
            fc_dim=fc_dim,
            conv_channels=conv_channels,
            nonnegative=nonnegative,
        )
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_p = dropout
        self.num_heads = num_heads
        self.use_conv = use_conv
        self.use_attention = use_attention
        self.pool = pool
        self.combine = combine
        self.fc_dim = hidden_dim // 2 if fc_dim is None else fc_dim
        self.conv_channels = conv_channels
        self.use_layernorm = use_layernorm
        self.nonnegative = nonnegative
        self.robust_loss = robust_loss
        self.label_key = self.label_keys[0]

        self.embedding_model = EmbeddingModel(dataset, embedding_dim)
        self.kinds: dict[str, str] = {}
        self.convs = nn.ModuleDict()
        self.rnns = nn.ModuleDict()
        self.attentions = nn.ModuleDict()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        for feature_key in self.feature_keys:
            processor = dataset.input_processors[feature_key]
            if isinstance(processor, NestedSequenceProcessor):
                self.kinds[feature_key] = "nested"
                if use_conv:
                    self.convs[feature_key] = EmbeddingConvolution(
                        in_channels=max(int(processor.size()), 1),
                        inter_channels=conv_channels,
                        dropout=dropout / 2,
                    )
            elif isinstance(processor, SequenceProcessor):
                self.kinds[feature_key] = "sequence"
            else:
                raise TypeError(
                    f"Feature '{feature_key}' uses {type(processor).__name__}. "
                    "UtilizationLSTM accepts sequence or nested_sequence "
                    "code features."
                )
            self.rnns[feature_key] = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=lstm_dropout,
            )
            if use_attention:
                self.attentions[feature_key] = nn.MultiheadAttention(
                    embed_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
        if combine == "gate":
            self.attn_alpha = nn.Parameter(torch.zeros(1))
        in_dim = hidden_dim * len(self.feature_keys)
        self.fc = nn.Linear(in_dim, self.fc_dim, bias=not use_layernorm)
        self.norm = nn.LayerNorm(self.fc_dim) if use_layernorm else nn.Identity()
        self.activation = nn.PReLU()
        self.dropout = nn.Dropout(dropout)
        output_size = self.label_processor.output_size()
        self.out = nn.Linear(self.fc_dim, output_size)
        self.out_activation = nn.ReLU()
        self.robust_criterion = nn.SmoothL1Loss()

    def _validate_init(
        self,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_heads: int,
        pool: str,
        combine: str,
        fc_dim: int | None,
        conv_channels: int,
        nonnegative: bool,
    ) -> None:
        """Reject configuration that cannot build the network."""
        if len(self.label_keys) != 1:
            raise ValueError(
                f"UtilizationLSTM supports exactly one label, got {self.label_keys}."
            )
        if len(self.feature_keys) < 1:
            raise ValueError("UtilizationLSTM needs at least one input feature.")
        if embedding_dim < 1 or hidden_dim < 2:
            raise ValueError(
                "embedding_dim must be >= 1 and hidden_dim must be >= 2, "
                f"got {embedding_dim} and {hidden_dim}."
            )
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        if num_heads < 1 or hidden_dim % num_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be positive and divide "
                f"hidden_dim ({hidden_dim})."
            )
        if pool not in ("max", "mean"):
            raise ValueError(f"pool must be 'max' or 'mean', got {pool!r}.")
        if combine not in ("sum", "gate"):
            raise ValueError(f"combine must be 'sum' or 'gate', got {combine!r}.")
        if fc_dim is not None and fc_dim < 1:
            raise ValueError(f"fc_dim must be positive, got {fc_dim}.")
        if conv_channels < 1:
            raise ValueError(f"conv_channels must be positive, got {conv_channels}.")
        if nonnegative and self.mode != "regression":
            raise ValueError(
                "nonnegative=True applies ReLU and is only valid when the "
                f"label mode is regression, got {self.mode!r}."
            )

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Encode visit histories and predict the label.

        Args:
            **kwargs: Batch fields from the dataset. Every input feature must
                be present. The label key is optional so the same call can
                score new patients. ``embed=True`` adds the concatenated
                patient vector under ``embed``.

        Returns:
            ``logit`` and ``y_prob``. When the label is in ``kwargs``, also
            ``loss`` and ``y_true``.
        """
        inputs: dict[str, torch.Tensor] = {}
        raw_values: dict[str, torch.Tensor] = {}
        for feature_key in self.feature_keys:
            value = self._feature_value(feature_key, kwargs[feature_key])
            raw_values[feature_key] = value
            inputs[feature_key] = value
        embedded = self.embedding_model(inputs)

        patient_parts: list[torch.Tensor] = []
        for feature_key in self.feature_keys:
            visit_mask = self._visit_mask(raw_values[feature_key])
            sequence = self._visit_embeddings(feature_key, embedded[feature_key])
            encoded, _ = self.rnns[feature_key](sequence)
            patient_parts.append(self._join_attention(feature_key, encoded, visit_mask))
        patient = torch.cat(patient_parts, dim=1)
        hidden = self.dropout(self.activation(self.norm(self.fc(patient))))
        logits = self.out(hidden)
        if self.nonnegative:
            logits = self.out_activation(logits)
        y_prob = self.label_processor.activation(logits)
        results: dict[str, torch.Tensor] = {"y_prob": y_prob, "logit": logits}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self._loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = patient
        return results

    def _feature_value(self, feature_key: str, feature: Any) -> torch.Tensor:
        """Return the code-id tensor for one batch field."""
        if isinstance(feature, torch.Tensor):
            packed: tuple[Any, ...] = (feature,)
        else:
            packed = feature
        schema = self.dataset.input_processors[feature_key].schema()
        if "value" not in schema:
            raise ValueError(
                f"Feature '{feature_key}' has no value tensor in its schema."
            )
        value = packed[schema.index("value")]
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"Feature '{feature_key}' value must be a tensor, got "
                f"{type(value).__name__}."
            )
        return value.to(self.device)

    def _visit_mask(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Mark steps that contain a real code.

        Padding uses index 0. A row that is entirely padding keeps its first
        step so the LSTM and attention still have one position.

        Args:
            token_ids: Code ids of shape ``(batch, time)`` or
                ``(batch, time, codes)``.

        Returns:
            Boolean mask of shape ``(batch, time)``. True means keep.
        """
        valid = token_ids != 0
        if valid.dim() == 3:
            valid = valid.any(dim=-1)
        elif valid.dim() != 2:
            raise ValueError(
                f"Code ids must have 2 or 3 dims, got shape {tuple(token_ids.shape)}."
            )
        empty = ~valid.any(dim=1)
        if bool(empty.any()):
            valid = valid.clone()
            valid[empty, 0] = True
        return valid

    def _visit_embeddings(
        self, feature_key: str, embedded: torch.Tensor
    ) -> torch.Tensor:
        """Reduce a feature to one vector per visit.

        Args:
            feature_key: Input field name.
            embedded: ``(batch, time, dim)`` or ``(batch, time, codes, dim)``.

        Returns:
            Tensor of shape ``(batch, time, embedding_dim)``.
        """
        if self.kinds[feature_key] == "sequence":
            if embedded.dim() == 2:
                return embedded.unsqueeze(1)
            if embedded.dim() != 3:
                raise ValueError(
                    f"Sequence feature '{feature_key}' produced shape "
                    f"{tuple(embedded.shape)}."
                )
            return embedded
        if embedded.dim() != 4:
            raise ValueError(
                f"Nested feature '{feature_key}' produced shape "
                f"{tuple(embedded.shape)}; expected four dimensions."
            )
        if not self.use_conv:
            return embedded.sum(dim=2)
        conv = self.convs[feature_key]
        fitted = self._match_code_slots(embedded, conv.in_channels)
        # Channels are the code slots: (batch, codes, time, dim).
        return conv(fitted.permute(0, 2, 1, 3))

    def _match_code_slots(self, embedded: torch.Tensor, n_codes: int) -> torch.Tensor:
        """Pad or truncate the code axis to the convolution width.

        Args:
            embedded: ``(batch, time, codes, dim)``.
            n_codes: Channel count of the visit convolution.

        Returns:
            Tensor whose code axis has length ``n_codes``.
        """
        width = embedded.size(2)
        if width == n_codes:
            return embedded
        if width > n_codes:
            return embedded[:, :, :n_codes]
        pad = embedded.new_zeros(
            embedded.size(0),
            embedded.size(1),
            n_codes - width,
            embedded.size(3),
        )
        return torch.cat((embedded, pad), dim=2)

    def _join_attention(
        self,
        feature_key: str,
        encoded: torch.Tensor,
        visit_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool attention, then combine it with the last real LSTM state.

        Args:
            feature_key: Input field this encoding came from.
            encoded: LSTM outputs ``(batch, time, hidden_dim)``.
            visit_mask: True for real visits, shape ``(batch, time)``.

        Returns:
            Patient vector of shape ``(batch, hidden_dim)``.
        """
        time = encoded.size(1)
        if visit_mask.size(1) != time:
            visit_mask = visit_mask[:, :time]
        lengths = visit_mask.long().sum(dim=1).clamp(min=1)
        index = torch.arange(encoded.size(0), device=encoded.device)
        last = encoded[index, lengths - 1]
        if not self.use_attention:
            return last
        attended, _ = self.attentions[feature_key](
            encoded,
            encoded,
            encoded,
            key_padding_mask=~visit_mask,
            need_weights=False,
        )
        pooled = self._pool(attended, visit_mask)
        if self.combine == "sum":
            return last + pooled
        alpha = torch.sigmoid(self.attn_alpha)
        return (1.0 - alpha) * last + alpha * pooled

    def _pool(self, attended: torch.Tensor, visit_mask: torch.Tensor) -> torch.Tensor:
        """Reduce attended states over time, ignoring padded visits.

        Args:
            attended: ``(batch, time, hidden_dim)``.
            visit_mask: True for real visits.

        Returns:
            Tensor of shape ``(batch, hidden_dim)``.
        """
        if self.pool == "mean":
            weights = visit_mask.unsqueeze(-1).to(attended.dtype)
            return (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        lowest = torch.finfo(attended.dtype).min
        filled = attended.masked_fill(~visit_mask.unsqueeze(-1), lowest)
        return filled.max(dim=1).values

    def _loss(self, logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Regression Smooth L1 when requested, otherwise the label loss.

        Args:
            logits: Model outputs.
            y_true: Batch labels.

        Returns:
            Scalar loss.
        """
        if self.robust_loss and self.mode == "regression":
            return self.robust_criterion(logits, y_true)
        return self.label_processor.loss(logits, y_true)
