# Authors: Dheer Toprani, Jun Ou
# Description: Step-wise feature embeddings and a mortality classification
#   model for heterogeneous clinical time series (PhysioNet 2012 layout).
# Paper: Kuznetsova et al., "On the Importance of Step-wise Embeddings for
#   Heterogeneous Clinical Time-Series", ML4H 2023.
# Paper link: https://proceedings.mlr.press/v225/kuznetsova23a.html

"""Step-wise embeddings for heterogeneous clinical time series.

An independent reimplementation of the paper's step-wise encoders for
PyHealth's dense-tensor inputs, written with reference to the authors'
MIT-licensed code (https://github.com/ratschlab/clinical-embeddings,
``icu_benchmarks/models/layers.py``). An earlier, unmerged PyHealth PR
(#1057) prototyped the same paper on MIMIC-III.

Paper: Kuznetsova et al., "On the Importance of Step-wise Embeddings for
Heterogeneous Clinical Time-Series", ML4H 2023,
https://proceedings.mlr.press/v225/kuznetsova23a.html
"""

import torch
from torch import nn

from pyhealth.datasets import SampleDataset

from .base_model import BaseModel


def _validate_groups(groups: dict[str, list[int]], num_features: int) -> None:
    """Check that ``groups`` partitions the feature indices into groups.

    Args:
        groups: Group name to feature indices.
        num_features: Number of features the groups must cover.

    Raises:
        ValueError: If ``groups`` is empty, a group is empty, an index is not
            an integer in ``[0, num_features)``, an index appears in two
            groups, or a feature is not in any group.
    """
    if not groups:
        raise ValueError("groups must contain at least one group.")
    seen: set[int] = set()
    for name, indices in groups.items():
        if not indices:
            raise ValueError(f"Group {name!r} is empty.")
        for index in indices:
            if not isinstance(index, int) or not 0 <= index < num_features:
                raise ValueError(
                    f"Group {name!r} has index {index!r}; indices must be "
                    f"integers in [0, {num_features})."
                )
            if index in seen:
                raise ValueError(
                    f"Feature {index} appears in more than one group."
                )
            seen.add(index)
    missing = sorted(set(range(num_features)) - seen)
    if missing:
        raise ValueError(f"groups leave features {missing} uncovered.")


def _transformer_encoder(
    embedding_dim: int, heads: int, layers: int, dropout: float
) -> nn.TransformerEncoder:
    """Build a batch-first transformer encoder over the token axis.

    Args:
        embedding_dim: Token size.
        heads: Number of attention heads.
        layers: Number of transformer layers.
        dropout: Dropout rate.

    Returns:
        A transformer encoder that maps ``[N, S, embedding_dim]`` to the same
        shape.
    """
    layer = nn.TransformerEncoderLayer(
        d_model=embedding_dim,
        nhead=heads,
        dim_feedforward=4 * embedding_dim,
        dropout=dropout,
        batch_first=True,
    )
    return nn.TransformerEncoder(
        layer, num_layers=layers, enable_nested_tensor=False
    )


class _FeatureTokenizer(nn.Module):
    """Turn a block of values and masks into one token per feature.

    Token ``f`` is ``values_f * weight_f + bias_f + mask_f * observed_f`` with
    the mask 1 where the cell is observed, so an observed cell gets an extra
    learned per-feature observation embedding and an unobserved, unfilled cell
    (value 0) carries only its bias. A forward-filled cell keeps mask 0, so it
    is tokenized as ``value * weight + bias`` without the observation
    embedding, and the model can still tell it apart from an observed cell. No
    key padding mask is needed, and no token is NaN.

    Args:
        num_features: Number of features to tokenize.
        embedding_dim: Size of one token.
    """

    def __init__(self, num_features: int, embedding_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_features, embedding_dim))
        self.bias = nn.Parameter(torch.zeros(num_features, embedding_dim))
        self.observed = nn.Parameter(torch.zeros(num_features, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Tokenize a block of shape ``[N, F]`` into ``[N, F, D]``.

        Args:
            values: Feature values of shape ``[N, F]``.
            mask: Observation indicators of shape ``[N, F]``.

        Returns:
            One token per feature and row, of shape ``[N, F, D]``.
        """
        return (
            values.unsqueeze(-1) * self.weight
            + self.bias
            + mask.unsqueeze(-1) * self.observed
        )


class _TokenEncoder(nn.Module):
    """Encode one feature group per row with a CLS-token transformer.

    The values become one token per feature, a learned CLS token is prepended,
    and a transformer encoder returns the CLS output as the row embedding.
    Groups may pass an existing encoder to share one transformer.

    Args:
        num_features: Number of features in the group.
        embedding_dim: Size of one token and of the row embedding.
        heads: Number of attention heads.
        layers: Number of transformer layers.
        dropout: Dropout rate.
        encoder: Transformer encoder to reuse instead of building one.
    """

    def __init__(
        self,
        num_features: int,
        embedding_dim: int,
        heads: int,
        layers: int,
        dropout: float,
        encoder: nn.TransformerEncoder | None = None,
    ) -> None:
        super().__init__()
        self.tokenizer = _FeatureTokenizer(num_features, embedding_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.encoder = (
            encoder
            if encoder is not None
            else _transformer_encoder(embedding_dim, heads, layers, dropout)
        )

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode a block of shape ``[N, F]`` into ``[N, D]``.

        Args:
            values: Feature values of shape ``[N, F]``.
            mask: Observation indicators of shape ``[N, F]``.

        Returns:
            One embedding per row, of shape ``[N, D]``.
        """
        tokens = self.tokenizer(values, mask)
        cls = self.cls.expand(tokens.size(0), -1, -1)
        return self.encoder(torch.cat((cls, tokens), dim=1))[:, 0]


class _AttentionAggregation(nn.Module):
    """Merge one token per group with a CLS-token transformer.

    The paper's ``attention_cls`` merge: learned group embeddings are added to
    the group tokens, a learned CLS token is prepended, and a transformer
    encoder returns the CLS output.

    Args:
        num_groups: Number of group tokens.
        embedding_dim: Size of one group token.
        heads: Number of attention heads.
        layers: Number of transformer layers.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        num_groups: int,
        embedding_dim: int,
        heads: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.group_embedding = nn.Parameter(
            torch.empty(1, num_groups, embedding_dim)
        )
        nn.init.normal_(self.group_embedding, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.encoder = _transformer_encoder(
            embedding_dim, heads, layers, dropout
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Merge group tokens of shape ``[N, G, D]`` into ``[N, D]``.

        Args:
            tokens: One token per group of shape ``[N, G, D]``.

        Returns:
            One merged embedding per row, of shape ``[N, D]``.
        """
        tokens = tokens + self.group_embedding
        cls = self.cls.expand(tokens.size(0), -1, -1)
        return self.encoder(torch.cat((cls, tokens), dim=1))[:, 0]


class StepWiseEncoder(nn.Module):
    """Encode every time step of a dense clinical time series on its own.

    The step-wise encoders over ``values [B, T, F]`` and ``mask [B, T, F]``
    (1 = observed, 0 = unobserved), matched to the paper's arms:

    * ``"raw"``: one linear layer over the concatenated values and mask, the
      paper's "+ linear embedding" arm with the observation mask added as an
      input.
    * ``"backbone"``: the step input is ``concat(values, mask)`` passed through
      unchanged (an identity embedding of width ``2F``), the paper's Backbone
      with an identity embedding and the hidden size set to its width.
    * ``"direct"``: a feature tokenizer, an FT-Transformer per time step, the
      paper's "+ FTT embedding" arm.
    * ``"grouped"``: one feature tokenizer and transformer per feature group,
      as in the authors' ``Splitted_Embedding``, followed by an aggregation
      of the group summaries; the paper's "+ FTT: organ groups" arm. With
      ``share_group_encoder=True`` every group keeps its own tokenizer and CLS
      token but the groups share one transformer encoder, a lower-capacity
      variant that is not in the paper.

    All rows ``B * T`` are encoded at once; only groups are looped over. The
    embedding of an all-missing step is well defined in every mode. The
    identity backbone returns its input unchanged, including any filled values;
    feature tokenizers retain their learned biases even when the mask is zero.

    Args:
        num_features: Number of measurements per time step (``F``).
        embedding_dim: Size of the embedding of one time step (``D``). For
            ``"backbone"`` it must equal ``2 * num_features``.
        mode: ``"raw"``, ``"backbone"``, ``"direct"`` (the default, needs no
            groups) or ``"grouped"``.
        groups: Group name to feature indices, required for ``"grouped"``.
            The indices must be disjoint and cover every feature.
        aggregation: How ``"grouped"`` merges the group summaries:
            ``"attention"`` (CLS-token transformer over the group tokens),
            ``"mean"``, or ``"concat"`` (a linear projection of the
            concatenation of the group summaries).
        share_group_encoder: Whether ``"grouped"`` uses one transformer
            encoder for every group instead of one per group.
        heads: Number of attention heads in every transformer.
        layers: Number of transformer layers in every transformer.
        dropout: Dropout rate in every transformer.

    Raises:
        ValueError: If the mode or aggregation is unknown, ``groups`` is
            given outside ``"grouped"``, is missing for ``"grouped"``, or is
            invalid, if ``share_group_encoder`` is set outside ``"grouped"``,
            if ``"backbone"`` gets ``embedding_dim != 2 * num_features``, or if
            ``embedding_dim`` is not divisible by ``heads``.

    Examples:
        >>> import torch
        >>> encoder = StepWiseEncoder(
        ...     num_features=4,
        ...     embedding_dim=8,
        ...     mode="grouped",
        ...     groups={"vitals": [0, 1], "labs": [2, 3]},
        ... )
        >>> values = torch.randn(2, 5, 4)
        >>> mask = torch.ones(2, 5, 4)
        >>> encoder(values, mask).shape
        torch.Size([2, 5, 8])
    """

    def __init__(
        self,
        num_features: int,
        embedding_dim: int = 32,
        mode: str = "direct",
        groups: dict[str, list[int]] | None = None,
        aggregation: str = "attention",
        share_group_encoder: bool = False,
        heads: int = 2,
        layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if mode not in ("raw", "backbone", "direct", "grouped"):
            raise ValueError(
                "mode must be 'raw', 'backbone', 'direct' or 'grouped', "
                f"not {mode!r}."
            )
        if aggregation not in ("attention", "mean", "concat"):
            raise ValueError(
                "aggregation must be 'attention', 'mean' or 'concat', "
                f"not {aggregation!r}."
            )
        if share_group_encoder and mode != "grouped":
            raise ValueError(
                "share_group_encoder is only used with mode='grouped'."
            )
        if num_features < 1:
            raise ValueError("num_features must be positive.")
        if heads < 1 or layers < 1:
            raise ValueError("heads and layers must be positive.")
        if mode == "backbone" and embedding_dim != 2 * num_features:
            raise ValueError(
                f"mode='backbone' needs embedding_dim == 2 * num_features = "
                f"{2 * num_features}, got {embedding_dim}."
            )
        if embedding_dim % heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by heads "
                f"({heads})."
            )
        self.num_features = num_features
        self.embedding_dim = embedding_dim
        self.mode = mode
        self.aggregation = aggregation
        self.share_group_encoder = share_group_encoder
        if mode == "grouped":
            if groups is None:
                raise ValueError("mode='grouped' requires groups.")
            _validate_groups(groups, num_features)
            self.group_indices = [tuple(indices) for indices in groups.values()]
            shared = (
                _transformer_encoder(embedding_dim, heads, layers, dropout)
                if share_group_encoder
                else None
            )
            self.group_encoders = nn.ModuleList(
                [
                    _TokenEncoder(
                        len(indices),
                        embedding_dim,
                        heads,
                        layers,
                        dropout,
                        encoder=shared,
                    )
                    for indices in groups.values()
                ]
            )
            self.group_attention = (
                _AttentionAggregation(
                    len(groups), embedding_dim, heads, layers, dropout
                )
                if aggregation == "attention"
                else None
            )
            self.group_projection = (
                nn.Linear(len(groups) * embedding_dim, embedding_dim)
                if aggregation == "concat"
                else None
            )
        elif groups is not None:
            raise ValueError("groups is only used with mode='grouped'.")
        elif mode == "raw":
            self.raw_projection = nn.Linear(2 * num_features, embedding_dim)
        elif mode == "direct":
            self.direct_encoder = _TokenEncoder(
                num_features, embedding_dim, heads, layers, dropout
            )

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode every time step of a batch.

        Args:
            values: Measurements of shape ``[B, T, F]``, 0 where unobserved.
                Callers may forward-fill the values; the mask still marks the
                filled cell unobserved (0). In feature-tokenizer modes, the
                token is ``value * weight + bias`` without the observation
                embedding.
            mask: Observation indicators of shape ``[B, T, F]``, 1 where
                observed.

        Returns:
            One embedding per time step, of shape ``[B, T, D]``.

        Raises:
            ValueError: If ``values`` or ``mask`` is not 3-D, they differ in
                shape, the feature axis does not match ``num_features``, or the
                batch or time axis is empty.
        """
        if values.dim() != 3 or mask.dim() != 3:
            raise ValueError(
                "values and mask must be 3-D [B, T, F] tensors, got shapes "
                f"{tuple(values.shape)} and {tuple(mask.shape)}."
            )
        if values.shape != mask.shape:
            raise ValueError(
                "values and mask must have the same shape, got "
                f"{tuple(values.shape)} and {tuple(mask.shape)}."
            )
        if values.size(-1) != self.num_features:
            raise ValueError(
                f"expected {self.num_features} features, got "
                f"{values.size(-1)}."
            )
        batch, steps = values.shape[:2]
        if batch < 1 or steps < 1:
            raise ValueError(
                f"expected a non-empty batch and at least one time step, got "
                f"shape {tuple(values.shape)}."
            )
        flat_values = values.reshape(batch * steps, -1)
        flat_mask = mask.reshape(batch * steps, -1)
        if self.mode == "raw":
            emb = self.raw_projection(
                torch.cat((flat_values, flat_mask), dim=-1)
            )
        elif self.mode == "backbone":
            emb = torch.cat((flat_values, flat_mask), dim=-1)
        elif self.mode == "direct":
            emb = self.direct_encoder(flat_values, flat_mask)
        else:
            summaries = [
                encoder(flat_values[..., indices], flat_mask[..., indices])
                for encoder, indices in zip(
                    self.group_encoders, self.group_indices
                )
            ]
            tokens = torch.stack(summaries, dim=1)
            if self.aggregation == "attention":
                emb = self.group_attention(tokens)
            elif self.aggregation == "mean":
                emb = tokens.mean(dim=1)
            else:
                emb = self.group_projection(tokens.flatten(1))
        return emb.reshape(batch, steps, self.embedding_dim)


class StepWiseTransformer(BaseModel):
    """Mortality model over step-wise clinical time-series embeddings.

    Each time step is encoded by :class:`StepWiseEncoder`, a learned positional
    embedding is added, a transformer encoder mixes the steps, mean pooling
    gives one patient embedding, and a static-feature branch (``LayerNorm``,
    ``Linear`` and ``ReLU``) is concatenated before the output layer. The
    pipeline is identical for every encoder mode.

    The model reads dense tensors: measurements and their observation mask,
    both ``[T, F]``, and optional static features ``[static_dim]``. Any batch
    size works in training and inference, with or without static features.

    The raw grid holds 0 where a cell is unobserved. Callers may forward-fill
    the values before the forward pass (the companion example does), while the
    mask still marks the cell unobserved (0). In ``direct`` and ``grouped``
    modes, the fill changes the token's value term without adding the learned
    observation embedding. In ``raw`` and ``backbone`` modes, it changes the
    value input while leaving the mask input unchanged.

    Args:
        dataset: Dataset providing the dense inputs; its first sample fixes
            the number of time steps, features and static features.
        value_key: Input key of the measurements ``[T, F]``.
        mask_key: Input key of the observation mask ``[T, F]``.
        static_key: Input key of the static features, or None for no static
            branch.
        mode: Step-wise encoder mode, see :class:`StepWiseEncoder`; defaults to
            ``"direct"``, which needs no ``groups``.
        groups: Feature groups for ``mode="grouped"``, see
            :class:`StepWiseEncoder`.
        aggregation: Group aggregation for ``mode="grouped"``, see
            :class:`StepWiseEncoder`.
        share_group_encoder: Whether ``mode="grouped"`` shares one transformer
            encoder across groups, see :class:`StepWiseEncoder`.
        embedding_dim: Size of the embedding of one time step. For
            ``mode="backbone"`` it must equal twice the number of features.
        heads: Number of attention heads in every transformer.
        ftt_layers: Number of transformer layers per time step.
        num_layers: Number of transformer layers over time.
        dropout: Dropout rate.

    Raises:
        ValueError: If a key is not in the dataset, the dataset is empty, the
            measurement or mask sample is not two-dimensional, the static
            sample is not one-dimensional, or the dataset does not have
            exactly one label field. The encoder arguments are validated as in
            :class:`StepWiseEncoder`.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "measurements": torch.zeros(3, 2),
        ...         "observed": torch.zeros(3, 2),
        ...         "static": torch.ones(4),
        ...         "mortality": i,
        ...     }
        ...     for i in range(2)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={
        ...         "measurements": "tensor",
        ...         "observed": "tensor",
        ...         "static": "tensor",
        ...     },
        ...     output_schema={"mortality": "binary"},
        ... )
        >>> model = StepWiseTransformer(
        ...     dataset=dataset,
        ...     mode="grouped",
        ...     groups={"a": [0], "b": [1]},
        ...     embedding_dim=8,
        ...     heads=2,
        ... )
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> output = model(**batch)
        >>> sorted(output)
        ['logit', 'loss', 'y_prob', 'y_true']
        >>> output["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        value_key: str = "measurements",
        mask_key: str = "observed",
        static_key: str | None = "static",
        mode: str = "direct",
        groups: dict[str, list[int]] | None = None,
        aggregation: str = "attention",
        share_group_encoder: bool = False,
        embedding_dim: int = 32,
        heads: int = 2,
        ftt_layers: int = 1,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(dataset=dataset)
        keys = [value_key, mask_key]
        if static_key is not None:
            keys.append(static_key)
        missing = [key for key in keys if key not in dataset.input_schema]
        if missing:
            raise ValueError(
                f"keys {missing} are not in dataset.input_schema."
            )
        if len(dataset) == 0:
            raise ValueError("dataset is empty.")
        if len(self.label_keys) != 1:
            raise ValueError(
                "StepWiseTransformer needs exactly one label field, got "
                f"{self.label_keys}."
            )
        sample = dataset[0]
        values = torch.as_tensor(sample[value_key])
        mask = torch.as_tensor(sample[mask_key])
        if values.dim() != 2:
            raise ValueError(
                f"{value_key!r} must be a [T, F] tensor, got shape "
                f"{tuple(values.shape)}."
            )
        if mask.shape != values.shape:
            raise ValueError(
                f"{mask_key!r} must have the shape of {value_key!r}, got "
                f"{tuple(mask.shape)} and {tuple(values.shape)}."
            )
        self.value_key = value_key
        self.mask_key = mask_key
        self.static_key = static_key
        self.label_key = self.label_keys[0]
        self.num_steps, self.num_features = values.shape
        self.embedding_dim = embedding_dim
        self.static_dim = 0
        if static_key is not None:
            static = torch.as_tensor(sample[static_key])
            if static.dim() != 1:
                raise ValueError(
                    f"{static_key!r} must be a [static_dim] tensor, got shape "
                    f"{tuple(static.shape)}."
                )
            self.static_dim = static.size(0)
        self.encoder = StepWiseEncoder(
            num_features=self.num_features,
            embedding_dim=embedding_dim,
            mode=mode,
            groups=groups,
            aggregation=aggregation,
            share_group_encoder=share_group_encoder,
            heads=heads,
            layers=ftt_layers,
            dropout=dropout,
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.num_steps, embedding_dim)
        )
        self.step_encoder = _transformer_encoder(
            embedding_dim, heads, num_layers, dropout
        )
        self.static_branch = (
            nn.Sequential(
                nn.LayerNorm(self.static_dim),
                nn.Linear(self.static_dim, embedding_dim),
                nn.ReLU(),
            )
            if static_key is not None
            else None
        )
        head_dim = embedding_dim * (2 if static_key is not None else 1)
        self.fc = nn.Linear(head_dim, self.label_processor.output_size())

    def forward(self, **kwargs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict from one batch of dense inputs.

        Args:
            **kwargs: The batch, with the configured value, mask and static
                keys, and optionally the label key for the loss.

        Returns:
            A dict with ``logit`` and ``y_prob``, plus ``loss`` and ``y_true``
            when the label key is in ``kwargs``.

        Raises:
            ValueError: If the values or mask are not 3-D, the batch or its
                time axis is empty, the batch has more time steps than the
                model was built for, or the static tensor is not ``[B,
                static_dim]``.
        """
        values = kwargs[self.value_key].to(self.device)
        mask = kwargs[self.mask_key].to(self.device)
        if values.dim() != 3 or mask.dim() != 3:
            raise ValueError(
                f"{self.value_key!r} and {self.mask_key!r} must be 3-D "
                f"[B, T, F] tensors, got shapes {tuple(values.shape)} and "
                f"{tuple(mask.shape)}."
            )
        batch, steps = values.shape[:2]
        if batch < 1 or steps < 1:
            raise ValueError(
                f"expected a non-empty batch and at least one time step, got "
                f"shape {tuple(values.shape)}."
            )
        if steps > self.num_steps:
            raise ValueError(
                f"got {steps} time steps, the model was built for "
                f"{self.num_steps}."
            )
        static = (
            kwargs[self.static_key].to(self.device)
            if self.static_branch is not None
            else None
        )
        if static is not None and static.shape != (batch, self.static_dim):
            raise ValueError(
                f"{self.static_key!r} must be a [B, {self.static_dim}] tensor "
                f"with B={batch}, got shape {tuple(static.shape)}."
            )
        emb = self.encoder(values, mask)
        emb = emb + self.position_embedding[:, :steps]
        emb = self.step_encoder(emb).mean(dim=1)
        if static is not None:
            emb = torch.cat((emb, self.static_branch(static)), dim=-1)
        logits = self.fc(emb)
        results = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
        }
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        return results

    def forward_from_embedding(
        self, **kwargs: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Run the model from its dense input features.

        The model already takes dense features, so this is :meth:`forward`; it
        exists for interpretability methods that need the entry point (see
        :class:`~pyhealth.models.base_model.BaseModel`).

        Args:
            **kwargs: The batch, as in :meth:`forward`.

        Returns:
            The same dict as :meth:`forward`.
        """
        return self.forward(**kwargs)
