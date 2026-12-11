"""Hurtful Words BERT with chunk-level training and stay-level predictions."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Any, Self

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..datasets import SampleDataset
from ..tasks._hurtful_words_masking import (
    DEFAULT_ENCODER,
    MAX_CHUNKS,
    MAX_SEQUENCE_LENGTH,
)
from .base_model import BaseModel


class _ChunkBatchNorm(nn.BatchNorm1d):
    """Use running statistics when a batch contains a single chunk."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.training and features.shape[0] == 1:
            return F.batch_norm(
                features,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                eps=self.eps,
            )
        return super().forward(features)


class HurtfulWordsBERT(BaseModel):
    """Predict ICU-stay mortality from clinical note chunks and acuity scores.

    Following *Hurtful Words* (Zhang et al., 2020,
    https://arxiv.org/abs/2003.11515), concatenate the last four layers' CLS
    representations with processed acuity features and apply a per-chunk MLP.
    Train with the stay label on each chunk and aggregate the resulting
    probabilities per stay using Equation 1.

    Args:
        dataset: A processed sample dataset with ragged ``input_ids``, numeric
            ``acuity``, and a single binary ``label`` output.
        hidden_dim: Width of each hidden layer in the chunk classifier.
        dropout: Dropout probability for the chunk classifier.
        num_layers: Number of hidden layers in the chunk classifier.
        pretrained_model_name: Hugging Face checkpoint or local encoder path.
        freeze_encoder: Freeze the encoder and keep it in evaluation mode.
        encoder: Optional encoder instance for offline use. It must expose
            ``config.hidden_size`` and return at least four hidden layers.
        c: Positive Equation 1 constant controlling max versus mean weighting.
        encoder_batch_size: Maximum number of chunks forwarded through the
            encoder in one call.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import HurtfulWordsBERT
        >>> from transformers import BertConfig, BertModel
        >>> samples = [
        ...     {"patient_id": "p1", "input_ids": [[2, 3]], "acuity": [50.],
        ...      "label": 0},
        ...     {"patient_id": "p2", "input_ids": [[2, 4, 3]], "acuity": [62.],
        ...      "label": 1},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"input_ids": "raw", "acuity": "tensor"},
        ...     {"label": "binary"},
        ... )
        >>> encoder = BertModel(BertConfig(
        ...     vocab_size=8, hidden_size=8, num_hidden_layers=4,
        ...     num_attention_heads=2, intermediate_size=16,
        ... ))
        >>> HurtfulWordsBERT(dataset, hidden_dim=4, encoder=encoder).mode
        'binary'
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        num_layers: int = 1,
        pretrained_model_name: str = DEFAULT_ENCODER,
        freeze_encoder: bool = True,
        encoder: nn.Module | None = None,
        c: float = 2.0,
        encoder_batch_size: int = 8,
    ) -> None:
        super().__init__(dataset)
        if hidden_dim < 1 or num_layers < 1 or encoder_batch_size < 1:
            raise ValueError(
                "hidden_dim, num_layers, and encoder_batch_size must be positive"
            )
        if not 0 <= dropout < 1 or not isfinite(c) or c <= 0:
            raise ValueError(
                "dropout must be in [0, 1) and c must be finite and positive"
            )
        if not {"input_ids", "acuity"}.issubset(dataset.input_schema):
            raise ValueError("The dataset needs input_ids and acuity inputs")
        if "input_ids" not in dataset.input_processors:
            raise ValueError(
                "The dataset needs a processor that preserves ragged input IDs"
            )
        acuity = dataset.input_processors.get("acuity")
        acuity_dim = acuity.size() if acuity is not None else None
        if not isinstance(acuity_dim, int) or acuity_dim < 1:
            raise ValueError("The dataset needs a fitted fixed-width acuity processor")
        if set(dataset.output_schema) != {"label"} or self.mode != "binary":
            raise ValueError("The dataset needs a single binary output named label")

        if encoder is None:
            from transformers import AutoModel

            if not pretrained_model_name.strip():
                raise ValueError("pretrained_model_name is required without an encoder")
            encoder = AutoModel.from_pretrained(pretrained_model_name)
        config = getattr(encoder, "config", None)
        encoder_dim = getattr(config, "hidden_size", None)
        if not isinstance(encoder_dim, int) or encoder_dim < 1:
            raise ValueError("The encoder needs a positive config.hidden_size")
        if getattr(config, "num_hidden_layers", 4) < 4:
            raise ValueError("The encoder needs at least four hidden layers")

        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if self.freeze_encoder:
            self.encoder.requires_grad_(False).eval()
        self.pad_id = getattr(config, "pad_token_id", None) or 0
        self.acuity_dim = acuity_dim
        self.c = c
        self.encoder_batch_size = encoder_batch_size

        layers: list[nn.Module] = []
        width = 4 * encoder_dim + acuity_dim
        for _ in range(num_layers):
            layers.extend(
                (
                    nn.Linear(width, hidden_dim),
                    _ChunkBatchNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
            width = hidden_dim
        layers.append(nn.Linear(width, self.label_processor.output_size()))
        self.head = nn.Sequential(*layers)

    def train(self, mode: bool = True) -> Self:
        """Set the classifier mode while keeping a frozen encoder deterministic.

        Args:
            mode: Whether to enable training mode for unfrozen modules.

        Returns:
            This model.
        """
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Score a batch of stays with the standard PyHealth training outputs.

        Args:
            **kwargs: Collated ``input_ids`` (one list of chunks per stay),
                ``acuity`` tensors, and optional processed binary ``label``.
                Additional keys such as demographic metadata are ignored.

        Returns:
            Stay-level ``logit`` and ``y_prob`` tensors of shape ``(batch, 1)``.
            Labeled batches also return ``y_true`` and scalar chunk-level ``loss``.
        """
        raw_chunks = kwargs.get("input_ids")
        if not isinstance(raw_chunks, (list, tuple)) or not raw_chunks:
            raise ValueError("input_ids must contain at least one stay")
        if any(not isinstance(stay, (list, tuple)) for stay in raw_chunks):
            raise ValueError("Each stay in input_ids must be a sequence of chunks")
        counts = [len(chunks) for chunks in raw_chunks]
        if any(not 1 <= count <= MAX_CHUNKS for count in counts):
            raise ValueError(
                f"Each stay must contain between 1 and {MAX_CHUNKS} chunks"
            )
        chunks = []
        for stay in raw_chunks:
            for chunk in stay:
                ids = torch.as_tensor(chunk)
                if ids.ndim != 1 or not 2 <= ids.numel() <= MAX_SEQUENCE_LENGTH:
                    raise ValueError(
                        "Each chunk must contain 2–512 one-dimensional token IDs"
                    )
                if (
                    ids.is_floating_point()
                    or ids.is_complex()
                    or ids.dtype == torch.bool
                ):
                    raise ValueError("Chunk token IDs must be integers")
                if (ids < 0).any():
                    raise ValueError("Chunk token IDs must be nonnegative")
                chunks.append(ids.to(device=self.device, dtype=torch.long))

        acuity = self._batch_tensor(kwargs.get("acuity"), "acuity")
        if acuity.shape != (len(counts), self.acuity_dim):
            raise ValueError("acuity must contain one fixed-width vector per stay")
        if not torch.isfinite(acuity).all():
            raise ValueError("The acuity processor must impute non-finite values")
        count_tensor = torch.tensor(counts, device=self.device)
        encoded = self._encode_chunks(chunks)
        repeated = acuity.repeat_interleave(count_tensor, dim=0)
        chunk_logits = self.head(torch.cat((encoded, repeated), dim=1))
        chunk_probs = self.label_processor.activation(chunk_logits)
        stay_probs = torch.stack(
            [
                (self.c / (self.c + n)) * part.amax(dim=0)
                + (n / (self.c + n)) * part.mean(dim=0)
                for n, part in zip(counts, chunk_probs.split(counts), strict=True)
            ]
        )
        outputs = {
            "y_prob": stay_probs,
            "logit": torch.logit(stay_probs, eps=torch.finfo(stay_probs.dtype).eps),
        }
        if "label" in kwargs:
            labels = self._batch_tensor(kwargs["label"], "label").reshape(-1, 1)
            if len(labels) != len(counts) or not ((labels == 0) | (labels == 1)).all():
                raise ValueError("Provide one binary label per stay")
            chunk_labels = labels.repeat_interleave(count_tensor, dim=0)
            outputs["y_true"] = labels
            outputs["loss"] = self.label_processor.loss(chunk_logits, chunk_labels)
        return outputs

    def _batch_tensor(
        self, values: torch.Tensor | Sequence[Any] | None, name: str
    ) -> torch.Tensor:
        if values is None:
            raise ValueError(f"The batch is missing {name}")
        weight = self.head[0].weight
        if isinstance(values, torch.Tensor):
            return values.to(device=self.device, dtype=weight.dtype)
        if not values:
            raise ValueError(f"The batch {name} values must be nonempty")
        return torch.stack(
            [
                torch.as_tensor(value, device=self.device, dtype=weight.dtype)
                for value in values
            ]
        )

    def _encode_chunks(self, chunks: list[torch.Tensor]) -> torch.Tensor:
        features = []
        for start in range(0, len(chunks), self.encoder_batch_size):
            group = chunks[start : start + self.encoder_batch_size]
            ids = pad_sequence(group, batch_first=True, padding_value=self.pad_id)
            lengths = torch.tensor([len(chunk) for chunk in group], device=self.device)
            mask = torch.arange(ids.shape[1], device=self.device) < lengths[:, None]
            with torch.set_grad_enabled(
                torch.is_grad_enabled() and not self.freeze_encoder
            ):
                states = self.encoder(
                    input_ids=ids,
                    attention_mask=mask.long(),
                    output_hidden_states=True,
                    return_dict=True,
                ).hidden_states
                if states is None or len(states) < 4:
                    raise ValueError(
                        "The encoder must return at least four hidden layers"
                    )
                features.append(
                    torch.cat([layer[:, 0, :] for layer in states[-4:]], dim=1)
                )
        return torch.cat(features).to(dtype=self.head[0].weight.dtype)
