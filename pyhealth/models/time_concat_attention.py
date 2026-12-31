"""Time-concatenation attention baseline for irregular ICU event streams.

Independent implementation of the attention-only arm of Barbieri et al.,
"Benchmarking Deep Learning Architectures for Predicting Readmission to the
ICU and Describing Patients-at-Risk", Scientific Reports 10, 1111 (2020).
https://doi.org/10.1038/s41598-020-58053-z
Reference: https://github.com/sebbarb/time_aware_attention

Architecture port for BTY-73, not a replication of clinical performance.
ICUReadmissionMIMIC3 uses different cohort rules, static features and raw
chart tokens compared with the paper.
"""

from math import ceil, isfinite
from typing import Any

import torch
from torch import nn

from ..datasets import SampleDataset
from ..processors import StageNetProcessor, TensorProcessor
from .base_model import BaseModel


class TimeConcatAttentionLayer(nn.Module):
    """Pool code embeddings concatenated with elapsed time using attention.

    Masked slots have zero attention; an empty stream has a zero vector.

    Args:
        embedding_dim: Width of the code embedding.
        dropout: Dropout on the concatenated representation.

    Examples:
        >>> import torch
        >>> layer = TimeConcatAttentionLayer(4, dropout=0.0)
        >>> x = torch.ones(2, 3, 4)
        >>> t = torch.tensor([[5., 2., 0.], [3., 0., 0.]])
        >>> mask = torch.tensor([[True, True, True], [True, False, False]])
        >>> pooled, weights = layer(x, t, mask)
        >>> pooled.shape, weights.shape
        (torch.Size([2, 5]), torch.Size([2, 3]))
    """

    def __init__(self, embedding_dim: int, dropout: float = 0.5):
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self.output_size = embedding_dim + 1
        self.dropout = nn.Dropout(dropout)
        self.hidden = nn.Linear(self.output_size, self.output_size)
        self.context = nn.Parameter(torch.randn(self.output_size))

    def forward(
        self, embeddings: torch.Tensor, times: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return weighted event vectors and normalized event weights."""
        if (
            embeddings.ndim != 3
            or embeddings.shape[-1] != self.output_size - 1
            or times.shape != embeddings.shape[:2]
            or mask.shape != times.shape
        ):
            raise ValueError("Expected embeddings [B,T,D], times and mask [B,T]")
        mask = mask.to(device=embeddings.device, dtype=torch.bool)
        times = times.to(device=embeddings.device, dtype=embeddings.dtype)
        if (mask & (~torch.isfinite(times) | (times < 0))).any():
            raise ValueError("Valid event times must be finite and nonnegative")
        if not torch.isfinite(embeddings[mask]).all():
            raise ValueError("Valid event embeddings must be finite")
        if times.shape[1] == 0:
            return embeddings.new_zeros((times.shape[0], self.output_size)), times

        # Mask before projection so NaN padding cannot poison gradients.
        features = torch.cat((embeddings, times.unsqueeze(-1)), dim=-1)
        features = torch.where(mask.unsqueeze(-1), features, 0.0)
        features = self.dropout(features)
        scores = torch.tanh(self.hidden(features)) @ self.context
        scores = scores.masked_fill(~mask, -torch.inf)
        has_events = mask.any(dim=1, keepdim=True)
        # Softmax of an all -inf row is undefined.
        scores = torch.where(has_events, scores, 0.0)
        weights = torch.softmax(scores, dim=1).masked_fill(~mask, 0.0)
        pooled = (features * weights.unsqueeze(-1)).sum(dim=1)
        return pooled, weights


class TimeConcatAttention(BaseModel):
    """Two-stream time-aware attention with static-feature fusion.

    Designed for ICUReadmissionMIMIC3: flat StageNet code/time pairs dp
    and cp and a fixed-width static tensor stat. Time offsets are days
    (dp) and hours (cp) before ICU discharge, not inter-event gaps. Inputs
    must already be restricted to the prediction cutoff. Each stream has
    separate embeddings, attention and scalar projection, followed by a
    joint linear binary classification head.

    Args:
        dataset: Processed ICUReadmissionMIMIC3 sample dataset.
        embedding_dim: Optional common width. Default is twice the ceiling
            of each stream's vocabulary size to the 1/4 power.
        dropout: Dropout probability, default 0.5.
        time_scales: Positive dp and cp scales; fit these on training data only.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> samples = [
        ...     {"patient_id": "a", "visit_id": "1", "stat": [50., 1.],
        ...      "dp": ([2.], ["DIAG_1"]), "cp": ([3.], ["MED_1"]),
        ...      "readmission": 1},
        ...     {"patient_id": "b", "visit_id": "2", "stat": [61., 0.],
        ...      "dp": ([0.], []), "cp": ([0.], []), "readmission": 0},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"dp": "stagenet", "cp": "stagenet", "stat": "tensor"},
        ...     output_schema={"readmission": "binary"},
        ... )  # doctest: +SKIP
        >>> model = TimeConcatAttention(dataset, dropout=0.0)  # doctest: +SKIP
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))  # doctest: +SKIP
        >>> model(**batch)["logit"].shape  # doctest: +SKIP
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int | None = None,
        dropout: float = 0.5,
        time_scales: tuple[float, float] = (1.0, 1.0),
    ):
        super().__init__(dataset)
        if set(self.feature_keys) != {"dp", "cp", "stat"}:
            raise ValueError("Expected ICUReadmissionMIMIC3 dp, cp and stat features")
        if len(self.label_keys) != 1 or self.mode != "binary":
            raise ValueError("TimeConcatAttention requires a binary output")
        if embedding_dim is not None and embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if len(time_scales) != 2 or any(
            not isfinite(scale) or scale <= 0 for scale in time_scales
        ):
            raise ValueError("time_scales must contain two finite positive numbers")
        scales = torch.tensor(time_scales, dtype=torch.float32)
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("time_scales must be representable as positive float32")
        self.register_buffer("time_scales", scales)
        self.label_key = self.label_keys[0]
        static = dataset.input_processors["stat"]
        if not isinstance(static, TensorProcessor):
            raise TypeError("stat must use TensorProcessor")
        width = static.size()
        if width is None or width <= 0:
            raise ValueError("stat must have a fitted, positive feature width")
        self.static_width = width
        self.embeddings = nn.ModuleDict()
        self.attention = nn.ModuleDict()
        self.projections = nn.ModuleDict()
        for key in ("dp", "cp"):
            processor = dataset.input_processors[key]
            if not isinstance(processor, StageNetProcessor):
                raise TypeError(f"{key} must use StageNetProcessor")
            vocab_size = processor.size()
            dim = embedding_dim or 2 * ceil(vocab_size**0.25)
            self.embeddings[key] = nn.Embedding(vocab_size, dim, padding_idx=0)
            self.attention[key] = TimeConcatAttentionLayer(dim, dropout)
            self.projections[key] = nn.Linear(dim + 1, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(width + 2, self.label_processor.output_size())

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Compute logits, probabilities and optional supervised loss."""
        stat = kwargs["stat"].to(self.device, dtype=self.classifier.weight.dtype)
        if stat.ndim != 2 or stat.shape[1] != self.static_width:
            raise ValueError("stat must have shape [batch, static_width]")
        if not torch.isfinite(stat).all():
            raise ValueError("Static features must be finite")
        scores, weights = [], {}
        for i, key in enumerate(("dp", "cp")):
            times, codes = kwargs[key]
            codes = codes.to(self.device)
            if codes.ndim != 2 or codes.shape[0] != stat.shape[0]:
                raise ValueError("Expected flat, batched StageNet code sequences")
            if codes.dtype not in (torch.int32, torch.int64):
                raise ValueError("StageNet codes must be integer indices")
            pooled, weights[key] = self.attention[key](
                self.embeddings[key](codes),
                times.to(self.device) / self.time_scales[i],
                codes != 0,
            )
            scores.append(self.projections[key](self.dropout(pooled)))
        fused = torch.cat([stat, *scores], dim=-1)
        logits = self.classifier(self.dropout(fused))
        results = {"logit": logits, "y_prob": self.label_processor.activation(logits)}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = fused
        if kwargs.get("return_attention", False):
            results["dp_attention"] = weights["dp"]
            results["cp_attention"] = weights["cp"]
        return results
