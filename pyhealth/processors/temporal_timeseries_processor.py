"""TemporalTimeseriesProcessor — a TemporalFeatureProcessor that wraps the
existing TimeseriesProcessor but **preserves** timestamps in the output dict
instead of discarding them after resampling.

Why: The original TimeseriesProcessor returns a plain ``Tensor (S, F)`` with
no timestamps — the temporal information is silently consumed during uniform
resampling.  This wrapper exposes those resampled timestamps so that
``UnifiedMultimodalEmbeddingModel`` can sort and align events across modalities
on a shared timeline.
"""
from datetime import datetime, timedelta
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch

from . import register_processor
from .base_processor import ModalityType, TemporalFeatureProcessor
from .utils import sample_on_grid


@register_processor("temporal_timeseries")
class TemporalTimeseriesProcessor(TemporalFeatureProcessor):
    """Temporal-aware wrapper around the classic TimeseriesProcessor.

    Identical processing to ``TimeseriesProcessor`` (uniform resampling +
    forward-fill imputation), but returns a **dict** ``{"value": Tensor,
    "time": Tensor}`` instead of a bare tensor, making it compatible with
    ``UnifiedMultimodalEmbeddingModel``.

    Input tuple format:
        ``(timestamps: list[datetime], values: np.ndarray[T, F])``;
        timestamps may be supplied in any order.

    Output dict:
        ``{"value": FloatTensor (S, F), "time": FloatTensor (S,)}``
        — ``S`` is determined by ``sampling_rate`` and the observation window.
        — ``time`` contains hours elapsed from the first observation.

    Args:
        sampling_rate: Uniform re-sampling interval.  Defaults to 1 hour.
        impute_strategy: Currently only ``"forward_fill"`` is supported.

    Examples:
        >>> from datetime import datetime, timedelta
        >>> import numpy as np
        >>> from pyhealth.processors import TemporalTimeseriesProcessor
        >>> proc = TemporalTimeseriesProcessor(sampling_rate=timedelta(hours=2))
        >>> ts = [datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 4), datetime(2023, 1, 1, 8)]
        >>> val = np.array([[120.0, 80.0], [115.0, 78.0], [118.0, 82.0]])
        >>> out = proc.process_temporal((ts, val))
        >>> tuple(out["value"].shape)  # 5 two-hour steps over 8 hours
        (5, 2)
        >>> out["time"].tolist()
        [0.0, 2.0, 4.0, 6.0, 8.0]
    """

    def __init__(
        self,
        sampling_rate: timedelta = timedelta(hours=1),
        impute_strategy: str = "forward_fill",
    ):
        self.sampling_rate = sampling_rate
        self.impute_strategy = impute_strategy
        self.n_features: int | None = None

    # ── FeatureProcessor interface ─────────────────────────────────────────

    def fit(self, samples: Iterable[dict[str, Any]], field: str) -> None:
        """Infer feature dimension from the first valid sample."""
        for sample in samples:
            if field in sample and sample[field] is not None:
                _, values = sample[field]
                arr = np.asarray(values)
                if arr.ndim == 2:
                    self.n_features = arr.shape[1]
                elif arr.ndim == 1:
                    self.n_features = 1
                break

    def _sample(
        self, timestamps: list[datetime], values: np.ndarray
    ) -> np.ndarray:
        """Resample readings chronologically without separating times and values.

        Python's sort is stable, so readings with equal timestamps keep their
        original order and retain the existing last-observed-value behaviour.
        """
        values = np.asarray(values)
        if values.ndim not in (1, 2):
            raise ValueError(
                "values must have shape (T,) or (T, F); "
                f"got an array with shape {values.shape}."
            )
        if values.shape[0] != len(timestamps):
            raise ValueError(
                "Expected one value row per timestamp, got "
                f"{len(timestamps)} timestamps and {values.shape[0]} value rows."
            )

        order = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
        if order != list(range(len(timestamps))):
            timestamps = [timestamps[i] for i in order]
            values = values[order]
        return sample_on_grid(timestamps, values, self.sampling_rate)

    def process(self, value: tuple[list[datetime], np.ndarray]) -> dict:
        """Process and return a dict compatible with TemporalFeatureProcessor.

        Args:
            value: ``(timestamps, values)`` where timestamps is a list of
                ``datetime`` objects and values is a ``np.ndarray`` of shape
                ``(T, F)`` or ``(T,)``.

        Returns:
            ``{"value": FloatTensor (S, F), "time": FloatTensor (S,)}``
        """
        timestamps, values = value

        if len(timestamps) == 0:
            raise ValueError("Timestamps list is empty.")

        sampled_values = self._sample(timestamps, values)
        total_steps, num_features = sampled_values.shape

        # Forward-fill imputation
        for f in range(num_features):
            last = 0.0
            for i in range(total_steps):
                if not np.isnan(sampled_values[i, f]):
                    last = sampled_values[i, f]
                else:
                    sampled_values[i, f] = last

        # Build time tensor (hours from first observation)
        hours_per_step = self.sampling_rate.total_seconds() / 3600.0
        time_hours = np.array(
            [i * hours_per_step for i in range(total_steps)], dtype=np.float32
        )

        return {
            "value": torch.tensor(sampled_values, dtype=torch.float32),
            "time":  torch.tensor(time_hours, dtype=torch.float32),
        }

    # process_temporal delegates to process (already returns dict)
    def process_temporal(self, value) -> dict:
        return self.process(value)

    def is_token(self) -> bool:
        return False

    def schema(self) -> tuple[str, ...]:
        return ("value", "time")

    def dim(self) -> tuple[int, ...]:
        return (2, 1)

    def spatial(self) -> tuple[bool, ...]:
        return (True, False)

    # ── TemporalFeatureProcessor interface ────────────────────────────────

    def modality(self) -> ModalityType:
        """Continuous vitals / lab timeseries → NUMERIC modality."""
        return ModalityType.NUMERIC

    def value_dim(self) -> int:
        """Number of features per time-step (used with nn.Linear).
        Must be called after fit()."""
        return self.n_features if self.n_features is not None else 1

    def size(self) -> int | None:
        """Alias for value_dim() — mirrors TimeseriesProcessor API."""
        return self.n_features

    def __repr__(self) -> str:
        return (
            f"TemporalTimeseriesProcessor("
            f"sampling_rate={self.sampling_rate}, "
            f"n_features={self.n_features})"
        )
