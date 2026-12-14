"""Dense tensors from numeric records, for the ``"dense"`` and ``"tabular"`` task views.

A task with a numeric time series emits it as records with ``NaN`` for a
value that was not measured::

    {"time": [0, 1, 2], "values": [[7.4, nan], [nan, nan], [7.3, 90.0]]}

and a static record as ``{"values": [[63.0, 1.0, nan, 80.0]]}``. Most
sequence models read plain padded tensors with a mask instead of the record
structures of :class:`~pyhealth.processors.JaggedFeatureProcessor`. The
processors here give them that layout. The imputation and scaling are done
by a ``JaggedFeatureProcessor`` inside, so the values are exactly those of
the ``"jagged"`` view: forward fill (series only), the training mean, then
zero for a feature never seen in training; standardization; and optional
missing-value indicators. :class:`TabularSeriesProcessor` summarizes those
same values over time into one fixed-width vector, for models that need
fixed columns (gradient-boosted trees, random forests).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from . import register_processor
from .base_processor import LegacyFeatureProcessor
from .jagged_processor import JaggedFeatureProcessor


class _DenseNumeric(LegacyFeatureProcessor):
    """Builds and fits the inner jagged processor of one numeric level."""

    stores_tensor = True
    learns_statistics = True  # the imputation means, at least
    #: The jagged ``ordering`` of the level: ``"series"`` or ``"single"``.
    ordering: str

    def __init__(
        self,
        forward_fill: bool = False,
        normalize: bool = True,
        missing_indicator: bool = True,
    ) -> None:
        self.forward_fill = forward_fill
        self.normalize = normalize
        self.missing_indicator = missing_indicator
        self.jagged: JaggedFeatureProcessor | None = None
        self.n_features: int | None = None

    def fit(self, samples: Iterable[dict[str, Any]], field: str) -> None:
        """Fits the imputation and scaling, on the training part with a split.

        Args:
            samples: Sample dictionaries; with a split, the training part.
            field: Key of the field in each sample.
        """
        for sample in samples:
            values = np.asarray(sample[field]["values"], dtype=np.float64)
            if values.size:
                self.n_features = values.shape[-1]
                break
        if self.n_features is None:
            raise ValueError(f"No values found for field '{field}'.")
        impute = [{"method": "mean", "by_dims": ()}, {"method": "zero"}]
        if self.forward_fill:
            impute.insert(0, {"method": "forward_fill"})
        level: dict[str, Any] = {
            "ordering": self.ordering,
            "values": [self.n_features],
            "impute": impute,
            "missing_indicator": self.missing_indicator,
        }
        if self.normalize:
            level["normalize"] = {"method": "zscore"}
        self.jagged = JaggedFeatureProcessor(levels=[level])
        self.jagged.fit(samples, field)

    def _parts(self, value: Any) -> dict[str, torch.Tensor]:
        """The inner jagged processor's output, by role."""
        roles = (role for _, role in self.jagged.schema())
        return dict(zip(roles, self.jagged.process(value)))

    def _tensor(
        self, value: Any, parts: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """The ``[N, F']`` values, with the missing indicators appended."""
        parts = self._parts(value) if parts is None else parts
        values = parts["values"].float()
        if self.missing_indicator:
            values = torch.cat([values, parts["mask"].float()], dim=-1)
        return values

    def size(self) -> int | None:
        """Width of the value tensor's last dimension, or None before fitting."""
        if self.n_features is None:
            return None
        return self.n_features * (2 if self.missing_indicator else 1)

    def is_token(self) -> bool:
        """Values are continuous."""
        return False

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(forward_fill={self.forward_fill}, "
            f"normalize={self.normalize}, "
            f"missing_indicator={self.missing_indicator})"
        )


@register_processor("dense_series")
class DenseSeriesProcessor(_DenseNumeric):
    """A numeric time series as a ``[T, F]`` tensor with a ``[T]`` step mask.

    The output is the tuple ``(value, mask)``. ``mask`` is 1 for every step
    of the series; batches pad it with 0, so a model can tell a padded step
    from a real step whose standardized values happen to be 0.

    Args:
        forward_fill: Carry each feature's last measurement forward before
            filling the rest with the training mean.
        normalize: Standardize each feature with the training mean and
            standard deviation.
        missing_indicator: Append one "was not measured" flag per feature,
            doubling the width.
        time: Also output each step's time, ``(value, mask, time [T])``, so
            per-step labels can be matched to the steps at or before them
            (see :class:`~pyhealth.models.PerStep`).

    Examples:
        >>> from pyhealth.processors import DenseSeriesProcessor
        >>> nan = float("nan")
        >>> samples = [{"x": {"time": [0, 1, 2], "values": [[1.0], [nan], [3.0]]}}]
        >>> processor = DenseSeriesProcessor(normalize=False)
        >>> processor.fit(samples, "x")
        >>> value, mask = processor.process(samples[0]["x"])
        >>> value
        tensor([[1., 0.],
                [1., 1.],
                [3., 0.]])
        >>> mask
        tensor([1., 1., 1.])
        >>> timed = DenseSeriesProcessor(normalize=False, time=True)
        >>> timed.fit(samples, "x")
        >>> timed.process(samples[0]["x"])[2]
        tensor([0., 1., 2.])
    """

    ordering = "series"

    def __init__(
        self,
        forward_fill: bool = True,
        normalize: bool = True,
        missing_indicator: bool = True,
        time: bool = False,
    ) -> None:
        super().__init__(forward_fill, normalize, missing_indicator)
        self.time = time

    def process(self, value: Any) -> tuple[torch.Tensor, ...]:
        """Returns ``(value [T, F'], mask [T])``, and ``time [T]`` with ``time``."""
        parts = self._parts(value)
        tensor = self._tensor(value, parts)
        mask = torch.ones(tensor.shape[0], dtype=torch.float32)
        if not self.time:
            return tensor, mask
        return tensor, mask, parts["time"].float()

    def collate(self, values: list[tuple[torch.Tensor, ...]]) -> tuple[torch.Tensor, ...]:
        """Pads each part of a batch of series to its longest, with zeros.

        Padded steps have mask 0 (and time 0).
        """
        return tuple(
            pad_sequence([value[i] for value in values], batch_first=True)
            for i in range(len(values[0]))
        )

    def schema(self) -> tuple[str, ...]:
        return ("value", "mask", "time") if self.time else ("value", "mask")

    def dim(self) -> tuple[int, ...]:
        return (2, 1, 1) if self.time else (2, 1)

    def spatial(self) -> tuple[bool, ...]:
        # (time, feature): time is spatial, features are not.
        return (True, False)

    def __repr__(self) -> str:
        return f"{super().__repr__()[:-1]}, time={self.time})"


@register_processor("dense_static")
class DenseStaticProcessor(_DenseNumeric):
    """A single numeric record as an ``[F]`` tensor.

    Args:
        normalize: Standardize each feature with the training mean and
            standard deviation.
        missing_indicator: Append one "was not measured" flag per feature.

    Examples:
        >>> from pyhealth.processors import DenseStaticProcessor
        >>> nan = float("nan")
        >>> samples = [{"s": {"values": [[60.0, nan]]}}, {"s": {"values": [[70.0, 2.0]]}}]
        >>> processor = DenseStaticProcessor(normalize=False)
        >>> processor.fit(samples, "s")
        >>> processor.process(samples[0]["s"])
        tensor([60.,  2.,  0.,  1.])
    """

    ordering = "single"

    def __init__(self, normalize: bool = True, missing_indicator: bool = True) -> None:
        super().__init__(False, normalize, missing_indicator)

    def process(self, value: Any) -> torch.Tensor:
        """Returns the ``[F']`` tensor of one record."""
        return self._tensor(value)[0]

    def schema(self) -> tuple[str, ...]:
        return ("value",)

    def dim(self) -> tuple[int, ...]:
        return (1,)

    def spatial(self) -> tuple[bool, ...]:
        return (False,)


_SUMMARIES = ("last", "mean", "min", "max", "measured")


@register_processor("tabular_series")
class TabularSeriesProcessor(_DenseNumeric):
    """A numeric time series summarized into one fixed-width ``[S * F]`` vector.

    The series is first imputed and scaled exactly as
    :class:`DenseSeriesProcessor` does (forward fill, the training mean, then
    zero; standardization). Each feature is then summarized over the time
    steps, one block of ``F`` columns per summary, in the order given:

    - ``"last"``: the value at the last step (the prediction time).
    - ``"mean"``, ``"min"``, ``"max"``: over all steps.
    - ``"measured"``: the fraction of steps at which the feature was
      measured rather than imputed.

    These are the historical features YAIB generates for its tabular
    baselines (minimum, maximum, mean and count of measurements), plus the
    last value.

    Args:
        summaries: The summaries to compute, a subset of ``"last"``,
            ``"mean"``, ``"min"``, ``"max"`` and ``"measured"``.
        forward_fill: Carry each feature's last measurement forward before
            filling the rest with the training mean.
        normalize: Standardize each feature with the training mean and
            standard deviation.

    Examples:
        >>> from pyhealth.processors import TabularSeriesProcessor
        >>> nan = float("nan")
        >>> samples = [{"x": {"time": [0, 1, 2], "values": [[1.0], [nan], [4.0]]}}]
        >>> processor = TabularSeriesProcessor(normalize=False)
        >>> processor.fit(samples, "x")
        >>> processor.process(samples[0]["x"])
        tensor([4.0000, 2.0000, 1.0000, 4.0000, 0.6667])
    """

    ordering = "series"

    def __init__(
        self,
        summaries: Iterable[str] = _SUMMARIES,
        forward_fill: bool = True,
        normalize: bool = True,
    ) -> None:
        self.summaries = tuple(summaries)
        unknown = sorted(set(self.summaries) - set(_SUMMARIES))
        if unknown or not self.summaries:
            raise ValueError(
                f"summaries must be a non-empty subset of {list(_SUMMARIES)}, "
                f"got {list(self.summaries)}."
            )
        # The missing-value flags are needed for "measured" only.
        super().__init__(forward_fill, normalize, "measured" in self.summaries)

    def process(self, value: Any) -> torch.Tensor:
        """Returns the ``[S * F]`` summary vector of one series."""
        series = self._tensor(value)  # [T, F] values, then [T, F] flags if kept
        if series.shape[0] == 0:
            raise ValueError(
                "TabularSeriesProcessor needs at least one time step to "
                "summarize; leave a sample with an empty series out of the task."
            )
        f = self.n_features
        values = series[:, :f]
        blocks = []
        for name in self.summaries:
            if name == "last":
                blocks.append(values[-1])
            elif name == "mean":
                blocks.append(values.mean(dim=0))
            elif name == "min":
                blocks.append(values.min(dim=0).values)
            elif name == "max":
                blocks.append(values.max(dim=0).values)
            else:  # "measured": the flags mark a value that was not measured
                blocks.append(1.0 - series[:, f:].mean(dim=0))
        return torch.cat(blocks)

    def size(self) -> int | None:
        """Width of the summary vector, or None before fitting."""
        if self.n_features is None:
            return None
        return self.n_features * len(self.summaries)

    def schema(self) -> tuple[str, ...]:
        return ("value",)

    def dim(self) -> tuple[int, ...]:
        return (1,)

    def spatial(self) -> tuple[bool, ...]:
        return (False,)

    def __repr__(self) -> str:
        return (
            f"TabularSeriesProcessor(summaries={list(self.summaries)}, "
            f"forward_fill={self.forward_fill}, normalize={self.normalize})"
        )
