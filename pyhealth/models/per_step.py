"""Runs a per-sample model on per-step labels, one prefix per label."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

import torch

from ..datasets import SampleDataset
from ..processors import DenseSeriesProcessor, TimeseriesLabelProcessor
from .base_model import BaseModel


class PerStep(BaseModel):
    """Predicts per-step labels with a model that predicts once per sample.

    A per-step (``timeseries_*``) label has records at times ``t``; each needs
    a prediction from the inputs at or before ``t``. ``PerStep`` builds
    ``model`` as if each label record were a sample of its own: for a record
    at ``t`` it cuts every series on the label's timeline to its steps at or
    before ``t`` and runs ``model`` on that prefix. Fields off the timeline
    (e.g. a static vector) are given whole. So any model of the ``dense`` view
    predicts per step, and no prediction sees a later step, whatever the
    model does inside (e.g. attention over all steps, or reading time
    backwards as RETAIN does).

    The cost is one forward pass of ``model`` per label record. In training,
    ``max_labels_per_sample`` records of each sample are drawn at random per
    batch; in evaluation every record is predicted, ``chunk_size`` at a time.

    The series on the label's timeline must be
    :class:`~pyhealth.processors.DenseSeriesProcessor` fields with
    ``time=True``, which give each step's time. A label record before a
    sample's first step gets a single all-zero step (the training mean, with
    standardization, and no missing-value flags).

    Args:
        dataset: A dataset with one per-step label.
        model: The model class to run, e.g. :class:`~pyhealth.models.Transformer`.
        max_labels_per_sample: Label records drawn per sample in training;
            None uses all.
        chunk_size: Label records per forward pass of ``model`` in evaluation.
        **kwargs: Arguments of ``model``.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import PerStep, RNN
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "x": {"time": [0, 1, 2], "values": [[1.0], [2.0], [float(i)]]},
        ...         "y": {"time": [1, 2], "values": [0.0, float(i % 2)]},
        ...     }
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples,
        ...     input_schema={"x": ("dense_series", {"time": True})},
        ...     output_schema={"y": ("timeseries_binary", {"timeline": ["x"]})},
        ... )
        >>> model = PerStep(dataset, model=RNN, hidden_dim=8)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> model.eval()(**batch)["y_prob"].shape  # one per label record
        torch.Size([8, 1])
    """

    accepted_views = ("dense",)
    per_step_output = True

    def __init__(
        self,
        dataset: SampleDataset,
        model: type[BaseModel],
        max_labels_per_sample: int | None = 16,
        chunk_size: int = 1024,
        **kwargs: Any,
    ) -> None:
        super().__init__(dataset)
        if len(self.label_keys) != 1:
            raise ValueError("PerStep supports one label key.")
        self.label_key = self.label_keys[0]
        processor = dataset.output_processors[self.label_key]
        if not isinstance(processor, TimeseriesLabelProcessor):
            raise TypeError(
                f"PerStep is for per-step (timeseries_*) labels; "
                f"'{self.label_key}' is not one. Use {model.__name__} directly."
            )
        if getattr(model, "per_step_output", False):
            raise ValueError(
                f"{model.__name__} predicts per step itself; use it directly."
            )
        self.timeline = tuple(processor.timeline)
        for field in self.timeline:
            series = dataset.input_processors.get(field)
            if not (isinstance(series, DenseSeriesProcessor) and series.time):
                raise ValueError(
                    f"PerStep needs '{field}', on the label's timeline, to be a "
                    "dense_series field with time=True, so that each label can "
                    "be matched to the steps at or before it; e.g. the dense "
                    "view of the YAIB per-hour tasks."
                )
        if max_labels_per_sample is not None and max_labels_per_sample < 1:
            raise ValueError("max_labels_per_sample must be at least 1 or None.")
        self.max_labels_per_sample = max_labels_per_sample
        self.chunk_size = chunk_size
        self.model = model(_PerSampleView(dataset, self.label_key, self.timeline), **kwargs)

    def _records(
        self, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The label records to predict and the sample of each.

        In training, at most ``max_labels_per_sample`` per sample, drawn at
        random; otherwise all, in order.
        """
        counts = offsets.diff()
        sample = torch.repeat_interleave(
            torch.arange(len(counts), device=offsets.device), counts
        )
        index = torch.arange(len(sample), device=offsets.device)
        limit = self.max_labels_per_sample
        if not self.training or limit is None or not len(counts) or int(counts.max()) <= limit:
            return index, sample
        # A random rank within each sample; keep the first `limit` ranks.
        order = torch.argsort(sample * 2.0 + torch.rand(len(sample), device=sample.device))
        rank = torch.empty_like(order)
        rank[order] = index - offsets[:-1][sample[order]]
        keep = rank < limit
        return index[keep], sample[keep]

    def _prefix_batch(
        self,
        batch: dict[str, Any],
        sample: torch.Tensor,
        label_time: torch.Tensor,
        values: torch.Tensor,
    ) -> dict[str, Any]:
        """The inner model's batch: one prefix per label record."""
        inner: dict[str, Any] = {self.label_key: values}
        for key in self.feature_keys:
            feature = batch[key]
            if key not in self.timeline:
                inner[key] = _select(feature, sample)
                continue
            value, mask, time = (t.to(self.device) for t in feature)
            value, mask, time = value[sample], mask[sample].bool(), time[sample]
            seen = mask & (time <= label_time.unsqueeze(1))
            length = seen.sum(dim=1).clamp(min=1)
            width = int(length.max())
            steps = torch.arange(width, device=self.device).unsqueeze(0)
            keep = (steps < length.unsqueeze(1)).float()
            # A record before the first step gets one all-zero step.
            value = value[:, :width] * seen[:, :width].unsqueeze(-1).float()
            inner[key] = (value, keep)
        if "embed" in batch:
            inner["embed"] = batch["embed"]
        return inner

    def forward(self, **batch: Any) -> dict[str, torch.Tensor]:
        """Predicts every label record of a batch (a sample of them in training).

        Returns:
            ``loss``, ``y_prob``, ``y_true`` (the packed records predicted) and
            ``logit``, one row per record; also ``embed`` if ``model`` gives it.
        """
        values, label_time, offsets = (t.to(self.device) for t in batch[self.label_key])
        index, sample = self._records(offsets)
        counts = torch.bincount(sample, minlength=len(offsets) - 1)
        kept = torch.cat([offsets.new_zeros(1), counts.cumsum(0)])
        y_true = (values[index], label_time[index], kept)
        size = len(index) if self.training else self.chunk_size
        outputs = []
        for start in range(0, max(len(index), 1), max(size, 1)):
            part = slice(start, start + size)
            inner = self._prefix_batch(
                batch, sample[part], label_time[index[part]], values[index[part]]
            )
            outputs.append(self.model(**inner))
        lengths = [len(o["logit"]) for o in outputs]
        results = {
            "loss": sum(o["loss"] * n for o, n in zip(outputs, lengths))
            / max(sum(lengths), 1),
            "y_prob": torch.cat([o["y_prob"] for o in outputs]),
            "logit": torch.cat([o["logit"] for o in outputs]),
            "y_true": y_true,
        }
        if all("embed" in o for o in outputs):
            results["embed"] = torch.cat([o["embed"] for o in outputs])
        return results


def _select(feature: Any, sample: torch.Tensor) -> Any:
    """Rows ``sample`` of a batched feature (a tensor, a tuple or a list)."""
    if isinstance(feature, torch.Tensor):
        return feature[sample.to(feature.device)]
    if isinstance(feature, tuple):
        return tuple(_select(part, sample) for part in feature)
    if isinstance(feature, list):
        return [feature[i] for i in sample.tolist()]
    return feature


class _PerSampleView:
    """A dataset as ``PerStep``'s inner model sees it: one label per sample.

    The label processor is the per-step label's static counterpart, and the
    series on the label's timeline have no time output. Everything else is
    the dataset's own.
    """

    def __init__(
        self, dataset: SampleDataset, label_key: str, timeline: tuple[str, ...]
    ) -> None:
        self._dataset = dataset
        self._label_key = label_key
        self._timeline = timeline
        base = dataset.output_processors[label_key].base
        self.output_processors = {**dataset.output_processors, label_key: base}
        self.output_schema = {**dataset.output_schema, label_key: type(base)}
        self.input_processors = dict(dataset.input_processors)
        for field in timeline:
            untimed = copy.copy(dataset.input_processors[field])
            untimed.time = False
            self.input_processors[field] = untimed

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def _sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        sample = dict(sample)
        for field in self._timeline:
            sample[field] = tuple(sample[field][:2])
        values = sample[self._label_key][0]
        sample[self._label_key] = values[0] if len(values) else values.new_zeros(
            values.shape[1:]
        )
        return sample

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._sample(self._dataset[index])

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for sample in self._dataset:
            yield self._sample(sample)
