"""Trivial baseline models for RQ4 benchmark trustworthiness evaluation (BTY-97).

Implements minimal non-clinical and demographics-only baselines as standard
:class:`~pyhealth.models.BaseModel` subclasses so they run inside
:class:`~pyhealth.benchmarks.ModelBenchmark` under the exact same splits,
seeds, optimizer, and evaluation protocol as learned models:

- :class:`SequenceLengthBaseline`: predicts solely from (causal) sequence
  length, generalizing the length-only baseline in
  ``examples/joint_seq_image_physionet2019_sepsis.py``.
- :class:`CountBaseline`: predicts solely from the (causal) number of visits,
  codes, or observed measurements.
- :class:`TimeSinceAdmissionBaseline`: predicts solely from elapsed time since
  admission (the label timestamp for per-step tasks, or latest observed
  timestamp for sample-level tasks).
- :class:`DemographicsBaseline`: demographics-only logistic/linear regression
  over static patient attributes (e.g. YAIB's ``static`` field or explicit
  demographic feature keys).

All per-step (``timeseries_*``) baselines are strictly causal: each prediction
at timestamp ``t`` uses only records with timestamp ``<= t``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

import torch
from torch import nn

from ..datasets import SampleDataset, get_dataloader
from ..models import BaseModel
from ..processors import (
    BridgeDataset,
    JaggedFeatureProcessor,
    TimeseriesLabelProcessor,
    transform_batch,
)


def _groups(offsets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Group index and within-group position for CSR ``offsets`` ``[G + 1]``."""
    counts = offsets.diff()
    if len(counts) == 0 or int(counts.sum().item()) == 0:
        empty = torch.empty(0, dtype=torch.long, device=offsets.device)
        return empty, empty
    group = torch.repeat_interleave(
        torch.arange(len(counts), device=offsets.device), counts
    )
    position = torch.arange(len(group), device=offsets.device) - offsets[group]
    return group, position


def _causal_record_counts(
    offsets: torch.Tensor,
    time: torch.Tensor,
    label_time: torch.Tensor,
    label_sample: torch.Tensor,
) -> torch.Tensor:
    """Number of records with ``time <= label_time`` per label step ``[ΣN]``."""
    counts = offsets.diff()
    n_samples = len(counts)
    width = int(counts.max().item()) if n_samples else 0
    if width == 0 or len(label_time) == 0:
        return torch.zeros(len(label_time), dtype=torch.float32, device=offsets.device)
    padded = time.new_full((n_samples, width), float("inf"), dtype=torch.float64)
    group, position = _groups(offsets)
    padded[group, position] = time.to(torch.float64)
    seen = torch.searchsorted(
        padded[label_sample],
        label_time.to(torch.float64).unsqueeze(1),
        right=True,
    )[:, 0]
    return seen.to(torch.float32)


def _causal_prefix_sum(
    offsets: torch.Tensor,
    time: torch.Tensor,
    weights: torch.Tensor,
    label_time: torch.Tensor,
    label_sample: torch.Tensor,
) -> torch.Tensor:
    """Cumulative sum of per-record ``weights`` with ``time <= label_time``."""
    seen = _causal_record_counts(offsets, time, label_time, label_sample).long()
    if len(label_time) == 0:
        return torch.zeros(0, dtype=torch.float32, device=offsets.device)
    if len(weights) == 0:
        return torch.zeros(len(label_time), dtype=torch.float32, device=offsets.device)
    prefix = torch.zeros(len(weights) + 1, dtype=torch.float32, device=offsets.device)
    prefix[1:] = torch.cumsum(weights.to(torch.float32), dim=0)
    starts = offsets[:-1][label_sample]
    ends = starts + seen
    return prefix[ends] - prefix[starts]


def _pick_default_sequence_field(
    dataset: SampleDataset,
    explicit: str | None = None,
) -> str:
    """Selects the primary sequential/dynamic field for length or count features."""
    if explicit is not None:
        if explicit not in dataset.input_processors:
            raise ValueError(
                f"Requested feature_key {explicit!r} not in dataset input_schema "
                f"({list(dataset.input_processors)})."
            )
        return explicit

    for preferred in ("dynamic", "x", "conditions", "events"):
        if preferred in dataset.input_processors:
            return preferred

    for key, proc in dataset.input_processors.items():
        if isinstance(proc, JaggedFeatureProcessor):
            top = proc.ordering()[proc.depth]
            if top != "single":
                return key
    if not dataset.input_processors:
        raise ValueError("Dataset has no input features.")
    return next(iter(dataset.input_processors))


class _TrivialLinearBaseline(BaseModel):
    """Base class for single-layer trivial baselines compatible with ModelBenchmark.

    Fits optional feature standardization strictly on ``dataset`` (the training
    split passed by :class:`~pyhealth.benchmarks.ModelBenchmark`) so there is no
    validation or test leakage.
    """

    def __init__(
        self,
        dataset: SampleDataset,
        *,
        standardize: bool = True,
        log1p: bool = False,
        scaler_batch_size: int = 256,
    ) -> None:
        raw_dataset = dataset
        super().__init__(BridgeDataset(dataset))
        if len(self.label_keys) != 1:
            raise ValueError(
                f"{type(self).__name__} supports exactly one label key, "
                f"got {self.label_keys}."
            )
        self.label_key = self.label_keys[0]
        self.per_step = isinstance(self.label_processor, TimeseriesLabelProcessor)
        self._raw_dataset = raw_dataset
        self.standardize = bool(standardize)
        self.log1p = bool(log1p)
        self._scaler_batch_size = int(scaler_batch_size)

        self.feature_dim = self._infer_feature_dim()
        self.register_buffer("feature_mean", torch.zeros(self.feature_dim))
        self.register_buffer("feature_std", torch.ones(self.feature_dim))
        self.fc = nn.Linear(self.feature_dim, self.label_processor.output_size())

        if self.standardize and len(raw_dataset) > 0:
            self._fit_scaler(raw_dataset)

    def _infer_feature_dim(self) -> int:
        return 1

    def _unpack_label(
        self, batch: Mapping[str, Any]
    ) -> tuple[Any | None, torch.Tensor | None, torch.Tensor | None]:
        """Returns ``(y_true, label_time, label_sample)`` on ``self.device``."""
        if self.label_key not in batch:
            return None, None, None
        raw_label = batch[self.label_key]
        if self.per_step:
            label = tuple(t.to(self.device) for t in raw_label)
            label_time = label[1]
            label_sample, _ = _groups(label[2])
            return label, label_time, label_sample
        return raw_label.to(self.device), None, None

    def _extract_features(
        self,
        raw_batch: Mapping[str, Any],
        bridged_batch: Mapping[str, Any],
        label_time: torch.Tensor | None,
        label_sample: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _transform_features(self, feats: torch.Tensor) -> torch.Tensor:
        feats = feats.to(device=self.device, dtype=torch.float32)
        if feats.dim() == 1:
            feats = feats.unsqueeze(-1)
        if self.log1p:
            feats = torch.sign(feats) * torch.log1p(torch.abs(feats))
        return feats

    @torch.no_grad()
    def _fit_scaler(self, dataset: SampleDataset) -> None:
        loader = get_dataloader(
            dataset, batch_size=max(1, min(self._scaler_batch_size, len(dataset))), shuffle=False
        )
        chunks: list[torch.Tensor] = []
        for batch in loader:
            bridged = transform_batch(self.dataset.input_processors, dict(batch))
            _, label_time, label_sample = self._unpack_label(batch)
            feats = self._extract_features(batch, bridged, label_time, label_sample)
            feats = self._transform_features(feats)
            if len(feats) > 0:
                chunks.append(feats.detach().cpu())
        if not chunks:
            return
        all_feats = torch.cat(chunks, dim=0)
        mean = all_feats.mean(dim=0)
        std = all_feats.std(dim=0, unbiased=False)
        std = torch.where(std > 1e-8, std, torch.ones_like(std))
        self.feature_mean.copy_(mean.to(self.feature_mean.device))
        self.feature_std.copy_(std.to(self.feature_std.device))

    def forward(self, **batch: Any) -> dict[str, torch.Tensor]:
        """Forward pass compatible with :class:`~pyhealth.trainer.Trainer`."""
        bridged = transform_batch(self.dataset.input_processors, dict(batch))
        y_true, label_time, label_sample = self._unpack_label(batch)
        feats = self._extract_features(batch, bridged, label_time, label_sample)
        feats = self._transform_features(feats)
        if self.standardize:
            feats = (feats - self.feature_mean) / self.feature_std
        logits = self.fc(feats)
        results: dict[str, torch.Tensor] = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
        }
        if y_true is not None:
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if batch.get("embed", False):
            results["embed"] = feats
        return results


class SequenceLengthBaseline(_TrivialLinearBaseline):
    """Predicts solely from sequence length (causal for per-step tasks).

    Generalizes the length-only baseline from
    ``examples/joint_seq_image_physionet2019_sepsis.py`` to any
    :class:`~pyhealth.benchmarks.ModelBenchmark` task.

    Args:
        dataset: Training :class:`~pyhealth.datasets.SampleDataset`.
        feature_key: Input field whose sequence length is measured. If ``None``,
            automatically selects ``"dynamic"``, ``"x"``, ``"conditions"``,
            ``"events"``, or the first non-static jagged field.
        length_key: Optional precomputed length metadata key (default
            ``"seq_length"``) used directly for sample-level tasks when present
            in the batch.
        standardize: Standardize the length feature using training-split mean
            and std (default ``True``).
        log1p: Apply signed ``log1p`` transform before standardization.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.benchmarks.trivial_baselines import SequenceLengthBaseline
        >>> ds = create_sample_dataset(
        ...     samples=[
        ...         {"patient_id": "p0", "conditions": ["a", "b"], "label": 1},
        ...         {"patient_id": "p1", "conditions": ["a"], "label": 0},
        ...     ],
        ...     input_schema={"conditions": "sequence"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = SequenceLengthBaseline(dataset=ds)
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> tuple(model(**batch)["logit"].shape)
        (2, 1)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str | None = None,
        length_key: str | None = "seq_length",
        standardize: bool = True,
        log1p: bool = False,
    ) -> None:
        self.target_feature_key = _pick_default_sequence_field(
            BridgeDataset(dataset), feature_key
        )
        self.length_key = length_key
        super().__init__(dataset, standardize=standardize, log1p=log1p)

    def _extract_features(
        self,
        raw_batch: Mapping[str, Any],
        bridged_batch: Mapping[str, Any],
        label_time: torch.Tensor | None,
        label_sample: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.per_step and self.length_key and self.length_key in raw_batch:
            raw_len = raw_batch[self.length_key]
            if isinstance(raw_len, torch.Tensor):
                return raw_len.to(device=self.device, dtype=torch.float32).reshape(-1, 1)
            return torch.as_tensor(
                raw_len, dtype=torch.float32, device=self.device
            ).reshape(-1, 1)

        proc = self.dataset.input_processors[self.target_feature_key]
        if isinstance(proc, JaggedFeatureProcessor):
            fields = dict(zip(proc.batch_schema(), bridged_batch[self.target_feature_key]))
            offsets = fields[(proc.depth, "offsets")].to(self.device)
            time = fields.get((proc.depth, "time"))
            if self.per_step:
                if label_time is None or label_sample is None:
                    raise ValueError(
                        "Per-step SequenceLengthBaseline requires packed label records."
                    )
                if time is not None:
                    return _causal_record_counts(
                        offsets, time.to(self.device), label_time, label_sample
                    ).unsqueeze(-1)
                return offsets.diff().to(torch.float32)[label_sample].unsqueeze(-1)
            return offsets.diff().to(torch.float32).unsqueeze(-1)

        raw_val = raw_batch[self.target_feature_key]
        if not isinstance(raw_val, torch.Tensor):
            raise TypeError(
                f"Unsupported tensor type for {self.target_feature_key!r}: "
                f"{type(raw_val).__name__}."
            )
        tensor = raw_val.to(self.device)
        if tensor.dim() >= 3:
            valid = tensor.ne(0).any(dim=tuple(range(2, tensor.dim())))
            lengths = valid.sum(dim=1).to(torch.float32)
        elif tensor.dim() == 2:
            lengths = tensor.ne(0).sum(dim=1).to(torch.float32)
        else:
            lengths = torch.ones(tensor.shape[0], dtype=torch.float32, device=self.device)
        if self.per_step and label_sample is not None:
            lengths = lengths[label_sample]
        return lengths.unsqueeze(-1)


class CountBaseline(_TrivialLinearBaseline):
    """Predicts solely from the (causal) number of visits, codes, or observations.

    Args:
        dataset: Training :class:`~pyhealth.datasets.SampleDataset`.
        feature_key: Input field to count over. If ``None``, selects the primary
            sequential/dynamic field.
        count_mode: ``"visits"`` counts top-level records (visits/hours);
            ``"codes"`` counts leaf-level tokens or observed non-missing
            measurements (default ``"codes"``).
        standardize: Standardize using training-split statistics.
        log1p: Apply ``log1p`` before standardization (default ``True`` because
            code/observation counts are heavy-tailed).

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.benchmarks.trivial_baselines import CountBaseline
        >>> ds = create_sample_dataset(
        ...     samples=[
        ...         {"patient_id": "p0", "conditions": [["a", "b"], ["c"]], "label": 1},
        ...         {"patient_id": "p1", "conditions": [["a"]], "label": 0},
        ...     ],
        ...     input_schema={"conditions": "nested_sequence"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = CountBaseline(dataset=ds, count_mode="codes")
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> tuple(model(**batch)["logit"].shape)
        (2, 1)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str | None = None,
        count_mode: Literal["visits", "codes"] = "codes",
        standardize: bool = True,
        log1p: bool = True,
    ) -> None:
        if count_mode not in ("visits", "codes"):
            raise ValueError(
                f"count_mode must be 'visits' or 'codes', got {count_mode!r}."
            )
        self.target_feature_key = _pick_default_sequence_field(
            BridgeDataset(dataset), feature_key
        )
        self.count_mode = count_mode
        super().__init__(dataset, standardize=standardize, log1p=log1p)

    def _extract_features(
        self,
        raw_batch: Mapping[str, Any],
        bridged_batch: Mapping[str, Any],
        label_time: torch.Tensor | None,
        label_sample: torch.Tensor | None,
    ) -> torch.Tensor:
        proc = self.dataset.input_processors[self.target_feature_key]
        if not isinstance(proc, JaggedFeatureProcessor):
            raise TypeError(
                f"CountBaseline requires a jagged/bridged field, got "
                f"{type(proc).__name__} for {self.target_feature_key!r}."
            )
        fields = dict(zip(proc.batch_schema(), bridged_batch[self.target_feature_key]))
        top_offsets = fields[(proc.depth, "offsets")].to(self.device)
        top_time = fields.get((proc.depth, "time"))

        if self.count_mode == "visits":
            if self.per_step:
                if label_time is None or label_sample is None:
                    raise ValueError(
                        "Per-step CountBaseline requires packed label records."
                    )
                if top_time is not None:
                    return _causal_record_counts(
                        top_offsets, top_time.to(self.device), label_time, label_sample
                    ).unsqueeze(-1)
                return top_offsets.diff().to(torch.float32)[label_sample].unsqueeze(-1)
            return top_offsets.diff().to(torch.float32).unsqueeze(-1)

        # count_mode == "codes": count leaf entries or non-missing dynamic values.
        if proc.depth == 0:
            mask = fields.get((0, "mask"))
            if mask is not None:
                # Jagged missing_indicator is True where a value was missing before imputation.
                obs_per_record = (
                    (~mask.to(self.device).bool())
                    .reshape(mask.shape[0], -1)
                    .sum(dim=1)
                )
            else:
                n_records = int(top_offsets[-1].item()) if len(top_offsets) else 0
                obs_per_record = torch.ones(n_records, dtype=torch.float32, device=self.device)
            if self.per_step:
                if label_time is None or label_sample is None:
                    raise ValueError(
                        "Per-step CountBaseline requires packed label records."
                    )
                if top_time is not None:
                    return _causal_prefix_sum(
                        top_offsets,
                        top_time.to(self.device),
                        obs_per_record,
                        label_time,
                        label_sample,
                    ).unsqueeze(-1)
            prefix = torch.zeros(
                len(obs_per_record) + 1, dtype=torch.float32, device=self.device
            )
            if len(obs_per_record) > 0:
                prefix[1:] = torch.cumsum(obs_per_record.to(torch.float32), dim=0)
            counts = prefix[top_offsets[1:]] - prefix[top_offsets[:-1]]
            if self.per_step and label_sample is not None:
                counts = counts[label_sample]
            return counts.unsqueeze(-1)

        # Nested jagged (e.g. nested_sequence visits -> codes): propagate offsets down.
        idx = top_offsets
        for lvl in range(proc.depth - 1, -1, -1):
            lvl_offsets = fields[(lvl, "offsets")].to(self.device)
            idx = lvl_offsets[idx]
        if self.per_step:
            if label_time is None or label_sample is None:
                raise ValueError("Per-step CountBaseline requires packed label records.")
            if top_time is not None:
                # Leaf counts per top-level record.
                top_idx = torch.arange(
                    int(top_offsets[-1].item()) + 1, device=self.device
                )
                for lvl in range(proc.depth - 1, -1, -1):
                    top_idx = fields[(lvl, "offsets")].to(self.device)[top_idx]
                per_top = top_idx.diff().to(torch.float32)
                return _causal_prefix_sum(
                    top_offsets,
                    top_time.to(self.device),
                    per_top,
                    label_time,
                    label_sample,
                ).unsqueeze(-1)
            return idx.diff().to(torch.float32)[label_sample].unsqueeze(-1)
        return idx.diff().to(torch.float32).unsqueeze(-1)


class TimeSinceAdmissionBaseline(_TrivialLinearBaseline):
    """Predicts solely from elapsed time since admission.

    For per-step (``timeseries_*``) tasks, uses each label step's own timestamp
    (hours since ICU admission in YAIB). For sample-level tasks, uses the latest
    observed timestamp from a jagged ``series`` field or a ``time_key`` tensor
    (such as ``x_time`` in :class:`~pyhealth.tasks.PhysioNet2019Sepsis`).

    Args:
        dataset: Training :class:`~pyhealth.datasets.SampleDataset`.
        feature_key: Optional jagged ``series`` field with timestamps.
        time_key: Optional explicit timestamp tensor field (default ``"x_time"``).
        standardize: Standardize using training-split statistics.
        log1p: Apply signed ``log1p`` before standardization.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.benchmarks.trivial_baselines import TimeSinceAdmissionBaseline
        >>> ds = create_sample_dataset(
        ...     samples=[
        ...         {"patient_id": "p0", "x_time": [1.0, 2.0, 5.0], "label": 1},
        ...         {"patient_id": "p1", "x_time": [1.0, 2.0, 0.0], "label": 0},
        ...     ],
        ...     input_schema={"x_time": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = TimeSinceAdmissionBaseline(dataset=ds)
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> tuple(model(**batch)["logit"].shape)
        (2, 1)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str | None = None,
        time_key: str | None = "x_time",
        standardize: bool = True,
        log1p: bool = False,
    ) -> None:
        bridged = BridgeDataset(dataset)
        self.time_key = time_key if time_key in dataset.input_processors else None
        self.target_feature_key = (
            _pick_default_sequence_field(bridged, feature_key)
            if self.time_key is None
            else None
        )
        super().__init__(dataset, standardize=standardize, log1p=log1p)

    def _extract_features(
        self,
        raw_batch: Mapping[str, Any],
        bridged_batch: Mapping[str, Any],
        label_time: torch.Tensor | None,
        label_sample: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.per_step:
            if label_time is None:
                raise ValueError(
                    "Per-step TimeSinceAdmissionBaseline requires packed label records."
                )
            return label_time.to(device=self.device, dtype=torch.float32).unsqueeze(-1)

        if self.time_key is not None and self.time_key in raw_batch:
            t_tensor = raw_batch[self.time_key].to(
                device=self.device, dtype=torch.float32
            )
            if t_tensor.dim() == 1:
                return t_tensor.unsqueeze(-1)
            flat = t_tensor.reshape(t_tensor.shape[0], -1)
            finite = torch.where(torch.isfinite(flat), flat, torch.zeros_like(flat))
            return finite.max(dim=1).values.unsqueeze(-1)

        assert self.target_feature_key is not None
        proc = self.dataset.input_processors[self.target_feature_key]
        if isinstance(proc, JaggedFeatureProcessor):
            fields = dict(zip(proc.batch_schema(), bridged_batch[self.target_feature_key]))
            offsets = fields[(proc.depth, "offsets")].to(self.device)
            time = fields.get((proc.depth, "time"))
            n_samples = max(len(offsets) - 1, 0)
            if time is not None and len(time) > 0:
                time_f = time.to(device=self.device, dtype=torch.float32)
                counts = offsets.diff()
                last_idx = (offsets[1:] - 1).clamp(min=0)
                elapsed = torch.where(
                    counts > 0,
                    time_f[last_idx],
                    torch.zeros(n_samples, dtype=torch.float32, device=self.device),
                )
                return elapsed.unsqueeze(-1)
            return offsets.diff().to(torch.float32).unsqueeze(-1)

        raise ValueError(
            "TimeSinceAdmissionBaseline could not locate timestamps in the batch."
        )


class DemographicsBaseline(_TrivialLinearBaseline):
    """Demographics-only logistic / linear regression baseline.

    Extracts static/demographic features (such as YAIB's ``static`` field
    containing age, sex, height, weight and optional missingness indicators, or
    user-specified demographic feature keys) and fits a single linear layer.

    Args:
        dataset: Training :class:`~pyhealth.datasets.SampleDataset`.
        feature_keys: Sequence of input field names to include. If ``None``,
            automatically selects ``("static",)`` or ``("demographics",)`` if
            present.
        include_mask: Concatenate missingness indicators when present on jagged
            static fields (default ``True``).
        standardize: Standardize using training-split statistics.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.benchmarks.trivial_baselines import DemographicsBaseline
        >>> ds = create_sample_dataset(
        ...     samples=[
        ...         {"patient_id": "p0", "demographics": [65.0, 1.0], "label": 1},
        ...         {"patient_id": "p1", "demographics": [42.0, 0.0], "label": 0},
        ...     ],
        ...     input_schema={"demographics": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = DemographicsBaseline(dataset=ds)
        >>> batch = next(iter(get_dataloader(ds, batch_size=2)))
        >>> tuple(model(**batch)["logit"].shape)
        (2, 1)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        feature_keys: Sequence[str] | None = None,
        include_mask: bool = True,
        standardize: bool = True,
    ) -> None:
        bridged = BridgeDataset(dataset)
        if feature_keys is None:
            for candidate in ("static", "demographics"):
                if candidate in bridged.input_processors:
                    feature_keys = (candidate,)
                    break
        if not feature_keys:
            raise ValueError(
                "DemographicsBaseline requires 'static' or 'demographics' in "
                "dataset.input_schema, or an explicit feature_keys argument."
            )
        missing = [k for k in feature_keys if k not in bridged.input_processors]
        if missing:
            raise ValueError(
                f"DemographicsBaseline feature_keys {missing} not found in "
                f"dataset.input_schema ({list(bridged.input_processors)})."
            )
        self.demo_feature_keys = tuple(feature_keys)
        self.include_mask = bool(include_mask)
        super().__init__(dataset, standardize=standardize, log1p=False)

    def _infer_feature_dim(self) -> int:
        total = 0
        for key in self.demo_feature_keys:
            proc = self.dataset.input_processors[key]
            if isinstance(proc, JaggedFeatureProcessor):
                v_dim = proc.value_dim()[0]
                if v_dim is None:
                    raise ValueError(
                        f"DemographicsBaseline field {key!r} has no numeric values."
                    )
                dim = 1
                for s in v_dim:
                    dim *= int(s)
                has_mask = any(
                    lvl == 0 and role == "mask" for lvl, role in proc.batch_schema()
                )
                total += (2 * dim) if (self.include_mask and has_mask) else dim
            else:
                sample = self._raw_dataset[0][key]
                t = torch.as_tensor(sample, dtype=torch.float32)
                total += int(t.numel())
        return total

    def _extract_features(
        self,
        raw_batch: Mapping[str, Any],
        bridged_batch: Mapping[str, Any],
        label_time: torch.Tensor | None,
        label_sample: torch.Tensor | None,
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for key in self.demo_feature_keys:
            proc = self.dataset.input_processors[key]
            if isinstance(proc, JaggedFeatureProcessor):
                fields = dict(zip(proc.batch_schema(), bridged_batch[key]))
                offsets = fields[(proc.depth, "offsets")].to(self.device)
                values = fields[(0, "values")].to(
                    device=self.device, dtype=torch.float32
                )
                flat = values.reshape(values.shape[0], -1)
                if self.include_mask and (0, "mask") in fields:
                    mask = fields[(0, "mask")].to(
                        device=self.device, dtype=torch.float32
                    )
                    flat = torch.cat([flat, mask.reshape(mask.shape[0], -1)], dim=-1)
                n_samples = max(len(offsets) - 1, 0)
                if flat.shape[0] == n_samples:
                    per_sample = flat
                else:
                    # Aggregate records per sample if a non-single field was passed.
                    counts = offsets.diff().clamp(min=1).unsqueeze(-1).to(torch.float32)
                    per_sample = torch.zeros(
                        (n_samples, flat.shape[1]),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    group, _ = _groups(offsets)
                    if len(group) > 0:
                        per_sample.index_add_(0, group, flat)
                        per_sample = per_sample / counts
                parts.append(per_sample)
            else:
                val = cast(torch.Tensor, raw_batch[key]).to(
                    device=self.device, dtype=torch.float32
                )
                parts.append(val.reshape(val.shape[0], -1))

        feats = torch.cat(parts, dim=-1)
        if self.per_step:
            if label_sample is None:
                raise ValueError(
                    "Per-step DemographicsBaseline requires packed label records."
                )
            feats = feats[label_sample]
        return feats
