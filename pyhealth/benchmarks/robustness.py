# Author: Yuzhe Zhao
# Description: RQ4 missing-history robustness evaluation protocol (BTY-100).

"""Missing-history robustness protocol and rank-stability utilities (RQ4).

Implements the RQ4 missing-history robustness protocol
(:doc:`/research/rq4_trustworthy_benchmarks`): each model is trained once per
patient-split seed on clean training data (with feature processors fitted on
the training split only) and evaluated without retraining when 10% to 50% of
each test patient's historical observations are removed.

Key components:
    - :func:`masked_history_batches`: reproducible per-patient history masking
      across token sequences, nested visit codes, multi-hot visit histories,
      continuous time series, StageNet temporal tuples, temporal dicts, and
      :class:`~pyhealth.processors.JaggedFeatureProcessor` packed
      CSR records while leaving static features and targets untouched.
    - :func:`evaluate_missing_history` and :class:`MissingHistoryReport`:
      test-time evaluation at 0% and 10%--50% missing history with normalized
      area under the missing-history curve and drop summaries.
    - :func:`kendall_tau_b` and :func:`rank_stability_report`: Kendall's tau-b
      rank correlation (adjusted for ties) and pairwise rank inversions
      comparing clean rankings against missing-history criteria.
    - :class:`MissingHistoryBenchmark`: :class:`~pyhealth.benchmarks.ModelBenchmark`
      subclass writing aggregate ``result.json`` and per-task
      ``rank_stability.json`` artifacts.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import logging
import math
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from numbers import Integral, Real
from pathlib import Path
from typing import Any, override

import torch

from pyhealth.datasets.splitter import Split
from pyhealth.processors import (
    CehrProcessor,
    DeepNestedFloatsProcessor,
    DeepNestedSequenceProcessor,
    EthosProcessor,
    JaggedFeatureProcessor,
    MultiHotProcessor,
    NestedFloatsProcessor,
    NestedMultiHotProcessor,
    NestedSequenceProcessor,
    SequenceProcessor,
    StageNetProcessor,
    StageNetTensorProcessor,
    TemporalTimeseriesProcessor,
    TimeseriesProcessor,
)

from ._serialization import _resolve
from .base import Evaluation, Result
from .model import ModelBenchmark, _write_json, deep_merge, summarize

logger = logging.getLogger(__name__)

#: Default RQ4 missing-history corruption rates (10% to 50% removed).
MISSING_HISTORY_RATES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)

#: Full evaluation curve rates including clean (0%) plus 10% to 50% removed.
MISSING_HISTORY_CURVE_RATES: tuple[float, ...] = (0.0, *MISSING_HISTORY_RATES)

#: Default patient-split seeds aligned with PyHealth leaderboard configs.
MISSING_HISTORY_SEEDS: tuple[int, ...] = (42, 1337, 2024)

_TOKEN_SEQUENCE_PROCESSORS = (
    SequenceProcessor,
    NestedSequenceProcessor,
    DeepNestedSequenceProcessor,
    CehrProcessor,
    EthosProcessor,
)

_LOWER_IS_BETTER_EXACT = frozenset(
    {
        "loss",
        "nll",
        "mae",
        "mse",
        "rmse",
        "mape",
        "smape",
        "brier",
        "brier_score",
        "brier_top",
        "ece",
        "ece_adapt",
        "cw_ece",
        "ks_error",
    }
)


def _validate_mask_rate(mask_rate: float, *, allow_zero: bool = True) -> float:
    """Validates a single missing-history rate in [0, 1] (or (0, 1])."""
    if isinstance(mask_rate, bool) or not isinstance(mask_rate, Real):
        raise TypeError(
            f"mask_rate must be a real number, got {type(mask_rate).__name__}."
        )
    value = float(mask_rate)
    if not math.isfinite(value):
        raise ValueError(f"mask_rate must be finite, got {mask_rate}.")
    if allow_zero:
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"mask_rate must be between 0 and 1, got {mask_rate}."
            )
    elif not 0.0 < value <= 1.0:
        raise ValueError(
            f"mask_rate must be in (0, 1], got {mask_rate}."
        )
    return value


def _validate_mask_rates(
    mask_rates: Sequence[float],
) -> tuple[float, ...]:
    """Validates and sorts positive corruption rates in (0, 1]."""
    if isinstance(mask_rates, (str, bytes)) or not isinstance(
        mask_rates, Sequence
    ):
        raise TypeError("mask_rates must be a non-empty sequence of floats.")
    cleaned = [_validate_mask_rate(r, allow_zero=False) for r in mask_rates]
    if not cleaned:
        raise ValueError("mask_rates must not be empty.")
    tags = [format_mask_rate_tag(r) for r in cleaned]
    if len(set(tags)) != len(tags):
        raise ValueError(
            f"mask_rates must not contain duplicate values, got {mask_rates}."
        )
    return tuple(sorted(cleaned))


def _validate_seed(seed: int) -> int:
    """Validates an integer RNG seed (rejecting booleans)."""
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError(
            f"seed must be an integer, got {type(seed).__name__}."
        )
    return int(seed)


def _is_higher_better(metric: str) -> bool:
    """Returns True when larger values of ``metric`` mean better performance."""
    name = metric.strip().lower().split("__")[0]
    if name in _LOWER_IS_BETTER_EXACT:
        return False
    lower_prefixes = ("loss_", "ece_", "brier_", "mae_", "mse_", "rmse_", "nll_")
    lower_suffixes = (
        "_loss",
        "_error",
        "_err",
        "_ece",
        "_brier",
        "_mae",
        "_mse",
        "_rmse",
    )
    return not (
        name.startswith(lower_prefixes) or name.endswith(lower_suffixes)
    )


def format_mask_rate_tag(mask_rate: float) -> str:
    """Formats a mask rate in ``[0, 1]`` as a compact percentage tag.

    Args:
        mask_rate: Missing-history rate in ``[0, 1]``.

    Returns:
        Percentage tag such as ``"0pct"``, ``"10pct"``, or ``"12_5pct"``.

    Examples:
        >>> from pyhealth.benchmarks.robustness import format_mask_rate_tag
        >>> [format_mask_rate_tag(r) for r in (0.0, 0.1, 0.25, 0.125, 0.5)]
        ['0pct', '10pct', '25pct', '12_5pct', '50pct']
    """
    value = _validate_mask_rate(mask_rate, allow_zero=True)
    pct = (Decimal(str(value)) * Decimal(100)).normalize()
    text = format(pct, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text.replace('.', '_')}pct"


def _sample_seed(seed: int, patient_id: Any) -> int:
    """Creates a deterministic random seed for one patient.

    The resulting seed depends only on the global seed and patient identifier,
    so masking is independent of dataloader order and batch size.
    """
    key = f"{seed}:{patient_id}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], byteorder="little") % (2**63 - 1)


def _field_seed(seed: int, patient_id: Any, field: str) -> int:
    """Creates a deterministic per-patient, per-feature seed.

    Preserves exact backward compatibility with ``_sample_seed`` on
    ``"conditions"`` while giving every additional modality its own stream.
    """
    if field == "conditions":
        return _sample_seed(seed, patient_id)
    key = f"{seed}:{patient_id}:{field}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], byteorder="little") % (2**63 - 1)


def _jagged_target_level(processor: JaggedFeatureProcessor) -> int | None:
    """Returns the highest historical payload level in a JaggedFeatureProcessor."""
    ordering = processor.ordering()
    top_hist = processor.depth
    if ordering[top_hist] == "single":
        if top_hist == 0:
            return None
        top_hist -= 1
    schema = set(processor.schema())
    for level in range(top_hist, -1, -1):
        if (level, "tokens") in schema or (level, "values") in schema:
            return level
    return top_hist


def historical_feature_keys(
    processors: Mapping[str, Any],
) -> tuple[str, ...]:
    """Selects sequential or temporal patient-history fields from processors.

    Selection is based on processor class: sequential and temporal processors
    are included while :class:`~pyhealth.processors.MultiHotProcessor`,
    :class:`~pyhealth.processors.TensorProcessor`, and
    :class:`~pyhealth.processors.JaggedFeatureProcessor` with a single
    ``"single"`` level are excluded so standard demographics and baseline
    attributes remain intact. When a task encodes a static token list with
    :class:`~pyhealth.processors.SequenceProcessor` or sequential history with
    :class:`~pyhealth.processors.TensorProcessor`, pass ``feature_keys`` (or
    ``task["task"]["missing_history_fields"]``) explicitly to override the
    masked field list.

    Args:
        processors: Mapping from feature key to fitted PyHealth processor
            (for example ``sample_dataset.input_processors``).

    Returns:
        Tuple of feature names carrying sequential or temporal history.

    Examples:
        >>> from pyhealth.benchmarks.robustness import historical_feature_keys
        >>> from pyhealth.processors import (
        ...     MultiHotProcessor,
        ...     NestedSequenceProcessor,
        ... )
        >>> procs = {
        ...     "conditions": NestedSequenceProcessor(),
        ...     "demographics": MultiHotProcessor(),
        ... }
        >>> historical_feature_keys(procs)
        ('conditions',)
    """
    historical_types = (
        *_TOKEN_SEQUENCE_PROCESSORS,
        NestedMultiHotProcessor,
        TimeseriesProcessor,
        NestedFloatsProcessor,
        DeepNestedFloatsProcessor,
        StageNetProcessor,
        StageNetTensorProcessor,
        TemporalTimeseriesProcessor,
    )
    selected: list[str] = []
    for field, processor in processors.items():
        if isinstance(processor, JaggedFeatureProcessor):
            if _jagged_target_level(processor) is not None:
                selected.append(field)
        elif isinstance(processor, historical_types):
            selected.append(field)
    return tuple(selected)


def _draw_mask(
    count: int,
    mask_rate: float,
    seed: int,
    patient_id: Any,
    field: str,
    device: torch.device,
) -> torch.Tensor:
    """Draws ``count`` deterministic Bernoulli mask booleans (True = hide)."""
    generator = torch.Generator()
    generator.manual_seed(_field_seed(seed, patient_id, field))
    random_values = torch.rand(count, generator=generator).to(device)
    return random_values < mask_rate


def _mask_token_tensor(
    tensor: torch.Tensor,
    patient_ids: Sequence[Any],
    mask_rate: float,
    seed: int,
    field: str,
) -> torch.Tensor:
    """Masks non-padding (> 0) integer token IDs to 0 (<pad>) per patient."""
    if len(patient_ids) != tensor.shape[0]:
        raise ValueError(
            f"Number of patient IDs must match the {field} batch size."
        )
    out = tensor.clone()
    for row, patient_id in enumerate(patient_ids):
        valid = out[row] > 0
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            continue
        hide = _draw_mask(
            valid_count, mask_rate, seed, patient_id, field, out.device
        )
        valid_positions = valid.nonzero(as_tuple=True)
        selected = tuple(pos[hide] for pos in valid_positions)
        out[row][selected] = 0
    return out


def _mask_active_entries_tensor(
    tensor: torch.Tensor,
    patient_ids: Sequence[Any],
    mask_rate: float,
    seed: int,
    field: str,
) -> torch.Tensor:
    """Masks non-zero entries (e.g. multi-hot visit codes) to 0 per patient."""
    if len(patient_ids) != tensor.shape[0]:
        raise ValueError(
            f"Number of patient IDs must match the {field} batch size."
        )
    out = tensor.clone()
    for row, patient_id in enumerate(patient_ids):
        valid = (out[row] != 0) | torch.isnan(out[row])
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            continue
        hide = _draw_mask(
            valid_count, mask_rate, seed, patient_id, field, out.device
        )
        valid_positions = valid.nonzero(as_tuple=True)
        selected = tuple(pos[hide] for pos in valid_positions)
        out[row][selected] = 0
    return out


def _mask_continuous_steps(
    tensor: torch.Tensor,
    patient_ids: Sequence[Any],
    mask_rate: float,
    seed: int,
    field: str,
    *,
    missing_indicators: bool = False,
    step_mask: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Masks non-padded historical time steps or visits in float tensors."""
    if len(patient_ids) != tensor.shape[0]:
        raise ValueError(
            f"Number of patient IDs must match the {field} batch size."
        )
    out = tensor.clone()
    if out.dim() == 4:
        for row, patient_id in enumerate(patient_ids):
            valid = ((out[row] != 0) | torch.isnan(out[row])).any(dim=-1)
            valid_count = int(valid.sum().item())
            if valid_count == 0:
                continue
            hide = _draw_mask(
                valid_count, mask_rate, seed, patient_id, field, out.device
            )
            g_idx, v_idx = valid.nonzero(as_tuple=True)
            out[row, g_idx[hide], v_idx[hide]] = 0.0
        return out

    use_indicators = (
        missing_indicators and out.dim() == 3 and out.shape[-1] % 2 == 0
    )
    has_step_mask = (
        isinstance(step_mask, torch.Tensor)
        and step_mask.dim() == 2
        and step_mask.shape == out.shape[:2]
    )
    masked_step_mask = (
        step_mask.clone()
        if has_step_mask and step_mask is not None
        else None
    )
    for row, patient_id in enumerate(patient_ids):
        if (
            has_step_mask
            and step_mask is not None
            and masked_step_mask is not None
        ):
            nz = (step_mask[row] != 0).nonzero(as_tuple=False).reshape(-1)
            valid_count = int(nz.numel())
            if valid_count == 0:
                continue
            hide = _draw_mask(
                valid_count, mask_rate, seed, patient_id, field, out.device
            )
            if use_indicators:
                sel = nz[hide]
            else:
                kept = nz[~hide]
                k = int(kept.numel())
                out[row].zero_()
                if k > 0:
                    out[row, :k] = tensor[row, kept]
                masked_step_mask[row].zero_()
                if k > 0:
                    masked_step_mask[row, :k] = (
                        True if masked_step_mask.dtype == torch.bool else 1
                    )
                continue
        elif out.dim() >= 3:
            active = ((out[row] != 0) | torch.isnan(out[row])).any(dim=-1)
            nz = active.nonzero(as_tuple=False).reshape(-1)
            valid_len = int(nz[-1].item()) + 1 if len(nz) > 0 else 0
            if valid_len == 0:
                continue
            hide = _draw_mask(
                valid_len, mask_rate, seed, patient_id, field, out.device
            )
            sel = hide.nonzero(as_tuple=False).reshape(-1)
        else:
            active = (out[row] != 0) | torch.isnan(out[row])
            nz = active.nonzero(as_tuple=False).reshape(-1)
            valid_len = int(nz[-1].item()) + 1 if len(nz) > 0 else 0
            if valid_len == 0:
                continue
            hide = _draw_mask(
                valid_len, mask_rate, seed, patient_id, field, out.device
            )
            sel = hide.nonzero(as_tuple=False).reshape(-1)
        if len(sel) == 0:
            continue
        if use_indicators:
            half = out.shape[-1] // 2
            out[row, sel, :half] = 0.0
            out[row, sel, half:] = 1.0
        else:
            out[row, sel] = 0.0
    if masked_step_mask is not None:
        return out, masked_step_mask
    return out


def _mask_jagged_batch(
    batch_value: tuple[torch.Tensor, ...],
    processor: JaggedFeatureProcessor,
    patient_ids: Sequence[Any],
    mask_rate: float,
    seed: int,
    field: str,
) -> tuple[torch.Tensor, ...]:
    """Drops historical records in a batched JaggedFeatureProcessor tuple."""
    target_level = _jagged_target_level(processor)
    if target_level is None:
        return tuple(t.clone() for t in batch_value)
    batch_schema = processor.batch_schema()
    fields = {k: t.clone() for k, t in zip(batch_schema, batch_value)}
    top_offsets = fields[(processor.depth, "offsets")]
    if len(patient_ids) != int(top_offsets.shape[0]) - 1:
        raise ValueError(
            f"Number of patient IDs must match the {field} batch size."
        )
    target_offsets = fields[(target_level, "offsets")]
    n_target = int(target_offsets[-1].item())
    device = target_offsets.device
    keep_target = torch.ones(n_target, dtype=torch.bool, device=device)
    for row, patient_id in enumerate(patient_ids):
        start = int(top_offsets[row].item())
        end = int(top_offsets[row + 1].item())
        for lvl in range(processor.depth - 1, target_level - 1, -1):
            lvl_off = fields[(lvl, "offsets")]
            start = int(lvl_off[start].item())
            end = int(lvl_off[end].item())
        count = end - start
        if count <= 0:
            continue
        hide = _draw_mask(count, mask_rate, seed, patient_id, field, device)
        keep_target[start:end] = ~hide

    for role in ("tokens", "values", "mask", "time"):
        if (target_level, role) in fields:
            fields[(target_level, role)] = fields[(target_level, role)][
                keep_target
            ]
    prefix = torch.zeros(n_target + 1, dtype=torch.long, device=device)
    prefix[1:] = keep_target.to(torch.long).cumsum(0)
    fields[(target_level, "offsets")] = prefix[target_offsets]

    keep_parent = keep_target
    for lvl in range(target_level - 1, -1, -1):
        old_off = fields[(lvl, "offsets")]
        counts = old_off.diff()
        keep_lvl = torch.repeat_interleave(keep_parent, counts)
        for role in ("tokens", "values", "mask", "time"):
            if (lvl, role) in fields:
                fields[(lvl, role)] = fields[(lvl, role)][keep_lvl]
        kept_counts = counts[keep_parent]
        new_off = torch.zeros(
            len(kept_counts) + 1, dtype=torch.long, device=old_off.device
        )
        new_off[1:] = kept_counts.cumsum(0)
        fields[(lvl, "offsets")] = new_off
        keep_parent = keep_lvl
    return tuple(fields[key] for key in batch_schema)


def _mask_temporal_dict_list(
    items: Sequence[Mapping[str, torch.Tensor]],
    patient_ids: Sequence[Any],
    mask_rate: float,
    seed: int,
    field: str,
) -> list[dict[str, torch.Tensor]]:
    """Drops hidden steps from TemporalTimeseriesProcessor sample dicts."""
    if len(patient_ids) != len(items):
        raise ValueError(
            f"Number of patient IDs must match the {field} batch size."
        )
    masked_items: list[dict[str, torch.Tensor]] = []
    for item, patient_id in zip(items, patient_ids):
        values = item["value"]
        n_steps = int(values.shape[0])
        out_item = {k: v.clone() for k, v in item.items()}
        if n_steps > 0:
            hide = _draw_mask(
                n_steps, mask_rate, seed, patient_id, field, values.device
            )
            keep = ~hide
            out_item["value"] = values[keep].clone()
            if "time" in out_item:
                out_item["time"] = out_item["time"][keep].clone()
        masked_items.append(out_item)
    return masked_items


def _mask_field_value(
    value: Any,
    processor: Any,
    batch: Mapping[str, Any],
    patient_ids: Sequence[Any],
    mask_rate: float,
    seed: int,
    field: str,
) -> Any:
    """Masks a single historical feature entry according to its modality."""
    if isinstance(processor, JaggedFeatureProcessor):
        return _mask_jagged_batch(
            value, processor, patient_ids, mask_rate, seed, field
        )
    if isinstance(processor, TemporalTimeseriesProcessor) or (
        isinstance(value, list)
        and (not value or (isinstance(value[0], Mapping) and "value" in value[0]))
        and not isinstance(value, torch.Tensor)
    ):
        return _mask_temporal_dict_list(
            value, patient_ids, mask_rate, seed, field
        )
    if isinstance(processor, (StageNetProcessor, StageNetTensorProcessor)) or (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[1], torch.Tensor)
        and (value[0] is None or isinstance(value[0], torch.Tensor))
    ):
        time_part = (
            value[0].clone() if isinstance(value[0], torch.Tensor) else value[0]
        )
        val_part = value[1]
        if isinstance(processor, StageNetProcessor) or (
            not torch.is_floating_point(val_part)
        ):
            masked_val = _mask_token_tensor(
                val_part, patient_ids, mask_rate, seed, field
            )
        else:
            masked_val = _mask_continuous_steps(
                val_part, patient_ids, mask_rate, seed, field
            )
        return (time_part, masked_val)
    if isinstance(value, torch.Tensor):
        if isinstance(processor, _TOKEN_SEQUENCE_PROCESSORS) or (
            not torch.is_floating_point(value) and value.dtype != torch.bool
        ):
            return _mask_token_tensor(
                value, patient_ids, mask_rate, seed, field
            )
        if (
            isinstance(processor, (NestedMultiHotProcessor, MultiHotProcessor))
            or value.dtype == torch.bool
        ):
            return _mask_active_entries_tensor(
                value, patient_ids, mask_rate, seed, field
            )
        step_mask = batch.get(f"{field}_mask")
        if isinstance(processor, TimeseriesProcessor):
            return _mask_continuous_steps(
                value,
                patient_ids,
                mask_rate,
                seed,
                field,
                missing_indicators=bool(
                    getattr(processor, "missing_indicators", False)
                ),
                step_mask=step_mask,
            )
        if (
            isinstance(
                processor, (NestedFloatsProcessor, DeepNestedFloatsProcessor)
            )
            or value.dim() >= 3
        ):
            return _mask_continuous_steps(
                value, patient_ids, mask_rate, seed, field, step_mask=step_mask
            )
        return _mask_active_entries_tensor(
            value, patient_ids, mask_rate, seed, field
        )
    raise TypeError(
        f"Unsupported batch representation for field {field!r}: "
        f"{type(value).__name__}."
    )


def masked_history_batches(
    dataloader: Iterable[dict[str, Any]],
    mask_rate: float,
    seed: int,
    *,
    feature_keys: Sequence[str] | None = None,
    processors: Mapping[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yields batches with patient-history entries reproducibly hidden.

    Each historical observation (non-padding code, multi-hot visit entry,
    continuous time step, StageNet event, or jagged CSR record) in the
    selected history fields is independently removed with probability
    ``mask_rate``. Randomness is seeded per ``(seed, patient_id, field)``
    (matching the original ``(seed, patient_id)`` stream on ``"conditions"``),
    making the corruption invariant to batch size and dataloader order while
    leaving padding, static features, and target labels untouched.

    Args:
        dataloader: Iterable yielding model-ready PyHealth batches containing
            ``"patient_id"`` and one or more historical feature fields.
        mask_rate: Fraction of historical entries to hide, in ``[0, 1]``.
        seed: Global random seed controlling the corruption.
        feature_keys: Optional explicit sequence of feature names to mask.
            When ``None`` and ``processors`` is ``None``, defaults to
            ``("conditions",)`` so existing 3-argument callers behave
            identically even on multi-field datasets. When ``None`` and
            ``processors`` is provided, historical fields are selected via
            :func:`historical_feature_keys`.
        processors: Optional mapping of feature processors (such as
            ``dataset.input_processors``) used to select historical fields
            when ``feature_keys`` is ``None`` and to handle processor-specific
            tensor layouts.

    Yields:
        Shallow copies of the input batches with masked historical fields.

    Examples:
        >>> import torch
        >>> batch = {
        ...     "patient_id": ["p0"],
        ...     "conditions": torch.tensor([[[2, 3, 0]]]),
        ...     "vitals": torch.tensor([[[1.5, 2.0], [0.0, 0.0]]]),
        ... }
        >>> masked = next(
        ...     masked_history_batches(
        ...         [batch],
        ...         mask_rate=1.0,
        ...         seed=0,
        ...         feature_keys=("conditions", "vitals"),
        ...     )
        ... )
        >>> masked["conditions"].tolist()
        [[[0, 0, 0]]]
        >>> masked["vitals"].tolist()
        [[[0.0, 0.0], [0.0, 0.0]]]

    Raises:
        TypeError: If ``mask_rate``, ``seed``, ``feature_keys``, or
            ``processors`` has an invalid type.
        ValueError: If ``mask_rate`` is outside ``[0, 1]``, ``feature_keys``
            is empty, or patient count disagrees with a field's batch size.
        KeyError: If ``"patient_id"`` or a target feature key is missing.
    """
    clean_rate = _validate_mask_rate(mask_rate, allow_zero=True)
    clean_seed = _validate_seed(seed)
    if feature_keys is not None:
        if isinstance(feature_keys, (str, bytes)) or not isinstance(
            feature_keys, Sequence
        ):
            raise TypeError(
                "feature_keys must be a sequence of field names, not a string."
            )
        explicit_keys = tuple(str(k) for k in feature_keys)
        if not explicit_keys:
            raise ValueError("feature_keys must not be empty.")
    else:
        explicit_keys = None

    if processors is not None and not isinstance(processors, Mapping):
        raise TypeError(
            "processors must be a mapping from field names to processors."
        )
    resolved_procs = processors
    if resolved_procs is None:
        dataset_obj = getattr(dataloader, "dataset", None)
        resolved_procs = getattr(dataset_obj, "input_processors", None)
    proc_map: Mapping[str, Any] = (
        resolved_procs if isinstance(resolved_procs, Mapping) else {}
    )
    auto_keys = (
        historical_feature_keys(processors) if processors is not None else ()
    )

    for batch in dataloader:
        if explicit_keys is not None:
            keys = explicit_keys
        elif processors is not None:
            if not auto_keys:
                raise ValueError(
                    "No historical feature fields were detected in processors; "
                    "pass feature_keys explicitly."
                )
            keys = auto_keys
        else:
            keys = ("conditions",)

        for field in keys:
            if field not in batch:
                if (
                    field == "conditions"
                    and explicit_keys is None
                    and processors is None
                ):
                    raise KeyError("Batch must contain 'conditions'.")
                raise KeyError(f"Batch must contain {field!r}.")
        if "patient_id" not in batch:
            raise KeyError(
                "Batch must contain 'patient_id' for reproducible masking."
            )

        patient_ids = batch["patient_id"]
        masked = dict(batch)
        for field in keys:
            out_val = _mask_field_value(
                batch[field],
                proc_map.get(field),
                batch,
                patient_ids,
                clean_rate,
                clean_seed,
                field,
            )
            if (
                isinstance(out_val, tuple)
                and len(out_val) == 2
                and f"{field}_mask" in batch
                and isinstance(batch[field], torch.Tensor)
            ):
                masked[field], masked[f"{field}_mask"] = out_val
            else:
                masked[field] = out_val
        yield masked


def _finite_or_none(value: float) -> float | None:
    """Converts NaN/inf floats to None for JSON serialization."""
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True)
class MissingHistoryReport:
    """Summary of one model evaluation across clean and missing-history rates.

    Attributes:
        mask_rates: Sorted positive corruption rates (e.g. ``0.1`` to ``0.5``).
        clean_scores: Uncorrupted (``0.0``) test metrics.
        scores_by_rate: Metrics keyed by :func:`format_mask_rate_tag`
            (``"0pct"``, ``"10pct"``, ..., ``"50pct"``).
        corrupted_mean: Mean of each metric across ``mask_rates``.
        au_missing_curve: Normalized trapezoidal area under the metric curve
            from ``0.0`` through ``max(mask_rates)``.
        mean_drop: Mean performance drop from clean across ``mask_rates``
            (positive means worse performance; negated for lower-is-better
            metrics such as loss or Brier score).
        max_drop: Largest performance drop from clean across ``mask_rates``.
        feature_keys: Historical feature names masked during evaluation.

    Examples:
        >>> from pyhealth.benchmarks.robustness import MissingHistoryReport
        >>> rep = MissingHistoryReport(
        ...     mask_rates=(0.1, 0.5),
        ...     clean_scores={"roc_auc": 0.9},
        ...     scores_by_rate={
        ...         "0pct": {"roc_auc": 0.9},
        ...         "10pct": {"roc_auc": 0.85},
        ...         "50pct": {"roc_auc": 0.75},
        ...     },
        ...     corrupted_mean={"roc_auc": 0.8},
        ...     au_missing_curve={"roc_auc": 0.815},
        ...     mean_drop={"roc_auc": 0.1},
        ...     max_drop={"roc_auc": 0.15},
        ...     feature_keys=("conditions",),
        ... )
        >>> round(rep.flat_metrics()["roc_auc__mean_drop"], 4)
        0.1
    """

    mask_rates: tuple[float, ...]
    clean_scores: dict[str, float]
    scores_by_rate: dict[str, dict[str, float]]
    corrupted_mean: dict[str, float]
    au_missing_curve: dict[str, float]
    mean_drop: dict[str, float]
    max_drop: dict[str, float]
    feature_keys: tuple[str, ...]

    def flat_metrics(self) -> dict[str, float]:
        """Flattens clean, per-rate, and summary curve metrics into one dict."""
        flat: dict[str, float] = dict(self.clean_scores)
        for rate in self.mask_rates:
            tag = format_mask_rate_tag(rate)
            for metric, val in self.scores_by_rate.get(tag, {}).items():
                flat[f"{metric}__mask_{tag}"] = float(val)
        for metric, val in self.corrupted_mean.items():
            flat[f"{metric}__corrupted_mean"] = float(val)
        for metric, val in self.au_missing_curve.items():
            flat[f"{metric}__au_missing_curve"] = float(val)
        for metric, val in self.mean_drop.items():
            flat[f"{metric}__mean_drop"] = float(val)
        for metric, val in self.max_drop.items():
            flat[f"{metric}__max_drop"] = float(val)
        return flat

    def to_dict(self) -> dict[str, Any]:
        """Serializes the report to a JSON-compatible dictionary."""
        return {
            "mask_rates": list(self.mask_rates),
            "feature_keys": list(self.feature_keys),
            "clean_scores": {
                k: _finite_or_none(v) for k, v in self.clean_scores.items()
            },
            "scores_by_rate": {
                tag: {k: _finite_or_none(v) for k, v in scores.items()}
                for tag, scores in self.scores_by_rate.items()
            },
            "corrupted_mean": {
                k: _finite_or_none(v) for k, v in self.corrupted_mean.items()
            },
            "au_missing_curve": {
                k: _finite_or_none(v) for k, v in self.au_missing_curve.items()
            },
            "mean_drop": {
                k: _finite_or_none(v) for k, v in self.mean_drop.items()
            },
            "max_drop": {
                k: _finite_or_none(v) for k, v in self.max_drop.items()
            },
        }


def _build_missing_history_report(
    clean_scores: Mapping[str, float],
    rate_scores: Mapping[float, Mapping[str, float]],
    mask_rates: tuple[float, ...],
    feature_keys: tuple[str, ...],
) -> MissingHistoryReport:
    """Computes curve integrals and degradation stats from raw scores."""
    clean = {k: float(v) for k, v in clean_scores.items()}
    by_rate: dict[str, dict[str, float]] = {"0pct": dict(clean)}
    for rate in mask_rates:
        by_rate[format_mask_rate_tag(rate)] = {
            k: float(v) for k, v in rate_scores[rate].items()
        }
    xs = [0.0, *mask_rates]
    span = xs[-1] - xs[0]
    corrupted_mean: dict[str, float] = {}
    au_curve: dict[str, float] = {}
    mean_drop: dict[str, float] = {}
    max_drop: dict[str, float] = {}
    for metric in sorted(clean):
        c_val = clean[metric]
        r_vals = [float(rate_scores[r].get(metric, math.nan)) for r in mask_rates]
        finite_r = [v for v in r_vals if math.isfinite(v)]
        corrupted_mean[metric] = (
            sum(finite_r) / len(finite_r) if finite_r else math.nan
        )
        ys = [c_val, *r_vals]
        if span > 0 and all(math.isfinite(y) for y in ys):
            area = sum(
                0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])
                for i in range(len(xs) - 1)
            )
            au_curve[metric] = area / span
        else:
            au_curve[metric] = math.nan
        sign = 1.0 if _is_higher_better(metric) else -1.0
        if math.isfinite(c_val) and finite_r:
            drops = [sign * (c_val - v) for v in finite_r]
            mean_drop[metric] = sum(drops) / len(drops)
            max_drop[metric] = max(drops)
        else:
            mean_drop[metric] = math.nan
            max_drop[metric] = math.nan
    return MissingHistoryReport(
        mask_rates=mask_rates,
        clean_scores=clean,
        scores_by_rate=by_rate,
        corrupted_mean=corrupted_mean,
        au_missing_curve=au_curve,
        mean_drop=mean_drop,
        max_drop=max_drop,
        feature_keys=feature_keys,
    )


def evaluate_missing_history(
    trainer: Any,
    data: Any,
    *,
    mask_rates: Sequence[float] = MISSING_HISTORY_RATES,
    seed: int = 0,
    batch_size: int = 64,
    feature_keys: Sequence[str] | None = None,
    processors: Mapping[str, Any] | None = None,
) -> MissingHistoryReport:
    """Evaluates a trained model on clean and 10%--50% missing-history data.

    Scores ``trainer`` once on the clean test data (``0.0``) and once at each
    rate in ``mask_rates`` without retraining, returning the full curve and
    degradation summary.

    Args:
        trainer: A trained :class:`~pyhealth.trainer.Trainer` (or object
            implementing ``evaluate(dataloader) -> Mapping[str, float]``).
        data: Test :class:`~pyhealth.datasets.SampleDataset` or reusable
            batch iterable / ``DataLoader``.
        mask_rates: Positive missing-history rates in ``(0, 1]``. Defaults to
            :data:`MISSING_HISTORY_RATES` ``(0.1, 0.2, 0.3, 0.4, 0.5)``.
        seed: Deterministic corruption seed. Calls ``torch.manual_seed(seed)``
            before clean and per-rate evaluations (resetting PyTorch's global
            RNG state).
        batch_size: Evaluation batch size when ``data`` is a dataset.
        feature_keys: Optional explicit sequence of historical fields to mask.
        processors: Optional processor mapping overriding dataset processors.

    Returns:
        :class:`MissingHistoryReport` with clean, per-rate, and curve metrics.

    Examples:
        >>> import torch
        >>> from pyhealth.benchmarks.robustness import evaluate_missing_history
        >>> class _DummyTrainer:
        ...     def evaluate(self, loader):
        ...         vals = [float((b['conditions'] > 0).sum()) for b in loader]
        ...         return {'accuracy': sum(vals) / 4.0}
        >>> batches = [
        ...     {
        ...         'patient_id': ['p0'],
        ...         'conditions': torch.tensor([[[2, 3, 4, 5]]]),
        ...     }
        ... ]
        >>> rep = evaluate_missing_history(
        ...     _DummyTrainer(), batches, mask_rates=(0.5, 1.0), seed=0
        ... )
        >>> (rep.clean_scores['accuracy'], rep.scores_by_rate['100pct']['accuracy'])
        (1.0, 0.0)
    """
    rates = _validate_mask_rates(mask_rates)
    clean_seed = _validate_seed(seed)
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral):
        raise TypeError("batch_size must be a positive integer.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    if hasattr(data, "input_processors") and not isinstance(
        data, torch.utils.data.DataLoader
    ):
        from pyhealth.datasets import get_dataloader

        loader: Iterable[dict[str, Any]] = get_dataloader(
            data, batch_size=int(batch_size), shuffle=False
        )
    elif isinstance(data, Iterator):
        loader = list(data)
    else:
        loader = data

    resolved_procs = processors
    if resolved_procs is None:
        ds_obj = (
            data
            if hasattr(data, "input_processors")
            else getattr(loader, "dataset", None)
        )
        resolved_procs = getattr(ds_obj, "input_processors", None)
    proc_map: Mapping[str, Any] = (
        resolved_procs if isinstance(resolved_procs, Mapping) else {}
    )

    if feature_keys is not None:
        if isinstance(feature_keys, (str, bytes)) or not isinstance(
            feature_keys, Sequence
        ):
            raise TypeError(
                "feature_keys must be a sequence of field names, not a string."
            )
        used_keys = tuple(str(k) for k in feature_keys)
        if not used_keys:
            raise ValueError("feature_keys must not be empty.")
    elif proc_map:
        auto = historical_feature_keys(proc_map)
        used_keys = auto if auto else ("conditions",)
    else:
        used_keys = ("conditions",)

    torch.manual_seed(clean_seed)
    clean_scores = {k: float(v) for k, v in trainer.evaluate(loader).items()}
    rate_scores: dict[float, dict[str, float]] = {}
    for rate in rates:
        torch.manual_seed(clean_seed)
        masked_iter = masked_history_batches(
            loader,
            mask_rate=rate,
            seed=clean_seed,
            feature_keys=used_keys,
            processors=proc_map if proc_map else None,
        )
        rate_scores[rate] = {
            k: float(v) for k, v in trainer.evaluate(masked_iter).items()
        }
    return _build_missing_history_report(
        clean_scores, rate_scores, rates, used_keys
    )


def kendall_tau_b(
    scores_a: Mapping[str, float] | Sequence[float],
    scores_b: Mapping[str, float] | Sequence[float],
    *,
    higher_is_better_a: bool = True,
    higher_is_better_b: bool = True,
) -> float:
    """Computes tie-adjusted Kendall's tau-b rank correlation between two criteria.

    Implements Kendall (1945), *Biometrika* 33(3):239--251
    (https://doi.org/10.1093/biomet/33.3.239):
    ``(C - D) / sqrt((C + D + T_a) * (C + D + T_b))``.

    Args:
        scores_a: Model-keyed mapping or sequence of scores under criterion A.
        scores_b: Model-keyed mapping or sequence of scores under criterion B.
        higher_is_better_a: Whether larger values in ``scores_a`` rank better.
        higher_is_better_b: Whether larger values in ``scores_b`` rank better.

    Returns:
        Kendall's tau-b in ``[-1, 1]``, or ``nan`` when fewer than two finite
        paired items exist or all items in either ranking are tied.

    Examples:
        >>> from pyhealth.benchmarks.robustness import kendall_tau_b
        >>> kendall_tau_b(
        ...     {"a": 0.9, "b": 0.8, "c": 0.7},
        ...     {"a": 0.85, "b": 0.75, "c": 0.65},
        ... )
        1.0
        >>> kendall_tau_b(
        ...     {"a": 0.9, "b": 0.8, "c": 0.7},
        ...     {"a": 0.6, "b": 0.8, "c": 0.9},
        ... )
        -1.0
    """
    if isinstance(scores_a, Mapping) and isinstance(scores_b, Mapping):
        if set(scores_a) != set(scores_b):
            raise ValueError(
                "Score mappings must have identical model keys."
            )
        keys = sorted(scores_a)
        raw_pairs = [(scores_a[k], scores_b[k]) for k in keys]
    elif (
        isinstance(scores_a, Sequence)
        and isinstance(scores_b, Sequence)
        and not isinstance(scores_a, (str, bytes))
        and not isinstance(scores_b, (str, bytes))
    ):
        if len(scores_a) != len(scores_b):
            raise ValueError("Score sequences must have equal length.")
        raw_pairs = list(zip(scores_a, scores_b))
    else:
        raise TypeError(
            "scores_a and scores_b must both be mappings or both be sequences."
        )

    oriented: list[tuple[float, float]] = []
    sign_a = 1.0 if higher_is_better_a else -1.0
    sign_b = 1.0 if higher_is_better_b else -1.0
    for va, vb in raw_pairs:
        if isinstance(va, bool) or isinstance(vb, bool):
            raise TypeError("Scores must be real numbers, not booleans.")
        if not isinstance(va, Real) or not isinstance(vb, Real):
            raise TypeError("Scores must be real numbers.")
        fa, fb = float(va), float(vb)
        if math.isfinite(fa) and math.isfinite(fb):
            oriented.append((sign_a * fa, sign_b * fb))

    n = len(oriented)
    if n < 2:
        return math.nan
    concordant = discordant = ties_a = ties_b = 0
    for i in range(n - 1):
        ai, bi = oriented[i]
        for j in range(i + 1, n):
            aj, bj = oriented[j]
            da = ai - aj
            db = bi - bj
            if da == 0.0 and db == 0.0:
                continue
            if da == 0.0:
                ties_a += 1
            elif db == 0.0:
                ties_b += 1
            elif (da > 0.0) == (db > 0.0):
                concordant += 1
            else:
                discordant += 1
    denom_sq = (concordant + discordant + ties_a) * (
        concordant + discordant + ties_b
    )
    if denom_sq == 0:
        return math.nan
    return (concordant - discordant) / math.sqrt(denom_sq)


def _extract_flat_score(entry: Any, key: str) -> float:
    """Extracts one scalar score from a Result, MissingHistoryReport, or dict."""
    if isinstance(entry, MissingHistoryReport):
        raw = entry.flat_metrics().get(key, math.nan)
        return float(raw) if raw is not None else math.nan
    source: Mapping[str, Any]
    if isinstance(entry, Result):
        source = entry.metrics
    elif isinstance(entry, Mapping):
        inner = entry.get("metrics")
        source = inner if isinstance(inner, Mapping) else entry
    else:
        raise TypeError(
            f"Unsupported model result type: {type(entry).__name__}."
        )
    val = source.get(key)
    if isinstance(val, Mapping):
        val = val.get("mean")
    if val is None:
        return math.nan
    return float(val)


def _average_ranks(
    scores: Mapping[str, float], *, higher_is_better: bool
) -> dict[str, float | None]:
    """Computes 1-based average ranks (1.0 = best) over finite model scores."""
    finite_items = [
        (m, float(v)) for m, v in scores.items() if math.isfinite(float(v))
    ]
    sign = -1.0 if higher_is_better else 1.0
    finite_items.sort(key=lambda kv: (sign * kv[1], kv[0]))
    ranks: dict[str, float | None] = {m: None for m in scores}
    idx = 0
    n = len(finite_items)
    while idx < n:
        end = idx + 1
        while end < n and finite_items[end][1] == finite_items[idx][1]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        for pos in range(idx, end):
            ranks[finite_items[pos][0]] = avg_rank
        idx = end
    return ranks


def rank_stability_report(
    model_results: Mapping[str, Any],
    *,
    metric: str = "roc_auc",
    mask_rates: Sequence[float] = MISSING_HISTORY_RATES,
    higher_is_better: bool | None = None,
) -> dict[str, Any]:
    """Compares clean model rankings against missing-history criteria via Kendall tau-b.

    Args:
        model_results: Mapping from ``model_id`` to a :class:`Result`,
            :class:`MissingHistoryReport`, or ``result.json`` dictionary.
        metric: Base evaluation metric name (for example ``"roc_auc"``).
        mask_rates: Missing-history rates included in the curve.
        higher_is_better: Optional override for metric direction.

    Returns:
        JSON-serializable dictionary with per-criterion scores, 1-based
        ranks, ``kendall_tau_b``, concordant/discordant counts, and
        ``inverted_pairs`` relative to the clean ranking.

    Examples:
        >>> from pyhealth.benchmarks.robustness import rank_stability_report
        >>> res = {
        ...     "rnn": {
        ...         "roc_auc": 0.90,
        ...         "roc_auc__mask_50pct": 0.70,
        ...         "roc_auc__corrupted_mean": 0.70,
        ...         "roc_auc__au_missing_curve": 0.80,
        ...         "roc_auc__mean_drop": 0.20,
        ...     },
        ...     "retain": {
        ...         "roc_auc": 0.85,
        ...         "roc_auc__mask_50pct": 0.80,
        ...         "roc_auc__corrupted_mean": 0.80,
        ...         "roc_auc__au_missing_curve": 0.825,
        ...         "roc_auc__mean_drop": 0.05,
        ...     },
        ... }
        >>> out = rank_stability_report(res, metric="roc_auc", mask_rates=(0.5,))
        >>> out["vs_clean"]["mask_50pct"]["kendall_tau_b"]
        -1.0
    """
    rates = _validate_mask_rates(mask_rates)
    hib = (
        _is_higher_better(metric)
        if higher_is_better is None
        else bool(higher_is_better)
    )
    models = sorted(str(m) for m in model_results)
    raw_by_model = {str(k): v for k, v in model_results.items()}

    criteria: list[tuple[str, str, bool]] = [
        (
            f"mask_{format_mask_rate_tag(r)}",
            f"{metric}__mask_{format_mask_rate_tag(r)}",
            hib,
        )
        for r in rates
    ] + [
        ("corrupted_mean", f"{metric}__corrupted_mean", hib),
        ("au_missing_curve", f"{metric}__au_missing_curve", hib),
        ("mean_drop", f"{metric}__mean_drop", False),
    ]

    clean_map = {m: _extract_flat_score(raw_by_model[m], metric) for m in models}
    scores_out: dict[str, dict[str, float | None]] = {
        "clean": {m: _finite_or_none(v) for m, v in clean_map.items()}
    }
    ranks_out: dict[str, dict[str, float | None]] = {
        "clean": _average_ranks(clean_map, higher_is_better=hib)
    }
    vs_clean: dict[str, dict[str, Any]] = {}
    sign_c = 1.0 if hib else -1.0

    for crit_name, flat_key, crit_hib in criteria:
        crit_map = {
            m: _extract_flat_score(raw_by_model[m], flat_key) for m in models
        }
        scores_out[crit_name] = {
            m: _finite_or_none(v) for m, v in crit_map.items()
        }
        ranks_out[crit_name] = _average_ranks(
            crit_map, higher_is_better=crit_hib
        )
        tau = kendall_tau_b(
            clean_map,
            crit_map,
            higher_is_better_a=hib,
            higher_is_better_b=crit_hib,
        )
        valid_m = [
            m
            for m in models
            if math.isfinite(clean_map[m]) and math.isfinite(crit_map[m])
        ]
        sign_b = 1.0 if crit_hib else -1.0
        n_conc = n_disc = 0
        inverted: list[list[str]] = []
        for i in range(len(valid_m) - 1):
            mi = valid_m[i]
            for j in range(i + 1, len(valid_m)):
                mj = valid_m[j]
                dc = sign_c * (clean_map[mi] - clean_map[mj])
                db = sign_b * (crit_map[mi] - crit_map[mj])
                if dc == 0.0 or db == 0.0:
                    continue
                if (dc > 0.0) == (db > 0.0):
                    n_conc += 1
                else:
                    n_disc += 1
                    better, worse = (mi, mj) if dc > 0.0 else (mj, mi)
                    inverted.append([better, worse])
        n_pairs = len(valid_m) * (len(valid_m) - 1) // 2
        inv_rate = (n_disc / n_pairs) if n_pairs > 0 else math.nan
        vs_clean[crit_name] = {
            "kendall_tau_b": _finite_or_none(tau),
            "n_models": len(valid_m),
            "n_pairs": n_pairs,
            "n_concordant": n_conc,
            "n_discordant": n_disc,
            "inversion_rate": _finite_or_none(inv_rate),
            "inverted_pairs": inverted,
        }

    return {
        "metric": metric,
        "higher_is_better": hib,
        "mask_rates": list(rates),
        "models": models,
        "scores": scores_out,
        "ranks": ranks_out,
        "vs_clean": vs_clean,
    }


def _save_seed_artifacts(parts: Sequence[Any], seed_dir: Path) -> None:
    """Saves fitted processors and patient split IDs for local debugging."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    train_path = getattr(parts[0], "path", None)
    if train_path:
        schema_file = Path(train_path) / "schema.pkl"
        if schema_file.is_file():
            shutil.copy2(schema_file, seed_dir / "processors.pkl")
    _write_json(
        seed_dir / "split.json",
        {
            name: sorted(part.patient_to_index)
            for name, part in zip(("train", "val", "test"), parts)
        },
    )


def _normalize_missing_history_fields(
    task: Mapping[str, Any],
) -> list[str] | None:
    """Validates and normalizes optional ``task.missing_history_fields``."""
    task_meta = task.get("task", {})
    raw = task_meta.get("missing_history_fields")
    if raw is None:
        return None
    task_id = task_meta.get("id", "<unknown>")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(
            f"Task {task_id!r} task.missing_history_fields must be a sequence "
            "of non-empty field names, not a string."
        )
    if any(not isinstance(item, str) for item in raw):
        raise TypeError(
            f"Task {task_id!r} task.missing_history_fields entries must be strings."
        )
    cleaned = [item for item in raw if item]
    if not cleaned or len(cleaned) != len(raw):
        raise ValueError(
            f"Task {task_id!r} task.missing_history_fields must contain "
            "at least one non-empty field name."
        )
    return cleaned


class MissingHistoryBenchmark(ModelBenchmark):
    """Evaluates models across 0% and 10%--50% missing patient history (RQ4).

    Extends :class:`ModelBenchmark` with the RQ4 missing-history protocol:
    each ``(task id, model id, version)`` evaluation trains the model once per
    patient-split seed on clean training data (fitting all feature processors
    on ``train`` only) and scores the unchanged ``test`` split at ``0%`` plus
    ``mask_rates`` (default ``10%`` to ``50%``) without retraining. A saved
    ``result.json`` is reused when its ``version``, ``mask_rates``,
    ``corruption_seed_offset``, ``missing_history_fields``, and split ``seeds``
    match.

    Outputs in ``<output_dir>[/dev]/[<dataset_id>/]<task_id>/<model_id>/``:
        - ``result.json``: aggregate mean/std over seeds for clean metrics,
          per-rate metrics (``<metric>__mask_<tag>``), ``corrupted_mean``,
          ``au_missing_curve``, ``mean_drop``, and ``max_drop``, plus aggregate
          split counts (never per-patient IDs or predictions).
        - ``<output_dir>[/dev]/[<dataset_id>/]<task_id>/rank_stability.json``:
          tie-aware Kendall's tau-b and pairwise rank inversions across all
          evaluated models on each task when at least two models succeed.

    Args:
        env: Environment dict matching :class:`ModelBenchmark`.
        tasks: Sequence of :class:`ModelBenchmark` task configuration dicts.
            Optional ``task["task"]["dataset_id"]`` nests outputs under
            ``<output_dir>/<dataset_id>/<task_id>/<model_id>/``; optional
            ``task["task"]["missing_history_fields"]`` overrides automatic
            historical feature detection.
        mask_rates: Positive missing-history rates in ``(0, 1]``. Defaults to
            :data:`MISSING_HISTORY_RATES` ``(0.1, 0.2, 0.3, 0.4, 0.5)``.
        corruption_seed_offset: Integer offset added to each split seed when
            generating test-time missing-history masks (default ``0``).
        save_artifacts: When ``True`` (default), saves local ``seed<N>/``
            checkpoints and splits like :class:`ModelBenchmark`. Set ``False``
            to emit aggregate-only ``result.json`` and ``rank_stability.json``
            files with no patient-ID ``split.json`` files.

    Examples:
        >>> from pathlib import Path
        >>> from pyhealth.benchmarks.robustness import MissingHistoryBenchmark
        >>> task = {
        ...     "task": {"id": "readmission", "dataset_id": "mimic3_demo"},
        ...     "models": [{"id": "rnn", "version": "v1"}],
        ... }
        >>> bench = MissingHistoryBenchmark({"compute": {"device": "cpu"}}, [task])
        >>> bench.mask_rates
        (0.1, 0.2, 0.3, 0.4, 0.5)
        >>> bench.run_output_dir(next(iter(bench.run_configs)), Path("out")).as_posix()
        'out/mimic3_demo/readmission/rnn'
    """

    def __init__(
        self,
        env: Mapping[str, Any],
        tasks: Sequence[Mapping[str, Any]],
        mask_rates: Sequence[float] = MISSING_HISTORY_RATES,
        *,
        corruption_seed_offset: int = 0,
        save_artifacts: bool = True,
    ) -> None:
        self.mask_rates = _validate_mask_rates(mask_rates)
        self.corruption_seed_offset = _validate_seed(corruption_seed_offset)
        if not isinstance(save_artifacts, bool):
            raise TypeError("save_artifacts must be a bool.")
        self.save_artifacts = save_artifacts
        self._validate_tasks(tasks)
        super().__init__(env, tasks)

    @staticmethod
    def _validate_tasks(tasks: Sequence[Mapping[str, Any]]) -> None:
        """Validates split targets and seed lists on configured tasks."""
        for task in tasks:
            _normalize_missing_history_fields(task)
            if "split" not in task:
                continue
            task_id = task.get("task", {}).get("id", "<unknown>")
            split_cfg = task["split"]
            target_path = split_cfg.get("target")
            if not isinstance(target_path, str):
                raise TypeError(
                    f"Task {task_id!r} split.target must be an import path string."
                )
            target = _resolve(target_path)
            if not (isinstance(target, type) and issubclass(target, Split)):
                raise TypeError(
                    f"Task {task_id!r} split target {target_path!r} must "
                    "resolve to a pyhealth.datasets.Split subclass."
                )
            seeds = split_cfg.get("params", {}).get("seeds")
            if isinstance(seeds, (str, bytes)) or not isinstance(
                seeds, Sequence
            ):
                raise TypeError(
                    f"Task {task_id!r} split.params.seeds must be a sequence."
                )
            cleaned = [_validate_seed(s) for s in seeds]
            if not cleaned:
                raise ValueError(
                    f"Task {task_id!r} split.params.seeds must not be empty."
                )
            if len(set(cleaned)) != len(cleaned):
                raise ValueError(
                    f"Task {task_id!r} split.params.seeds has duplicates: {cleaned}."
                )

    @staticmethod
    def build_run_configs(
        tasks: Sequence[Mapping[str, Any]],
    ) -> dict[Evaluation, tuple[Mapping[str, Any], Mapping[str, Any]]]:
        """Maps each ``(task, model)`` evaluation to its config pair."""
        configs: dict[Evaluation, tuple[Mapping[str, Any], Mapping[str, Any]]] = {}
        for task in tasks:
            t_meta = task["task"]
            dataset_id = t_meta.get("dataset_id")
            for model in task["models"]:
                params: dict[str, Any] = {
                    "task_id": str(t_meta["id"]),
                    "model_id": str(model["id"]),
                    "version": str(model["version"]),
                }
                if dataset_id is not None:
                    params["dataset_id"] = str(dataset_id)
                configs[Evaluation(params)] = (task, model)
        return configs

    @property
    @override
    def name(self) -> str:
        return "missing_history"

    def task_output_dir(self, task: Mapping[str, Any], output_dir: Path) -> Path:
        """``<output_dir>[/dev]/[<dataset_id>/]<task_id>/``."""
        root = output_dir / "dev" if self.dev else output_dir
        dataset_id = task["task"].get("dataset_id")
        task_id = str(task["task"]["id"])
        if dataset_id is not None:
            return root / str(dataset_id) / task_id
        return root / task_id

    @override
    def run_output_dir(self, ev: Evaluation, output_dir: Path) -> Path:
        """``<output_dir>[/dev]/[<dataset_id>/]<task_id>/<model_id>/``."""
        root = output_dir / "dev" if self.dev else output_dir
        dataset_id = ev.params.get("dataset_id")
        if dataset_id is not None:
            return root / str(dataset_id) / ev.params["task_id"] / ev.params["model_id"]
        return root / ev.params["task_id"] / ev.params["model_id"]

    @override
    def saved(self, ev: Evaluation, output_dir: Path | None) -> Result | None:
        """Returns cached result if version, mask settings, fields, and seeds match."""
        if output_dir is None:
            return None
        path = self.run_output_dir(ev, output_dir) / "result.json"
        if not path.is_file():
            return None
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("version") != ev.params["version"]:
            logger.info(
                f"[new version] {path}: {data.get('version')} -> {ev.params['version']}"
            )
            return None
        metadata = data.get("metadata")
        if not isinstance(metadata, Mapping):
            return None
        saved_rates = metadata.get("mask_rates")
        if not isinstance(saved_rates, list) or len(saved_rates) != len(
            self.mask_rates
        ):
            return None
        if not all(
            isinstance(sr, Real)
            and not isinstance(sr, bool)
            and math.isclose(float(sr), mr, rel_tol=0.0, abs_tol=1e-12)
            for sr, mr in zip(saved_rates, self.mask_rates)
        ):
            logger.info(
                f"[new mask_rates] {path}: {saved_rates} -> {list(self.mask_rates)}"
            )
            return None
        saved_offset = metadata.get("corruption_seed_offset")
        if (
            isinstance(saved_offset, bool)
            or not isinstance(saved_offset, Integral)
            or int(saved_offset) != self.corruption_seed_offset
        ):
            logger.info(
                f"[new corruption_seed_offset] {path}: "
                f"{saved_offset} -> {self.corruption_seed_offset}"
            )
            return None
        if "missing_history_fields" not in metadata:
            return None
        if ev in self.run_configs:
            task_cfg = self.run_configs[ev][0]
            expected_fields = _normalize_missing_history_fields(task_cfg)
            if metadata.get("missing_history_fields") != expected_fields:
                logger.info(
                    f"[new missing_history_fields] {path}: "
                    f"{metadata.get('missing_history_fields')} -> {expected_fields}"
                )
                return None
            if "split" in task_cfg:
                expected_seeds = [
                    str(_validate_seed(s))
                    for s in task_cfg["split"]["params"]["seeds"]
                ]
                saved_seeds = metadata.get("seeds")
                if (
                    not isinstance(saved_seeds, Mapping)
                    or list(saved_seeds.keys()) != expected_seeds
                ):
                    logger.info(f"[new seeds] {path}: -> {expected_seeds}")
                    return None
        return Result("success", data["metrics"], dict(metadata))

    # Overrides ModelBenchmark._evaluate so cache hits validate missing-history
    # metadata in saved() and each task writes rank_stability.json across models.
    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        results: dict[Evaluation, Result] = {}
        datasets_by_key: dict[tuple[str | None, str], Any] = {}
        by_task: dict[
            tuple[str | None, str], tuple[Mapping[str, Any], dict[str, Result]]
        ] = {}
        for ev in evaluations:
            task_cfg, model_cfg = self.run_configs[ev]
            ds_key = (ev.params.get("dataset_id"), ev.params["task_id"])
            label = f"{ev.params['task_id']} / {ev.params['model_id']}"
            if (hit := self.saved(ev, output_dir)) is not None:
                logger.info(f"[done before] {label}")
                results[ev] = hit
                by_task.setdefault(ds_key, (task_cfg, {}))[1][
                    ev.params["model_id"]
                ] = hit
                continue
            try:
                if ds_key not in datasets_by_key:
                    datasets_by_key[ds_key] = self._load_dataset(
                        task_cfg, cache_dir
                    )
                dataset = datasets_by_key[ds_key]
                run_dir = (
                    self.run_output_dir(ev, output_dir)
                    if output_dir is not None
                    else None
                )
                if run_dir is not None:
                    shutil.rmtree(run_dir, ignore_errors=True)
                result = self._evaluate_one(
                    task_cfg, model_cfg, dataset, run_dir
                )
            except Exception as exc:
                logger.exception(f"[failed] {label}")
                results[ev] = Result(
                    "failed",
                    {},
                    {"error": str(exc), "error_type": type(exc).__name__},
                )
                continue
            if run_dir is not None:
                _write_json(
                    run_dir / "result.json",
                    {
                        "version": ev.params["version"],
                        "metrics": result.metrics,
                        "metadata": result.metadata,
                    },
                )
            logger.info(f"[done] {label}: {result.metrics}")
            results[ev] = result
            by_task.setdefault(ds_key, (task_cfg, {}))[1][
                ev.params["model_id"]
            ] = result
        if output_dir is not None:
            for ds_key, (task_cfg, task_results) in by_task.items():
                for cand_ev in self.run_configs:
                    cand_key = (
                        cand_ev.params.get("dataset_id"),
                        cand_ev.params["task_id"],
                    )
                    cand_model = cand_ev.params["model_id"]
                    if cand_key == ds_key and cand_model not in task_results:
                        saved_res = self.saved(cand_ev, output_dir)
                        if saved_res is not None:
                            task_results[cand_model] = saved_res
                if len(task_results) >= 2:
                    self._write_task_rank_stability(
                        task_cfg, task_results, output_dir
                    )
        return results

    def _write_task_rank_stability(
        self,
        task: Mapping[str, Any],
        task_results: Mapping[str, Result],
        output_dir: Path,
    ) -> None:
        """Writes per-task Kendall tau-b rank stability across evaluated models."""
        metrics_list = list(task.get("training", {}).get("metrics", ()))
        payload: dict[str, Any] = {
            "task_id": str(task["task"]["id"]),
            "dataset_id": task["task"].get("dataset_id"),
            "mask_rates": list(self.mask_rates),
            "corruption_seed_offset": self.corruption_seed_offset,
            "missing_history_fields": _normalize_missing_history_fields(task),
            "models": sorted(task_results),
            "metrics": {
                m: rank_stability_report(
                    task_results, metric=m, mask_rates=self.mask_rates
                )
                for m in metrics_list
            },
        }
        _write_json(
            self.task_output_dir(task, output_dir) / "rank_stability.json",
            payload,
        )

    @override
    def _evaluate_one(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        dataset: Any,
        output_dir: Path | None,
    ) -> Result:
        """Trains once per split seed and evaluates clean + missing-history curve."""
        task_cfg, split_cfg = task["task"], task["split"]
        task_obj = _resolve(task_cfg["target"])(**task_cfg.get("params", {}))
        split_cls = _resolve(split_cfg["target"])
        split_params = {
            k: v for k, v in split_cfg["params"].items() if k != "seeds"
        }
        sig = inspect.signature(split_cls)
        accepts_seed = "seed" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )

        flat_runs: list[dict[str, float]] = []
        seed_metadata: dict[str, dict[str, Any]] = {}
        used_features: tuple[str, ...] = ()
        for raw_seed in split_cfg["params"]["seeds"]:
            seed = _validate_seed(raw_seed)
            kwargs = dict(split_params)
            if accepts_seed:
                kwargs["seed"] = seed
            split = split_cls(**kwargs)
            parts = dataset.set_task(task_obj, split=split)
            if len(parts) != 3:
                raise ValueError(
                    "MissingHistoryBenchmark expects a 3-way (train, val, test) "
                    f"split, got {len(parts)} parts."
                )
            train, val, test = parts
            artifact_dir = output_dir if self.save_artifacts else None
            if artifact_dir is not None:
                _save_seed_artifacts((train, val, test), artifact_dir / f"seed{seed}")
            report = self._train_and_evaluate_seed(
                task, model, seed, (train, val, test), artifact_dir
            )
            used_features = report.feature_keys
            flat = report.flat_metrics()
            flat_runs.append(flat)
            seed_metadata[str(seed)] = {
                "metrics": {k: _finite_or_none(v) for k, v in flat.items()},
                "missing_history": report.to_dict(),
                "n_train_patients": len(train.patient_to_index),
                "n_val_patients": len(val.patient_to_index),
                "n_test_patients": len(test.patient_to_index),
                "n_train_samples": len(train),
                "n_val_samples": len(val),
                "n_test_samples": len(test),
            }
            gc.collect()

        return Result(
            "success",
            summarize(flat_runs),
            {
                "task_id": str(task_cfg["id"]),
                "dataset_id": task_cfg.get("dataset_id"),
                "model_id": str(model["id"]),
                "mask_rates": list(self.mask_rates),
                "corruption_seed_offset": self.corruption_seed_offset,
                "missing_history_fields": _normalize_missing_history_fields(task),
                "curve_rates": [0.0, *self.mask_rates],
                "feature_keys": list(used_features),
                "seeds": seed_metadata,
            },
        )

    def _train_and_evaluate_seed(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        seed: int,
        parts: tuple[Any, Any, Any],
        artifact_dir: Path | None,
    ) -> MissingHistoryReport:
        """Trains one model on clean ``train`` and evaluates missing-history curve."""
        from pyhealth.datasets import get_dataloader
        from pyhealth.trainer import Trainer
        from pyhealth.utils import set_seed

        train, val, test = parts
        training = deep_merge(task["training"], model.get("training", {}))
        optimizer = training.get("optimizer", {})
        batch_size = int(training["batch_size"])
        field_override = _normalize_missing_history_fields(task)

        trainer_logger = logging.getLogger(Trainer.__module__)
        handlers = list(trainer_logger.handlers)
        try:
            set_seed(seed)
            model_obj = _resolve(model["target"])(
                dataset=train, **model.get("params", {})
            )
            trainer = Trainer(
                model=model_obj,
                metrics=training["metrics"],
                device=self.device,
                enable_logging=artifact_dir is not None,
                output_path=str(artifact_dir) if artifact_dir else None,
                exp_name=f"seed{seed}",
            )
            train_loader = get_dataloader(
                train, batch_size, shuffle=True, seed=seed
            )
            val_loader = get_dataloader(val, batch_size)
            if getattr(model_obj, "fit_outside_trainer", False):
                model_obj.fit(train_loader, val_loader)
            else:
                trainer.train(
                    train_dataloader=train_loader,
                    val_dataloader=val_loader,
                    epochs=training["epochs"],
                    optimizer_class=_resolve(
                        optimizer.get("target", "torch.optim.Adam")
                    ),
                    optimizer_params=optimizer.get("params"),
                    **training.get("trainer", {}),
                )
            return evaluate_missing_history(
                trainer,
                test,
                mask_rates=self.mask_rates,
                seed=seed + self.corruption_seed_offset,
                batch_size=batch_size,
                feature_keys=field_override,
            )
        finally:
            for handler in trainer_logger.handlers:
                if handler not in handlers:
                    trainer_logger.removeHandler(handler)
                    handler.close()
