# Author: Yuzhe Zhao
"""Ground-truth feature-recovery and valid-only faithfulness metrics."""

from __future__ import annotations

import contextlib
import copy
import functools
import io
import itertools
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from .base import _ablate_codes, _is_discrete
from .evaluator import Evaluator
from .utils import (
    SampleClass,
    SampleFilterFn,
    get_model_predictions,
    threshold_sample_filter,
)

if TYPE_CHECKING:
    from ...interpret.methods.base_interpreter import BaseInterpreter
    from ...models.base_model import BaseModel

DEFAULT_RECOVERY_KS: tuple[int, ...] = (1, 3, 5, 10)
_AttributionInput = Tensor | tuple[Any, ...] | Mapping[str, Any]
_MaskInput = Tensor | Mapping[str, Tensor]
_ValidMaskSpec = _MaskInput | str | Callable[[Mapping[str, Any]], Any] | None
_IDENTIFIER_COLUMNS: tuple[str, ...] = ("patient_id", "visit_id", "record_id")
_NEG_INF: float = float("-inf")


class _SafeDatasetView:
    """Schema-only dataset view hiding labels, ground-truth masks, and raw rows."""

    def __init__(self, dataset: Any) -> None:
        for attr_name in (
            "input_schema",
            "output_schema",
            "input_processors",
            "output_processors",
        ):
            setattr(self, attr_name, dict(getattr(dataset, attr_name, {}) or {}))
        self.dataset_name = "DatasetView"
        self.task_name = "TaskView"


def clean_eval_model(model: BaseModel, *, blind_dataset: bool = False) -> BaseModel:
    """Returns an independent hook-free ``eval()`` deepcopy of ``model``.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.metrics.interpretability import clean_eval_model
        >>> from pyhealth.models import MLP
        >>> rows = [{"patient_id": f"p{i}", "x": [1.0, 0.0], "y": i} for i in (0, 1)]
        >>> ds = create_sample_dataset(rows, {"x": "tensor"}, {"y": "binary"})
        >>> mdl = MLP(ds, embedding_dim=4, hidden_dim=4)
        >>> clone = clean_eval_model(mdl.train(), blind_dataset=True)
        >>> clone is not mdl and not clone.training and mdl.dataset is ds
        True
    """
    memo: dict[int, Any] = {}
    if blind_dataset:
        for module in model.modules():
            ds_obj = getattr(module, "dataset", None)
            if ds_obj is not None and not isinstance(ds_obj, _SafeDatasetView):
                memo.setdefault(id(ds_obj), _SafeDatasetView(ds_obj))
    cloned = copy.deepcopy(model, memo)
    hook_attrs = (
        "_forward_hooks",
        "_forward_pre_hooks",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_full_backward_hooks",
    )
    for module in cloned.modules():
        for hook_attr in hook_attrs:
            hooks = getattr(module, hook_attr, None)
            if hooks is not None:
                hooks.clear()
    cloned.eval()
    return cloned


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))

def _validate_k(cutoff: Any) -> int:
    if isinstance(cutoff, bool) or not isinstance(cutoff, int):
        raise TypeError("Cutoff k must be an integer.")
    if cutoff < 1:
        raise ValueError("Cutoff k must be >= 1.")
    return int(cutoff)


def _validate_ks(ks: Sequence[int]) -> tuple[int, ...]:
    if not _is_sequence(ks) or not ks:
        raise ValueError("ks must be a non-empty sequence of positive integers.")
    return tuple(dict.fromkeys(_validate_k(item) for item in ks))


def _validate_percentages(percentages: Sequence[float]) -> tuple[float, ...]:
    if not _is_sequence(percentages) or not percentages:
        raise ValueError("percentages must be a non-empty sequence in (0, 100].")
    validated: list[float] = []
    for raw_pct in percentages:
        if isinstance(raw_pct, bool) or not isinstance(raw_pct, (int, float)):
            raise TypeError("Each percentage must be numeric.")
        pct = float(raw_pct)
        if not math.isfinite(pct) or pct <= 0.0 or pct > 100.0:
            raise ValueError("Each percentage must lie in (0, 100].")
        validated.append(int(pct) if pct.is_integer() else pct)
    return tuple(dict.fromkeys(validated))


def _has_fixed_width_linear(model: Any, key: str, values: Tensor) -> bool:
    """Returns whether ``key`` uses a fixed-width 2D ``nn.Linear`` projection."""
    if values.ndim != 2:
        return False
    for owner in (model, getattr(model, "embedding_model", None)):
        layers = getattr(owner, "embedding_layers", None)
        if isinstance(layers, (nn.ModuleDict, Mapping)) and key in layers:
            return isinstance(layers[key], nn.Linear)
    return False


def _move_to_device(value: Any, device: torch.device, *, clone: bool = False) -> Any:
    if isinstance(value, Tensor):
        return value.to(device).clone() if clone else value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device, clone=clone) for item in value)
    return value


def _is_binary_mask_tensor(tensor: Tensor) -> bool:
    if tensor.dtype == torch.bool or tensor.numel() == 0:
        return True
    detached = tensor.detach()
    if detached.is_complex() or (
        detached.is_floating_point() and not bool(torch.isfinite(detached).all())
    ):
        return False
    return bool(((detached == 0) | (detached == 1)).all())


def _tuple_value_index(raw_tuple: tuple[Any, ...], processor: Any = None) -> int:
    """Identifies the primary value tensor slot in a feature tuple."""
    schema_fn = getattr(processor, "schema", None)
    schema = schema_fn() if callable(schema_fn) else None
    if _is_sequence(schema) and "value" in schema:
        idx = list(schema).index("value")
        if idx < len(raw_tuple) and isinstance(raw_tuple[idx], Tensor):
            return idx
    if (
        len(raw_tuple) >= 2
        and raw_tuple[0] is None
        and isinstance(raw_tuple[1], Tensor)
    ):
        return 1
    if len(raw_tuple) >= 2 and all(isinstance(x, Tensor) for x in raw_tuple[:2]):
        first, second = raw_tuple[0], raw_tuple[1]
        is_mask = _is_binary_mask_tensor(second) and second.ndim == first.ndim
        if first.ndim == 2 and second.shape[:2] == first.shape and not is_mask:
            return 1
    return 0


def _unwrap_value_tensor(value: Any, processor: Any = None) -> Tensor:
    """Extracts the primary ``Tensor`` from a tensor or tuple input."""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, tuple) and value:
        idx = _tuple_value_index(value, processor)
        if idx < len(value) and isinstance(value[idx], Tensor):
            return value[idx]
    raise TypeError(f"Expected a Tensor or feature tuple, got {type(value).__name__}.")


def _replace_value_tensor(
    raw_input: Any, new_values: Tensor, processor: Any = None
) -> Any:
    """Replaces the primary value tensor inside ``raw_input``."""
    if isinstance(raw_input, Tensor):
        return new_values
    if isinstance(raw_input, tuple) and raw_input:
        idx = _tuple_value_index(raw_input, processor)
        items = list(raw_input)
        items[idx] = new_values
        return tuple(items)
    return new_values


def _decode_attribution(raw_attr: Any) -> tuple[Tensor, Tensor | None]:
    if isinstance(raw_attr, Tensor):
        if raw_attr.dtype == torch.bool:
            raise ValueError("Attribution scores cannot be boolean tensors.")
        return raw_attr, None
    if isinstance(raw_attr, tuple) and raw_attr:
        idx = _tuple_value_index(raw_attr)
        if idx < len(raw_attr) and isinstance(raw_attr[idx], Tensor):
            scores = raw_attr[idx]
            if scores.dtype == torch.bool:
                raise ValueError("Attribution scores cannot be boolean tensors.")
            tail = idx + 1
            has_tail = tail < len(raw_attr) and isinstance(raw_attr[tail], Tensor)
            mask = raw_attr[tail] if has_tail else None
            return scores, mask
    raise TypeError(f"Unsupported attribution format: {type(raw_attr).__name__}.")


def _broadcast_bool_mask(
    mask_tensor: Tensor, target_shape: tuple[int, ...], device: torch.device
) -> Tensor:
    if not _is_binary_mask_tensor(mask_tensor):
        raise ValueError("Mask tensor must contain boolean or binary {0, 1} values.")
    trimmed = mask_tensor
    while trimmed.ndim > len(target_shape) and trimmed.shape[-1] == 1:
        trimmed = trimmed.squeeze(-1)
    if trimmed.ndim > len(target_shape):
        raise ValueError("Mask rank exceeds target tensor rank.")
    bool_mask = (trimmed.detach() > 0).to(device=device, dtype=torch.bool)
    padded_shape = (*bool_mask.shape, *([1] * (len(target_shape) - bool_mask.ndim)))
    try:
        return torch.broadcast_to(bool_mask.reshape(padded_shape), target_shape).clone()
    except RuntimeError as exc:
        raise ValueError("Mask shape is incompatible with target tensor.") from exc


def _align_scores_and_mask(
    raw_attr: Any, target_shape: tuple[int, ...], device: torch.device,
    valid_mask_in: Any = None, use_abs: bool = False,
) -> tuple[Tensor, Tensor]:
    """Aligns attribution scores and validity mask onto ``target_shape``."""
    raw_scores, attr_mask = _decode_attribution(raw_attr)
    target_ndim = len(target_shape)
    if min(raw_scores.ndim, target_ndim) < 2 or (
        tuple(raw_scores.shape[:target_ndim]) != target_shape
    ):
        raise ValueError("Attribution shape prefix does not match target shape.")
    score_dtype = torch.float64 if raw_scores.dtype == torch.float64 else torch.float32
    scores = raw_scores.detach().to(device=device, dtype=score_dtype)
    if use_abs:
        scores = scores.abs()
    valid_t = None if valid_mask_in is None else _unwrap_value_tensor(valid_mask_in)
    full_shape = tuple(scores.shape)
    valid_full = (
        torch.ones(full_shape, dtype=torch.bool, device=device)
        if valid_t is None
        else _broadcast_bool_mask(valid_t, full_shape, device)
    )
    if attr_mask is not None:
        valid_full = valid_full & _broadcast_bool_mask(attr_mask, full_shape, device)
    masked_scores = torch.where(valid_full, scores, torch.zeros_like(scores))
    if masked_scores.ndim > target_ndim:
        reduce_dims = tuple(range(target_ndim, masked_scores.ndim))
        return masked_scores.sum(dim=reduce_dims), valid_full.any(dim=reduce_dims)
    return masked_scores, valid_full


def _align_modality(
    raw_attr: Any, gt_mask: Any, valid_mask: Any, use_abs: bool
) -> tuple[Tensor, Tensor, Tensor]:
    device = _decode_attribution(raw_attr)[0].device
    gt_raw = _unwrap_value_tensor(gt_mask)
    if not _is_binary_mask_tensor(gt_raw):
        raise ValueError("ground_truth_mask must be boolean or binary {0, 1}.")
    gt_bool = (gt_raw.detach() > 0).to(device=device, dtype=torch.bool)
    scores, valid_bool = _align_scores_and_mask(
        raw_attr, tuple(gt_bool.shape), device, valid_mask, use_abs
    )
    batch_size = gt_bool.shape[0]
    return (
        scores.reshape(batch_size, -1),
        gt_bool.reshape(batch_size, -1),
        valid_bool.reshape(batch_size, -1),
    )


def _prepare_flat_inputs(
    attributions: _AttributionInput, ground_truth_mask: _MaskInput,
    valid_mask: _MaskInput | None, use_abs: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Prepares concatenated ``(scores, gt_mask, valid_mask)`` across modalities."""
    if not isinstance(attributions, Mapping):
        if isinstance(ground_truth_mask, Mapping) or isinstance(valid_mask, Mapping):
            raise TypeError("Mapping masks require Mapping attributions.")
        attributions = {"_0": attributions}
    if not attributions:
        raise ValueError("attributions mapping cannot be empty.")
    if isinstance(ground_truth_mask, Mapping):
        if not ground_truth_mask:
            raise ValueError("ground_truth_mask mapping cannot be empty.")
        if set(ground_truth_mask) - set(attributions):
            raise KeyError("ground_truth_mask has keys absent from attributions.")
        keys = sorted(attributions)
        gt_map: dict[str, Any] = dict(ground_truth_mask)
    elif len(attributions) == 1:
        keys = [next(iter(attributions))]
        gt_map = {keys[0]: ground_truth_mask}
    else:
        raise TypeError("Multi-modality attributions require a ground_truth_mask dict.")

    if valid_mask is None or isinstance(valid_mask, Mapping):
        valid_map: dict[str, Any] = dict(valid_mask or {})
    elif len(keys) == 1:
        valid_map = {keys[0]: valid_mask}
    else:
        raise TypeError("Multi-modality attributions require a valid_mask dict.")

    for key in keys:
        if key not in gt_map:
            score_tensor = _decode_attribution(attributions[key])[0]
            gt_map[key] = torch.zeros(
                score_tensor.shape[:2], dtype=torch.bool, device=score_tensor.device
            )
    aligned = [
        _align_modality(attributions[k], gt_map[k], valid_map.get(k), use_abs)
        for k in keys
    ]
    if len({item[0].shape[0] for item in aligned}) != 1:
        raise ValueError("All modalities must share the same batch size.")
    ref_dev = aligned[0][0].device
    return (
        torch.cat([item[0].to(ref_dev) for item in aligned], dim=1),
        torch.cat([item[1].to(ref_dev) for item in aligned], dim=1),
        torch.cat([item[2].to(ref_dev) for item in aligned], dim=1),
    )


def _compute_prf_at_ks(
    attributions: _AttributionInput, ground_truth_mask: _MaskInput,
    ks: Sequence[int], valid_mask: _MaskInput | None = None, use_abs: bool = False,
) -> dict[int, tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Computes tie-aware ``(precision, recall, f1, eligible)`` per cutoff."""
    cutoffs = _validate_ks(ks)
    scores, gt_mask, valid = _prepare_flat_inputs(
        attributions, ground_truth_mask, valid_mask, use_abs
    )
    batch_size, width = scores.shape
    device = scores.device
    valid_gt = gt_mask & valid
    clean_scores = torch.where(
        valid,
        torch.nan_to_num(scores, nan=_NEG_INF, neginf=_NEG_INF),
        torch.full_like(scores, _NEG_INF),
    )
    valid_counts = valid.sum(dim=1)
    pos_counts = valid_gt.sum(dim=1)
    eligible = (valid_counts > 0) & (pos_counts > 0)
    has_elig = bool(eligible.any())
    sorted_elig = (
        torch.sort(clean_scores[eligible], dim=1, descending=True)[0]
        if has_elig
        else clean_scores[:0]
    )
    results: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    for cutoff in cutoffs:
        precision = torch.zeros(batch_size, dtype=torch.float32, device=device)
        recall = torch.zeros(batch_size, dtype=torch.float32, device=device)
        f1_score = torch.zeros(batch_size, dtype=torch.float32, device=device)
        if has_elig:
            eff_k = valid_counts[eligible].clamp(max=min(cutoff, width))
            threshold = sorted_elig.gather(1, (eff_k - 1).unsqueeze(1))
            elig_valid = valid[eligible]
            elig_gt = valid_gt[eligible]
            elig_scores = clean_scores[eligible]
            above = elig_valid & (elig_scores > threshold)
            tied = elig_valid & (elig_scores == threshold)
            rem_slots = (eff_k.float() - above.sum(dim=1).float()).clamp(min=0.0)
            tied_frac = (elig_gt & tied).sum(dim=1).float() / tied.sum(
                dim=1
            ).float().clamp(min=1.0)
            expected_tp = (elig_gt & above).sum(dim=1).float() + rem_slots * tied_frac
            prec_elig = expected_tp / eff_k.float()
            rec_elig = expected_tp / pos_counts[eligible].float()
            denom = prec_elig + rec_elig
            f1_score[eligible] = torch.where(
                denom > 0,
                2.0 * prec_elig * rec_elig / denom.clamp(min=1e-12),
                torch.zeros_like(prec_elig),
            )
            precision[eligible] = prec_elig
            recall[eligible] = rec_elig
        results[cutoff] = (precision, recall, f1_score, eligible.clone())
    return results


def _cutoff_metric(
    metric_index: int, attributions: _AttributionInput, ground_truth_mask: _MaskInput,
    k: int, valid_mask: _MaskInput | None, use_abs: bool,
) -> tuple[Tensor, Tensor]:
    cutoff = _validate_k(k)
    entry = _compute_prf_at_ks(
        attributions, ground_truth_mask, (cutoff,), valid_mask, use_abs
    )[cutoff]
    return entry[metric_index], entry[3]


def precision_at_k(
    attributions: _AttributionInput, ground_truth_mask: _MaskInput, k: int,
    valid_mask: _MaskInput | None = None, use_abs: bool = False,
) -> tuple[Tensor, Tensor]:
    """Tie-aware, padding-safe per-sample Precision@k.

    Examples:
        >>> import torch
        >>> from pyhealth.metrics.interpretability import precision_at_k
        >>> a, g = torch.tensor([[0.9, 0.2, 0.8]]), torch.tensor([[True, False, True]])
        >>> [t.tolist() for t in precision_at_k(a, g, 2)]
        [[1.0], [True]]
    """
    return _cutoff_metric(0, attributions, ground_truth_mask, k, valid_mask, use_abs)


def recall_at_k(
    attributions: _AttributionInput, ground_truth_mask: _MaskInput, k: int,
    valid_mask: _MaskInput | None = None, use_abs: bool = False,
) -> tuple[Tensor, Tensor]:
    """Tie-aware, padding-safe per-sample Recall@k.

    Examples:
        >>> import torch
        >>> from pyhealth.metrics.interpretability import recall_at_k
        >>> a, g = torch.tensor([[0.9, 0.1, 0.8]]), torch.tensor([[True, False, True]])
        >>> [t.tolist() for t in recall_at_k(a, g, 1)]
        [[0.5], [True]]
    """
    return _cutoff_metric(1, attributions, ground_truth_mask, k, valid_mask, use_abs)


def f1_at_k(
    attributions: _AttributionInput, ground_truth_mask: _MaskInput, k: int,
    valid_mask: _MaskInput | None = None, use_abs: bool = False,
) -> tuple[Tensor, Tensor]:
    """Tie-aware, padding-safe per-sample F1@k.

    Examples:
        >>> import torch
        >>> from pyhealth.metrics.interpretability import f1_at_k
        >>> a, g = torch.tensor([[0.9, 0.2, 0.8]]), torch.tensor([[True, False, True]])
        >>> [t.tolist() for t in f1_at_k(a, g, 2)]
        [[1.0], [True]]
    """
    return _cutoff_metric(2, attributions, ground_truth_mask, k, valid_mask, use_abs)


class FeatureRecoveryMetric:
    """Batch evaluator computing Precision@k, Recall@k, and F1@k across cutoffs.

    Examples:
        >>> import torch
        >>> from pyhealth.metrics.interpretability import FeatureRecoveryMetric
        >>> out = FeatureRecoveryMetric(ks=(1, 2)).compute(
        ...     {"codes": torch.tensor([[0.8, 0.1, 0.9]])},
        ...     torch.tensor([[True, False, True]]),
        ... )
        >>> round(float(out["recall@2"][0][0]), 4)
        1.0
    """

    def __init__(
        self, ks: Sequence[int] = DEFAULT_RECOVERY_KS, use_abs: bool = False
    ) -> None:
        self.ks = _validate_ks(ks)
        self.use_abs = bool(use_abs)

    def compute(
        self,
        attributions: _AttributionInput,
        ground_truth_mask: _MaskInput,
        valid_mask: _MaskInput | None = None,
    ) -> dict[str, tuple[Tensor, Tensor]]:
        """Returns ``{metric@k: (per_sample_scores, eligible_mask)}``."""
        by_k = _compute_prf_at_ks(
            attributions, ground_truth_mask, self.ks, valid_mask, self.use_abs
        )
        names = ("precision", "recall", "f1")
        return {
            f"{name}@{cutoff}": (by_k[cutoff][idx], by_k[cutoff][3])
            for cutoff in self.ks
            for idx, name in enumerate(names)
        }


def _is_aux_mask(
    key: str, feature_keys: set[str], processors: Mapping[str, Any]
) -> bool:
    return key.endswith("_mask") and key not in feature_keys and key not in processors


def _collate_with_sidecars(
    base_collate: Callable[[list[Any]], Any], sidecar_candidates: set[str],
    feature_keys: set[str], processors: Mapping[str, Any], batch: list[Any],
) -> Any:
    """Preserves optional masks and pre-padding shapes across all batch rows."""
    if not (
        isinstance(batch, list) and batch and all(isinstance(r, Mapping) for r in batch)
    ):
        return base_collate(batch)
    all_keys: list[str] = list(dict.fromkeys(k for row in batch for k in row))
    sidecar_keys = {
        key
        for key in all_keys
        if (
            key in sidecar_candidates
            or _is_aux_mask(key, feature_keys, processors)
            or (key not in feature_keys and not all(key in row for row in batch))
        )
    }

    raw_shapes: dict[str, list[tuple[int, ...] | None]] = {}
    for key in all_keys:
        if key in sidecar_keys or (feature_keys and key not in feature_keys):
            continue
        proc = processors.get(key)
        shapes: list[tuple[int, ...] | None] = []
        for row in batch:
            shape = None
            with contextlib.suppress(TypeError):
                shape = tuple(_unwrap_value_tensor(row.get(key), proc).shape)
            shapes.append(shape)
        if any(item is not None for item in shapes):
            raw_shapes[key] = shapes

    stripped_rows = [
        {k: v for k, v in row.items() if k not in sidecar_keys} for row in batch
    ]
    collated = dict(base_collate(stripped_rows))
    sidecar_map: dict[str, list[Any]] = {}
    for key in sidecar_keys:
        if any(key in row for row in batch):
            values = [row.get(key) for row in batch]
            sidecar_map[key] = values
            if key not in collated:
                collated[key] = values
    collated["_ph_sidecar_masks"] = sidecar_map
    collated["_ph_raw_shapes"] = raw_shapes
    return collated


def _wrap_dataloader(
    dataloader: Iterable[Mapping[str, Any]], valid_mask_col: str | None,
    mask_key: str, feature_keys: set[str], processors: Mapping[str, Any],
) -> Iterable[Mapping[str, Any]]:
    if not isinstance(dataloader, torch.utils.data.DataLoader):
        return dataloader
    base_collate = dataloader.collate_fn
    if base_collate is None:
        return dataloader
    sidecars = {mask_key, *((valid_mask_col,) if valid_mask_col else ())}
    shallow_loader = copy.copy(dataloader)
    shallow_loader.collate_fn = functools.partial(
        _collate_with_sidecars, base_collate, sidecars, feature_keys, processors
    )
    return shallow_loader


def _to_mask_tensor(item: Any, device: torch.device) -> Tensor:
    raw = item if isinstance(item, Tensor) else torch.as_tensor(item)
    if not _is_binary_mask_tensor(raw):
        raise ValueError("Mask entries must be boolean or binary {0, 1}.")
    return (raw.detach() > 0).to(device=device, dtype=torch.bool)


def _pad_one_mask(
    mask: Tensor, target_subshape: tuple[int, ...], device: torch.device,
    raw_subshape: tuple[int, ...] | None = None,
) -> Tensor:
    trimmed = mask
    while trimmed.ndim > len(target_subshape) and trimmed.shape[-1] == 1:
        trimmed = trimmed.squeeze(-1)
    if trimmed.ndim == 0:
        return torch.full(
            target_subshape, bool(trimmed.item()), dtype=torch.bool, device=device
        )
    if trimmed.ndim > len(target_subshape):
        raise ValueError("Sample mask rank exceeds feature tensor rank.")
    if raw_subshape is not None and len(raw_subshape) >= trimmed.ndim:
        sample_target = raw_subshape[: trimmed.ndim]
        if 0 not in sample_target and all(
            s in (1, d) for s, d in zip(trimmed.shape, sample_target)
        ):
            trimmed = trimmed.expand(sample_target).clone()
    effective_shape = target_subshape[: trimmed.ndim]
    out = torch.zeros(effective_shape, dtype=torch.bool, device=device)
    for axis, (src_dim, dst_dim) in enumerate(zip(trimmed.shape, effective_shape)):
        if src_dim > dst_dim:
            if bool(trimmed.narrow(axis, dst_dim, src_dim - dst_dim).any()):
                raise ValueError("Sample mask exceeds collated feature length.")
            trimmed = trimmed.narrow(axis, 0, dst_dim)
    if trimmed.numel() > 0 and out.numel() > 0:
        out[tuple(slice(0, dim) for dim in trimmed.shape)] = trimmed
    if len(effective_shape) < len(target_subshape):
        pad_ones = (1,) * (len(target_subshape) - len(effective_shape))
        return out.reshape(*effective_shape, *pad_ones).expand(target_subshape).clone()
    return out


def _coerce_modality_mask(
    raw_mask: Any, target_shape: tuple[int, ...],
    raw_shapes: Sequence[tuple[int, ...] | None] | None, device: torch.device,
    *, default_missing: bool,
) -> tuple[Tensor, Tensor]:
    """Coerces a tensor or per-sample mask list into ``(mask, row_present)``."""
    batch_size = target_shape[0]
    all_rows = torch.ones(batch_size, dtype=torch.bool, device=device)
    if isinstance(raw_mask, Tensor) or not (
        _is_sequence(raw_mask) and not isinstance(raw_mask, tuple)
    ):
        mask_t = _to_mask_tensor(raw_mask, device)
        return _broadcast_bool_mask(mask_t, target_shape, device), all_rows
    if len(raw_mask) != batch_size:
        raise ValueError("Per-sample mask list length does not match batch size.")
    subshape = target_shape[1:]
    rows: list[Tensor] = []
    present: list[bool] = []
    for idx, item in enumerate(raw_mask):
        raw_sub = raw_shapes[idx] if raw_shapes and idx < len(raw_shapes) else None
        if item is None:
            present.append(False)
            rows.append(
                torch.full(subshape, default_missing, dtype=torch.bool, device=device)
            )
        else:
            present.append(True)
            rows.append(
                _pad_one_mask(_to_mask_tensor(item, device), subshape, device, raw_sub)
            )
    present_t = torch.tensor(present, dtype=torch.bool, device=device)
    return torch.stack(rows, dim=0), present_t


def _parse_mask_spec(
    raw_spec: Any, shapes: Mapping[str, tuple[int, ...]],
    raw_shapes: Mapping[str, list[tuple[int, ...] | None]], device: torch.device,
    *, default_missing: bool,
) -> dict[str, tuple[Tensor, Tensor]]:
    if _is_sequence(raw_spec) and any(isinstance(x, Mapping) for x in raw_spec):
        if not default_missing and any(x is None for x in raw_spec):
            raise KeyError("Missing ground-truth mask in batch sample.")
        raw_spec = {
            key: [x.get(key) if isinstance(x, Mapping) else None for x in raw_spec]
            for key in shapes
        }
        raw_spec = {k: v for k, v in raw_spec.items() if any(x is not None for x in v)}
    if isinstance(raw_spec, Mapping):
        out: dict[str, tuple[Tensor, Tensor]] = {}
        for key, sub_val in raw_spec.items():
            if sub_val is None:
                continue
            if key not in shapes:
                raise KeyError(f"Unknown feature key {key!r} in mask.")
            out[key] = _coerce_modality_mask(
                sub_val, shapes[key], raw_shapes.get(key), device,
                default_missing=default_missing,
            )
        return out
    if (
        not default_missing
        and _is_sequence(raw_spec)
        and any(x is None for x in raw_spec)
    ):
        raise KeyError("Missing ground-truth mask in batch sample.")
    if len(shapes) != 1:
        raise TypeError("Multi-modality inputs require a dict mask.")
    only_k = next(iter(shapes))
    return {
        only_k: _coerce_modality_mask(
            raw_spec, shapes[only_k], raw_shapes.get(only_k), device,
            default_missing=default_missing,
        )
    }


def _infer_gt_rank(
    raw_gt: Any, key: str, full_ndim: int,
    mask_ranks: Mapping[str, int] | None, device: torch.device,
) -> int:
    if mask_ranks and key in mask_ranks:
        return max(2, min(full_ndim, mask_ranks[key]))
    sub = raw_gt.get(key) if isinstance(raw_gt, Mapping) else raw_gt
    if isinstance(sub, Tensor):
        return max(2, min(full_ndim, sub.ndim))
    if _is_sequence(sub) and not isinstance(sub, tuple):
        for item in sub:
            cand = item.get(key) if isinstance(item, Mapping) else item
            if cand is not None:
                return max(2, min(full_ndim, _to_mask_tensor(cand, device).ndim + 1))
    return min(full_ndim, 2)


def _collate_ground_truth_mask(
    raw_gt: Any, shapes: Mapping[str, tuple[int, ...]],
    raw_shapes: Mapping[str, list[tuple[int, ...] | None]],
    mask_ranks: Mapping[str, int] | None, device: torch.device,
) -> dict[str, Tensor]:
    """Collates tensor, mapping, or per-sample ground-truth masks onto ``device``."""
    gt_shapes = {
        k: shape[: _infer_gt_rank(raw_gt, k, len(shape), mask_ranks, device)]
        for k, shape in shapes.items()
    }
    parsed = _parse_mask_spec(
        raw_gt, gt_shapes, raw_shapes, device, default_missing=False
    )
    return {
        k: parsed[k][0]
        if k in parsed
        else torch.zeros(gt_shapes[k], dtype=torch.bool, device=device)
        for k in shapes
    }


def _resolve_explicit_valid_masks(
    valid_mask_spec: _ValidMaskSpec, batch: Mapping[str, Any],
    shapes: Mapping[str, tuple[int, ...]],
    raw_shapes: Mapping[str, list[tuple[int, ...] | None]],
    mask_key: str, device: torch.device,
) -> dict[str, tuple[Tensor, Tensor]]:
    """Resolves explicit validity masks and ``<feature>_mask`` columns."""
    sidecars: Mapping[str, Any] = batch.get("_ph_sidecar_masks") or {}
    resolved: dict[str, tuple[Tensor, Tensor]] = {}

    def _merge(key: str, mask_val: Tensor, row_flags: Tensor) -> None:
        if key in resolved:
            prev_mask, prev_rows = resolved[key]
            resolved[key] = (prev_mask & mask_val, prev_rows | row_flags)
        else:
            resolved[key] = (mask_val, row_flags)

    for key, shape in shapes.items():
        aux_col = f"{key}_mask"
        if aux_col == mask_key or aux_col in shapes:
            continue
        aux_val = sidecars.get(aux_col, batch.get(aux_col))
        if aux_val is not None:
            m_val, r_flags = _coerce_modality_mask(
                aux_val, shape, raw_shapes.get(key), device, default_missing=True
            )
            _merge(key, m_val, r_flags)

    raw_spec: Any = None
    if callable(valid_mask_spec):
        clean_view = {
            k: v for k, v in batch.items() if k != mask_key and not k.startswith("_ph_")
        }
        raw_spec = valid_mask_spec(clean_view)
    elif isinstance(valid_mask_spec, str):
        raw_spec = sidecars.get(valid_mask_spec, batch.get(valid_mask_spec))
        if raw_spec is None:
            raise KeyError(f"Validity mask column {valid_mask_spec!r} not in batch.")
    else:
        raw_spec = valid_mask_spec

    if raw_spec is None:
        return resolved
    parsed = _parse_mask_spec(
        raw_spec, shapes, raw_shapes, device, default_missing=True
    )
    for key, (m_val, r_flags) in parsed.items():
        _merge(key, m_val, r_flags)
    return resolved


def _infer_batch_validity(
    feature_inputs: Mapping[str, Any],
    raw_shapes: Mapping[str, list[tuple[int, ...] | None]],
    explicit_masks: Mapping[str, tuple[Tensor, Tensor]],
    processors: Mapping[str, Any], model: Any, device: torch.device,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Computes per-modality boolean validity masks and zero-masked inputs."""
    valid_map: dict[str, Tensor] = {}
    clean_inputs: dict[str, Any] = {}
    for key, raw_input in feature_inputs.items():
        proc = processors.get(key)
        values = _unwrap_value_tensor(raw_input, proc).to(device)
        full_shape = tuple(values.shape)
        batch_size = full_shape[0]
        bounds = torch.ones(full_shape, dtype=torch.bool, device=device)
        per_row_shapes = raw_shapes.get(key)
        if per_row_shapes is not None:
            for row_idx, row_shape in enumerate(per_row_shapes):
                if row_shape is None:
                    continue
                for axis, dim_len in enumerate(row_shape):
                    target_axis = axis + 1
                    if target_axis < values.ndim and dim_len < full_shape[target_axis]:
                        bounds[row_idx].narrow(
                            axis, dim_len, full_shape[target_axis] - dim_len
                        ).fill_(False)

        is_fixed_2d = _has_fixed_width_linear(model, key, values)
        tok_fn = getattr(proc, "is_token", None)
        is_tok = bool(tok_fn()) if callable(tok_fn) else _is_discrete(values)
        if is_tok:
            auto_valid = bounds & (values != 0)
        elif per_row_shapes is not None or is_fixed_2d:
            auto_valid = bounds.clone()
        elif values.ndim >= 3:
            step_nonzero = (values.abs().sum(dim=-1, keepdim=True) != 0).expand(
                full_shape
            )
            auto_valid = bounds & step_nonzero
        else:
            auto_valid = bounds.clone()

        if isinstance(raw_input, tuple) and len(raw_input) >= 2:
            val_idx = _tuple_value_index(raw_input, proc)
            tail_idx = val_idx + 1
            if tail_idx < len(raw_input) and isinstance(raw_input[tail_idx], Tensor):
                tup_mask = raw_input[tail_idx]
                if _is_binary_mask_tensor(tup_mask) and tup_mask.ndim <= values.ndim:
                    auto_valid = auto_valid & _broadcast_bool_mask(
                        tup_mask, full_shape, device
                    )

        if key in explicit_masks:
            exp_mask, exp_rows = explicit_masks[key]
            row_view = exp_rows.view(batch_size, *([1] * (values.ndim - 1)))
            valid = torch.where(row_view, bounds & exp_mask, auto_valid)
        else:
            valid = auto_valid

        valid_map[key] = valid
        clean_vals = torch.where(valid, values, torch.zeros_like(values))
        clean_inputs[key] = _replace_value_tensor(
            _move_to_device(raw_input, device, clone=True), clean_vals, proc
        )
    return valid_map, clean_inputs


def _interpreter_nodes(interpreter: Any) -> list[Any]:
    nodes: list[Any] = [interpreter]
    for attr_name in ("experts", "interpreters"):
        children = getattr(interpreter, attr_name, None)
        if _is_sequence(children):
            nodes.extend(children)
    return nodes


@contextlib.contextmanager
def _blind_interpreter_context(interpreter: Any):
    """Temporarily binds ``interpreter`` (and child experts) to blinded model clones."""
    from ...models.base_model import BaseModel

    saved_models: list[tuple[Any, Any]] = []
    memo: dict[int, BaseModel] = {}
    try:
        for node in _interpreter_nodes(interpreter):
            orig_model = getattr(node, "model", None)
            if isinstance(orig_model, BaseModel):
                key = id(orig_model)
                if key not in memo:
                    memo[key] = clean_eval_model(orig_model, blind_dataset=True)
                saved_models.append((node, orig_model))
                node.model = memo[key]
        yield
    finally:
        for node, orig_model in reversed(saved_models):
            node.model = orig_model


def _read_token_dict(obj: Any, attr_name: str) -> dict[str, float] | None:
    raw = getattr(obj, attr_name, None)
    if callable(raw):
        raw = raw()
    if not isinstance(raw, Mapping):
        return None
    parsed = {
        str(k): float(v)
        for k, v in raw.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    return parsed or None


def _collect_row_lengths(
    inputs: Mapping[str, Any], valid_map: Mapping[str, Tensor],
    processors: Mapping[str, Any], model: Any,
) -> dict[str, tuple[list[int], int]]:
    lengths_map: dict[str, tuple[list[int], int]] = {}
    for key, raw_in in inputs.items():
        values = _unwrap_value_tensor(raw_in, processors.get(key))
        if values.ndim < 2 or _has_fixed_width_linear(model, key, values):
            continue
        batch_size, seq_len = int(values.shape[0]), int(values.shape[1])
        if seq_len <= 1:
            continue
        valid_mask = valid_map[key]
        lengths = [
            int(step_valid.nonzero(as_tuple=False)[-1, 0].item()) + 1
            if bool((step_valid := valid_mask[idx].reshape(seq_len, -1).any(-1)).any())
            else 1
            for idx in range(batch_size)
        ]
        if any(length < seq_len for length in lengths):
            lengths_map[key] = (lengths, seq_len)
    return lengths_map


def _slice_row_item(
    value: Any, row_idx: int, keep_len: int | None, seq_len: int, device: torch.device
) -> Any:
    if isinstance(value, tuple):
        return tuple(
            _slice_row_item(sub, row_idx, keep_len, seq_len, device) for sub in value
        )
    if not isinstance(value, Tensor):
        return value
    row_tensor = value[row_idx : row_idx + 1].to(device)
    if keep_len is not None and row_tensor.ndim >= 2 and row_tensor.shape[1] == seq_len:
        return row_tensor[:, :keep_len].clone()
    return row_tensor.clone()


def _call_with_token_tracking(
    interpreter: Any, fn: Callable[[], Any], usage_totals: dict[str, float]
) -> tuple[Any, bool]:
    holders = _interpreter_nodes(interpreter)
    before = [_read_token_dict(obj, "token_usage") for obj in holders]
    output = fn()
    found = False
    for idx, obj in enumerate(holders):
        delta = _read_token_dict(obj, "last_usage")
        if (
            delta is None
            and (after := _read_token_dict(obj, "token_usage")) is not None
        ):
            prev = before[idx] or {}
            delta = {k: max(0.0, v - prev.get(k, 0.0)) for k, v in after.items()}
        if delta:
            for key, val in delta.items():
                usage_totals[key] = usage_totals.get(key, 0.0) + float(val)
            found = True
            if idx == 0:
                break
    return output, found


def _invoke_interpreter(
    interpreter: Any, clean_inputs: Mapping[str, Any], target_vec: Tensor | None,
    feature_keys: Sequence[str], valid_map: Mapping[str, Tensor],
    processors: Mapping[str, Any], model: Any, device: torch.device,
    usage_totals: dict[str, float],
) -> tuple[Any, bool]:
    """Runs ``interpreter.attribute`` with blinding and ragged-perturbation safety."""
    attr_fn = getattr(interpreter, "attribute", interpreter)
    is_perturbation = any(
        hasattr(node, "max_coalitions") or hasattr(node, "n_samples")
        for node in _interpreter_nodes(interpreter)
    )
    row_lengths = (
        _collect_row_lengths(clean_inputs, valid_map, processors, model)
        if is_perturbation
        else {}
    )
    mixed_targets = (
        target_vec is not None
        and target_vec.numel() > 1
        and not bool((target_vec == target_vec[0]).all())
    )

    with _blind_interpreter_context(interpreter):
        if not row_lengths and not mixed_targets:
            call_kw = {
                k: _move_to_device(v, device, clone=True)
                for k, v in clean_inputs.items()
            }
            if target_vec is not None and target_vec.numel() > 0:
                call_kw["target_class_idx"] = int(target_vec[0].item())
            return _call_with_token_tracking(
                interpreter, lambda: attr_fn(**call_kw), usage_totals
            )
        first_val = _unwrap_value_tensor(
            clean_inputs[feature_keys[0]], processors.get(feature_keys[0])
        )
        batch_size = int(first_val.shape[0])
        per_row_maps: list[dict[str, Tensor]] = []
        any_tokens = False
        for row_idx in range(batch_size):
            row_kw = {
                k: _slice_row_item(
                    v,
                    row_idx,
                    *(row_lengths[k][0][row_idx], row_lengths[k][1])
                    if k in row_lengths
                    else (None, -1),
                    device,
                )
                for k, v in clean_inputs.items()
            }
            if target_vec is not None:
                row_kw["target_class_idx"] = int(target_vec[row_idx].item())
            raw_out, used = _call_with_token_tracking(
                interpreter, lambda kw=row_kw: attr_fn(**kw), usage_totals
            )
            any_tokens = any_tokens or used
            row_dict = (
                dict(raw_out)
                if isinstance(raw_out, Mapping)
                else {feature_keys[0]: raw_out}
            )
            padded_row: dict[str, Tensor] = {}
            for key in feature_keys:
                full_t = _unwrap_value_tensor(clean_inputs[key], processors.get(key))
                target_len = int(full_t.shape[1])
                scores = _decode_attribution(row_dict[key])[0].to(device)
                if scores.ndim >= 2 and scores.shape[1] != target_len:
                    pad_s = (scores.shape[0], target_len, *scores.shape[2:])
                    padded = torch.zeros(pad_s, dtype=scores.dtype, device=device)
                    padded[:, : scores.shape[1]] = scores
                    scores = padded
                padded_row[key] = scores
            per_row_maps.append(padded_row)
        merged = {
            key: torch.cat([row_map[key] for row_map in per_row_maps], dim=0)
            for key in feature_keys
        }
        return merged, any_tokens


def _select_valid_top_masks(
    scores_map: Mapping[str, Tensor],
    valid_map: Mapping[str, Tensor],
    percentage: float,
    faith_mask: Tensor,
) -> tuple[list[dict[str, Tensor]], list[int]]:
    """Builds position-neutral top-percentage valid masks averaged across ties."""
    keys = list(scores_map)
    batch_size = int(scores_map[keys[0]].shape[0])
    quantile = min(max(1.0 - (float(percentage) / 100.0), 0.0), 1.0)
    per_mod: dict[str, list[list[Tensor]]] = {k: [] for k in keys}
    for key, scores in scores_map.items():
        valid = valid_map[key]
        for idx in range(batch_size):
            row_valid = valid[idx].flatten()
            if not bool(faith_mask[idx]) or not bool(row_valid.any()):
                per_mod[key].append([torch.zeros_like(valid[idx], dtype=torch.bool)])
                continue
            valid_vals = torch.nan_to_num(
                scores[idx].flatten()[row_valid], nan=_NEG_INF, neginf=_NEG_INF
            )
            num_valid = int(valid_vals.numel())
            count = min(
                num_valid, max(1, num_valid - math.ceil(quantile * (num_valid - 1)))
            )
            sorted_vals, _ = torch.sort(valid_vals, descending=True)
            thresh = sorted_vals[count - 1]
            above = valid_vals > thresh
            tied = valid_vals == thresh
            rem = count - int(above.sum().item())
            num_tied = int(tied.sum().item())
            if rem == num_tied:
                chosen_list = [above | tied]
            else:
                tied_idx = tied.nonzero(as_tuple=False).squeeze(-1)
                if math.comb(num_tied, rem) <= 16:
                    combos = list(itertools.combinations(range(num_tied), rem))
                elif num_tied <= 64:
                    combos = [
                        tuple((m + j) % num_tied for j in range(rem))
                        for m in range(num_tied)
                    ]
                else:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(17 + num_tied * 131 + rem)
                    combos = [
                        tuple(torch.randperm(num_tied, generator=gen)[:rem].tolist())
                        for _ in range(16)
                    ]
                chosen_list = []
                for combo in combos:
                    chosen = above.clone()
                    chosen[tied_idx[list(combo)]] = True
                    chosen_list.append(chosen)
            row_masks: list[Tensor] = []
            for chosen in chosen_list:
                flat_mask = torch.zeros_like(row_valid)
                flat_mask[row_valid] = chosen
                row_masks.append(flat_mask.reshape(valid[idx].shape))
            per_mod[key].append(row_masks)
    sample_dicts: list[list[dict[str, Tensor]]] = []
    for idx in range(batch_size):
        lists = [per_mod[k][idx] for k in keys]
        if math.prod(len(x) for x in lists) <= 16:
            sample_dicts.append(
                [dict(zip(keys, prod)) for prod in itertools.product(*lists)]
            )
        else:
            n_d = max(len(x) for x in lists)
            sample_dicts.append(
                [
                    {k: per_mod[k][idx][d % len(per_mod[k][idx])] for k in keys}
                    for d in range(n_d)
                ]
            )
    counts = [len(sd) for sd in sample_dicts]
    batch_draws = [
        {
            k: torch.stack(
                [sample_dicts[i][min(d, counts[i] - 1)][k] for i in range(batch_size)],
                dim=0,
            )
            for k in keys
        }
        for d in range(max(counts))
    ]
    return batch_draws, counts


def _compute_float_stats(
    feature_inputs: Mapping[str, Any], valid_map: Mapping[str, Tensor],
    processors: Mapping[str, Any],
) -> dict[str, tuple[Tensor, Tensor]]:
    """Computes coordinate-wise valid batch means and stds for float features."""
    stats: dict[str, tuple[Tensor, Tensor]] = {}
    for key, raw_input in feature_inputs.items():
        values = _unwrap_value_tensor(raw_input, processors.get(key))
        if not values.is_floating_point():
            continue
        valid = valid_map[key].to(device=values.device, dtype=torch.bool)
        valid_float = valid.to(dtype=values.dtype)
        valid_sum = torch.where(valid, values, torch.zeros_like(values)).sum(
            dim=0, keepdim=True
        )
        valid_count = valid_float.sum(dim=0, keepdim=True)
        coord_mean = valid_sum / valid_count.clamp(min=1.0)
        valid_entries = values[valid]
        coord_std = (
            valid_entries.std() if valid_entries.numel() >= 2 else values.new_zeros(())
        )
        stats[key] = (coord_mean, coord_std)
    return stats


def _apply_valid_ablation(
    inputs: Mapping[str, Any], remove_masks: Mapping[str, Tensor],
    valid_map: Mapping[str, Tensor], float_stats: Mapping[str, tuple[Tensor, Tensor]],
    processors: Mapping[str, Any], strategy: str,
) -> dict[str, Any]:
    """Applies valid-only feature removal using ``zero``, ``mean``, or ``noise``."""
    ablated: dict[str, Any] = {}
    for key, raw_input in inputs.items():
        if key not in remove_masks:
            ablated[key] = raw_input
            continue
        proc = processors.get(key)
        values = _unwrap_value_tensor(raw_input, proc)
        valid = valid_map[key]
        remove_bool = remove_masks[key] & valid
        if _is_discrete(values):
            updated = _ablate_codes(values, remove_bool)
        elif strategy == "zero":
            updated = torch.where(remove_bool, torch.zeros_like(values), values)
        elif strategy == "mean":
            coord_mean = float_stats[key][0].expand_as(values)
            updated = torch.where(remove_bool, coord_mean, values)
        elif strategy == "noise":
            coord_std = float_stats[key][1]
            noisy = values + torch.randn_like(values) * coord_std
            updated = torch.where(remove_bool, noisy, values)
        else:
            raise ValueError(f"Unknown ablation strategy: {strategy!r}.")
        ablated[key] = _replace_value_tensor(raw_input, updated, proc)
    return ablated


def _evaluate_faithfulness_batch(
    evaluator: Evaluator, eval_model: BaseModel, clean_inputs: Mapping[str, Any],
    attr_map: Mapping[str, Any], valid_map: Mapping[str, Tensor],
    processors: Mapping[str, Any], percentages: Sequence[float],
    use_abs: bool, target_idx: Tensor | None,
) -> tuple[dict[str, Tensor], dict[str, dict[float, Tensor]], Tensor]:
    """Computes valid-only comprehensiveness and sufficiency on one batch."""
    classifier_type = evaluator.metrics["comprehensiveness"].classifier_type
    strategy = evaluator.ablation_strategy
    first_val = _unwrap_value_tensor(
        next(iter(clean_inputs.values())),
        processors.get(next(iter(clean_inputs))),
    )
    batch_size = int(first_val.shape[0])
    device = first_val.device
    aligned_attrs = {
        key: _align_scores_and_mask(
            attr_map[key],
            tuple(_unwrap_value_tensor(clean_inputs[key], processors.get(key)).shape),
            device,
            valid_map[key],
            use_abs,
        )[0]
        for key in clean_inputs
    }
    has_valid = (
        torch.stack(
            [vm.reshape(batch_size, -1).any(dim=1) for vm in valid_map.values()]
        ).any(dim=0)
        if valid_map
        else torch.ones(batch_size, dtype=torch.bool, device=device)
    )
    metric_names = ("comprehensiveness", "sufficiency")
    per_pct: dict[str, dict[float, Tensor]] = {
        m: {p: torch.zeros(batch_size, device=device) for p in percentages}
        for m in metric_names
    }
    orig_probs, resolved_tgt, sample_cls = get_model_predictions(
        model=eval_model,
        inputs=dict(clean_inputs),
        target_class_idx=target_idx,
        classifier_type=classifier_type,
        sample_filter=evaluator.sample_filter,
    )
    faith_mask = (sample_cls != SampleClass.IGNORE) & has_valid
    if not bool(faith_mask.any()):
        return (
            {m: torch.zeros(batch_size, device=device) for m in metric_names},
            per_pct,
            faith_mask,
        )

    float_stats = _compute_float_stats(clean_inputs, valid_map, processors)
    neg_rows = sample_cls == SampleClass.NEGATIVE
    ranked_attrs = {
        k: sc
        if use_abs
        else torch.where(neg_rows.view(batch_size, *([1] * (sc.ndim - 1))), -sc, sc)
        for k, sc in aligned_attrs.items()
    }
    orig_signed = torch.where(neg_rows, -orig_probs, orig_probs)
    for pct in percentages:
        top_draws, draw_counts = _select_valid_top_masks(
            ranked_attrs, valid_map, pct, faith_mask
        )
        count_t = torch.tensor(draw_counts, dtype=torch.long, device=device)
        for m_name in metric_names:
            acc_drops = torch.zeros(batch_size, dtype=torch.float32, device=device)
            for draw_idx, top_masks in enumerate(top_draws):
                rem_masks = (
                    top_masks
                    if m_name == "comprehensiveness"
                    else {k: (~top_masks[k]) & valid_map[k] for k in top_masks}
                )
                ablated_in = _apply_valid_ablation(
                    clean_inputs,
                    rem_masks,
                    valid_map,
                    float_stats,
                    processors,
                    strategy,
                )
                abl_probs, _, _ = get_model_predictions(
                    model=eval_model,
                    inputs=ablated_in,
                    target_class_idx=resolved_tgt,
                    sample_class=sample_cls,
                    classifier_type=classifier_type,
                )
                abl_signed = torch.where(neg_rows, -abl_probs, abl_probs)
                active = faith_mask & (count_t > draw_idx)
                acc_drops[active] += (
                    orig_signed[active] - abl_signed[active]
                ).float()
            per_pct[m_name][pct] = torch.where(
                faith_mask, acc_drops / count_t.float(), acc_drops
            )
    avg = {
        m: torch.stack([per_pct[m][p] for p in percentages]).mean(0)
        for m in metric_names
    }
    return avg, per_pct, faith_mask


def _normalize_target_idx(
    raw_target: Any, batch_size: int, device: torch.device
) -> Tensor | None:
    """Normalizes optional ``target_class_idx`` into a 1D ``int64`` tensor."""
    if raw_target is None:
        return None
    if isinstance(raw_target, bool):
        raise TypeError("target_class_idx cannot be a boolean.")
    vec = torch.as_tensor(raw_target, device=device)
    if vec.dtype == torch.bool or not _is_discrete(vec):
        raise TypeError("target_class_idx must have integer dtype.")
    vec = vec.to(dtype=torch.long)
    if vec.ndim == 0:
        vec = vec.expand(batch_size).clone()
    if vec.ndim != 1 or int(vec.shape[0]) != batch_size or bool((vec < 0).any()):
        raise ValueError("Invalid target_class_idx shape or negative entry.")
    return vec


def _rank_level_valid(valid_tensor: Tensor, gt_tensor: Tensor) -> Tensor:
    """Reduces ``valid_tensor`` trailing axes down to ``gt_tensor.ndim`` when needed."""
    if valid_tensor.ndim > gt_tensor.ndim:
        dims = tuple(range(gt_tensor.ndim, valid_tensor.ndim))
        return valid_tensor.any(dim=dims)
    return valid_tensor


def evaluate_feature_recovery(
    model: BaseModel,
    dataloader: Iterable[Mapping[str, Any]],
    interpreter: BaseInterpreter,
    ks: Sequence[int] = DEFAULT_RECOVERY_KS,
    mask_key: str = "planted_feature_mask",
    valid_mask: _ValidMaskSpec = None,
    use_abs: bool = False,
    include_faithfulness: bool = False,
    percentages: Sequence[float] = (1, 5, 10, 20, 50),
    ablation_strategy: str = "zero",
    sample_filter: SampleFilterFn | None = None,
    mask_ranks: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluates dataset-wide planted-feature recovery and valid-only faithfulness.

    Note:
        Ties at the top-``k`` or top-percentage cutoff are broken without
        position bias: recovery uses proportional expected overlap, and
        faithfulness averages ablation drops uniformly across boundary-tied
        valid positions. Interpreters (or ensemble members) may optionally
        expose ``last_usage`` (per-call) or ``token_usage`` (cumulative)
        ``Mapping[str, float]`` attributes to record token totals.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.interpret.methods import RandomBaseline
        >>> from pyhealth.metrics.interpretability import evaluate_feature_recovery
        >>> from pyhealth.models import MLP
        >>> rows = [
        ...     {"patient_id": f"p{i}", "codes": ["C0", f"C{i + 1}"],
        ...      "label": 1 - i, "planted_feature_mask": torch.tensor([False, i == 0])}
        ...     for i in (0, 1)
        ... ]
        >>> ds = create_sample_dataset(rows, {"codes": "sequence"}, {"label": "binary"})
        >>> mdl = MLP(dataset=ds, embedding_dim=8, hidden_dim=8)
        >>> out = evaluate_feature_recovery(
        ...     mdl, get_dataloader(ds, 2), RandomBaseline(mdl), ks=(1,)
        ... )
        >>> out["n_evaluated_samples"], out["n_total_samples"]
        (1, 2)
    """
    if isinstance(valid_mask, str) and valid_mask == mask_key:
        raise ValueError("valid_mask column cannot equal ground-truth mask_key.")
    cutoffs = _validate_ks(ks)
    recovery_metric = FeatureRecoveryMetric(ks=cutoffs, use_abs=use_abs)
    pcts = _validate_percentages(percentages) if include_faithfulness else ()
    if include_faithfulness and ablation_strategy not in ("zero", "mean", "noise"):
        raise ValueError(f"Unsupported ablation_strategy: {ablation_strategy!r}.")
    if mask_ranks is not None:
        if not isinstance(mask_ranks, Mapping):
            raise TypeError("mask_ranks must be a mapping of feature key to rank.")
        for rk_key, rk_val in mask_ranks.items():
            if isinstance(rk_val, bool) or not isinstance(rk_val, int) or rk_val < 2:
                raise ValueError(f"Invalid mask rank for {rk_key!r}.")

    dataset = getattr(model, "dataset", None)
    processors: Mapping[str, Any] = getattr(dataset, "input_processors", None) or {}
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    if hasattr(model, "eval"):
        model.eval()

    eval_model: BaseModel | None = None
    evaluator: Evaluator | None = None
    if include_faithfulness:
        eval_model = clean_eval_model(model, blind_dataset=True)
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator = Evaluator(
                eval_model,
                percentages=list(pcts),
                ablation_strategy=ablation_strategy,
                sample_filter=sample_filter or threshold_sample_filter(0.5),
            )

    feature_keys = set(getattr(model, "feature_keys", ()) or ())
    label_keys = (
        set(getattr(model, "label_keys", ()) or ())
        | set(getattr(dataset, "output_schema", None) or {})
        | set(getattr(dataset, "output_processors", None) or {})
    )
    if not feature_keys:
        label_keys |= {"label", "labels", "y", "y_true"} - set(processors)
    valid_col = valid_mask if isinstance(valid_mask, str) else None
    wrapped_loader = _wrap_dataloader(
        dataloader, valid_col, mask_key, feature_keys, processors
    )

    rec_names = [f"{m}@{k}" for k in cutoffs for m in ("precision", "recall", "f1")]
    faith_names = ("comprehensiveness", "sufficiency")
    pct_tags = [(p, int(p) if float(p).is_integer() else p) for p in pcts]
    rec_sums = dict.fromkeys(rec_names, 0.0)
    faith_sums = dict.fromkeys(
        (*faith_names, *(f"{m}@{tag}" for m in faith_names for _, tag in pct_tags)),
        0.0,
    )
    n_evaluated = 0
    n_total = 0
    n_faith = 0
    wall_time = 0.0
    has_tokens = False
    usage_totals: dict[str, float] = {}

    for batch in wrapped_loader:
        if mask_key not in batch:
            raise KeyError(f"Ground-truth key {mask_key!r} missing from batch.")
        raw_shapes: Mapping[str, list[tuple[int, ...] | None]] = (
            batch.get("_ph_raw_shapes") or {}
        )
        excluded = {
            mask_key,
            *_IDENTIFIER_COLUMNS,
            *label_keys,
            *((valid_col,) if valid_col else ()),
        }
        feature_inputs: dict[str, Any] = {}
        raw_target: Any = None
        for key, val in batch.items():
            if key == "target_class_idx":
                raw_target = val
                continue
            if (
                key in excluded
                or key.startswith(("planted_", "_ph_"))
                or _is_aux_mask(key, feature_keys, processors)
            ):
                continue
            if not feature_keys or key in feature_keys:
                feature_inputs[key] = _move_to_device(val, device)

        input_shapes = {
            k: tuple(_unwrap_value_tensor(v, processors.get(k)).shape)
            for k, v in feature_inputs.items()
        }
        explicit_masks = _resolve_explicit_valid_masks(
            valid_mask, batch, input_shapes, raw_shapes, mask_key, device
        )
        valid_map, clean_inputs = _infer_batch_validity(
            feature_inputs, raw_shapes, explicit_masks, processors, model, device
        )
        ordered_keys = list(clean_inputs)
        batch_size = input_shapes[ordered_keys[0]][0] if ordered_keys else 0
        target_vec = _normalize_target_idx(raw_target, batch_size, device)

        sync_cuda = device.type == "cuda" and torch.cuda.is_available()
        if sync_cuda:
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()
        attrs, used_tok = _invoke_interpreter(
            interpreter, clean_inputs, target_vec, ordered_keys,
            valid_map, processors, model, device, usage_totals,
        )
        if sync_cuda:
            torch.cuda.synchronize(device)
        wall_time += time.perf_counter() - t_start
        has_tokens = has_tokens or used_tok

        if isinstance(attrs, Mapping):
            if feature_inputs and set(attrs) != set(feature_inputs):
                diff = sorted(set(attrs) ^ set(feature_inputs))
                raise KeyError(f"Attribution keys do not match features: {diff}.")
            attr_dict: dict[str, Any] = dict(attrs)
        elif len(feature_inputs) > 1:
            raise TypeError("Multi-modality models require dict attributions.")
        else:
            attr_dict = {ordered_keys[0]: attrs} if ordered_keys else {}

        gt_mask = _collate_ground_truth_mask(
            batch[mask_key], input_shapes, raw_shapes, mask_ranks, device
        )
        rank_valid = {
            k: _rank_level_valid(valid_map[k], gt_mask[k]) for k in valid_map
        }
        batch_rec = recovery_metric.compute(attr_dict, gt_mask, valid_mask=rank_valid)
        first_scores, elig_rec = batch_rec[rec_names[0]]
        n_total += int(first_scores.shape[0])
        n_evaluated += int(elig_rec.sum().item())
        for name in rec_names:
            vals, mask_el = batch_rec[name]
            if bool(mask_el.any()):
                rec_sums[name] += float(vals[mask_el].sum().item())

        if evaluator is not None and eval_model is not None:
            f_avg, f_pct, f_elig = _evaluate_faithfulness_batch(
                evaluator, eval_model, clean_inputs, attr_dict,
                valid_map, processors, pcts, use_abs, target_vec,
            )
            count_f = int(f_elig.sum().item())
            if count_f > 0:
                n_faith += count_f
                for f_name in faith_names:
                    faith_sums[f_name] += float(f_avg[f_name][f_elig].sum().item())
                    for p_val, tag in pct_tags:
                        faith_sums[f"{f_name}@{tag}"] += float(
                            f_pct[f_name][p_val][f_elig].sum().item()
                        )

    nan_val = float("nan")
    summary: dict[str, Any] = {
        **{k: rec_sums[k] / n_evaluated if n_evaluated else nan_val for k in rec_names},
        "n_evaluated_samples": n_evaluated,
        "n_total_samples": n_total,
        "wall_time_seconds": wall_time,
        "mean_wall_time_per_sample": wall_time / n_total if n_total else 0.0,
        **(usage_totals if has_tokens else {}),
    }
    if evaluator is not None:
        summary["n_faithfulness_samples"] = n_faith
        summary.update(
            {k: v / n_faith if n_faith else nan_val for k, v in faith_sums.items()}
        )
    return summary


__all__ = [
    "DEFAULT_RECOVERY_KS",
    "FeatureRecoveryMetric",
    "clean_eval_model",
    "evaluate_feature_recovery",
    "f1_at_k",
    "precision_at_k",
    "recall_at_k",
]
