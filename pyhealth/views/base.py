"""Abstract TaskView contract, ViewManifest audit record, and view registry."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import torch

from pyhealth.data.records import (
    Code,
    CodeSet,
    ColumnSpec,
    EventSeries,
    GraphNode,
    Numeric,
    Record,
    SeriesNode,
    SetNode,
    StructNode,
    describe_record_shape,
    is_record,
)
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.processors.dense_processor import DenseStaticProcessor
from pyhealth.views.vocab import format_code

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FieldPlan:
    """Audit record describing how source field(s) lowered to a target field.

    Examples:
        >>> from pyhealth.views.base import FieldPlan
        >>> plan = FieldPlan(
        ...     ("static",), "static", "struct_to_dense_static",
        ...     ("age [years]",),
        ... )
        >>> plan.target_field
        'static'
        >>> plan.feature_names
        ('age [years]',)
    """

    source_fields: tuple[str, ...]
    target_field: str
    rule: str
    feature_names: tuple[str, ...] = ()
    vocab: dict[str, int] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_fields", tuple(self.source_fields))
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        if self.vocab is not None:
            object.__setattr__(self, "vocab", dict(self.vocab))


@dataclass(frozen=True)
class ViewManifest:
    """Auditable summary of what a TaskView consumed, dropped, and warned.

    Examples:
        >>> from pyhealth.views.base import FieldPlan, ViewManifest
        >>> manifest = ViewManifest(
        ...     "dense",
        ...     {"static": FieldPlan(("static",), "static", "rule")},
        ...     {"ignored": "unsupported"},
        ... )
        >>> manifest.view_name
        'dense'
        >>> sorted(manifest.dropped_fields)
        ['ignored']
    """

    view_name: str
    consumed_fields: dict[str, FieldPlan]
    dropped_fields: dict[str, str]
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "consumed_fields", dict(self.consumed_fields))
        object.__setattr__(self, "dropped_fields", dict(self.dropped_fields))
        object.__setattr__(self, "warnings", tuple(self.warnings))


VIEW_REGISTRY: dict[str, type[TaskView]] = {}


def register_view(name: str, cls: type[TaskView] | None = None):
    """Registers a :class:`TaskView` subclass under ``name``.

    Examples:
        >>> from pyhealth.views.base import VIEW_REGISTRY, TaskView, register_view
        >>> class _DummyView(TaskView):
        ...     name = "doctest_dummy"
        ...     def fit(self, samples, input_keys):
        ...         raise NotImplementedError
        ...     def transform(self, sample):
        ...         raise NotImplementedError
        ...     def output_processors(self):
        ...         raise NotImplementedError
        >>> register_view("doctest_dummy", _DummyView) is _DummyView
        True
        >>> "doctest_dummy" in VIEW_REGISTRY
        True
        >>> VIEW_REGISTRY.pop("doctest_dummy", None) is _DummyView
        True
        >>> "doctest_dummy" in VIEW_REGISTRY
        False
    """
    if cls is None:
        def _register(view_cls: type[TaskView]) -> type[TaskView]:
            register_view(name, view_cls)
            return view_cls

        return _register
    existing = VIEW_REGISTRY.get(name)
    if existing is not None and existing is not cls:
        # Tolerate reloads / duplicate module instances (same class name and
        # qualname, e.g. imported once as a top-level module and once as
        # ``pyhealth.views.<module>``) by replacing the stale entry; a
        # genuinely different class under the same name is an error.
        reload_duplicate = (
            existing.__name__ == cls.__name__
            and existing.__qualname__ == cls.__qualname__
        )
        if not reload_duplicate:
            raise ValueError(f"TaskView '{name}' is already registered.")
    VIEW_REGISTRY[name] = cls
    return cls


def get_view(name: str, **kwargs: Any) -> TaskView:
    """Instantiates a registered :class:`TaskView` by name.

    Examples:
        >>> import pyhealth.views  # noqa: F401  (registers the built-in views)
        >>> from pyhealth.views.base import get_view
        >>> view = get_view("dense")
        >>> type(view).__name__
        'DenseView'
        >>> view.name
        'dense'
    """
    if name not in VIEW_REGISTRY:
        raise ValueError(
            f"Unknown TaskView {name!r}. Available views: {sorted(VIEW_REGISTRY)}."
        )
    return VIEW_REGISTRY[name](**kwargs)


class _DenseVectorDescriptor(DenseStaticProcessor):
    """Fixed-width float32 vector descriptor compatible with dense/tabular models.

    Subclasses :class:`DenseStaticProcessor` (no normalization, no missing
    indicator of its own) so models that branch on that type read ``size()``
    correctly. The view's transform already produces the final vector, so
    :meth:`process` is an idempotent ``as_tensor`` conversion.
    """

    stores_tensor = True

    def __init__(
        self,
        width: int,
        feature_names: Sequence[str] = (),
        learns_statistics: bool = False,
    ) -> None:
        super().__init__(normalize=False, missing_indicator=False)
        self.n_features = int(width)
        self.feature_names = tuple(feature_names)
        self.learns_statistics = bool(learns_statistics)

    def fit(self, samples: Iterable[dict[str, Any]], field: str) -> None:
        return None

    def process(self, value: Any) -> torch.Tensor:
        return torch.as_tensor(value, dtype=torch.float32).reshape(-1)

    def size(self) -> int:
        return int(self.n_features)

    def __repr__(self) -> str:
        return f"_DenseVectorDescriptor(width={self.n_features})"


def _callable_id(fn: Callable[..., Any]) -> str:
    module = getattr(fn, "__module__", "") or ""
    qualname = getattr(fn, "__qualname__", None) or type(fn).__name__
    return f"{module}.{qualname}" if module else qualname


def _materialize_samples(samples: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Materializes an iterable of samples once so single-pass iterators are safe."""
    return list(samples)


def _select_candidate_fields(
    input_keys: Sequence[str],
    include_fields: tuple[str, ...] | None,
    exclude_fields: tuple[str, ...],
) -> list[str]:
    keys = list(input_keys)
    if include_fields is not None:
        keep = set(include_fields)
        keys = [k for k in keys if k in keep]
    if exclude_fields:
        excluded = set(exclude_fields)
        keys = [k for k in keys if k not in excluded]
    return keys


def _get_col_names(
    spec: ColumnSpec | None, n_cols: int, prefix: str
) -> tuple[str, ...]:
    if spec is not None and len(getattr(spec, "columns", ()) or ()) == n_cols:
        return tuple(spec.columns)
    return tuple(f"{prefix}_{i}" for i in range(n_cols))


def _numeric_spec(records: Any) -> tuple[ColumnSpec | None, str | None]:
    """Single non-None ColumnSpec among Numeric records, or an error."""
    found: ColumnSpec | None = None
    for rec in records or []:
        if rec is None or not isinstance(rec, Numeric):
            continue
        spec = getattr(rec, "spec", None)
        if spec is None:
            continue
        if found is None:
            found = spec
        elif tuple(getattr(spec, "columns", ()) or ()) != tuple(found.columns):
            return None, (
                "heterogeneous Numeric ColumnSpec across samples "
                f"({found.columns!r} vs {tuple(getattr(spec, 'columns', ()) or ())!r})"
            )
    return found, None


def _numeric_width(record: Any) -> int:
    arr = np.asarray(record.data if isinstance(record, Numeric) else record)
    if arr.ndim > 1:
        raise ValueError(
            f"Numeric leaf must be scalar or 1D vector, got shape {arr.shape}."
        )
    return int(arr.size) if arr.ndim else 1


def _numeric_to_1d(record: Any, width: int | None = None) -> np.ndarray:
    """Numeric leaf (or ``None``) as a flat float64 vector of length ``width``."""
    if record is None:
        return np.full((width or 0,), np.nan, dtype=np.float64)
    arr = np.asarray(record.data if isinstance(record, Numeric) else record, dtype=np.float64)
    if arr.ndim > 1:
        raise ValueError(
            f"Numeric leaf must be scalar or 1D vector, got shape {arr.shape}."
        )
    flat = arr.reshape(-1) if arr.ndim else arr.reshape(1)
    if width is not None and flat.size != width:
        raise ValueError(
            f"Numeric leaf width mismatch: expected {width}, got {flat.size}."
        )
    return flat.astype(np.float64)


def _sort_series_indices(time: Any) -> np.ndarray:
    """Stable argsort of ``time``; identity when already non-decreasing."""
    if time is None:
        return np.empty((0,), dtype=np.int64)
    arr = np.asarray(time, dtype=np.float64).reshape(-1)
    if arr.size < 2 or bool(np.all(np.diff(arr) >= 0)):
        return np.arange(arr.size, dtype=np.int64)
    return np.argsort(arr, kind="mergesort")


def _series_elements(
    record: Any, slot: str | None = None
) -> tuple[list[Any], list[float] | None]:
    """Elements of a ``SeriesNode`` (time-sorted, stably), optionally one struct slot."""
    if record is None or not isinstance(record, SeriesNode):
        return [], None
    data = list(record.data or [])
    time = record.time
    if time is not None:
        idx = _sort_series_indices(time)
        data = [data[i] for i in idx.tolist()]
        time_list: list[float] | None = [float(np.asarray(time)[i]) for i in idx.tolist()]
    else:
        time_list = None
    if slot is not None:
        data = [
            el.data.get(slot) if isinstance(el, StructNode) else None for el in data
        ]
    return data, time_list


def _codes_of(record: Any) -> list[str]:
    """Formatted codes of a ``Code`` / ``CodeSet`` / ``SetNode[Code]`` (else ``[]``)."""
    if record is None:
        return []
    if isinstance(record, Code):
        return [format_code(record.code, getattr(record, "namespace", None))]
    if isinstance(record, CodeSet):
        ns = getattr(record, "namespace", None)
        return [format_code(c, ns) for c in (record.codes or [])]
    if isinstance(record, SetNode):
        out: list[str] = []
        for el in record.data or []:
            if isinstance(el, Code):
                out.append(format_code(el.code, getattr(el, "namespace", None)))
        return out
    return []


def _source_field_name(field: str, slot: str | None = None) -> str:
    """Dot-path source name for a (possibly virtual) field/slot, e.g. ``visits.conditions``."""
    return f"{field}.{slot}" if slot is not None else field


def _target_field_name(field: str, slot: str | None = None) -> str:
    """ModuleDict-safe target name for a field/slot (no ``"."``), e.g. ``visits__conditions``."""
    raw = f"{field}__{slot}" if slot is not None else field
    return raw.replace(".", "__")


@dataclass(frozen=True)
class _StructSlotSpec:
    name: str
    kind: Literal["numeric", "code", "codeset", "set_code"]
    width: int = 1
    columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class _FieldPattern:
    kind: str
    width: int = 1
    timed: bool = False
    has_values: bool = False
    axis: str | None = None
    slots: tuple[_StructSlotSpec, ...] = ()
    dropped_slots: tuple[tuple[str, str], ...] = ()
    reason: str | None = None
    columns: tuple[str, ...] = ()


def _inspect_numeric_list(
    records: list[Numeric], context: str
) -> tuple[int | None, ColumnSpec | None, str | None]:
    width: int | None = None
    spec, spec_err = _numeric_spec(records)
    if spec_err is not None:
        return None, None, f"{context}: {spec_err}"
    try:
        for rec in records:
            w = _numeric_width(rec)
            if w == 0:
                return None, None, f"{context}: empty Numeric vector (width 0)"
            if width is None:
                width = w
            elif w != width:
                return None, None, f"{context}: inconsistent Numeric widths ({width} vs {w})"
    except ValueError as exc:
        return None, None, f"{context}: {exc}"
    if spec is not None and width is not None and len(spec.columns) != width:
        return None, None, (
            f"{context}: ColumnSpec has {len(spec.columns)} columns "
            f"but Numeric width is {width}"
        )
    return width, spec, None


def _classify_slot_values(
    slot: str, values: list[Any], *, allow_code_sets: bool
) -> tuple[_StructSlotSpec | None, str | None]:
    """Classifies all non-None values of one struct slot."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return None, "all slot values are None"
    types = {type(v) for v in non_null}
    if types == {Numeric}:
        width, spec, err = _inspect_numeric_list(non_null, f"StructNode slot '{slot}'")
        if err is not None or width is None:
            return None, err or "invalid Numeric slot"
        return (
            _StructSlotSpec(
                slot, "numeric", width, tuple(spec.columns) if spec else ()
            ),
            None,
        )
    if types == {Code}:
        return _StructSlotSpec(slot, "code", 1), None
    if allow_code_sets and types == {CodeSet}:
        return _StructSlotSpec(slot, "codeset", 1), None
    if allow_code_sets and types == {SetNode}:
        inner = [c for s in non_null for c in (s.data or [])]
        if all(isinstance(c, Code) for c in inner):
            return _StructSlotSpec(slot, "set_code", 1), None
    shapes = ", ".join(sorted({describe_record_shape(v) for v in non_null[:10]}))
    return None, f"unsupported StructNode slot shape ({shapes})"


def _inspect_struct(
    field: str, nodes: list[StructNode], *, allow_code_sets: bool = False
) -> _FieldPattern:
    slot_names: list[str] = []
    slot_values: dict[str, list[Any]] = {}
    for node in nodes:
        for slot, value in (node.data or {}).items():
            if slot not in slot_values:
                slot_values[slot] = []
                slot_names.append(slot)
            slot_values[slot].append(value)
    if not slot_values:
        return _FieldPattern(
            kind="unsupported",
            reason="StructNode has no slots in training samples",
        )
    specs: list[_StructSlotSpec] = []
    dropped: list[tuple[str, str]] = []
    for slot in sorted(slot_values):
        spec, err = _classify_slot_values(
            slot, slot_values[slot], allow_code_sets=allow_code_sets
        )
        if spec is not None:
            specs.append(spec)
        else:
            dropped.append((slot, err or "unsupported slot"))
    if not specs:
        detail = "; ".join(f"{s}: {r}" for s, r in dropped)
        return _FieldPattern(
            kind="unsupported",
            dropped_slots=tuple(dropped),
            reason=f"StructNode has no supported Numeric/Code slots ({detail})",
        )
    return _FieldPattern(
        kind="struct",
        slots=tuple(specs),
        dropped_slots=tuple(dropped),
    )


def _inspect_series_struct(
    field: str, elements: list[StructNode], timed: bool, axis: Any
) -> _FieldPattern:
    slot_values: dict[str, list[Any]] = {}
    for el in elements:
        for slot, value in (el.data or {}).items():
            slot_values.setdefault(slot, []).append(value)
    if not slot_values:
        return _FieldPattern(
            kind="unsupported",
            reason="StructNode has no slots in training samples",
        )
    specs: list[_StructSlotSpec] = []
    dropped: list[tuple[str, str]] = []
    for slot in sorted(slot_values):
        spec, err = _classify_slot_values(
            slot, slot_values[slot], allow_code_sets=True
        )
        if spec is not None:
            specs.append(spec)
        else:
            dropped.append((slot, err or "unsupported slot"))
    if not specs:
        detail = "; ".join(f"{s}: {r}" for s, r in dropped)
        return _FieldPattern(
            kind="unsupported",
            dropped_slots=tuple(dropped),
            reason=f"StructNode has no supported slots ({detail})",
        )
    return _FieldPattern(
        kind="series_struct",
        timed=timed,
        axis=axis,
        slots=tuple(specs),
        dropped_slots=tuple(dropped),
    )


def _inspect_series(
    field: str,
    nodes: list[SeriesNode],
) -> _FieldPattern:
    timed = any(n.time is not None for n in nodes)
    untimed = any(n.time is None for n in nodes)
    if timed and untimed:
        return _FieldPattern(
            kind="unsupported",
            reason="inconsistent timed vs untimed SeriesNode across samples",
        )
    axis = None
    for n in nodes:
        if axis is None:
            axis = n.axis
    elements: list[Any] = [el for n in nodes for el in (n.data or [])]
    if not elements:
        return _FieldPattern(
            kind="unsupported",
            reason="SeriesNode has no elements in training samples",
        )
    elem_types = {type(e) for e in elements}
    if elem_types == {Numeric}:
        numeric_els = [e for e in elements if isinstance(e, Numeric)]
        width, spec, err = _inspect_numeric_list(numeric_els, f"SeriesNode[{field}]")
        if err is not None or width is None:
            return _FieldPattern(
                kind="unsupported", reason=err or "invalid Numeric"
            )
        return _FieldPattern(
            kind="series_numeric",
            width=width,
            timed=timed,
            axis=axis,
            columns=tuple(spec.columns) if spec else (),
        )
    if elem_types == {CodeSet}:
        return _FieldPattern(kind="series_codeset", timed=timed, axis=axis)
    if elem_types == {SetNode}:
        inner = [c for s in elements for c in (s.data or [])]
        if all(isinstance(c, Code) for c in inner):
            return _FieldPattern(kind="series_set_code", timed=timed, axis=axis)
    if elem_types == {Code}:
        return _FieldPattern(kind="series_code", timed=timed, axis=axis)
    if elem_types == {StructNode}:
        return _inspect_series_struct(
            field, [e for e in elements if isinstance(e, StructNode)], timed, axis
        )
    shapes = ", ".join(sorted({describe_record_shape(e) for e in elements[:10]}))
    return _FieldPattern(
        kind="unsupported",
        reason=f"unsupported or heterogeneous SeriesNode elements ({shapes})",
    )


def inspect_field_pattern(
    field: str,
    values: list[Any],
    *,
    allow_struct_code_sets: bool = False,
) -> _FieldPattern:
    """Inspects training values of ``field`` and classifies its Record pattern.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.data.records import Code, ColumnSpec, Numeric
        >>> from pyhealth.views.base import inspect_field_pattern
        >>> vitals = [Numeric(np.array([80.0]), ColumnSpec(("heart_rate [bpm]",)))]
        >>> pattern = inspect_field_pattern("vitals", vitals)
        >>> pattern.kind
        'numeric'
        >>> pattern.columns
        ('heart_rate [bpm]',)
        >>> inspect_field_pattern("dx", [Code("I50.9", "ICD10CM")]).kind
        'code'
    """
    non_null = [v for v in values if v is not None]
    if not non_null:
        return _FieldPattern(
            kind="unsupported", reason="all training values are None/missing"
        )
    non_records = [v for v in non_null if not is_record(v)]
    if non_records:
        return _FieldPattern(
            kind="unsupported",
            reason=f"expected Record, got {type(non_records[0]).__name__}",
        )
    top_types = {type(v) for v in non_null}
    if len(top_types) > 1:
        shapes = ", ".join(
            sorted({describe_record_shape(v) for v in non_null[:10]})
        )
        return _FieldPattern(
            kind="unsupported",
            reason=f"heterogeneous record types across samples ({shapes})",
        )
    only_type = next(iter(top_types))
    if only_type is Numeric:
        numerics = [v for v in non_null if isinstance(v, Numeric)]
        width, spec, err = _inspect_numeric_list(numerics, f"field {field!r}")
        if err is not None or width is None:
            return _FieldPattern(
                kind="unsupported", reason=err or "invalid Numeric"
            )
        return _FieldPattern(
            kind="numeric", width=width, columns=tuple(spec.columns) if spec else ()
        )
    if only_type is Code:
        return _FieldPattern(kind="code")
    if only_type is CodeSet:
        return _FieldPattern(kind="codeset")
    if only_type is SetNode:
        inner = [c for s in non_null for c in (s.data or [])]  # type: ignore[attr-defined]
        if all(isinstance(c, Code) for c in inner):
            return _FieldPattern(kind="set_code")
        return _FieldPattern(
            kind="unsupported",
            reason=f"unsupported SetNode ({describe_record_shape(non_null[0])})",
        )
    if only_type is EventSeries:
        has_values = any(
            getattr(es, "values", None) is not None for es in non_null
        )
        axis = getattr(non_null[0], "axis", None)
        return _FieldPattern(
            kind="event_series", has_values=has_values, timed=True, axis=axis
        )
    if only_type is SeriesNode:
        return _inspect_series(
            field, [v for v in non_null if isinstance(v, SeriesNode)]
        )
    if only_type is StructNode:
        return _inspect_struct(
            field,
            [v for v in non_null if isinstance(v, StructNode)],
            allow_code_sets=allow_struct_code_sets,
        )
    return _FieldPattern(
        kind="unsupported",
        reason=f"unsupported record modality ({describe_record_shape(non_null[0])})",
    )



def _prune_reason_for(rec: Any) -> str:
    return f"dropped modality ({type(rec).__name__})"


def _prune_append(
    audits: list[tuple[str, str]], path: str, reason: str
) -> None:
    if not any(existing == path for existing, _ in audits):
        audits.append((path, reason))


def _prune_record_tree(
    rec: Any,
    drop_modalities: tuple[type[Record], ...],
    path: str,
) -> tuple[Any, list[tuple[str, str]]]:
    """Recursively prunes matching Record modalities from a Record tree.

    Returns ``(pruned_record, audits)`` where ``audits`` is a list of
    ``(path_key, reason)`` pairs. Pure and module-level so TaskView instances
    remain fully pickleable.
    """
    if rec is None:
        return None, []
    if isinstance(rec, drop_modalities):
        return None, [(path, _prune_reason_for(rec))]

    if isinstance(rec, StructNode):
        audits: list[tuple[str, str]] = []
        new_data: dict[str, Record] = {}
        for slot, value in (rec.data or {}).items():
            if value is None:
                continue
            slot_path = f"{path}.{slot}"
            child, child_audits = _prune_record_tree(
                value, drop_modalities, slot_path
            )
            if child is None:
                if child_audits:
                    for key, reason in child_audits:
                        _prune_append(audits, key, reason)
                    _prune_append(audits, slot_path, child_audits[-1][1])
                else:
                    _prune_append(
                        audits, slot_path, _prune_reason_for(value)
                    )
                continue
            for key, reason in child_audits:
                _prune_append(audits, key, reason)
            new_data[slot] = child
        if not new_data:
            if not audits:
                return rec, []
            _prune_append(
                audits, path, "all StructNode slots dropped by drop_modalities"
            )
            return None, audits
        return StructNode(new_data), audits

    if isinstance(rec, SeriesNode):
        audits = []
        new_data: list[Record] = []
        keep_indices: list[int] = []
        for index, element in enumerate(rec.data or []):
            if isinstance(element, drop_modalities):
                cls_name = type(element).__name__
                _prune_append(
                    audits,
                    f"{path}[{cls_name}]",
                    f"dropped modality ({cls_name})",
                )
                continue
            child, child_audits = _prune_record_tree(
                element, drop_modalities, path
            )
            if child is None:
                if child_audits:
                    for key, reason in child_audits:
                        _prune_append(audits, key, reason)
                    _prune_append(
                        audits,
                        f"{path}[{type(element).__name__}]",
                        f"dropped modality ({type(element).__name__})",
                    )
                else:
                    _prune_append(
                        audits,
                        f"{path}[{type(element).__name__}]",
                        _prune_reason_for(element),
                    )
                continue
            for key, reason in child_audits:
                _prune_append(audits, key, reason)
            new_data.append(child)
            keep_indices.append(index)
        if not new_data:
            if not audits:
                return rec, []
            _prune_append(
                audits, path, "all SeriesNode elements dropped by drop_modalities"
            )
            return None, audits
        new_time: np.ndarray | None = None
        if rec.time is not None:
            time_arr = np.asarray(rec.time)
            new_time = time_arr[np.asarray(keep_indices, dtype=np.int64)]
        return (
            SeriesNode(new_data, time=new_time, axis=rec.axis),
            audits,
        )

    if isinstance(rec, SetNode):
        audits = []
        new_items: list[Record] = []
        for element in rec.data or []:
            if isinstance(element, drop_modalities):
                cls_name = type(element).__name__
                _prune_append(
                    audits,
                    f"{path}[{cls_name}]",
                    f"dropped modality ({cls_name})",
                )
                continue
            child, child_audits = _prune_record_tree(
                element, drop_modalities, path
            )
            if child is None:
                for key, reason in child_audits:
                    _prune_append(audits, key, reason)
                _prune_append(
                    audits,
                    f"{path}[{type(element).__name__}]",
                    f"dropped modality ({type(element).__name__})",
                )
                continue
            for key, reason in child_audits:
                _prune_append(audits, key, reason)
            new_items.append(child)
        if not new_items:
            if not audits:
                return rec, []
            _prune_append(
                audits, path, "all SetNode elements dropped by drop_modalities"
            )
            return None, audits
        return SetNode(new_items), audits

    if isinstance(rec, GraphNode):
        audits = []
        new_nodes: list[Record] = []
        index_map: dict[int, int] = {}
        for old_index, node in enumerate(rec.nodes or []):
            if isinstance(node, drop_modalities):
                cls_name = type(node).__name__
                _prune_append(
                    audits,
                    f"{path}[{cls_name}]",
                    f"dropped modality ({cls_name})",
                )
                continue
            child, child_audits = _prune_record_tree(
                node, drop_modalities, path
            )
            if child is None:
                for key, reason in child_audits:
                    _prune_append(audits, key, reason)
                _prune_append(
                    audits, f"{path}[{type(node).__name__}]", _prune_reason_for(node)
                )
                continue
            for key, reason in child_audits:
                _prune_append(audits, key, reason)
            index_map[old_index] = len(new_nodes)
            new_nodes.append(child)
        new_edges: list[tuple[int, int] | tuple[int, int, Record]] = []
        for edge in rec.edges or []:
            source, target = edge[0], edge[1]
            if source not in index_map or target not in index_map:
                continue
            new_source, new_target = index_map[source], index_map[target]
            if len(edge) == 3:
                edge_rec = edge[2]
                if isinstance(edge_rec, drop_modalities):
                    cls_name = type(edge_rec).__name__
                    _prune_append(
                        audits,
                        f"{path}[{cls_name}]",
                        f"dropped modality ({cls_name})",
                    )
                    continue
                child, child_audits = _prune_record_tree(
                    edge_rec, drop_modalities, path
                )
                if child is None:
                    for key, reason in child_audits:
                        _prune_append(audits, key, reason)
                    continue
                for key, reason in child_audits:
                    _prune_append(audits, key, reason)
                new_edges.append((new_source, new_target, child))
            else:
                new_edges.append((new_source, new_target))
        if not new_nodes:
            if not audits:
                return rec, []
            _prune_append(
                audits, path, "all GraphNode vertices dropped by drop_modalities"
            )
            return None, audits
        return GraphNode(
            new_nodes, new_edges, directed=rec.directed
        ), audits

    return rec, []

class TaskView(ABC):
    """Abstract non-trainable projection from lossless Record IR to a model view.

    Examples:
        >>> import pyhealth.views  # noqa: F401  (registers the built-in views)
        >>> from pyhealth.views.base import TaskView, get_view
        >>> view = get_view("dense")
        >>> isinstance(view, TaskView)
        True
        >>> view.on_unsupported
        'error'
    """

    name: ClassVar[str]

    def __init__(
        self,
        *,
        on_unsupported: Literal["drop", "error"] = "error",
        include_fields: Sequence[str] | None = None,
        exclude_fields: Sequence[str] | None = None,
        field_reducers: Mapping[str, Callable[[Record], Record]] | None = None,
        drop_modalities: Sequence[type[Record]] = (),
    ) -> None:
        if on_unsupported not in ("drop", "error"):
            raise ValueError(
                f"on_unsupported must be 'drop' or 'error', got {on_unsupported!r}."
            )
        validated_modalities: list[type[Record]] = []
        for modality in drop_modalities:
            if not (isinstance(modality, type) and issubclass(modality, Record)):
                raise TypeError(
                    "drop_modalities entries must be Record subclasses, got "
                    f"{modality!r}."
                )
            if modality not in validated_modalities:
                validated_modalities.append(modality)
        self.on_unsupported: Literal["drop", "error"] = on_unsupported
        self.include_fields: tuple[str, ...] | None = (
            tuple(include_fields) if include_fields is not None else None
        )
        self.exclude_fields: tuple[str, ...] = tuple(exclude_fields or ())
        self.field_reducers: dict[str, Callable[[Record], Record]] = dict(
            field_reducers or {}
        )
        self.drop_modalities: tuple[type[Record], ...] = tuple(
            validated_modalities
        )
        self._manifest: ViewManifest | None = None

    @property
    def requires_fit(self) -> bool:
        """Whether this view fits statistics or runtime vocabularies on train data."""
        return True

    @property
    def manifest(self) -> ViewManifest | None:
        """Returns the ViewManifest produced by the most recent :meth:`fit`."""
        return self._manifest

    def _view_cache_params(self) -> dict[str, Any]:
        """Subclasses override to include view-specific config in cache_config()."""
        return {}

    def cache_config(self) -> dict[str, Any]:
        """Returns a deterministic, JSON-serializable config dict for caching."""
        return {
            "view_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "view_name": self.name,
            "on_unsupported": self.on_unsupported,
            "include_fields": (
                list(self.include_fields) if self.include_fields is not None else None
            ),
            "exclude_fields": list(self.exclude_fields),
            "field_reducers": {
                k: _callable_id(fn) for k, fn in sorted(self.field_reducers.items())
            },
            "drop_modalities": sorted(
                f"{modality.__module__}.{modality.__qualname__}"
                for modality in self.drop_modalities
            ),
            "params": self._view_cache_params(),
        }

    def _apply_reducer(self, field: str, value: Any) -> Any:
        if value is not None and field in self.field_reducers:
            return self.field_reducers[field](value)
        return value

    def _prune_record(
        self,
        field: str,
        rec: Any,
        dropped_fields: dict[str, str],
        warnings_list: list[str],
    ) -> Any:
        """Recursively prunes ``rec`` by :attr:`drop_modalities`, auditing drops."""
        if rec is None or not self.drop_modalities:
            return rec
        pruned, audits = _prune_record_tree(rec, self.drop_modalities, field)
        for path, reason in audits:
            if path not in dropped_fields:
                dropped_fields[path] = reason
                msg = f"Dropped {path!r}: {reason}"
                warnings_list.append(msg)
                logger.warning("%s: %s", type(self).__name__, msg)
        return pruned

    def _prune_value(self, rec: Any) -> Any:
        """Returns ``rec`` with :attr:`drop_modalities` pruned (for transform)."""
        if rec is None or not self.drop_modalities:
            return rec
        pruned, _audits = _prune_record_tree(rec, self.drop_modalities, "")
        return pruned

    def _handle_unsupported(
        self,
        field: str,
        reason: str,
        dropped_fields: dict[str, str],
        warnings_list: list[str],
    ) -> None:
        if self.on_unsupported == "error":
            raise ValueError(
                f"{type(self).__name__}: unsupported field {field!r}: {reason}"
            )
        dropped_fields[field] = reason
        msg = f"Dropped field {field!r}: {reason}"
        warnings_list.append(msg)
        logger.warning("%s: %s", type(self).__name__, msg)

    def _require_fitted(self) -> None:
        if self._manifest is None:
            raise RuntimeError(f"{type(self).__name__}.fit() must be called first.")

    @abstractmethod
    def fit(
        self,
        samples: Iterable[dict[str, Any]],
        input_keys: Sequence[str],
    ) -> ViewManifest:
        """Fits view state strictly on ``samples`` and returns a :class:`ViewManifest`."""

    @abstractmethod
    def transform(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Transforms ONLY the consumed input fields of one sample."""

    @abstractmethod
    def output_processors(self) -> dict[str, FeatureProcessor]:
        """Returns processor descriptors for each output field emitted by :meth:`transform`."""

    @classmethod
    def for_model(cls, model_class: type, **kwargs: Any) -> TaskView:
        """Returns the first registered TaskView accepted by ``model_class``."""
        accepted = getattr(model_class, "accepted_views", ()) or ()
        for view_name in accepted:
            if view_name in VIEW_REGISTRY:
                return get_view(view_name, **kwargs)
        raise ValueError(
            f"{model_class.__name__} declares accepted_views={accepted!r}, "
            f"none of which are registered in {sorted(VIEW_REGISTRY)}."
        )
