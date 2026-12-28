"""Abstract TaskView contract, ViewManifest audit record, and view registry."""

from __future__ import annotations

import hashlib
import logging
import pickle
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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
    axes_alignable,
    convert_axis_values,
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
    base = f"{module}.{qualname}" if module else qualname
    hasher = hashlib.sha256()
    code = getattr(fn, "__code__", None)
    if code is not None:
        hasher.update(code.co_code)
        hasher.update(repr(code.co_consts).encode("utf-8"))
        hasher.update(repr(getattr(fn, "__defaults__", None)).encode("utf-8"))
        hasher.update(repr(getattr(fn, "__kwdefaults__", None)).encode("utf-8"))
    try:
        hasher.update(pickle.dumps(fn))
    except (pickle.PicklingError, TypeError, AttributeError):
        if code is None:
            return base
    return f"{base}:{hasher.hexdigest()[:16]}"


def _reiterable_samples(
    samples: Iterable[dict[str, Any]],
) -> Iterable[dict[str, Any]]:
    """Returns ``samples`` as a re-iterable stream, materializing only iterators."""
    if isinstance(samples, Iterator):
        return list(samples)
    return samples


class _FieldStream:
    """Re-iterable streaming view yielding reduced and pruned records of one field."""

    def __init__(
        self,
        samples: Iterable[dict[str, Any]],
        field: str,
        view: TaskView,
    ) -> None:
        self._samples = samples
        self._field = field
        self._view = view

    def __iter__(self) -> Iterator[Any]:
        apply_reducer = self._view._apply_reducer
        prune_value = self._view._prune_value
        field = self._field
        for sample in self._samples:
            yield prune_value(apply_reducer(field, sample.get(field)))


class _MappedStream:
    """Re-iterable streaming view yielding ``{target: adapter(rec)}`` dicts."""

    def __init__(
        self,
        records: Iterable[Any],
        target: str,
        adapter: Callable[[Any], Any],
    ) -> None:
        self._records = records
        self._target = target
        self._adapter = adapter

    def __iter__(self) -> Iterator[dict[str, Any]]:
        target = self._target
        adapter = self._adapter
        for rec in self._records:
            yield {target: adapter(rec)}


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


def _align_series_time(
    rec: Any,
    fitted_axis: str | None,
    field: str = "",
) -> np.ndarray:
    """Extracts 1D float64 coordinates from ``rec.time``, aligning to ``fitted_axis``."""
    arr = np.asarray(rec.time, dtype=np.float64).reshape(-1)
    if fitted_axis is None:
        return arr
    rec_axis = getattr(rec, "axis", None)
    if rec_axis is None:
        raise ValueError(
            f"Field {field!r}: expected axis alignable with {fitted_axis!r}, got None."
        )
    if rec_axis == fitted_axis:
        return arr
    if not axes_alignable(rec_axis, fitted_axis):
        raise ValueError(
            f"Field {field!r}: axis {rec_axis!r} is not alignable with "
            f"fitted axis {fitted_axis!r}."
        )
    return np.asarray(convert_axis_values(arr, rec_axis, fitted_axis), dtype=np.float64)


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


def _validate_axes(
    axes: list[str], has_none: bool, context: str
) -> tuple[str | None, str | None]:
    if not axes:
        return None, None
    if has_none:
        return None, f"{context}: inconsistent None vs non-None axis across samples"
    first = axes[0]
    for ax in axes[1:]:
        if not axes_alignable(first, ax):
            return (
                None,
                (
                    f"{context}: heterogeneous axis origins across samples "
                    f"({first!r} vs {ax!r})"
                ),
            )
    return first, None


class _NumericAccumulator:
    """Streaming validator for Numeric widths and ColumnSpec consistency."""

    def __init__(self, context: str) -> None:
        self.context = context
        self.width: int | None = None
        self.spec: ColumnSpec | None = None
        self.error: str | None = None

    def update(self, rec: Numeric) -> None:
        if self.error is not None:
            return
        spec = getattr(rec, "spec", None)
        if spec is not None:
            if self.spec is None:
                self.spec = spec
            elif tuple(getattr(spec, "columns", ()) or ()) != tuple(self.spec.columns):
                self.error = (
                    f"{self.context}: heterogeneous Numeric ColumnSpec across samples "
                    f"({self.spec.columns!r} vs "
                    f"{tuple(getattr(spec, 'columns', ()) or ())!r})"
                )
                return
        try:
            w = _numeric_width(rec)
        except ValueError as exc:
            self.error = f"{self.context}: {exc}"
            return
        if w == 0:
            self.error = f"{self.context}: empty Numeric vector (width 0)"
            return
        if self.width is None:
            self.width = w
        elif w != self.width:
            self.error = (
                f"{self.context}: inconsistent Numeric widths ({self.width} vs {w})"
            )

    def finalize(self) -> tuple[int | None, ColumnSpec | None, str | None]:
        if self.error is not None:
            return None, None, self.error
        if (
            self.spec is not None
            and self.width is not None
            and len(self.spec.columns) != self.width
        ):
            return (
                None,
                None,
                (
                    f"{self.context}: ColumnSpec has {len(self.spec.columns)} columns "
                    f"but Numeric width is {self.width}"
                ),
            )
        return self.width, self.spec, None


class _SlotAccumulator:
    """Streaming classifier for one StructNode slot."""

    def __init__(self, slot: str, *, allow_code_sets: bool) -> None:
        self.slot = slot
        self.allow_code_sets = allow_code_sets
        self.seen_non_null = False
        self.types: set[type] = set()
        self.num = _NumericAccumulator(f"StructNode slot '{slot}'")
        self.set_all_codes = True
        self.sample_shapes: set[str] = set()

    def update(self, value: Any) -> None:
        if value is None:
            return
        self.seen_non_null = True
        vtype = type(value)
        self.types.add(vtype)
        if len(self.sample_shapes) < 10:
            self.sample_shapes.add(describe_record_shape(value))
        if vtype is Numeric:
            self.num.update(value)
        elif vtype is SetNode and self.set_all_codes:
            for item in value.data or []:
                if not isinstance(item, Code):
                    self.set_all_codes = False
                    break

    def finalize(self) -> tuple[_StructSlotSpec | None, str | None]:
        if not self.seen_non_null:
            return None, "all slot values are None"
        if self.types == {Numeric}:
            width, spec, err = self.num.finalize()
            if err is not None or width is None:
                return None, err or "invalid Numeric slot"
            return (
                _StructSlotSpec(
                    self.slot, "numeric", width, tuple(spec.columns) if spec else ()
                ),
                None,
            )
        if self.types == {Code}:
            return _StructSlotSpec(self.slot, "code", 1), None
        if self.allow_code_sets and self.types == {CodeSet}:
            return _StructSlotSpec(self.slot, "codeset", 1), None
        if self.allow_code_sets and self.types == {SetNode} and self.set_all_codes:
            return _StructSlotSpec(self.slot, "set_code", 1), None
        shapes = ", ".join(sorted(self.sample_shapes))
        return None, f"unsupported StructNode slot shape ({shapes})"


class _FieldPatternAccumulator:
    """Streaming classifier for one input field across training samples."""

    def __init__(
        self, field: str, *, allow_struct_code_sets: bool = False
    ) -> None:
        self.field = field
        self.allow_struct_code_sets = allow_struct_code_sets
        self.seen_non_null = False
        self.non_record_type: str | None = None
        self.top_types: set[type] = set()
        self.sample_shapes: set[str] = set()
        self.num = _NumericAccumulator(f"field {field!r}")
        self.set_all_codes = True
        self.event_has_values = False
        self.event_axes: list[str] = []
        self.event_axis_none = False
        self.struct_slots: dict[str, _SlotAccumulator] = {}
        self.series_timed = False
        self.series_untimed = False
        self.series_axes: list[str] = []
        self.series_axis_none = False
        self.series_has_elements = False
        self.series_elem_types: set[type] = set()
        self.series_elem_shapes: set[str] = set()
        self.series_num = _NumericAccumulator(f"SeriesNode[{field}]")
        self.series_set_all_codes = True
        self.series_struct_slots: dict[str, _SlotAccumulator] = {}

    def update(self, value: Any) -> None:
        if value is None:
            return
        self.seen_non_null = True
        if not is_record(value):
            if self.non_record_type is None:
                self.non_record_type = type(value).__name__
            return
        vtype = type(value)
        self.top_types.add(vtype)
        if len(self.sample_shapes) < 10:
            self.sample_shapes.add(describe_record_shape(value))
        if vtype is Numeric:
            self.num.update(value)
        elif vtype is SetNode:
            if self.set_all_codes:
                for item in value.data or []:
                    if not isinstance(item, Code):
                        self.set_all_codes = False
                        break
        elif vtype is EventSeries:
            if getattr(value, "values", None) is not None:
                self.event_has_values = True
            ax = getattr(value, "axis", None)
            if ax is None:
                self.event_axis_none = True
            elif ax not in self.event_axes:
                self.event_axes.append(ax)
        elif vtype is StructNode:
            for slot, slot_val in (value.data or {}).items():
                acc = self.struct_slots.get(slot)
                if acc is None:
                    acc = _SlotAccumulator(
                        slot, allow_code_sets=self.allow_struct_code_sets
                    )
                    self.struct_slots[slot] = acc
                acc.update(slot_val)
        elif vtype is SeriesNode:
            if value.time is not None:
                self.series_timed = True
            else:
                self.series_untimed = True
            if value.axis is None:
                self.series_axis_none = True
            elif value.axis not in self.series_axes:
                self.series_axes.append(value.axis)
            for el in value.data or []:
                self.series_has_elements = True
                etype = type(el)
                self.series_elem_types.add(etype)
                if len(self.series_elem_shapes) < 10:
                    self.series_elem_shapes.add(describe_record_shape(el))
                if etype is Numeric:
                    self.series_num.update(el)
                elif etype is SetNode and self.series_set_all_codes:
                    for item in el.data or []:
                        if not isinstance(item, Code):
                            self.series_set_all_codes = False
                            break
                elif etype is StructNode:
                    for slot, slot_val in (el.data or {}).items():
                        acc = self.series_struct_slots.get(slot)
                        if acc is None:
                            acc = _SlotAccumulator(slot, allow_code_sets=True)
                            self.series_struct_slots[slot] = acc
                        acc.update(slot_val)

    def _finalize_struct(
        self,
        slots_map: dict[str, _SlotAccumulator],
        *,
        kind: str,
        timed: bool = False,
        axis: str | None = None,
    ) -> _FieldPattern:
        if not slots_map:
            return _FieldPattern(
                kind="unsupported",
                reason="StructNode has no slots in training samples",
            )
        specs: list[_StructSlotSpec] = []
        dropped: list[tuple[str, str]] = []
        for slot in sorted(slots_map):
            spec, err = slots_map[slot].finalize()
            if spec is not None:
                specs.append(spec)
            else:
                dropped.append((slot, err or "unsupported slot"))
        if not specs:
            detail = "; ".join(f"{s}: {r}" for s, r in dropped)
            label = (
                "StructNode has no supported Numeric/Code slots"
                if kind == "struct"
                else "StructNode has no supported slots"
            )
            return _FieldPattern(
                kind="unsupported",
                dropped_slots=tuple(dropped),
                reason=f"{label} ({detail})",
            )
        return _FieldPattern(
            kind=kind,
            timed=timed,
            axis=axis,
            slots=tuple(specs),
            dropped_slots=tuple(dropped),
        )

    def _finalize_series(self) -> _FieldPattern:
        if self.series_timed and self.series_untimed:
            return _FieldPattern(
                kind="unsupported",
                reason="inconsistent timed vs untimed SeriesNode across samples",
            )
        series_axis: str | None = None
        if self.series_timed:
            series_axis, axis_err = _validate_axes(
                self.series_axes, self.series_axis_none, f"SeriesNode[{self.field}]"
            )
            if axis_err is not None:
                return _FieldPattern(kind="unsupported", reason=axis_err)
        if not self.series_has_elements:
            return _FieldPattern(
                kind="unsupported",
                reason="SeriesNode has no elements in training samples",
            )
        if self.series_elem_types == {Numeric}:
            width, spec, err = self.series_num.finalize()
            if err is not None or width is None:
                return _FieldPattern(
                    kind="unsupported", reason=err or "invalid Numeric"
                )
            return _FieldPattern(
                kind="series_numeric",
                width=width,
                timed=self.series_timed,
                axis=series_axis,
                columns=tuple(spec.columns) if spec else (),
            )
        if self.series_elem_types == {CodeSet}:
            return _FieldPattern(
                kind="series_codeset",
                timed=self.series_timed,
                axis=series_axis,
            )
        if self.series_elem_types == {SetNode} and self.series_set_all_codes:
            return _FieldPattern(
                kind="series_set_code",
                timed=self.series_timed,
                axis=series_axis,
            )
        if self.series_elem_types == {Code}:
            return _FieldPattern(
                kind="series_code",
                timed=self.series_timed,
                axis=series_axis,
            )
        if self.series_elem_types == {StructNode}:
            return self._finalize_struct(
                self.series_struct_slots,
                kind="series_struct",
                timed=self.series_timed,
                axis=series_axis,
            )
        shapes = ", ".join(sorted(self.series_elem_shapes))
        return _FieldPattern(
            kind="unsupported",
            reason=f"unsupported or heterogeneous SeriesNode elements ({shapes})",
        )

    def finalize(self) -> _FieldPattern:
        if not self.seen_non_null:
            return _FieldPattern(
                kind="unsupported", reason="all training values are None/missing"
            )
        if self.non_record_type is not None:
            return _FieldPattern(
                kind="unsupported",
                reason=f"expected Record, got {self.non_record_type}",
            )
        if len(self.top_types) > 1:
            shapes = ", ".join(sorted(self.sample_shapes))
            return _FieldPattern(
                kind="unsupported",
                reason=f"heterogeneous record types across samples ({shapes})",
            )
        only_type = next(iter(self.top_types))
        if only_type is Numeric:
            width, spec, err = self.num.finalize()
            if err is not None or width is None:
                return _FieldPattern(
                    kind="unsupported", reason=err or "invalid Numeric"
                )
            return _FieldPattern(
                kind="numeric",
                width=width,
                columns=tuple(spec.columns) if spec else (),
            )
        if only_type is Code:
            return _FieldPattern(kind="code")
        if only_type is CodeSet:
            return _FieldPattern(kind="codeset")
        if only_type is SetNode:
            if self.set_all_codes:
                return _FieldPattern(kind="set_code")
            shape = next(iter(sorted(self.sample_shapes)), "SetNode")
            return _FieldPattern(
                kind="unsupported",
                reason=f"unsupported SetNode ({shape})",
            )
        if only_type is EventSeries:
            event_axis, axis_err = _validate_axes(
                self.event_axes, self.event_axis_none, f"EventSeries[{self.field}]"
            )
            if axis_err is not None:
                return _FieldPattern(kind="unsupported", reason=axis_err)
            return _FieldPattern(
                kind="event_series",
                has_values=self.event_has_values,
                timed=True,
                axis=event_axis,
            )
        if only_type is SeriesNode:
            return self._finalize_series()
        if only_type is StructNode:
            return self._finalize_struct(self.struct_slots, kind="struct")
        shape = next(iter(sorted(self.sample_shapes)), only_type.__name__)
        return _FieldPattern(
            kind="unsupported",
            reason=f"unsupported record modality ({shape})",
        )


def _inspect_fields_streaming(
    samples: Iterable[dict[str, Any]],
    candidates: Sequence[str],
    view: TaskView,
    dropped_fields: dict[str, str],
    warnings_list: list[str],
    *,
    allow_struct_code_sets: bool = False,
) -> tuple[dict[str, _FieldPattern], set[str]]:
    """Inspects all ``candidates`` in a single streaming pass over ``samples``."""
    accs = {
        field: _FieldPatternAccumulator(
            field, allow_struct_code_sets=allow_struct_code_sets
        )
        for field in candidates
    }
    raw_non_null: dict[str, bool] = {field: False for field in candidates}
    for sample in samples:
        for field in candidates:
            raw = view._apply_reducer(field, sample.get(field))
            if raw is not None:
                raw_non_null[field] = True
            pruned = view._prune_record(field, raw, dropped_fields, warnings_list)
            accs[field].update(pruned)
    patterns: dict[str, _FieldPattern] = {}
    all_pruned: set[str] = set()
    for field in candidates:
        acc = accs[field]
        if view.drop_modalities and raw_non_null[field] and not acc.seen_non_null:
            all_pruned.add(field)
            continue
        patterns[field] = acc.finalize()
    return patterns, all_pruned


def inspect_field_pattern(
    field: str,
    values: Iterable[Any],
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
    acc = _FieldPatternAccumulator(
        field, allow_struct_code_sets=allow_struct_code_sets
    )
    for value in values:
        acc.update(value)
    return acc.finalize()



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

    Note:
        Any callable supplied in ``field_reducers`` must be pure, non-mutating,
        and pickleable (a module-level function or pickleable callable class),
        as streaming ``fit()`` may evaluate reducers across multiple passes.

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
        for field_name, fn in self.field_reducers.items():
            if not callable(fn):
                raise TypeError(
                    f"field_reducers[{field_name!r}] must be callable, got "
                    f"{type(fn).__name__}."
                )
            if getattr(fn, "__name__", None) == "<lambda>":
                raise TypeError(
                    f"field_reducers[{field_name!r}] cannot be a lambda "
                    "(lambdas are not pickleable and cannot produce stable "
                    "cache keys); use a module-level function or pickleable "
                    "callable class."
                )
            try:
                pickle.dumps(fn)
            except (pickle.PicklingError, TypeError, AttributeError) as exc:
                raise TypeError(
                    f"field_reducers[{field_name!r}] must be pickleable so "
                    f"fitted views can be saved and cached reliably: {exc}"
                ) from exc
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
