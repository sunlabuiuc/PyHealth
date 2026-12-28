"""LLMTextView: cross-field clinical text serializer emitting a 'prompt' field."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any, Literal

logger = logging.getLogger(__name__)

import numpy as np

from pyhealth.data.records import (
    Audio,
    Code,
    CodeSet,
    EventSeries,
    GraphNode,
    Image,
    Numeric,
    Record,
    SeriesNode,
    SetNode,
    Signal,
    StructNode,
    Text,
    Video,
    Volume,
    describe_record_shape,
    is_record,
)
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.processors.raw_processor import RawProcessor
from pyhealth.views.base import (
    FieldPlan,
    TaskView,
    ViewManifest,
    _numeric_to_1d,
    _reiterable_samples,
    _select_candidate_fields,
    _series_elements,
    register_view,
)
from pyhealth.views.vocab import format_code

_UNSUPPORTED_LEAF_TYPES = (Image, Volume, Video, Audio, Signal, GraphNode)


def _format_number(val: Any) -> str:
    f = float(val)
    if np.isnan(f):
        return "missing"
    if np.isinf(f):
        return str(f)
    if f.is_integer() and abs(f) < 1e15:
        return str(int(f))
    return format(f, ".6g")


class _LLMSupportAccumulator:
    """Streaming support tracker for LLMTextView across training samples."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.seen_non_null = False
        self.non_record_type: str | None = None
        self.types: set[type] = set()
        self.sample_shapes: set[str] = set()
        self.struct_slots: dict[str, _LLMSupportAccumulator] = {}
        self.seq_has_elements = False
        self.seq_elem_types: set[type] = set()
        self.seq_struct_acc: _LLMSupportAccumulator | None = None

    def update(self, value: Any) -> None:
        if value is None:
            return
        self.seen_non_null = True
        if not is_record(value):
            if self.non_record_type is None:
                self.non_record_type = type(value).__name__
            return
        vtype = type(value)
        self.types.add(vtype)
        if len(self.sample_shapes) < 10:
            self.sample_shapes.add(describe_record_shape(value))
        if vtype is StructNode:
            for slot, slot_val in (value.data or {}).items():
                acc = self.struct_slots.get(slot)
                if acc is None:
                    acc = _LLMSupportAccumulator(f"{self.path}.{slot}")
                    self.struct_slots[slot] = acc
                acc.update(slot_val)
        elif vtype in (SeriesNode, SetNode):
            for el in value.data or []:
                self.seq_has_elements = True
                etype = type(el)
                self.seq_elem_types.add(etype)
                if etype is StructNode:
                    if self.seq_struct_acc is None:
                        self.seq_struct_acc = _LLMSupportAccumulator(self.path)
                    self.seq_struct_acc.update(el)

    def finalize(
        self,
        view: LLMTextView,
        dropped_fields: dict[str, str],
        warnings_list: list[str],
    ) -> bool:
        path = self.path
        if not self.seen_non_null:
            view._handle_unsupported(
                path, "all training values are None/missing", dropped_fields, warnings_list
            )
            return False
        if self.non_record_type is not None:
            view._handle_unsupported(
                path,
                f"expected Record, got {self.non_record_type}",
                dropped_fields,
                warnings_list,
            )
            return False
        types = self.types
        first_shape = next(iter(sorted(self.sample_shapes)), path)
        if types <= set(_UNSUPPORTED_LEAF_TYPES):
            view._handle_unsupported(
                path,
                f"non-text modality ({first_shape}, {path})",
                dropped_fields,
                warnings_list,
            )
            return False
        if types <= {GraphNode}:
            view._handle_unsupported(
                path,
                f"non-text modality ({first_shape}, {path})",
                dropped_fields,
                warnings_list,
            )
            return False
        if types <= {StructNode}:
            if not self.struct_slots:
                view._handle_unsupported(
                    path,
                    "StructNode has no slots in training samples",
                    dropped_fields,
                    warnings_list,
                )
                return False
            supported_slots: list[str] = []
            for slot in sorted(self.struct_slots):
                if self.struct_slots[slot].finalize(view, dropped_fields, warnings_list):
                    supported_slots.append(slot)
            view._allowed_struct_slots[path] = tuple(supported_slots)
            if not supported_slots:
                view._handle_unsupported(
                    path,
                    "StructNode has no supported child slots",
                    dropped_fields,
                    warnings_list,
                )
                return False
            return True
        if types <= {SeriesNode, SetNode}:
            if not self.seq_has_elements:
                view._handle_unsupported(
                    path,
                    f"{path} has no elements in training samples",
                    dropped_fields,
                    warnings_list,
                )
                return False
            elem_types = self.seq_elem_types
            supported_types = elem_types - set(_UNSUPPORTED_LEAF_TYPES) - {GraphNode}
            if supported_types == {StructNode} and self.seq_struct_acc is not None:
                unsupported = elem_types & (set(_UNSUPPORTED_LEAF_TYPES) | {GraphNode})
                if unsupported:
                    names = ", ".join(sorted(t.__name__ for t in unsupported))
                    view._handle_unsupported(
                        f"{path}.item",
                        f"series/set of unsupported modality ({names}, {path}.item)",
                        dropped_fields,
                        warnings_list,
                    )
                return self.seq_struct_acc.finalize(view, dropped_fields, warnings_list)
            unsupported = elem_types & (set(_UNSUPPORTED_LEAF_TYPES) | {GraphNode})
            if unsupported:
                names = ", ".join(sorted(t.__name__ for t in unsupported))
                if not supported_types:
                    view._handle_unsupported(
                        path,
                        f"series/set of unsupported modality ({names}, {path})",
                        dropped_fields,
                        warnings_list,
                    )
                else:
                    view._handle_unsupported(
                        f"{path}.item",
                        f"series/set of unsupported modality ({names}, {path}.item)",
                        dropped_fields,
                        warnings_list,
                    )
            return bool(supported_types) and not (
                supported_types <= set(_UNSUPPORTED_LEAF_TYPES)
            )
        if types <= {Numeric, Code, CodeSet, Text, EventSeries}:
            return True
        if types & {Numeric, Code, CodeSet, Text, EventSeries, StructNode, SeriesNode, SetNode}:
            unsupported = types & (set(_UNSUPPORTED_LEAF_TYPES) | {GraphNode})
            if unsupported and not (
                types <= (set(_UNSUPPORTED_LEAF_TYPES) | {GraphNode})
            ):
                names = ", ".join(sorted(t.__name__ for t in unsupported))
                view._handle_unsupported(
                    path,
                    f"unsupported {names} element in multimodal {path}",
                    dropped_fields,
                    warnings_list,
                )
            return True
        shapes = ", ".join(sorted(self.sample_shapes))
        view._handle_unsupported(
            path,
            f"unsupported or heterogeneous record shape ({shapes})",
            dropped_fields,
            warnings_list,
        )
        return False


@register_view("llm_text")
class LLMTextView(TaskView):
    """Serializes supported Record IR fields into a single clinical ``prompt`` string.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.data.records import ColumnSpec, Numeric, Text
        >>> from pyhealth.views.llm import LLMTextView
        >>> samples = [{
        ...     "note": Text(text="admitted with chest pain"),
        ...     "hr": Numeric(np.array(80.0), ColumnSpec(("heart_rate [bpm]",))),
        ... }]
        >>> view = LLMTextView()
        >>> _manifest = view.fit(samples, ["note", "hr"])
        >>> prompt = view.transform(samples[0])["prompt"]
        >>> "heart_rate [bpm]=80" in prompt
        True
        >>> "admitted with chest pain" in prompt
        True
    """

    name = "llm_text"

    def __init__(
        self,
        *,
        max_steps: int | None = 32,
        max_events: int | None = 64,
        include_fields: Sequence[str] | None = None,
        exclude_fields: Sequence[str] | None = None,
        on_unsupported: Literal["drop", "error"] = "error",
        field_reducers=None,
        drop_modalities: Sequence[type[Record]] = (),
    ) -> None:
        super().__init__(
            on_unsupported=on_unsupported,
            include_fields=include_fields,
            exclude_fields=exclude_fields,
            field_reducers=field_reducers,
            drop_modalities=drop_modalities,
        )
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
        if max_events is not None and max_events < 1:
            raise ValueError(f"max_events must be >= 1, got {max_events}.")
        self.max_steps = max_steps
        self.max_events = max_events
        self._consumed_sources: tuple[str, ...] = ()
        self._allowed_struct_slots: dict[str, tuple[str, ...]] = {}

    @property
    def requires_fit(self) -> bool:
        return False

    def _view_cache_params(self) -> dict[str, Any]:
        return {"max_steps": self.max_steps, "max_events": self.max_events}

    def fit(
        self,
        samples: Iterable[dict[str, Any]],
        input_keys: Sequence[str],
    ) -> ViewManifest:
        samples = _reiterable_samples(samples)
        self._allowed_struct_slots = {}
        consumed_sources: list[str] = []
        dropped_fields: dict[str, str] = {}
        warnings_list: list[str] = []
        candidates = _select_candidate_fields(
            input_keys, self.include_fields, self.exclude_fields
        )
        accs = {field: _LLMSupportAccumulator(field) for field in candidates}
        raw_non_null: dict[str, bool] = {field: False for field in candidates}
        truncated_series: set[str] = set()
        truncated_events: set[str] = set()
        for sample in samples:
            for field in candidates:
                raw = self._apply_reducer(field, sample.get(field))
                if raw is not None:
                    raw_non_null[field] = True
                pruned = self._prune_record(field, raw, dropped_fields, warnings_list)
                accs[field].update(pruned)
                if (
                    field not in truncated_series
                    and isinstance(pruned, SeriesNode)
                    and pruned.time is not None
                    and self.max_steps is not None
                    and len(pruned.data or []) > self.max_steps
                ):
                    truncated_series.add(field)
                if (
                    field not in truncated_events
                    and isinstance(pruned, EventSeries)
                    and self.max_events is not None
                    and len(pruned.codes or []) > self.max_events
                ):
                    truncated_events.add(field)
        for field in candidates:
            acc = accs[field]
            if self.drop_modalities and raw_non_null[field] and not acc.seen_non_null:
                continue
            if acc.finalize(self, dropped_fields, warnings_list):
                consumed_sources.append(field)
            if field in truncated_series:
                warnings_list.append(
                    f"Field {field!r}: series truncated to last "
                    f"{self.max_steps} step(s)."
                )
            if field in truncated_events:
                warnings_list.append(
                    f"Field {field!r}: EventSeries truncated to last "
                    f"{self.max_events} event(s)."
                )
        if not consumed_sources:
            raise ValueError(
                f"{type(self).__name__} could not consume any input fields "
                f"(candidates={list(candidates)}, dropped={sorted(dropped_fields)})."
            )
        self._consumed_sources = tuple(consumed_sources)
        consumed = {
            "prompt": FieldPlan(
                self._consumed_sources,
                "prompt",
                f"clinical_text_summary(max_steps={self.max_steps}, "
                f"max_events={self.max_events})",
            )
        }
        self._manifest = ViewManifest(
            self.name, consumed, dropped_fields, tuple(warnings_list)
        )
        return self._manifest

    # -- rendering ----------------------------------------------------------
    def _format_numeric(self, rec: Numeric, field_path: str) -> str:
        arr = _numeric_to_1d(rec)
        spec = getattr(rec, "spec", None)
        columns = tuple(getattr(spec, "columns", ()) or ()) if spec is not None else ()
        parts: list[str] = []
        for j, v in enumerate(arr.tolist()):
            if j < len(columns):
                name = columns[j]
            else:
                name = f"col_{j}"
            parts.append(f"{name}={_format_number(v)}")
        return ", ".join(parts)

    def _format_record(self, rec: Any, path: str) -> str:
        if rec is None:
            return ""
        if isinstance(rec, _UNSUPPORTED_LEAF_TYPES + (GraphNode,)):
            return ""
        if isinstance(rec, Numeric):
            return self._format_numeric(rec, path)
        if isinstance(rec, Code):
            return format_code(rec.code, getattr(rec, "namespace", None))
        if isinstance(rec, CodeSet):
            ns = getattr(rec, "namespace", None)
            return "; ".join(format_code(c, ns) for c in (rec.codes or []))
        if isinstance(rec, Text):
            load = getattr(rec, "load", None)
            if callable(load):
                try:
                    load()
                except (OSError, ValueError) as exc:
                    logger.warning("Text.load() failed for %r: %s", path, exc)
            text = getattr(rec, "text", None)
            return str(text).strip() if text is not None else ""
        if isinstance(rec, StructNode):
            allowed = self._allowed_struct_slots.get(path)
            lines: list[str] = []
            for slot in sorted((rec.data or {}).keys()):
                if allowed is not None and slot not in allowed:
                    continue
                value = rec.data[slot]  # type: ignore[index]
                content = self._format_record(value, f"{path}.{slot}")
                if content:
                    lines.append(f"  {slot}: {content}")
            return "\n".join(lines)
        if isinstance(rec, SetNode):
            parts = [self._format_record(el, path) for el in (rec.data or [])]
            return "; ".join(p for p in parts if p)
        if isinstance(rec, EventSeries):
            return self._format_event_series(rec, path)
        if isinstance(rec, SeriesNode):
            return self._format_series(rec, path)
        return ""

    def _format_series(self, rec: SeriesNode, path: str) -> str:
        elements, times = _series_elements(rec)
        total = len(elements)
        start = 0
        omitted = 0
        if self.max_steps is not None and total > self.max_steps:
            omitted = total - self.max_steps
            start = omitted
            elements = elements[start:]
            if times is not None:
                times = times[start:]
        lines: list[str] = []
        if omitted:
            lines.append(f"  ... ({omitted} earlier steps omitted)")
        for i, el in enumerate(elements):
            content = self._format_record(el, path)
            if not content:
                continue
            header = (
                f"t={_format_number(times[i])}" if times is not None else f"step {start + i}"
            )
            if "\n" in content:
                lines.append(f"  {header}:\n{content}")
            else:
                lines.append(f"  {header}: {content}")
        return "\n".join(lines)

    def _format_event_series(self, rec: EventSeries, path: str) -> str:
        time = np.asarray(rec.time, dtype=np.float64).reshape(-1) if rec.time is not None else np.empty(0)
        order = np.argsort(time, kind="mergesort") if time.size else np.arange(0)
        codes = list(rec.codes or [])
        ns = getattr(rec, "namespace", None)
        values = rec.values
        vals = (
            np.asarray(values, dtype=np.float64).reshape(-1)
            if values is not None
            else None
        )
        items: list[tuple[int, str]] = []
        for idx in order.tolist():
            if idx >= len(codes):
                continue
            line = f"t={_format_number(time[idx])} {format_code(codes[idx], ns)}"
            if vals is not None and idx < vals.size and np.isfinite(vals[idx]):
                line += f" = {_format_number(vals[idx])}"
            items.append((idx, line))
        total = len(items)
        omitted = 0
        if self.max_events is not None and total > self.max_events:
            omitted = total - self.max_events
            items = items[omitted:]
        lines: list[str] = []
        if omitted:
            lines.append(f"  ... ({omitted} earlier events omitted)")
        lines.extend(f"  {line}" for _i, line in items)
        return "\n".join(lines)

    def transform(self, sample: dict[str, Any]) -> dict[str, Any]:
        if self._manifest is None:
            self.fit([sample], list(sample.keys()))
        sections: list[str] = []
        for field in self._consumed_sources:
            rec = self._apply_reducer(field, sample.get(field))
            rec = self._prune_value(rec)
            if rec is None:
                continue
            content = self._format_record(rec, field)
            if not content:
                continue
            axis = getattr(rec, "axis", None)
            if isinstance(rec, (SeriesNode, EventSeries)) and axis is not None:
                heading = f"{field} ({axis})"
                sections.append(f"{heading}:\n{content}")
            elif isinstance(rec, (SeriesNode, EventSeries)):
                sections.append(f"{field}:\n{content}")
            else:
                sections.append(f"{field}: {content}")
        return {"prompt": "\n\n".join(sections)}

    def output_processors(self) -> dict[str, FeatureProcessor]:
        return {"prompt": RawProcessor()}
