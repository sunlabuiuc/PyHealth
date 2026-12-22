"""LLMTextView: cross-field clinical text serializer emitting a 'prompt' field."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

logger = logging.getLogger(__name__)

import numpy as np

from pyhealth.data.records import (
    Audio,
    Code,
    CodeSet,
    EventSeries,
    FieldMetadata,
    GraphNode,
    Image,
    Numeric,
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

from .base import (
    FieldPlan,
    TaskView,
    ViewManifest,
    _materialize_samples,
    _numeric_to_1d,
    _select_candidate_fields,
    _series_elements,
    register_view,
)
from .vocab import format_code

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


@register_view("llm_text")
class LLMTextView(TaskView):
    """Serializes supported Record IR fields into a single clinical ``prompt`` string."""

    name = "llm_text"

    def __init__(
        self,
        *,
        max_steps: int | None = 32,
        max_events: int | None = 64,
        include_fields: Sequence[str] | None = None,
        exclude_fields: Sequence[str] | None = None,
        on_unsupported: Literal["drop", "error"] = "drop",
        field_reducers=None,
    ) -> None:
        super().__init__(
            on_unsupported=on_unsupported,
            include_fields=include_fields,
            exclude_fields=exclude_fields,
            field_reducers=field_reducers,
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

    # -- fit-time support inspection ---------------------------------------
    def _inspect_value_support(
        self,
        path: str,
        values: list[Any],
        dropped_fields: dict[str, str],
        warnings_list: list[str],
    ) -> bool:
        """Inspects whether ``path`` (recursively for StructNode) has supported records."""
        non_null = [v for v in values if v is not None]
        if not non_null:
            self._handle_unsupported(
                path, "all training values are None/missing", dropped_fields, warnings_list
            )
            return False
        non_records = [v for v in non_null if not is_record(v)]
        if non_records:
            self._handle_unsupported(
                path,
                f"expected Record, got {type(non_records[0]).__name__}",
                dropped_fields,
                warnings_list,
            )
            return False
        types = {type(v) for v in non_null}
        if types <= set(_UNSUPPORTED_LEAF_TYPES):
            self._handle_unsupported(
                path,
                f"non-text modality ({describe_record_shape(non_null[0])}, {path})",
                dropped_fields,
                warnings_list,
            )
            return False
        if types <= {GraphNode}:
            self._handle_unsupported(
                path,
                f"non-text modality ({describe_record_shape(non_null[0])}, {path})",
                dropped_fields,
                warnings_list,
            )
            return False
        if types <= {StructNode}:
            slot_values: dict[str, list[Any]] = {}
            for node in non_null:
                for slot, value in (node.data or {}).items():
                    slot_values.setdefault(slot, []).append(value)
            if not slot_values:
                self._handle_unsupported(
                    path,
                    "StructNode has no slots in training samples",
                    dropped_fields,
                    warnings_list,
                )
                return False
            supported_slots: list[str] = []
            for slot in sorted(slot_values):
                if self._inspect_value_support(
                    f"{path}.{slot}", slot_values[slot], dropped_fields, warnings_list
                ):
                    supported_slots.append(slot)
            self._allowed_struct_slots[path] = tuple(supported_slots)
            if not supported_slots:
                self._handle_unsupported(
                    path,
                    "StructNode has no supported child slots",
                    dropped_fields,
                    warnings_list,
                )
                return False
            return True
        if types <= {SeriesNode, SetNode}:
            elements: list[Any] = []
            for node in non_null:
                elements.extend(list(node.data or []))
            if not elements:
                self._handle_unsupported(
                    path,
                    f"{path} has no elements in training samples",
                    dropped_fields,
                    warnings_list,
                )
                return False
            elem_types = {type(e) for e in elements}
            supported_types = elem_types - set(_UNSUPPORTED_LEAF_TYPES) - {GraphNode}
            # StructNode elements: inspect at ``path`` so slot drops are
            # recorded as ``f"{path}.{slot}"`` (e.g. ``visits.cxr``).
            if supported_types == {StructNode}:
                return self._inspect_value_support(
                    path,
                    elements,
                    dropped_fields,
                    warnings_list,
                )
            unsupported = elem_types & (set(_UNSUPPORTED_LEAF_TYPES) | {GraphNode})
            if unsupported:
                names = ", ".join(sorted(t.__name__ for t in unsupported))
                if not supported_types:
                    # Entire SeriesNode/SetNode field unsupported: audit under
                    # the field's own path (e.g. "cxr"), like other views.
                    self._handle_unsupported(
                        path,
                        f"series/set of unsupported modality ({names}, {path})",
                        dropped_fields,
                        warnings_list,
                    )
                else:
                    self._handle_unsupported(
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
        # Heterogeneous mix: supported if any supported type is present;
        # unsupported instances are skipped at render time.
        if types & {Numeric, Code, CodeSet, Text, EventSeries, StructNode, SeriesNode, SetNode}:
            unsupported = types & (set(_UNSUPPORTED_LEAF_TYPES) | {GraphNode})
            if unsupported and not (
                types <= (set(_UNSUPPORTED_LEAF_TYPES) | {GraphNode})
            ):
                names = ", ".join(sorted(t.__name__ for t in unsupported))
                self._handle_unsupported(
                    path,
                    f"unsupported {names} element in multimodal {path}",
                    dropped_fields,
                    warnings_list,
                )
            return True
        shapes = ", ".join(sorted({describe_record_shape(v) for v in non_null[:10]}))
        self._handle_unsupported(
            path,
            f"unsupported or heterogeneous record shape ({shapes})",
            dropped_fields,
            warnings_list,
        )
        return False

    def fit(
        self,
        samples: Iterable[dict[str, Any]],
        field_metadata: Mapping[str, FieldMetadata],
        input_keys: Sequence[str],
    ) -> ViewManifest:
        samples = _materialize_samples(samples)
        self._field_metadata = dict(field_metadata)
        self._allowed_struct_slots = {}
        consumed_sources: list[str] = []
        dropped_fields: dict[str, str] = {}
        warnings_list: list[str] = []
        for field in _select_candidate_fields(
            input_keys, self.include_fields, self.exclude_fields
        ):
            values = [
                self._apply_reducer(field, s.get(field), field_metadata)
                for s in samples
            ]
            if self._inspect_value_support(field, values, dropped_fields, warnings_list):
                consumed_sources.append(field)
            # Truncation warnings from training lengths.
            for v in values:
                if (
                    isinstance(v, SeriesNode)
                    and v.time is not None
                    and self.max_steps is not None
                    and len(v.data or []) > self.max_steps
                ):
                    warnings_list.append(
                        f"Field {field!r}: series truncated to last "
                        f"{self.max_steps} step(s)."
                    )
                    break
                if (
                    isinstance(v, EventSeries)
                    and self.max_events is not None
                    and len(v.codes or []) > self.max_events
                ):
                    warnings_list.append(
                        f"Field {field!r}: EventSeries truncated to last "
                        f"{self.max_events} event(s)."
                    )
                    break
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
    def _slot_meta(
        self, path: str, slot: str, parent_meta: FieldMetadata | None
    ) -> FieldMetadata | None:
        return (
            self._field_metadata.get(f"{path}.{slot}")
            or self._field_metadata.get(f"{path}.item.{slot}")
            or parent_meta
        )

    def _format_numeric(
        self, rec: Numeric, field_path: str, meta: FieldMetadata | None
    ) -> str:
        arr = _numeric_to_1d(rec)
        columns = list(getattr(meta, "columns", ()) or ()) if meta else []
        parts: list[str] = []
        for j, v in enumerate(arr.tolist()):
            col = columns[j] if j < len(columns) else None
            name = col.name if col is not None else f"col_{j}"
            categories = getattr(col, "categories", None) if col else None
            if categories and float(v) in categories:
                rendered = str(categories[float(v)])
            elif categories and v in categories:  # type: ignore[operator]
                rendered = str(categories[v])  # type: ignore[index]
            else:
                rendered = _format_number(v)
            unit = (getattr(col, "unit", None) if col else None) or (
                getattr(meta, "unit", None) if meta else None
            )
            parts.append(f"{name}={rendered}" + (f" {unit}" if unit else ""))
        return ", ".join(parts)

    def _format_record(
        self, rec: Any, path: str, meta: FieldMetadata | None
    ) -> str:
        if rec is None:
            return ""
        if isinstance(rec, _UNSUPPORTED_LEAF_TYPES + (GraphNode,)):
            return ""
        if isinstance(rec, Numeric):
            return self._format_numeric(rec, path, meta)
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
                content = self._format_record(
                    value, f"{path}.{slot}", self._slot_meta(path, slot, meta)
                )
                if content:
                    lines.append(f"  {slot}: {content}")
            return "\n".join(lines)
        if isinstance(rec, SetNode):
            item_meta = self._field_metadata.get(f"{path}.item") or meta
            parts = [
                self._format_record(el, path, item_meta) for el in (rec.data or [])
            ]
            return "; ".join(p for p in parts if p)
        if isinstance(rec, EventSeries):
            return self._format_event_series(rec, path, meta)
        if isinstance(rec, SeriesNode):
            return self._format_series(rec, path, meta)
        return ""

    def _format_series(
        self, rec: SeriesNode, path: str, meta: FieldMetadata | None
    ) -> str:
        elements, times = _series_elements(rec)
        item_meta = self._field_metadata.get(f"{path}.item") or meta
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
            content = self._format_record(el, path, item_meta)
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

    def _format_event_series(
        self, rec: EventSeries, path: str, meta: FieldMetadata | None
    ) -> str:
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
        unit = getattr(meta, "unit", None) if meta else None
        items: list[tuple[int, str]] = []
        for idx in order.tolist():
            if idx >= len(codes):
                continue
            line = f"t={_format_number(time[idx])} {format_code(codes[idx], ns)}"
            if vals is not None and idx < vals.size and np.isfinite(vals[idx]):
                line += f" = {_format_number(vals[idx])}" + (f" {unit}" if unit else "")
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
            self.fit([sample], {}, list(sample.keys()))
        sections: list[str] = []
        for field in self._consumed_sources:
            rec = self._apply_reducer(
                field, sample.get(field), self._field_metadata
            )
            if rec is None:
                continue
            meta = self._field_metadata.get(field)
            content = self._format_record(rec, field, meta)
            if not content:
                continue
            axis = getattr(rec, "axis", None) or (getattr(meta, "axis", None) if meta else None)
            if isinstance(rec, (SeriesNode, EventSeries)) and axis is not None:
                heading = (
                    f"{field} (origin={axis.origin}, unit={axis.unit})"
                )
                sections.append(f"{heading}:\n{content}")
            elif isinstance(rec, (SeriesNode, EventSeries)):
                sections.append(f"{field}:\n{content}")
            else:
                sections.append(f"{field}: {content}")
        return {"prompt": "\n\n".join(sections)}

    def output_processors(self) -> dict[str, FeatureProcessor]:
        return {"prompt": RawProcessor()}
