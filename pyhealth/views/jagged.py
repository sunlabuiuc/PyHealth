"""JaggedView: lowers Record IR fields to JaggedFeatureProcessor CSR tensors."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pyhealth.data.records import Record
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.processors.jagged_processor import JaggedFeatureProcessor, LevelConfig
from pyhealth.views.base import (
    FieldPlan,
    TaskView,
    ViewManifest,
    _align_series_time,
    _codes_of,
    _FieldPattern,
    _FieldStream,
    _get_col_names,
    _inspect_fields_streaming,
    _MappedStream,
    _numeric_to_1d,
    _reiterable_samples,
    _select_candidate_fields,
    _series_elements,
    _source_field_name,
    _target_field_name,
    register_view,
)
from pyhealth.views.vocab import format_code


def _series_time(
    record: Any,
    elements_len: int,
    axis: str | None = None,
    field: str = "",
) -> list[float]:
    if record is not None and getattr(record, "time", None) is not None:
        idx_time = _align_series_time(record, axis, field)
        order = np.argsort(idx_time, kind="mergesort") if elements_len else np.arange(0)
        return [float(idx_time[i]) for i in order.tolist()] if elements_len else []
    if axis is not None and record is not None and elements_len > 0:
        raise ValueError(
            f"Field {field!r}: expected timed series on axis "
            f"{axis!r}, got untimed record (time=None)."
        )
    return [float(i) for i in range(elements_len)]


@dataclass
class _SeriesNumericAdapter:
    width: int
    timed: bool
    slot: str | None = None
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> dict[str, Any]:
        elements, _ = _series_elements(rec, self.slot)
        rows = [_numeric_to_1d(el, self.width) for el in elements]
        values = (
            np.stack(rows).astype(np.float64)
            if rows
            else np.empty((0, self.width), dtype=np.float64)
        )
        out: dict[str, Any] = {"values": values}
        out["time"] = (
            _series_time(rec, len(elements), self.axis, self.field)
            if self.timed
            else [float(i) for i in range(len(elements))]
        )
        return out


@dataclass
class _NumericAdapter:
    width: int

    def __call__(self, rec: Any) -> dict[str, Any]:
        return {"values": [_numeric_to_1d(rec, self.width).tolist()]}


@dataclass
class _StructAdapter:
    num_slots: tuple[tuple[str, int, int], ...]  # (name, offset, width)
    code_slots: tuple[str, ...]
    num_width: int

    def __call__(self, rec: Any) -> dict[str, Any]:
        data = getattr(rec, "data", None) or {}
        row: list[float] = []
        for name, _offset, width in self.num_slots:
            row.extend(_numeric_to_1d(data.get(name), width).tolist())
        out: dict[str, Any] = {}
        if self.num_width:
            out["values"] = [row]
        if self.code_slots:
            tokens: list[str] = []
            for name in self.code_slots:
                codes = _codes_of(data.get(name))
                tokens.append(codes[0] if codes else "<unk>")
            out["tokens"] = tokens
        return out


@dataclass
class _CodeAdapter:
    slot: str | None = None

    def __call__(self, rec: Any) -> dict[str, Any]:
        codes = _codes_of(rec)
        return {"tokens": [codes[0] if codes else "<unk>"]}


@dataclass
class _CodeSetAdapter:
    slot: str | None = None

    def __call__(self, rec: Any) -> dict[str, Any]:
        return {"tokens": _codes_of(rec)}


@dataclass
class _SeriesCodeSetAdapter:
    timed: bool
    slot: str | None = None
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> dict[str, Any]:
        elements, _ = _series_elements(rec, self.slot)
        return {
            "time": (
                _series_time(rec, len(elements), self.axis, self.field)
                if self.timed
                else [float(i) for i in range(len(elements))]
            ),
            "children": [{"tokens": _codes_of(el)} for el in elements],
        }


@dataclass
class _SeriesCodeAdapter:
    timed: bool
    slot: str | None = None
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> dict[str, Any]:
        elements, _ = _series_elements(rec, self.slot)
        tokens: list[str] = []
        for el in elements:
            codes = _codes_of(el)
            tokens.append(codes[0] if codes else "<unk>")
        return {
            "time": (
                _series_time(rec, len(elements), self.axis, self.field)
                if self.timed
                else [float(i) for i in range(len(elements))]
            ),
            "tokens": tokens,
        }


@dataclass
class _EventSeriesAdapter:
    has_values: bool
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> dict[str, Any]:
        if rec is None:
            out: dict[str, Any] = {"time": [], "tokens": []}
            if self.has_values:
                out["values"] = np.empty((0, 1), dtype=np.float64)
            return out
        time = _align_series_time(rec, self.axis, self.field)
        order = np.argsort(time, kind="mergesort") if time.size else np.arange(0)
        codes = list(rec.codes or [])
        out = {
            "time": [float(time[i]) for i in order.tolist()],
            "tokens": [
                format_code(codes[i], getattr(rec, "namespace", None))
                for i in order.tolist()
                if i < len(codes)
            ],
        }
        if self.has_values:
            values = rec.values
            vals = (
                np.asarray(values, dtype=np.float64).reshape(-1)
                if values is not None
                else np.full((len(codes),), np.nan)
            )
            out["values"] = [
                [float(vals[i]) if i < vals.size else float("nan")]
                for i in order.tolist()
            ]
        return out


@register_view("jagged")
class JaggedView(TaskView):
    """Projects Record IR fields onto :class:`~pyhealth.processors.JaggedFeatureProcessor`.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.data.records import Code, ColumnSpec, Numeric, StructNode
        >>> from pyhealth.views.jagged import JaggedView
        >>> samples = [{"static": StructNode({
        ...     "age": Numeric(np.array(65.0), ColumnSpec(("age [years]",))),
        ...     "sex": Code("F", "sex"),
        ... })}]
        >>> view = JaggedView()
        >>> manifest = view.fit(samples, ["static"])
        >>> manifest.consumed_fields["static"].rule
        'struct_to_jagged_single'
        >>> manifest.consumed_fields["static"].feature_names
        ('age [years]', 'sex')
        >>> isinstance(view.transform(samples[0])["static"], tuple)
        True
    """

    name = "jagged"

    def __init__(
        self,
        *,
        forward_fill: bool = True,
        normalize: bool = True,
        missing_indicator: bool = True,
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
        self.forward_fill = forward_fill
        self.normalize = normalize
        self.missing_indicator = missing_indicator
        self._processors: dict[str, JaggedFeatureProcessor] = {}
        self._adapters: dict[str, Any] = {}
        self._source_by_target: dict[str, str] = {}

    def _view_cache_params(self) -> dict[str, Any]:
        return {
            "forward_fill": self.forward_fill,
            "normalize": self.normalize,
            "missing_indicator": self.missing_indicator,
        }

    def _build_numeric_level(
        self, ordering: str, width: int, *, forward_fill: bool
    ) -> LevelConfig:
        impute: list[dict[str, Any]] = []
        if forward_fill:
            impute.append({"method": "forward_fill"})
        impute.extend([{"method": "mean", "by_dims": ()}, {"method": "zero"}])
        level: LevelConfig = {
            "ordering": ordering,  # type: ignore[typeddict-item]
            "values": [width],
            "impute": impute,  # type: ignore[arg-type]
            "missing_indicator": self.missing_indicator,
        }
        if self.normalize:
            level["normalize"] = {"method": "zscore"}
        return level

    def _fit_one(
        self,
        target: str,
        source: str,
        records: Iterable[Any],
        pattern: _FieldPattern,
        slot: str | None,
    ) -> FieldPlan:
        kind = pattern.kind
        if kind == "series_numeric":
            ordering = "series" if pattern.timed else "sequence"
            proc = JaggedFeatureProcessor(
                levels=[
                    self._build_numeric_level(
                        ordering, pattern.width, forward_fill=self.forward_fill
                    )
                ]
            )
            adapter: Any = _SeriesNumericAdapter(
                pattern.width, pattern.timed, slot, axis=pattern.axis, field=target
            )
            rule = f"series_numeric_to_jagged_{ordering}"
            feature_names = (
                tuple(pattern.columns)
                if pattern.columns and len(pattern.columns) == pattern.width
                else _get_col_names(None, pattern.width, target)
            )
        elif kind == "numeric":
            proc = JaggedFeatureProcessor(
                levels=[
                    self._build_numeric_level(
                        "single", pattern.width, forward_fill=False
                    )
                ]
            )
            adapter = _NumericAdapter(pattern.width)
            rule = "numeric_to_jagged_single"
            feature_names = (
                tuple(pattern.columns)
                if pattern.columns and len(pattern.columns) == pattern.width
                else _get_col_names(None, pattern.width, target)
            )
        elif kind == "struct":
            num_slots: list[tuple[str, int, int]] = []
            code_slots: list[str] = []
            offset = 0
            for spec in pattern.slots:
                if spec.kind == "numeric":
                    num_slots.append((spec.name, offset, spec.width))
                    offset += spec.width
                elif spec.kind == "code":
                    code_slots.append(spec.name)
            num_width = offset
            level: LevelConfig = {"ordering": "single"}
            if num_width:
                built = self._build_numeric_level(
                    "single", num_width, forward_fill=False
                )
                level["values"] = built["values"]
                level["impute"] = built["impute"]
                if "normalize" in built:
                    level["normalize"] = built["normalize"]
                level["missing_indicator"] = built["missing_indicator"]
            if code_slots:
                level["tokens"] = 1
            proc = JaggedFeatureProcessor(levels=[level])
            adapter = _StructAdapter(
                tuple(num_slots), tuple(code_slots), num_width
            )
            rule = "struct_to_jagged_single"
            names: list[str] = []
            for spec in pattern.slots:
                if spec.kind == "numeric":
                    if spec.columns and len(spec.columns) == spec.width:
                        names.extend(spec.columns)
                    elif spec.width == 1:
                        names.append(spec.name)
                    else:
                        names.extend(_get_col_names(None, spec.width, spec.name))
                else:
                    names.append(spec.name)
            feature_names = tuple(names)
        elif kind == "code":
            proc = JaggedFeatureProcessor(
                levels=[{"ordering": "single", "tokens": 1}]
            )
            adapter = _CodeAdapter(slot)
            rule = "code_to_jagged_single"
            feature_names = ()
        elif kind in ("codeset", "set_code"):
            proc = JaggedFeatureProcessor(levels=[{"ordering": "set", "tokens": 1}])
            adapter = _CodeSetAdapter(slot)
            rule = "_to_jagged_set"
            feature_names = ()
        elif kind in ("series_codeset", "series_set_code"):
            ordering = "series" if pattern.timed else "sequence"
            proc = JaggedFeatureProcessor(
                levels=[{"ordering": "set", "tokens": 1}, {"ordering": ordering}]
            )
            adapter = _SeriesCodeSetAdapter(
                pattern.timed, slot, axis=pattern.axis, field=target
            )
            rule = f"_to_jagged_{ordering}_of_sets"
            feature_names = ()
        elif kind == "series_code":
            ordering = "series" if pattern.timed else "sequence"
            proc = JaggedFeatureProcessor(
                levels=[{"ordering": ordering, "tokens": 1}]
            )
            adapter = _SeriesCodeAdapter(
                pattern.timed, slot, axis=pattern.axis, field=target
            )
            rule = f"series_code_to_jagged_{ordering}"
            feature_names = ()
        elif kind == "event_series":
            level = LevelConfig({"ordering": "series", "tokens": 1})
            if pattern.has_values:
                built = self._build_numeric_level(
                    "series", 1, forward_fill=self.forward_fill
                )
                level["values"] = built["values"]
                level["impute"] = built["impute"]
                if "normalize" in built:
                    level["normalize"] = built["normalize"]
                level["missing_indicator"] = built["missing_indicator"]
            proc = JaggedFeatureProcessor(levels=[level])
            adapter = _EventSeriesAdapter(
                pattern.has_values, axis=pattern.axis, field=target
            )
            rule = (
                "event_series_to_jagged_token_value_series"
                if pattern.has_values
                else "event_series_to_jagged_token_series"
            )
            feature_names = ()
        else:  # pragma: no cover - guarded by caller
            raise ValueError(f"Unhandled pattern kind: {kind}")
        proc.fit(_MappedStream(records, target, adapter), target)
        self._processors[target] = proc
        self._adapters[target] = adapter
        self._source_by_target[target] = source
        return FieldPlan(
            (_source_field_name(source, slot),), target, rule, feature_names
        )

    def fit(
        self,
        samples: Iterable[dict[str, Any]],
        input_keys: Sequence[str],
    ) -> ViewManifest:
        samples = _reiterable_samples(samples)
        self._processors = {}
        self._adapters = {}
        self._source_by_target = {}
        consumed: dict[str, FieldPlan] = {}
        dropped_fields: dict[str, str] = {}
        warnings_list: list[str] = []
        field_kind_map = {
            "numeric": "series_numeric",
            "code": "series_code",
            "codeset": "series_codeset",
            "set_code": "series_set_code",
        }
        candidates = _select_candidate_fields(
            input_keys, self.include_fields, self.exclude_fields
        )
        patterns, all_pruned = _inspect_fields_streaming(
            samples, candidates, self, dropped_fields, warnings_list
        )
        for field in candidates:
            if field in all_pruned:
                continue
            pattern = patterns[field]
            if pattern.kind == "unsupported":
                for slot_name, reason in pattern.dropped_slots:
                    self._handle_unsupported(
                        f"{field}.{slot_name}", reason, dropped_fields, warnings_list
                    )
                self._handle_unsupported(
                    field,
                    pattern.reason or "unsupported field",
                    dropped_fields,
                    warnings_list,
                )
                continue
            field_stream = _FieldStream(samples, field, self)
            if pattern.kind == "series_struct":
                for slot_name, reason in pattern.dropped_slots:
                    self._handle_unsupported(
                        f"{field}.{slot_name}", reason, dropped_fields, warnings_list
                    )
                for spec in pattern.slots:
                    target = _target_field_name(field, spec.name)
                    virtual = _FieldPattern(
                        kind=field_kind_map[spec.kind],
                        width=spec.width,
                        timed=pattern.timed,
                        axis=pattern.axis,
                        columns=spec.columns,
                    )
                    plan = self._fit_one(
                        target, field, field_stream, virtual, slot=spec.name
                    )
                    consumed[plan.target_field] = plan
                continue
            if pattern.kind == "struct":
                for slot_name, reason in pattern.dropped_slots:
                    self._handle_unsupported(
                        f"{field}.{slot_name}", reason, dropped_fields, warnings_list
                    )
            plan = self._fit_one(
                _target_field_name(field), field, field_stream, pattern, slot=None,
            )
            consumed[plan.target_field] = plan
        if not consumed:
            raise ValueError(
                f"{type(self).__name__} could not consume any input fields "
                f"(candidates={list(candidates)}, dropped={sorted(dropped_fields)})."
            )
        self._manifest = ViewManifest(
            self.name, consumed, dropped_fields, tuple(warnings_list)
        )
        return self._manifest

    def transform(self, sample: dict[str, Any]) -> dict[str, Any]:
        self._require_fitted()
        out: dict[str, Any] = {}
        for target, adapter in self._adapters.items():
            source = self._source_by_target[target]
            rec = self._apply_reducer(source, sample.get(source))
            rec = self._prune_value(rec)
            out[target] = self._processors[target].process(adapter(rec))
        return out

    def output_processors(self) -> dict[str, FeatureProcessor]:
        return dict(self._processors)
