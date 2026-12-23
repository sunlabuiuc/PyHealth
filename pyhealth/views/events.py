"""EventView: whole-sample cross-field merger into chronological EHR timelines."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

from pyhealth.data.records import (
    axes_alignable,
    axis_dimension,
    convert_axis_values,
    parse_label_unit,
    unit_to_seconds,
)
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.processors.event_processor import (
    ORIGIN,
    EventBirthProcessor,
    EventStreamProcessor,
)
from pyhealth.views.base import (
    FieldPlan,
    TaskView,
    ViewManifest,
    _codes_of,
    _FieldPattern,
    _materialize_samples,
    _numeric_to_1d,
    _select_candidate_fields,
    _series_elements,
    inspect_field_pattern,
    register_view,
)
from pyhealth.views.vocab import format_code

_YEAR_SECONDS = 365.25 * 86400.0


class _EventStreamDescriptor(EventStreamProcessor):
    """Descriptor for merged chronological events produced by :class:`EventView`."""

    stores_tensor = False
    learns_statistics = False

    def __init__(
        self,
        source_fields: tuple[str, ...] = (),
        origin: str | None = None,
    ) -> None:
        super().__init__(names=[], time_unit="seconds")
        self.source_fields = tuple(source_fields)
        self.origin = origin

    def process(self, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return list(value)
        if isinstance(value, dict) and "values" in value:
            return super().process(value)
        return value

    def __repr__(self) -> str:
        return f"_EventStreamDescriptor(origin={self.origin!r}, sources={self.source_fields!r})"


class _EventBirthDescriptor(EventBirthProcessor):
    """Descriptor for birth_datetime produced by :class:`EventView`."""

    stores_tensor = False
    learns_statistics = False

    def __init__(self, source_field: str | None = None, age_index: int = 0) -> None:
        super().__init__(age_index=age_index)
        self.source_field = source_field

    def process(self, value: Any) -> Any:
        if value is None or isinstance(value, datetime):
            return value
        if isinstance(value, dict):
            return super().process(value)
        if isinstance(value, (int, float, np.floating)):
            age = float(value)  # type: ignore[arg-type]
            if np.isnan(age):
                return None
            return ORIGIN - timedelta(days=age * 365.25)
        return value

    def __repr__(self) -> str:
        return f"_EventBirthDescriptor(source_field={self.source_field!r})"


@dataclass
class _SeriesSpec:
    source_field: str
    kind: str  # event_series | series_numeric | series_code | series_codeset | series_set_code
    axis: str | None = None
    slot: str | None = None
    codes: tuple[str, ...] = ()
    units: tuple[str | None, ...] = ()


@dataclass
class _AgeSpec:
    source_field: str
    slot: str | None
    index: int
    factor: float  # seconds per age unit


def _is_time_axis(axis: str | None) -> bool:
    if axis is None:
        return False
    _origin, unit = parse_label_unit(axis)
    return unit is None or axis_dimension(unit) == "time"


def _age_factor(unit: str | None = None) -> float:
    unit = unit or "years"
    if axis_dimension(unit) == "time":
        try:
            return float(unit_to_seconds(unit))
        except (KeyError, ValueError) as exc:
            logger.warning("Unknown age unit %r: %s", unit, exc)
    return _YEAR_SECONDS


@register_view("events")
class EventView(TaskView):
    """Merges time-aligned Record IR streams into ``events`` and ``birth_datetime``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.data.records import ColumnSpec, Numeric, SeriesNode, StructNode
        >>> from pyhealth.views.events import EventView
        >>> samples = [{
        ...     "static": StructNode({
        ...         "age": Numeric(np.array(65.0), ColumnSpec(("age [years]",))),
        ...     }),
        ...     "labs": SeriesNode(
        ...         [Numeric(np.array(80.0), ColumnSpec(("heart_rate [bpm]",)))],
        ...         time=np.array([1.0]),
        ...         axis="icu_admission [hours]",
        ...     ),
        ... }]
        >>> view = EventView()
        >>> manifest = view.fit(samples, ["static", "labs"])
        >>> sorted(manifest.consumed_fields)
        ['birth_datetime', 'events']
        >>> out = view.transform(samples[0])
        >>> out["events"][0][1:]
        ('heart_rate', 80.0, 'bpm')
        >>> out["birth_datetime"] is not None
        True
    """

    name = "events"

    def __init__(
        self,
        *,
        origin: str | None = None,
        age_key: str = "age",
        code_prefix: str | None = None,
        code_overrides: Mapping[str, str] | None = None,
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
        self.origin = origin
        self.age_key = age_key
        self.code_prefix = code_prefix
        self.code_overrides: dict[str, str] = dict(code_overrides or {})
        self._primary_origin: str | None = origin
        self._primary_axis: str | None = origin
        self._series_specs: tuple[_SeriesSpec, ...] = ()
        self._age_spec: _AgeSpec | None = None

    @property
    def requires_fit(self) -> bool:
        return False

    def _view_cache_params(self) -> dict[str, Any]:
        return {
            "origin": self.origin,
            "age_key": self.age_key,
            "code_prefix": self.code_prefix,
            "code_overrides": dict(sorted(self.code_overrides.items())),
        }

    def _resolve_code(self, raw: str, formatted: str) -> str:
        return self.code_overrides.get(raw) or self.code_overrides.get(formatted) or formatted

    # -- age extraction ---------------------------------------------------
    def _extract_age_from_numeric(
        self,
        field: str,
        width: int,
        columns: tuple[str, ...],
        dropped_fields: dict[str, str],
        warnings_list: list[str],
    ) -> tuple[str, str | None, int, float] | None:
        age_idx: int | None = None
        age_unit: str | None = None
        for i, col in enumerate(columns):
            name, unit = parse_label_unit(col)
            if name.lower() == self.age_key.lower():
                age_idx = i
                age_unit = unit
                break
        if age_idx is None:
            if columns:
                for col in columns:
                    name, _u = parse_label_unit(col)
                    self._handle_unsupported(
                        f"{field}.{name}",
                        "static non-age column cannot be represented as timed events",
                        dropped_fields,
                        warnings_list,
                    )
            else:
                self._handle_unsupported(
                    field,
                    "static Numeric field has no column matching age_key "
                    f"{self.age_key!r} in its ColumnSpec",
                    dropped_fields,
                    warnings_list,
                )
            return None
        for i, col in enumerate(columns):
            if i != age_idx:
                name, _u = parse_label_unit(col)
                self._handle_unsupported(
                    f"{field}.{name}",
                    "static non-age column cannot be represented as timed events",
                    dropped_fields,
                    warnings_list,
                )
        return (field, None, age_idx, _age_factor(age_unit))

    def _extract_age_from_struct(
        self,
        field: str,
        pattern: _FieldPattern,
        dropped_fields: dict[str, str],
        warnings_list: list[str],
    ) -> tuple[str, str | None, int, float] | None:
        age_slot = None
        age_index = 0
        age_unit: str | None = None
        for spec in pattern.slots:
            if spec.kind != "numeric":
                continue
            # Slot name match (scalar), else spec-column match.
            slot_name, slot_unit = parse_label_unit(spec.name)
            matched: int | None = None
            matched_unit = slot_unit
            if slot_name.lower() == self.age_key.lower() and spec.width == 1:
                matched = 0
            else:
                for i, col in enumerate(spec.columns):
                    cname, cunit = parse_label_unit(col)
                    if cname.lower() == self.age_key.lower():
                        matched = i
                        matched_unit = cunit
                        break
                if matched is None and slot_name.lower() == self.age_key.lower():
                    matched = 0
            if matched is not None:
                age_slot = spec
                age_index = matched
                age_unit = matched_unit
                break
        if age_slot is None:
            self._handle_unsupported(
                field,
                f"StructNode has no numeric slot matching age_key {self.age_key!r}",
                dropped_fields,
                warnings_list,
            )
            return None
        for spec in pattern.slots:
            if spec is age_slot:
                # Drop any non-age columns inside the age slot itself.
                for i, col in enumerate(spec.columns):
                    if i != age_index:
                        cname, _u = parse_label_unit(col)
                        if cname.lower() != self.age_key.lower():
                            self._handle_unsupported(
                                f"{field}.{spec.name}.{cname}",
                                "static non-age column cannot be represented as timed events",
                                dropped_fields,
                                warnings_list,
                            )
                continue
            self._handle_unsupported(
                f"{field}.{spec.name}",
                "static non-age slot cannot be represented as timed events",
                dropped_fields,
                warnings_list,
            )
        return (field, age_slot.name, age_index, _age_factor(age_unit))

    # -- fit ---------------------------------------------------------------
    def fit(
        self,
        samples: Iterable[dict[str, Any]],
        input_keys: Sequence[str],
    ) -> ViewManifest:
        samples = _materialize_samples(samples)
        candidates = _select_candidate_fields(
            input_keys, self.include_fields, self.exclude_fields
        )
        patterns: dict[str, _FieldPattern] = {}
        values_by_field: dict[str, list[Any]] = {}
        for field in candidates:
            vals = [self._apply_reducer(field, s.get(field)) for s in samples]
            values_by_field[field] = vals
            patterns[field] = inspect_field_pattern(field, vals)

        # Primary origin: explicit override, else first time-dimension series.
        primary_origin = self.origin
        primary_axis = self.origin
        if primary_origin is None:
            for field in candidates:
                pat = patterns[field]
                axis = pat.axis
                if pat.kind in (
                    "event_series", "series_numeric", "series_code",
                    "series_codeset", "series_set_code", "series_struct",
                ) and _is_time_axis(axis):
                    primary_origin = parse_label_unit(axis)[0]
                    primary_axis = axis
                    break
        self._primary_origin = primary_origin
        self._primary_axis = primary_axis

        consumed: dict[str, FieldPlan] = {}
        dropped_fields: dict[str, str] = {}
        warnings_list: list[str] = []
        specs: list[_SeriesSpec] = []
        age_spec: _AgeSpec | None = None

        def _record_age(spec_tuple) -> None:
            nonlocal age_spec
            if spec_tuple is None:
                return
            src, slot_name, idx, factor = spec_tuple
            if age_spec is not None:
                warnings_list.append(
                    "multiple age fields found; keeping first age source"
                )
                self._handle_unsupported(
                    src,
                    "multiple age fields found; keeping first age source",
                    dropped_fields,
                    warnings_list,
                )
                return
            age_spec = _AgeSpec(src, slot_name, idx, factor)

        series_kinds = {
            "event_series", "series_numeric", "series_code",
            "series_codeset", "series_set_code",
        }
        for field in candidates:
            pat = patterns[field]
            if pat.kind == "unsupported":
                for slot_name, reason in pat.dropped_slots:
                    self._handle_unsupported(
                        f"{field}.{slot_name}", reason, dropped_fields, warnings_list
                    )
                self._handle_unsupported(
                    field,
                    pat.reason or "unsupported field",
                    dropped_fields,
                    warnings_list,
                )
                continue
            if pat.kind == "numeric":
                _record_age(
                    self._extract_age_from_numeric(
                        field, pat.width, pat.columns, dropped_fields, warnings_list
                    )
                )
                continue
            if pat.kind == "struct":
                for slot_name, reason in pat.dropped_slots:
                    # Unsupported slots are dropped regardless of age handling.
                    self._handle_unsupported(
                        f"{field}.{slot_name}", reason, dropped_fields, warnings_list
                    )
                _record_age(
                    self._extract_age_from_struct(
                        field, pat, dropped_fields, warnings_list
                    )
                )
                continue
            if pat.kind in series_kinds or pat.kind == "series_struct":
                axis = pat.axis
                if pat.kind != "event_series" and not pat.timed:
                    self._handle_unsupported(
                        field,
                        "untimed SeriesNode cannot be placed on a timeline",
                        dropped_fields,
                        warnings_list,
                    )
                    continue
                if not _is_time_axis(axis):
                    self._handle_unsupported(
                        field,
                        f"series axis {axis} is missing or not in 'time' dimension",
                        dropped_fields,
                        warnings_list,
                    )
                    continue
                _axis_origin, _axis_unit = parse_label_unit(axis)
                _prim_origin, _prim_unit = (
                    parse_label_unit(primary_axis) if primary_axis is not None else (None, None)
                )
                _alignable = primary_axis is not None and (
                    axes_alignable(axis, primary_axis)
                    or (
                        _axis_origin == _prim_origin
                        and (_axis_unit is None or _prim_unit is None)
                    )
                )
                if primary_axis is not None and not _alignable:
                    self._handle_unsupported(
                        field,
                        f"axis {axis!r} is not alignable with "
                        f"primary axis {primary_axis!r}",
                        dropped_fields,
                        warnings_list,
                    )
                    continue
                if pat.kind == "series_struct":
                    for slot_name, reason in pat.dropped_slots:
                        self._handle_unsupported(
                            f"{field}.{slot_name}",
                            reason,
                            dropped_fields,
                            warnings_list,
                        )
                    for spec in pat.slots:
                        codes, units = self._slot_codes_units(field, spec)
                        kind_map = {
                            "numeric": "series_numeric",
                            "code": "series_code",
                            "codeset": "series_codeset",
                            "set_code": "series_set_code",
                        }
                        specs.append(
                            _SeriesSpec(
                                source_field=field,
                                kind=kind_map[spec.kind],
                                axis=axis,
                                slot=spec.name,
                                codes=codes,
                                units=units,
                            )
                        )
                elif pat.kind == "series_numeric":
                    codes, units = self._numeric_codes_units(field, pat.width, pat.columns, None)
                    specs.append(
                        _SeriesSpec(field, pat.kind, axis, None, codes, units)
                    )
                else:
                    specs.append(_SeriesSpec(field, pat.kind, axis))
                continue
            self._handle_unsupported(
                field,
                f"field pattern {pat.kind} has no timeline representation",
                dropped_fields,
                warnings_list,
            )

        self._series_specs = tuple(specs)
        self._age_spec = age_spec
        source_fields = tuple(dict.fromkeys(s.source_field for s in specs))
        consumed["events"] = FieldPlan(
            source_fields,
            "events",
            f"merge_chronological_events(origin={primary_origin})",
        )
        if age_spec is not None:
            consumed["birth_datetime"] = FieldPlan(
                (age_spec.source_field,),
                "birth_datetime",
                f"age_to_birth_datetime(origin={primary_origin})",
            )
        self._manifest = ViewManifest(
            self.name, consumed, dropped_fields, tuple(warnings_list)
        )
        return self._manifest

    def _numeric_codes_units(
        self,
        field: str,
        width: int,
        columns: tuple[str, ...],
        slot: str | None,
    ) -> tuple[tuple[str, ...], tuple[str | None, ...]]:
        codes: list[str] = []
        units: list[str | None] = []
        prefix = f"{field}.{slot}" if slot else field
        for j in range(width):
            if columns and j < len(columns):
                col_name, col_unit = parse_label_unit(columns[j])
                code = self.code_overrides.get(
                    col_name,
                    f"{self.code_prefix}/{col_name}" if self.code_prefix else col_name,
                )
                # Also honour overrides keyed by computed code, if any.
                code = self.code_overrides.get(code, code)
            else:
                col_name = f"col_{j}"
                col_unit = None
                if self.code_overrides.get(col_name):
                    code = self.code_overrides[col_name]
                elif width == 1:
                    code = prefix
                else:
                    code = f"{prefix}/{col_name}"
            codes.append(code)
            units.append(col_unit)
        return tuple(codes), tuple(units)

    def _slot_codes_units(
        self, field: str, spec: Any
    ) -> tuple[tuple[str, ...], tuple[str | None, ...]]:
        if spec.kind != "numeric":
            return (f"{field}.{spec.name}",), (None,)
        return self._numeric_codes_units(field, spec.width, tuple(spec.columns or ()), spec.name)

    def _to_seconds(self, time_arr: np.ndarray, src_axis: str | None, field: str) -> np.ndarray:
        if src_axis is None:
            raise ValueError(f"Field {field!r}: missing coordinate axis.")
        arr = np.asarray(time_arr, dtype=np.float64).reshape(-1)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Field {field!r}: timestamps must be finite.")
        _origin, unit = parse_label_unit(src_axis)
        if unit is None:
            return arr
        if axis_dimension(unit) != "time":
            raise ValueError(f"Field {field!r}: axis unit {unit!r} is not a time unit.")
        primary = self._primary_axis
        if primary is not None and primary != src_axis and axes_alignable(src_axis, primary):
            converted = convert_axis_values(arr, src_axis, primary)
            _po, primary_unit = parse_label_unit(primary)
            factor = float(unit_to_seconds(primary_unit)) if primary_unit is not None else 1.0
            return np.asarray(converted, dtype=np.float64) * factor
        return arr * float(unit_to_seconds(unit))

    # -- transform ----------------------------------------------------------
    def transform(self, sample: dict[str, Any]) -> dict[str, Any]:
        if self._manifest is None:
            self.fit([sample], list(sample.keys()))
        events: list[tuple[datetime, str, float | None, str | None]] = []
        for spec in self._series_specs:
            rec = self._apply_reducer(spec.source_field, sample.get(spec.source_field))
            if rec is None:
                continue
            self._emit_spec(spec, rec, events)
        events.sort(key=lambda item: item[0])

        birth: datetime | None = None
        if self._age_spec is not None:
            birth = self._birth_datetime(sample)
        descriptor = _EventStreamDescriptor(
            tuple(dict.fromkeys(s.source_field for s in self._series_specs)),
            self._primary_origin,
        )
        processed_events = descriptor.process(events)
        birth_proc = _EventBirthDescriptor(
            self._age_spec.source_field if self._age_spec else None,
            self._age_spec.index if self._age_spec else 0,
        )
        return {
            "events": processed_events,
            "birth_datetime": birth_proc.process(birth),
        }

    def _sorted_times(self, rec: Any, spec: _SeriesSpec) -> tuple[np.ndarray, list[int]]:
        time = np.asarray(rec.time, dtype=np.float64).reshape(-1)
        order = np.argsort(time, kind="mergesort") if time.size else np.arange(0)
        axis = getattr(rec, "axis", None) or spec.axis
        seconds = self._to_seconds(
            time[order] if time.size else time, axis, spec.source_field
        )
        return seconds, order.tolist()

    def _emit_spec(
        self,
        spec: _SeriesSpec,
        rec: Any,
        events: list[tuple[datetime, str, float | None, str | None]],
    ) -> None:
        field = spec.source_field
        if spec.kind == "event_series":
            seconds, order = self._sorted_times(rec, spec)
            codes = list(rec.codes or [])
            ns = getattr(rec, "namespace", None)
            values = rec.values
            vals = (
                np.asarray(values, dtype=np.float64).reshape(-1)
                if values is not None
                else None
            )
            for pos, idx in enumerate(order):
                if idx >= len(codes):
                    continue
                when = ORIGIN + timedelta(seconds=float(seconds[pos]))
                code = self._resolve_code(
                    codes[idx], format_code(codes[idx], ns)
                )
                value: float | None = None
                if vals is not None and idx < vals.size:
                    v = float(vals[idx])
                    if np.isinf(v):
                        raise ValueError(
                            f"Field {field!r}: non-finite value {v} at event {idx}."
                        )
                    value = None if np.isnan(v) else v
                events.append((when, code, value, None))
            return

        elements, _t = _series_elements(rec, spec.slot)
        if spec.kind == "series_numeric":
            seconds, order = self._sorted_times(rec, spec)
            rows = [
                _numeric_to_1d(elements[i], len(spec.codes)) if elements else None
                for i in order
            ]
            for pos, row in enumerate(rows):
                if row is None:
                    continue
                when = ORIGIN + timedelta(seconds=float(seconds[pos]))
                for col_idx, v in enumerate(row):
                    fv = float(v)
                    if np.isnan(fv):
                        continue
                    if np.isinf(fv):
                        raise ValueError(
                            f"Field {field!r}: non-finite value {fv} "
                            f"at event {col_idx}."
                        )
                    events.append(
                        (
                            when,
                            spec.codes[col_idx],
                            fv,
                            spec.units[col_idx] if col_idx < len(spec.units) else None,
                        )
                    )
            return

        # Code-bearing series: one event per code present at each step.
        seconds, order = self._sorted_times(rec, spec)
        for pos, idx in enumerate(order):
            if idx >= len(elements):
                continue
            when = ORIGIN + timedelta(seconds=float(seconds[pos]))
            for raw in _codes_of(elements[idx]):
                code = self._resolve_code(raw, raw)
                # _resolve_code expects (raw, formatted); both are the
                # formatted token here, overrides keyed by it still apply.
                events.append((when, code, None, None))

    def _birth_datetime(self, sample: dict[str, Any]) -> datetime | None:
        assert self._age_spec is not None
        spec = self._age_spec
        rec = self._apply_reducer(spec.source_field, sample.get(spec.source_field))
        if rec is None:
            return None
        if spec.slot is not None:
            data = getattr(rec, "data", None) or {}
            age_rec = data.get(spec.slot)
            if age_rec is None:
                return None
            arr = _numeric_to_1d(age_rec)
        else:
            arr = _numeric_to_1d(rec)
            if spec.index >= arr.size:
                return None
        age = float(arr[spec.index])
        if np.isnan(age):
            return None
        if np.isinf(age):
            raise ValueError(
                f"Field {spec.source_field!r}: non-finite age {age}."
            )
        return ORIGIN - timedelta(seconds=age * spec.factor)

    def output_processors(self) -> dict[str, FeatureProcessor]:
        return {
            "events": _EventStreamDescriptor(
                tuple(dict.fromkeys(s.source_field for s in self._series_specs)),
                self._primary_origin,
            ),
            "birth_datetime": _EventBirthDescriptor(
                self._age_spec.source_field if self._age_spec else None,
                self._age_spec.index if self._age_spec else 0,
            ),
        }
