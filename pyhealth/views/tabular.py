"""TabularView: lowers Record IR fields to fixed-width float32 vectors."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from pyhealth.data.records import Record
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.processors.dense_processor import (
    DenseStaticProcessor,
    TabularSeriesProcessor,
)
from pyhealth.views.base import (
    FieldPlan,
    TaskView,
    ViewManifest,
    _align_series_time,
    _codes_of,
    _DenseVectorDescriptor,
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
from pyhealth.views.vocab import RuntimeVocab, format_code

_EVENT_SUMMARIES = ("last", "mean", "min", "max", "count")


def _sort_series_indices(time: Any) -> np.ndarray:
    arr = np.asarray(time, dtype=np.float64).reshape(-1) if time is not None else np.empty(0)
    if arr.size < 2 or bool(np.all(np.diff(arr) >= 0)):
        return np.arange(arr.size, dtype=np.int64)
    return np.argsort(arr, kind="mergesort")


def _collect_all_tokens(rec: Any, slot: str | None = None) -> list[str]:
    if rec is None:
        return []
    if slot is not None or type(rec).__name__ == "SeriesNode":
        elements, _t = _series_elements(rec, slot)
        return [tok for el in elements for tok in _codes_of(el)]
    return _codes_of(rec)


@dataclass
class _SeriesAdapter:
    width: int
    timed: bool
    slot: str | None = None
    axis: str | None = None
    field: str = ""

    def adapt_fit(self, rec: Any) -> dict[str, Any]:
        return self._adapt(rec, empty_row=False)

    def adapt_transform(self, rec: Any) -> dict[str, Any]:
        return self._adapt(rec, empty_row=True)

    def __call__(self, rec: Any) -> dict[str, Any]:
        return self.adapt_transform(rec)

    def _adapt(self, rec: Any, *, empty_row: bool) -> dict[str, Any]:
        elements, _ = _series_elements(rec, self.slot)
        if not elements:
            if self.timed and rec is not None and getattr(rec, "time", None) is not None:
                _align_series_time(rec, self.axis, self.field)
            if empty_row:
                return {
                    "time": [0.0],
                    "values": np.full((1, self.width), np.nan, dtype=np.float64),
                }
            return {"time": [], "values": np.empty((0, self.width), dtype=np.float64)}
        values = np.stack([_numeric_to_1d(el, self.width) for el in elements])
        if self.timed and rec is not None and getattr(rec, "time", None) is not None:
            time = _align_series_time(rec, self.axis, self.field)
            order = _sort_series_indices(time)
            time_list = [float(time[i]) for i in order.tolist()]
        elif self.timed and self.axis is not None and rec is not None:
            raise ValueError(
                f"Field {self.field!r}: expected timed series on axis "
                f"{self.axis!r}, got untimed record (time=None)."
            )
        else:
            time_list = [float(i) for i in range(len(elements))]
        return {"time": time_list, "values": values}


@dataclass
class _StaticAdapter:
    width: int

    def __call__(self, rec: Any) -> dict[str, Any]:
        return {"values": [_numeric_to_1d(rec, self.width).tolist()]}


@dataclass
class _StructRowAdapter:
    num_slots: tuple[tuple[str, int, int], ...]

    def __call__(self, rec: Any) -> dict[str, Any]:
        data = getattr(rec, "data", None) or {}
        row: list[float] = []
        for nm, _o, w in self.num_slots:
            row.extend(_numeric_to_1d(data.get(nm), w).tolist())
        return {"values": [row]}


@dataclass
class _StructTransform:
    num_proc: DenseStaticProcessor | None
    num_slots: tuple[tuple[str, int, int], ...]
    code_slots: tuple[str, ...]
    slot_vocabs: dict[str, RuntimeVocab]

    def __call__(self, rec: Any) -> torch.Tensor:
        data = getattr(rec, "data", None) or {}
        parts: list[torch.Tensor] = []
        if self.num_proc is not None:
            row: list[float] = []
            for name, _off, width in self.num_slots:
                row.extend(_numeric_to_1d(data.get(name), width).tolist())
            parts.append(self.num_proc.process({"values": [row]}))
        for slot in self.code_slots:
            vocab = self.slot_vocabs[slot]
            vec = torch.zeros(len(vocab.non_special_tokens()), dtype=torch.float32)
            for tok in _codes_of(data.get(slot)):
                col = vocab.encode(tok) - len(vocab.special_tokens)
                if 0 <= col < vec.numel():
                    vec[col] = 1.0
            parts.append(vec)
        if not parts:
            return torch.zeros(0, dtype=torch.float32)
        return torch.cat(parts)


@dataclass
class _BagTransform:
    code_to_idx: dict[str, int]
    width: int
    is_count: bool
    slot: str | None = None
    series: bool = False

    def __call__(self, rec: Any) -> torch.Tensor:
        if self.series or self.slot is not None:
            tokens = _collect_all_tokens(rec, self.slot)
        else:
            tokens = _codes_of(rec)
        vec = torch.zeros(self.width, dtype=torch.float32)
        for tok in tokens:
            idx = self.code_to_idx.get(tok)
            if idx is None:
                continue
            if self.is_count:
                vec[idx] += 1.0
            else:
                vec[idx] = 1.0
        return vec


def _event_per_code(
    rec: Any,
    axis: str | None = None,
    field: str = "",
) -> tuple[list[str], list[float]]:
    """(formatted codes, values) time-sorted stably; values NaN when absent."""
    if rec is None:
        return [], []
    time = _align_series_time(rec, axis, field)
    if time.size and not bool(np.all(np.isfinite(time))):
        raise ValueError(
            f"Field {field!r}: EventSeries time must contain only finite values."
        )
    if not getattr(rec, "codes", None):
        return [], []
    order = _sort_series_indices(time)
    codes = list(rec.codes or [])
    ns = getattr(rec, "namespace", None)
    values = rec.values
    vals = (
        np.asarray(values, dtype=np.float64).reshape(-1)
        if values is not None
        else np.full((len(codes),), np.nan)
    )
    if vals.size and bool(np.any(np.isinf(vals))):
        raise ValueError(
            f"Field {field!r}: EventSeries values must not contain +/-inf."
        )
    out_codes: list[str] = []
    out_vals: list[float] = []
    for i in order.tolist():
        if i >= len(codes):
            continue
        out_codes.append(format_code(codes[i], ns))
        out_vals.append(float(vals[i]) if i < vals.size else float("nan"))
    return out_codes, out_vals


def _event_raw_summaries(
    rec: Any,
    codes: list[str],
    code_to_idx: dict[str, int],
    summaries: Sequence[str],
    *,
    axis: str | None = None,
    field: str = "",
) -> np.ndarray:
    ev_codes, ev_vals = _event_per_code(rec, axis=axis, field=field)
    by_code: dict[str, list[float]] = {c: [] for c in codes}
    for code, val in zip(ev_codes, ev_vals):
        if code in by_code and np.isfinite(val):
            by_code[code].append(val)
    out = np.zeros(len(codes) * len(summaries), dtype=np.float64)
    for code, vals in by_code.items():
        base = code_to_idx[code] * len(summaries)
        measured = vals
        for j, name in enumerate(summaries):
            if name == "count":
                out[base + j] = len(ev_codes) and sum(
                    1 for c in ev_codes if c == code
                )
            elif not measured:
                out[base + j] = 0.0
            elif name == "last":
                out[base + j] = measured[-1]
            elif name == "mean":
                out[base + j] = float(np.mean(measured))
            elif name == "min":
                out[base + j] = float(np.min(measured))
            elif name == "max":
                out[base + j] = float(np.max(measured))
    return out


@dataclass
class _EventSeriesValueTransform:
    codes: tuple[str, ...]
    code_to_idx: dict[str, int]
    means: np.ndarray
    stds: np.ndarray
    summaries: tuple[str, ...]
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> torch.Tensor:
        raw = _event_raw_summaries(
            rec,
            list(self.codes),
            self.code_to_idx,
            self.summaries,
            axis=self.axis,
            field=self.field,
        )
        std = np.asarray(self.stds, dtype=np.float64)
        mean = np.asarray(self.means, dtype=np.float64)
        out = np.where(std > 0, (raw - mean) / np.where(std > 0, std, 1.0), raw - mean)
        return torch.from_numpy(out.astype(np.float32))


@dataclass
class _EventSeriesCountTransform:
    codes: tuple[str, ...]
    code_to_idx: dict[str, int]
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> torch.Tensor:
        ev_codes, _ = _event_per_code(rec, axis=self.axis, field=self.field)
        vec = torch.zeros(len(self.codes), dtype=torch.float32)
        for code in ev_codes:
            idx = self.code_to_idx.get(code)
            if idx is not None:
                vec[idx] += 1.0
        return vec


@register_view("tabular")
class TabularView(TaskView):
    """Projects Record IR fields onto fixed-width tabular float32 vectors.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.data.records import Code, ColumnSpec, Numeric, StructNode
        >>> from pyhealth.views.tabular import TabularView
        >>> samples = [{"static": StructNode({
        ...     "age": Numeric(np.array(65.0), ColumnSpec(("age [years]",))),
        ...     "sex": Code("F", "sex"),
        ... })}]
        >>> view = TabularView(normalize=False, missing_indicator=False)
        >>> manifest = view.fit(samples, ["static"])
        >>> manifest.consumed_fields["static"].feature_names
        ('age [years]', 'sex=sex::F')
        >>> view.transform(samples[0])["static"].tolist()
        [65.0, 1.0]
        >>> view.output_processors()["static"].size()
        2
    """

    name = "tabular"

    def __init__(
        self,
        *,
        summaries: Iterable[str] = ("last", "mean", "min", "max", "measured"),
        forward_fill: bool = True,
        normalize: bool = True,
        missing_indicator: bool = True,
        bag_mode: Literal["binary", "count"] = "binary",
        min_freq: int = 1,
        max_vocab_size: int | None = None,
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
        if bag_mode not in ("binary", "count"):
            raise ValueError(f"bag_mode must be 'binary' or 'count', got {bag_mode!r}.")
        self.summaries = tuple(summaries)
        self.forward_fill = forward_fill
        self.normalize = normalize
        self.missing_indicator = missing_indicator
        self.bag_mode = bag_mode
        self.min_freq = min_freq
        self.max_vocab_size = max_vocab_size
        self._processors: dict[str, FeatureProcessor] = {}
        self._transforms: dict[str, tuple[str, Any]] = {}  # target -> (source, adapter)

    def _view_cache_params(self) -> dict[str, Any]:
        return {
            "summaries": list(self.summaries),
            "forward_fill": self.forward_fill,
            "normalize": self.normalize,
            "missing_indicator": self.missing_indicator,
            "bag_mode": self.bag_mode,
            "min_freq": self.min_freq,
            "max_vocab_size": self.max_vocab_size,
        }

    def _make_vocab(self, tokens: Iterable[str]) -> RuntimeVocab:
        return RuntimeVocab(min_freq=self.min_freq, max_size=self.max_vocab_size).fit(tokens)

    def _fit_one(
        self,
        field: str,
        pattern: _FieldPattern,
        raw_values: Iterable[Any],
        dropped_fields: dict[str, str],
        warnings_list: list[str],
        slot: str | None = None,
    ) -> FieldPlan | None:
        kind = pattern.kind
        target = _target_field_name(field, slot)
        source_fields = (_source_field_name(field, slot),)
        vocab_dict: dict[str, int] | None = None
        if kind == "series_numeric":
            adapter = _SeriesAdapter(
                pattern.width, pattern.timed, slot, axis=pattern.axis, field=target
            )
            proc: FeatureProcessor = TabularSeriesProcessor(
                summaries=self.summaries,
                forward_fill=self.forward_fill,
                normalize=self.normalize,
            )
            proc.fit(_MappedStream(raw_values, target, adapter.adapt_fit), target)
            col_names = (
                tuple(pattern.columns)
                if pattern.columns and len(pattern.columns) == pattern.width
                else _get_col_names(None, pattern.width, target)
            )
            feature_names = tuple(
                f"{name}_{summary}"
                for summary in self.summaries
                for name in col_names
            )
            rule = "series_numeric_to_tabular_summaries"
            self._processors[target] = proc
            self._transforms[target] = (field, adapter)
            return FieldPlan(source_fields, target, rule, feature_names)
        if kind == "numeric":
            proc = DenseStaticProcessor(
                normalize=self.normalize, missing_indicator=self.missing_indicator
            )
            adapter = _StaticAdapter(pattern.width)
            proc.fit(_MappedStream(raw_values, target, adapter), target)
            names = list(
                tuple(pattern.columns)
                if pattern.columns and len(pattern.columns) == pattern.width
                else _get_col_names(None, pattern.width, target)
            )
            if self.missing_indicator:
                names.extend(f"{n}_missing" for n in list(names))
            self._processors[target] = proc
            self._transforms[target] = (field, adapter)
            return FieldPlan(
                source_fields, target, "numeric_to_dense_static", tuple(names)
            )
        if kind == "struct":
            num_slots: list[tuple[str, int, int]] = []
            code_slots: list[str] = []
            offset = 0
            for spec in pattern.slots:
                if spec.kind == "numeric":
                    num_slots.append((spec.name, offset, spec.width))
                    offset += spec.width
                elif spec.kind == "code":
                    code_slots.append(spec.name)
            num_proc: DenseStaticProcessor | None = None
            num_names: list[str] = []
            if offset:
                num_proc = DenseStaticProcessor(
                    normalize=self.normalize, missing_indicator=self.missing_indicator
                )

                row_adapter = _StructRowAdapter(tuple(num_slots))
                num_proc.fit(_MappedStream(raw_values, target, row_adapter), target)
                for spec in pattern.slots:
                    if spec.kind == "numeric":
                        if spec.columns and len(spec.columns) == spec.width:
                            num_names.extend(spec.columns)
                        elif spec.width == 1:
                            num_names.append(spec.name)
                        else:
                            num_names.extend(_get_col_names(None, spec.width, spec.name))
                if self.missing_indicator:
                    num_names.extend(f"{n}_missing" for n in list(num_names))
            slot_vocabs: dict[str, RuntimeVocab] = {}
            vocab_dict = {}
            for cs in code_slots:
                v = self._make_vocab(
                    t
                    for r in raw_values
                    for t in _codes_of((getattr(r, "data", None) or {}).get(cs))
                )
                slot_vocabs[cs] = v
                for tok in v.non_special_tokens():
                    vocab_dict[f"{cs}={tok}"] = v.encode(tok)
            transform = _StructTransform(
                num_proc, tuple(num_slots), tuple(code_slots), slot_vocabs
            )
            width = 0
            if num_proc is not None and num_proc.size() is not None:
                width += int(num_proc.size())
            width += sum(len(v.non_special_tokens()) for v in slot_vocabs.values())
            names = list(num_names)
            for cs in code_slots:
                names.extend(f"{cs}={tok}" for tok in slot_vocabs[cs].non_special_tokens())
            self._processors[target] = _DenseVectorDescriptor(
                width, tuple(names), learns_statistics=True
            )
            self._transforms[target] = (field, transform)
            return FieldPlan(
                source_fields, target, "struct_to_tabular_vector", tuple(names), vocab_dict or None
            )
        if kind in ("code", "codeset", "set_code", "series_code", "series_codeset", "series_set_code"):
            is_series = kind.startswith("series_")
            vocab = self._make_vocab(
                t
                for r in raw_values
                for t in (
                    _collect_all_tokens(r, slot)
                    if (is_series or slot is not None)
                    else _codes_of(r)
                )
            )
            cols = vocab.non_special_tokens()
            code_to_idx = {tok: i for i, tok in enumerate(cols)}
            transform = _BagTransform(
                code_to_idx, len(cols), self.bag_mode == "count", slot=slot, series=is_series
            )
            rule = f"{kind}_to_bag_of_codes_{self.bag_mode}"
            self._processors[target] = _DenseVectorDescriptor(
                len(cols), tuple(cols), learns_statistics=False
            )
            self._transforms[target] = (field, transform)
            return FieldPlan(source_fields, target, rule, tuple(cols), vocab.to_dict())
        if kind == "event_series":
            vocab = self._make_vocab(
                t
                for r in raw_values
                for t in _event_per_code(r, axis=pattern.axis, field=target)[0]
            )
            cols = vocab.non_special_tokens()
            if not cols:
                self._handle_unsupported(
                    _source_field_name(field, slot),
                    "EventSeries vocabulary is empty after frequency filtering",
                    dropped_fields,
                    warnings_list,
                )
                return None
            code_to_idx = {tok: i for i, tok in enumerate(cols)}
            if pattern.has_values:
                summaries = _EVENT_SUMMARIES
                width = len(cols) * len(summaries)
                count = 0
                mean = np.zeros(width, dtype=np.float64)
                m2 = np.zeros(width, dtype=np.float64)
                for r in raw_values:
                    row = _event_raw_summaries(
                        r,
                        cols,
                        code_to_idx,
                        summaries,
                        axis=pattern.axis,
                        field=target,
                    )
                    count += 1
                    delta = row - mean
                    mean += delta / count
                    m2 += delta * (row - mean)
                means = mean if count else np.zeros(width, dtype=np.float64)
                stds = (
                    np.sqrt(m2 / count)
                    if count
                    else np.ones(width, dtype=np.float64)
                )
                transform = _EventSeriesValueTransform(
                    tuple(cols),
                    code_to_idx,
                    means,
                    stds,
                    summaries,
                    axis=pattern.axis,
                    field=target,
                )
                feature_names = tuple(
                    f"{code}_{summary}" for code in cols for summary in summaries
                )
                rule = "event_series_to_per_code_summaries"
                self._processors[target] = _DenseVectorDescriptor(
                    len(feature_names), feature_names, learns_statistics=True
                )
            else:
                transform = _EventSeriesCountTransform(
                    tuple(cols),
                    code_to_idx,
                    axis=pattern.axis,
                    field=target,
                )
                feature_names = tuple(f"{code}_count" for code in cols)
                rule = "event_series_to_per_code_counts"
                self._processors[target] = _DenseVectorDescriptor(
                    len(feature_names), feature_names, learns_statistics=False
                )
            self._transforms[target] = (field, transform)
            return FieldPlan(source_fields, target, rule, feature_names, vocab.to_dict())
        raise ValueError(f"Unhandled pattern kind: {kind}")

    def fit(
        self,
        samples: Iterable[dict[str, Any]],
        input_keys: Sequence[str],
    ) -> ViewManifest:
        samples = _reiterable_samples(samples)
        self._processors = {}
        self._transforms = {}
        consumed: dict[str, FieldPlan] = {}
        dropped_fields: dict[str, str] = {}
        warnings_list: list[str] = []
        kind_map = {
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
                    virtual = _FieldPattern(
                        kind=kind_map[spec.kind],
                        width=spec.width,
                        timed=pattern.timed,
                        axis=pattern.axis,
                        columns=spec.columns,
                    )
                    plan = self._fit_one(
                        field,
                        virtual,
                        field_stream,
                        dropped_fields,
                        warnings_list,
                        slot=spec.name,
                    )
                    if plan is not None:
                        consumed[plan.target_field] = plan
                continue
            if pattern.kind == "struct":
                for slot_name, reason in pattern.dropped_slots:
                    self._handle_unsupported(
                        f"{field}.{slot_name}", reason, dropped_fields, warnings_list
                    )
            plan = self._fit_one(
                field, pattern, field_stream, dropped_fields, warnings_list, slot=None
            )
            if plan is not None:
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
        for target, (source, adapter) in self._transforms.items():
            rec = self._apply_reducer(source, sample.get(source))
            rec = self._prune_value(rec)
            out[target] = self._processors[target].process(adapter(rec))
        return out

    def output_processors(self) -> dict[str, FeatureProcessor]:
        return dict(self._processors)

