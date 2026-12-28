"""DenseView: lowers Record IR fields to padded dense tensors & token sequences."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from pyhealth.data.records import Record
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.processors.dense_processor import (
    DenseSeriesProcessor,
    DenseStaticProcessor,
)
from pyhealth.processors.nested_sequence_processor import NestedSequenceProcessor
from pyhealth.processors.sequence_processor import SequenceProcessor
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


class _ViewNestedSequenceProcessor(NestedSequenceProcessor):
    """NestedSequenceProcessor descriptor whose size() returns vocab size."""

    def size(self) -> int:
        return len(self.code_vocab)


def _sort_series_indices(time: Any) -> np.ndarray:
    arr = np.asarray(time, dtype=np.float64).reshape(-1) if time is not None else np.empty(0)
    if arr.size < 2 or bool(np.all(np.diff(arr) >= 0)):
        return np.arange(arr.size, dtype=np.int64)
    return np.argsort(arr, kind="mergesort")


def _extract_codeset_tokens(rec: Any) -> list[str]:
    return _codes_of(rec)


@dataclass
class _SeriesNumericAdapter:
    width: int
    timed: bool
    slot: str | None = None
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> dict[str, Any]:
        elements, _ = _series_elements(rec, self.slot)
        if not elements:
            if self.timed and rec is not None and getattr(rec, "time", None) is not None:
                _align_series_time(rec, self.axis, self.field)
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
class _StaticNumericAdapter:
    width: int

    def __call__(self, rec: Any) -> dict[str, Any]:
        return {"values": [_numeric_to_1d(rec, self.width).tolist()]}


@dataclass
class _StructTransform:
    num_proc: DenseStaticProcessor | None
    num_slots: tuple[tuple[str, int, int], ...]
    code_slots: tuple[str, ...]
    slot_vocabs: dict[str, RuntimeVocab]
    num_width: int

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
                idx = vocab.encode(tok)
                col = idx - len(vocab.special_tokens)
                if 0 <= col < vec.numel():
                    vec[col] = 1.0
            parts.append(vec)
        if not parts:
            return torch.zeros(0, dtype=torch.float32)
        return torch.cat(parts)


@dataclass
class _StructRowAdapter:
    num_slots: tuple[tuple[str, int, int], ...]

    def __call__(self, rec: Any) -> dict[str, Any]:
        data = getattr(rec, "data", None) or {}
        row: list[float] = []
        for nm, _o, w in self.num_slots:
            row.extend(_numeric_to_1d(data.get(nm), w).tolist())
        return {"values": [row]}


def _collect_tokens(rec: Any, kind: str, slot: str | None) -> list[str]:
    if kind == "series_code":
        elements, _t = _series_elements(rec, slot)
        return [t for el in elements for t in _codes_of(el)]
    return _codes_of(rec)


@dataclass
class _CodeSeqAdapter:
    slot: str | None = None

    def __call__(self, rec: Any) -> list[str]:
        return _codes_of(rec)


@dataclass
class _SeriesCodeSeqAdapter:
    slot: str | None = None

    def __call__(self, rec: Any) -> list[str]:
        elements, _ = _series_elements(rec, self.slot)
        out: list[str] = []
        for el in elements:
            out.extend(_codes_of(el))
        return out


@dataclass
class _SeriesCodeAdapter:
    slot: str | None = None

    def __call__(self, rec: Any) -> list[str]:
        elements, _ = _series_elements(rec, self.slot)
        out = []
        for el in elements:
            codes = _codes_of(el)
            out.append(codes[0] if codes else "<pad>")
        return out


@dataclass
class _NestedCodeSetAdapter:
    slot: str | None = None

    def __call__(self, rec: Any) -> list[list[str]]:
        elements, _ = _series_elements(rec, self.slot)
        return [_extract_codeset_tokens(el) for el in elements]


@dataclass
class _EventPivotAdapter:
    code_to_col: dict[str, int]
    fallback_width: int = 0
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> dict[str, Any]:
        width = len(self.code_to_col)
        if rec is None:
            return {"time": [], "values": np.empty((0, width), dtype=np.float64)}
        time = _align_series_time(rec, self.axis, self.field)
        if not getattr(rec, "codes", None):
            return {"time": [], "values": np.empty((0, width), dtype=np.float64)}
        order = _sort_series_indices(time)
        codes = list(rec.codes or [])
        ns = getattr(rec, "namespace", None)
        values = rec.values
        vals = (
            np.asarray(values, dtype=np.float64).reshape(-1)
            if values is not None
            else np.full((len(codes),), np.nan)
        )
        uniq, inverse = np.unique(time[order], return_inverse=True)
        matrix = np.full((uniq.size, width), np.nan, dtype=np.float64)
        for row_pos, idx in enumerate(order.tolist()):
            if idx >= len(codes):
                continue
            col = self.code_to_col.get(format_code(codes[idx], ns))
            if col is None:
                continue
            matrix[inverse[row_pos], col] = (
                float(vals[idx]) if idx < vals.size else float("nan")
            )
        return {"time": [float(t) for t in uniq.tolist()], "values": matrix}


@dataclass
class _EventSeqAdapter:
    axis: str | None = None
    field: str = ""

    def __call__(self, rec: Any) -> list[str]:
        if rec is None:
            return []
        time = _align_series_time(rec, self.axis, self.field)
        if not getattr(rec, "codes", None):
            return []
        order = _sort_series_indices(time)
        codes = list(rec.codes or [])
        ns = getattr(rec, "namespace", None)
        return [
            format_code(codes[i], ns) for i in order.tolist() if i < len(codes)
        ]


@register_view("dense")
class DenseView(TaskView):
    """Projects Record IR fields onto dense tensors and padded token sequences.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.data.records import Code, ColumnSpec, Numeric, StructNode
        >>> from pyhealth.views.dense import DenseView
        >>> samples = [{"static": StructNode({
        ...     "age": Numeric(np.array(65.0), ColumnSpec(("age [years]",))),
        ...     "sex": Code("F", "sex"),
        ... })}]
        >>> view = DenseView(normalize=False, missing_indicator=False)
        >>> manifest = view.fit(samples, ["static"])
        >>> manifest.consumed_fields["static"].feature_names
        ('age [years]', 'sex=sex::F')
        >>> view.transform(samples[0])["static"].tolist()
        [65.0, 1.0]
        >>> view.output_processors()["static"].size()
        2
    """

    name = "dense"

    def __init__(
        self,
        *,
        forward_fill: bool = True,
        normalize: bool = True,
        missing_indicator: bool = True,
        min_freq: int = 1,
        max_vocab_size: int | None = None,
        padding: int = 0,
        max_event_pivot_codes: int = 256,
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
        if padding < 0:
            raise ValueError(f"padding must be >= 0, got {padding}.")
        self.forward_fill = forward_fill
        self.normalize = normalize
        self.missing_indicator = missing_indicator
        self.min_freq = min_freq
        self.max_vocab_size = max_vocab_size
        self.padding = padding
        self.max_event_pivot_codes = max_event_pivot_codes
        self._processors: dict[str, FeatureProcessor] = {}
        self._adapters: dict[str, Any] = {}
        self._source_by_target: dict[str, str] = {}

    def _view_cache_params(self) -> dict[str, Any]:
        return {
            "forward_fill": self.forward_fill,
            "normalize": self.normalize,
            "missing_indicator": self.missing_indicator,
            "min_freq": self.min_freq,
            "max_vocab_size": self.max_vocab_size,
            "padding": self.padding,
            "max_event_pivot_codes": self.max_event_pivot_codes,
        }

    def _make_vocab(self, tokens: Iterable[str]) -> RuntimeVocab:
        return RuntimeVocab(min_freq=self.min_freq, max_size=self.max_vocab_size).fit(tokens)

    @staticmethod
    def _sequence_processor(vocab: RuntimeVocab) -> SequenceProcessor:
        proc = SequenceProcessor()
        proc.code_vocab = vocab.to_dict()
        proc._next_index = len(proc.code_vocab)
        return proc

    def _fit_one(
        self,
        target: str,
        source: str,
        records: Iterable[Any],
        pattern: _FieldPattern,
        slot: str | None,
        dropped_fields: dict[str, str],
        warnings_list: list[str],
    ) -> FieldPlan:
        kind = pattern.kind
        vocab_dict: dict[str, int] | None = None
        feature_names: tuple[str, ...] = ()
        if kind == "series_numeric":
            proc: FeatureProcessor = DenseSeriesProcessor(
                forward_fill=self.forward_fill,
                normalize=self.normalize,
                missing_indicator=self.missing_indicator,
            )
            adapter: Any = _SeriesNumericAdapter(
                pattern.width, pattern.timed, slot, axis=pattern.axis, field=target
            )
            rule = "series_numeric_to_dense_series"
            base_names = (
                _get_col_names(None, pattern.width, target)
                if not pattern.columns
                else tuple(pattern.columns)
            )
            feature_names = (
                base_names + tuple(f"{n}_missing" for n in base_names)
                if self.missing_indicator
                else base_names
            )
            proc.fit(_MappedStream(records, target, adapter), target)
        elif kind == "numeric":
            proc = DenseStaticProcessor(
                normalize=self.normalize, missing_indicator=self.missing_indicator
            )
            adapter = _StaticNumericAdapter(pattern.width)
            rule = "numeric_to_dense_static"
            base_names = (
                _get_col_names(None, pattern.width, target)
                if not pattern.columns
                else tuple(pattern.columns)
            )
            feature_names = (
                base_names + tuple(f"{n}_missing" for n in base_names)
                if self.missing_indicator
                else base_names
            )
            proc.fit(_MappedStream(records, target, adapter), target)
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
            num_proc: DenseStaticProcessor | None = None
            num_names: list[str] = []
            if num_width:
                num_proc = DenseStaticProcessor(
                    normalize=self.normalize, missing_indicator=self.missing_indicator
                )

                row_adapter = _StructRowAdapter(tuple(num_slots))
                num_proc.fit(_MappedStream(records, target, row_adapter), target)
                for spec in pattern.slots:
                    if spec.kind == "numeric":
                        if spec.columns and len(spec.columns) == spec.width:
                            num_names.extend(spec.columns)
                        elif spec.width == 1:
                            num_names.append(spec.name)
                        else:
                            num_names.extend(
                                _get_col_names(None, spec.width, spec.name)
                            )
                if self.missing_indicator:
                    num_names.extend(f"{n}_missing" for n in list(num_names))
            slot_vocabs: dict[str, RuntimeVocab] = {}
            vocab_dict = {}
            for cs in code_slots:
                v = self._make_vocab(
                    t
                    for r in records
                    for t in _codes_of((getattr(r, "data", None) or {}).get(cs))
                )
                slot_vocabs[cs] = v
                for tok in v.non_special_tokens():
                    vocab_dict[f"{cs}={tok}"] = v.encode(tok)
            adapter = _StructTransform(
                num_proc, tuple(num_slots), tuple(code_slots), slot_vocabs, num_width
            )
            # Width: numeric processor output (incl. indicators) + one-hot cols.
            width = 0
            if num_proc is not None and num_proc.size() is not None:
                width += int(num_proc.size())
            width += sum(len(v.non_special_tokens()) for v in slot_vocabs.values())
            names = list(num_names)
            for cs in code_slots:
                names.extend(
                    f"{cs}={tok}" for tok in slot_vocabs[cs].non_special_tokens()
                )
            feature_names = tuple(names)
            proc = _DenseVectorDescriptor(width, feature_names, learns_statistics=True)
            rule = "struct_to_dense_static"
        elif kind in ("code", "codeset", "set_code", "series_code"):
            vocab = self._make_vocab(
                t for r in records for t in _collect_tokens(r, kind, slot)
            )
            proc = self._sequence_processor(vocab)
            adapter = (
                _SeriesCodeAdapter(slot)
                if kind == "series_code"
                else _CodeSeqAdapter(slot)
            )
            rule = f"{kind}_to_sequence"
            vocab_dict = vocab.to_dict()
            feature_names = tuple(vocab.non_special_tokens())
        elif kind in ("series_codeset", "series_set_code"):
            adapter = _NestedCodeSetAdapter(slot)
            vocab = self._make_vocab(
                t for r in records for sub in adapter(r) for t in sub
            )
            proc = _ViewNestedSequenceProcessor(padding=self.padding)
            proc.code_vocab = vocab.to_dict()
            proc._next_index = len(proc.code_vocab)
            max_inner = 1
            for r in records:
                for sub in adapter(r):
                    max_inner = max(max_inner, len(sub))
            proc._max_inner_len = max_inner + self.padding
            rule = f"{kind}_to_nested_sequence"
            vocab_dict = vocab.to_dict()
            feature_names = tuple(vocab.non_special_tokens())
        elif kind == "event_series":
            adapter_seq = _EventSeqAdapter(axis=pattern.axis, field=target)
            vocab = self._make_vocab(
                t for r in records for t in adapter_seq(r)
            )
            non_special = vocab.non_special_tokens()
            if (
                pattern.has_values
                and non_special
                and len(non_special) <= self.max_event_pivot_codes
            ):
                proc = DenseSeriesProcessor(
                    forward_fill=self.forward_fill,
                    normalize=self.normalize,
                    missing_indicator=self.missing_indicator,
                )
                code_to_col = {tok: i for i, tok in enumerate(non_special)}
                adapter = _EventPivotAdapter(
                    code_to_col, axis=pattern.axis, field=target
                )
                rule = "event_series_pivoted_to_dense_series"
                base_names = tuple(non_special)
                feature_names = (
                    base_names + tuple(f"{n}_missing" for n in base_names)
                    if self.missing_indicator
                    else base_names
                )
                proc.fit(_MappedStream(records, target, adapter), target)
            else:
                proc = self._sequence_processor(vocab)
                adapter = adapter_seq
                if pattern.has_values:
                    rule = "event_series_codes_to_sequence_values_dropped"
                    warnings_list.append(
                        f"Field {target!r}: EventSeries values dropped in dense "
                        f"sequence (pivot limit {self.max_event_pivot_codes} exceeded or empty)."
                    )
                else:
                    rule = "event_series_codes_to_sequence"
                feature_names = tuple(non_special)
            vocab_dict = vocab.to_dict()
        else:  # pragma: no cover - guarded by caller
            raise ValueError(f"Unhandled pattern kind: {kind}")
        self._processors[target] = proc
        self._adapters[target] = adapter
        self._source_by_target[target] = source
        return FieldPlan(
            (_source_field_name(source, slot),), target, rule, feature_names, vocab_dict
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
                    target = _target_field_name(field, spec.name)
                    virtual = _FieldPattern(
                        kind=kind_map[spec.kind],
                        width=spec.width,
                        timed=pattern.timed,
                        axis=pattern.axis,
                        columns=spec.columns,
                    )
                    plan = self._fit_one(
                        target, field, field_stream, virtual, spec.name,
                        dropped_fields, warnings_list,
                    )
                    consumed[plan.target_field] = plan
                continue
            if pattern.kind == "struct":
                for slot_name, reason in pattern.dropped_slots:
                    self._handle_unsupported(
                        f"{field}.{slot_name}", reason, dropped_fields, warnings_list
                    )
            plan = self._fit_one(
                _target_field_name(field), field, field_stream, pattern, None,
                dropped_fields, warnings_list,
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
            proc = self._processors[target]
            val = proc.process(adapter(rec))
            if (
                isinstance(proc, DenseSeriesProcessor)
                and isinstance(val, tuple)
                and len(val) == 2
                and val[0].shape[0] == 0
            ):
                width = int(proc.size() or val[0].shape[1])
                val = (
                    torch.zeros((1, width), dtype=torch.float32),
                    torch.zeros(1, dtype=torch.float32),
                )
            out[target] = val
        return out

    def output_processors(self) -> dict[str, FeatureProcessor]:
        return dict(self._processors)
