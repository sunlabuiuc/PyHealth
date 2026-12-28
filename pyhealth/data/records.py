"""Lossless record IR: recursive ``Record`` trees and ``"label [unit]"`` strings.

This module is the view- and model-agnostic interchange format between a
``Task`` and a ``TaskView``. A task emits samples whose input fields are trees
of :class:`Record` objects. Column names/units and coordinate axes are plain
``"label [unit]"`` strings (see :func:`parse_label_unit`); a minimal immutable
:class:`ColumnSpec` is attached directly to :class:`Numeric` when a spec is
wanted.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "Audio",
    "Code",
    "CodeSet",
    "ColumnSpec",
    "EventSeries",
    "GraphNode",
    "Image",
    "LeafNode",
    "Numeric",
    "Record",
    "SeriesNode",
    "SetNode",
    "Signal",
    "SpecializedLeafNode",
    "StructNode",
    "StructureNode",
    "Text",
    "Video",
    "Volume",
    "axes_alignable",
    "axis_dimension",
    "contains_records",
    "convert_axis_values",
    "describe_record_shape",
    "is_record",
    "parse_label_unit",
    "register_unit",
    "unit_to_seconds",
]


def _normalize_name(value: str) -> str:
    return value.strip().lower()


# ---------------------------------------------------------------------------
# Generalized axis and extensible physical-dimension unit registry
# ---------------------------------------------------------------------------

#: dimension -> {normalized unit -> factor to the dimension's base unit}
_UNIT_REGISTRY: dict[str, dict[str, float]] = {
    "time": {
        "seconds": 1.0,
        "second": 1.0,
        "s": 1.0,
        "sec": 1.0,
        "minutes": 60.0,
        "minute": 60.0,
        "min": 60.0,
        "hours": 3600.0,
        "hour": 3600.0,
        "h": 3600.0,
        "hr": 3600.0,
        "days": 86400.0,
        "day": 86400.0,
        "d": 86400.0,
        "weeks": 604800.0,
        "week": 604800.0,
        "w": 604800.0,
        "years": 365.25 * 86400.0,
        "year": 365.25 * 86400.0,
        "y": 365.25 * 86400.0,
        "yr": 365.25 * 86400.0,
    },
    "length": {
        "um": 1e-6,
        "micrometers": 1e-6,
        "micrometer": 1e-6,
        "micrometres": 1e-6,
        "micrometre": 1e-6,
        "mm": 1e-3,
        "millimeters": 1e-3,
        "millimetres": 1e-3,
        "cm": 1e-2,
        "centimeters": 1e-2,
        "centimetres": 1e-2,
        "m": 1.0,
        "meters": 1.0,
        "metres": 1.0,
        "meter": 1.0,
        "metre": 1.0,
    },
    "frequency": {
        "hz": 1.0,
        "hertz": 1.0,
        "khz": 1e3,
        "kilohertz": 1e3,
    },
}


def _unit_factor(unit: str | None) -> float | None:
    """Factor converting ``unit`` to its dimension's base unit, or ``None``."""
    if unit is None:
        return None
    normalized = _normalize_name(unit)
    if not normalized:
        return None
    for units in _UNIT_REGISTRY.values():
        factor = units.get(normalized)
        if factor is not None:
            return factor
    return None


def register_unit(
    dimension: str, unit: str, to_base: float, *, override: bool = False
) -> None:
    """Register ``unit`` in physical ``dimension`` with factor ``to_base``.

    ``to_base`` converts a value in ``unit`` to the dimension's base unit
    (e.g. registering ``"fortnight"`` in ``"time"`` with ``14 * 86400.0``).
    Lookup is case-insensitive: dimension and unit are normalized to lower
    case, and later lookups normalize the same way.

    If ``unit`` is already registered with the same dimension and factor,
    re-registering it is an idempotent no-op. If it is already registered
    under a different dimension or with a different factor, a
    ``ValueError`` is raised unless ``override=True`` is passed, in which
    case the existing registration is replaced (removed from its old
    dimension, if any) and the new one is written.

    Raises:
        ValueError: If ``dimension``/``unit`` is empty, ``to_base`` is not
            a positive finite number, or ``unit`` conflicts with an existing
            registration (see above) and ``override`` is not set.

    Example:
        >>> register_unit("doctest_time", "doctest_tick", 2.0)
        >>> register_unit("doctest_time", "doctest_tick", 2.0)  # idempotent
        >>> axis_dimension("doctest_tick")
        'doctest_time'
    """
    if not isinstance(dimension, str) or not _normalize_name(dimension):
        raise ValueError("dimension must be a non-empty string")
    if not isinstance(unit, str) or not _normalize_name(unit):
        raise ValueError("unit must be a non-empty string")
    try:
        factor = float(to_base)
    except (TypeError, ValueError) as err:
        raise ValueError(f"to_base must be a positive number, got {to_base!r}") from err
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"to_base must be > 0, got {to_base!r}")
    norm_dim = _normalize_name(dimension)
    norm_unit = _normalize_name(unit)
    for existing_dim, units in _UNIT_REGISTRY.items():
        if norm_unit not in units:
            continue
        existing_factor = units[norm_unit]
        if existing_dim == norm_dim and existing_factor == factor:
            return
        if not override:
            raise ValueError(
                f"unit {norm_unit!r} is already registered in dimension "
                f"{existing_dim!r} with factor {existing_factor!r}; pass "
                "override=True to replace that registration"
            )
        if existing_dim != norm_dim:
            del _UNIT_REGISTRY[existing_dim][norm_unit]
        break
    _UNIT_REGISTRY.setdefault(norm_dim, {})[norm_unit] = factor


def axis_dimension(unit: str | None) -> str | None:
    """Return the registered physical dimension of ``unit``, or ``None``.

    Returns ``None`` for ``None``, empty or unregistered units. Lookup is
    case-insensitive.

    Example:
        >>> axis_dimension("hours")
        'time'
        >>> axis_dimension("furlong") is None
        True
    """
    if unit is None:
        return None
    normalized = _normalize_name(unit)
    if not normalized:
        return None
    for dimension, units in _UNIT_REGISTRY.items():
        if normalized in units:
            return dimension
    return None


def parse_label_unit(label: str) -> tuple[str, str | None]:
    """Split a ``"label [unit]"`` string into ``(name, unit)``.

    The convention works identically for :class:`ColumnSpec` columns and
    coordinate axis strings. Only a trailing ``[...]`` with a non-empty unit
    (and a non-empty name before ``[``) is treated as a unit, so colons in
    names never collide with the separator: ``"LOINC:8867-4 [bpm]"`` parses
    to ``("LOINC:8867-4", "bpm")``. Labels without a trailing unit return
    ``(label.strip(), None)``, as does an empty bracket such as ``"foo []"``
    (which is returned verbatim, stripped, as the name).

    Example:
        >>> parse_label_unit("LOINC:8867-4 [bpm]")
        ('LOINC:8867-4', 'bpm')
        >>> parse_label_unit("gcs_total")
        ('gcs_total', None)
    """
    if not isinstance(label, str):
        raise TypeError(f"label must be a string, got {type(label).__name__}")
    stripped = label.strip()
    if stripped.endswith("]"):
        opening = stripped.rfind("[")
        if opening > 0:
            unit = stripped[opening + 1 : -1].strip()
            name = stripped[:opening].strip()
            if unit and name:
                return (name, unit)
    return (stripped, None)


@dataclass(frozen=True)
class ColumnSpec:
    """Minimal immutable column spec attached directly to :class:`Numeric`.

    Attributes:
        columns: Non-empty ``"label [unit]"`` strings, in column order,
            e.g. ``("heart_rate [bpm]", "respiratory_rate")``.

    Example:
        >>> spec = ColumnSpec(("heart_rate [bpm]", "gcs_total"))
        >>> spec.names
        ('heart_rate', 'gcs_total')
        >>> spec.units
        ('bpm', None)
        >>> len(spec)
        2
    """

    columns: tuple[str, ...]

    def __post_init__(self) -> None:
        columns = self.columns
        if isinstance(columns, (str, bytes)) or columns is None:
            raise ValueError(
                "ColumnSpec columns must be a non-empty tuple of "
                f"non-empty strings, got {columns!r}"
            )
        try:
            coerced = tuple(columns)
        except TypeError as err:
            raise ValueError(
                "ColumnSpec columns must be a non-empty tuple of "
                f"non-empty strings, got {columns!r}"
            ) from err
        if not coerced:
            raise ValueError("ColumnSpec columns must be non-empty")
        for column in coerced:
            if not isinstance(column, str) or not column.strip():
                raise ValueError(
                    "ColumnSpec columns must be non-empty strings, "
                    f"got {column!r}"
                )
        object.__setattr__(self, "columns", coerced)

    @property
    def names(self) -> tuple[str, ...]:
        """Parsed column names (see :func:`parse_label_unit`)."""
        return tuple(parse_label_unit(column)[0] for column in self.columns)

    @property
    def units(self) -> tuple[str | None, ...]:
        """Parsed column units (see :func:`parse_label_unit`)."""
        return tuple(parse_label_unit(column)[1] for column in self.columns)

    def __len__(self) -> int:
        return len(self.columns)


def axes_alignable(a: str, b: str) -> bool:
    """Whether coordinates on axis strings ``a`` and ``b`` can be compared.

    Both are split with :func:`parse_label_unit`. True iff the origins/names
    match exactly and (the units are equal or both units are registered in
    the same physical dimension). E.g. ``"icu_admission [hours]"`` aligns
    with ``"icu_admission [minutes]"`` but not ``"birth [hours]"``.

    Example:
        >>> axes_alignable("icu_admission [hours]", "icu_admission [minutes]")
        True
        >>> axes_alignable("admission [days]", "birth [days]")
        False
    """
    origin_a, unit_a = parse_label_unit(a)
    origin_b, unit_b = parse_label_unit(b)
    if origin_a != origin_b:
        return False
    if unit_a == unit_b:
        return True
    dim_a = axis_dimension(unit_a)
    return dim_a is not None and dim_a == axis_dimension(unit_b)


def convert_axis_values(values: np.ndarray, src: str, dst: str) -> np.ndarray:
    """Convert axis coordinate ``values`` from axis ``src`` to axis ``dst``.

    ``src``/``dst`` are plain ``"label [unit]"`` strings. Returns a
    ``float64`` array scaled by ``src_factor / dst_factor`` (1.0 when the
    units are identical, even if unregistered).

    Raises:
        ValueError: If ``src`` and ``dst`` are not alignable.

    Example:
        >>> convert_axis_values(
        ...     np.array([120.0]), "icu_admission [minutes]", "icu_admission [hours]"
        ... ).tolist()
        [2.0]
    """
    if not axes_alignable(src, dst):
        raise ValueError(f"axes are not alignable: {src!r} vs {dst!r}")
    _, src_unit = parse_label_unit(src)
    _, dst_unit = parse_label_unit(dst)
    result = np.asarray(values, dtype=np.float64)
    if src_unit == dst_unit:
        return result
    src_factor = _unit_factor(src_unit)
    dst_factor = _unit_factor(dst_unit)
    if src_factor is None or dst_factor is None:  # pragma: no cover - guarded above
        raise ValueError(f"cannot convert between units {src_unit!r} and {dst_unit!r}")
    return result * (src_factor / dst_factor)


def unit_to_seconds(unit: str | None) -> float:
    """Seconds per ``unit`` for a unit in the ``"time"`` dimension.

    Raises:
        ValueError: If ``unit`` is ``None``, unregistered, or registered in a
            non-time dimension.

    Example:
        >>> unit_to_seconds("hours")
        3600.0
        >>> unit_to_seconds("minutes")
        60.0
    """
    if axis_dimension(unit) != "time":
        raise ValueError(f"unit {unit!r} is not a time unit")
    factor = _unit_factor(unit)
    # axis_dimension == "time" guarantees a factor exists.
    assert factor is not None
    return factor


# ---------------------------------------------------------------------------
# Recursive Record hierarchy
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Record(ABC):
    """Base type for the data a task hands to a task view.

    Records form a small recursive type system that describes raw clinical
    inputs without reference to any model. A task builds each input field as
    a tree of records: :class:`StructureNode` subclasses give the shape (an
    unordered set, named fields, an ordered series, a graph) and
    :class:`LeafNode` subclasses hold the values (codes, numbers, text,
    images, volumes, video, audio, signals). A structure node can hold any
    record, so one tree can mix modalities, for example a patient timeline
    with a note on day 1, a chest X-ray on day 2 and a brain MRI on day 3.

    Because a record describes the data rather than a tensor layout, the same
    task output can go to different views, each producing the encoding its
    model needs (a code vocabulary, a pretrained tokenizer, an image
    transform). This keeps tasks independent of the models trained on them.

    All records are pickleable.

    Example:
        >>> isinstance(Numeric(np.array(1.0)), Record)
        True
    """


@dataclass(eq=False)
class StructureNode(Record):
    """Base type for records that hold other records.

    A structure node fixes how its children relate to each other (no order,
    named fields, an ordered series, or a graph) and says nothing about what
    they are.
    Children can be any :class:`Record`, including other structure nodes, and
    do not need to share a type.

    Example:
        >>> isinstance(SetNode([]), StructureNode)
        True
    """


@dataclass(eq=False)
class SetNode(StructureNode):
    """Unordered collection of records that may repeat (a multiset).

    Use it when order carries no meaning and a model should treat the items as
    permutation-invariant, such as the diagnosis codes recorded in one visit or
    the regions cut from one image. The same record can appear more than once,
    for example a drug given twice in one visit.

    The items are stored in a list because records are not hashable. The list
    order is arbitrary, and processors and models must not depend on it.

    Attributes:
        data: The member records, in no particular order.

    Example:
        >>> SetNode([Code("I50.9", "ICD10CM")]).data[0].code
        'I50.9'
    """

    data: list[Record]


@dataclass(eq=False)
class StructNode(StructureNode):
    """Fixed group of records, each in its own named slot.

    Use it for values that belong together, such as one lab event
    ``{"code": Code("50912", "d_labitems"), "value": Numeric(numpy.array(1.2))}``
    or a visit with separate ``"conditions"`` and ``"procedures"`` fields.

    A slot name identifies the slot and nothing more. Processors match slots
    across samples by name, so a name must mean the same slot in every sample
    of a field, and samples may list their slots in any order. A name never
    says what the slot holds: that is given by the type of the record in it
    (``Code``, ``Numeric``, ...), so no name such as ``"value"`` or ``"time"``
    is special to a processor or model.

    A sample with no record for a slot leaves the slot out. A processor learns
    the full set of slots from the samples it is fitted on.

    Attributes:
        data: Mapping from slot name to record.

    Example:
        >>> visit = StructNode(
        ...     {"code": Code("50912", "d_labitems"), "value": Numeric(np.array(1.2))}
        ... )
        >>> visit.data["code"].namespace
        'd_labitems'
        >>> float(visit.data["value"].data)
        1.2
    """

    data: dict[str, Record]


@dataclass(eq=False)
class SeriesNode(StructureNode):
    """Ordered collection of records, optionally placed along an axis.

    With ``time=None`` the items are only ordered, one step apart (visits
    without timestamps, fixed-interval frames). With ``time`` set, the items
    sit at irregular positions along ``axis``, such as event times in days
    since admission.

    ``axis`` is a plain ``"label [unit]"`` string: two series are on the
    same axis exactly when their axes are alignable (same origin, same unit
    or same registered physical dimension; see :func:`axes_alignable`).
    Processors and models align series by that match alone, so the origin
    must name everything needed to compare coordinates.
    ``"admission [days]"`` and ``"birth [days]"`` are different axes. Use
    the same origin for every series on one clock, in every field and every
    sample. Items need not share a shape or :class:`ColumnSpec`.

    Attributes:
        data: The records, in order.
        time: 1D array with one coordinate per item in ``data``, in the same
            order, or ``None`` for a plain ordered sequence. Named ``time``
            for clinical EHR ergonomics, where most series are temporal, but
            may store coordinates along any physical or logical ``axis``
            (e.g., ``"lung_apex [mm]"`` or ``"chr1 [kb]"``). Only
            datetime-based views such as :class:`EventView` require ``axis``
            to have a time dimension.
        axis: The axis of ``time``, such as ``"icu_admission [hours]"``,
            ``"admission [days]"``, or ``"lung_apex [mm]"``. ``None`` when
            ``time`` is ``None``.

    Example:
        A timeline that mixes modalities, with coordinates in days since
        admission:

        >>> timeline = SeriesNode(
        ...     data=[
        ...         Text(text="Admitted with chest pain."),
        ...         Image(path="cxr.png"),
        ...         Volume(path="brain_mri.nii.gz"),
        ...     ],
        ...     time=np.array([1.0, 2.0, 3.0]),
        ...     axis="admission [days]",
        ... )
    """

    data: list[Record]
    time: np.ndarray | None = None
    axis: str | None = None

    def __post_init__(self) -> None:
        if self.time is None:
            if self.axis is not None:
                raise ValueError("SeriesNode axis must be None when time is None")
            return
        time_arr = np.asarray(self.time)
        if time_arr.ndim != 1:
            raise ValueError(
                f"SeriesNode time must be 1D, got shape {time_arr.shape}"
            )
        if len(time_arr) != len(self.data):
            raise ValueError(
                f"SeriesNode time length {len(time_arr)} does not match "
                f"data length {len(self.data)}"
            )


@dataclass(eq=False)
class GraphNode(StructureNode):
    """Graph whose vertices, and optionally edges, are records.

    Use it for relational data such as a molecule (atoms joined by bonds), a
    patient's codes linked by a knowledge graph, or regions of an image and
    their adjacency. Vertices and edge records can be any :class:`Record`,
    including other structure nodes, and do not need to share a type.

    A vertex is referred to by its index in ``nodes``. The indices only name
    vertices: like the items of a :class:`SetNode`, vertices have no order,
    and processors and models must not depend on it.

    Attributes:
        nodes: The vertex records.
        edges: One tuple per edge: ``(source, target)``, or
            ``(source, target, record)`` for an edge that carries data, with
            ``source`` and ``target`` indices into ``nodes``. Edges with and
            without data can be mixed; an edge with no data leaves the record
            out rather than giving ``None``. The same pair may appear more
            than once (a multigraph).
        directed: Whether ``(u, v)`` and ``(v, u)`` are different edges.
            When ``False``, each edge is listed once, in either direction,
            and a processor adds the reverse direction if its model needs it.

    Example:
        Ethanol's heavy atoms, C-C-O, with a bond type on one edge only:

        >>> ethanol = GraphNode(
        ...     nodes=[Code("C", "element"), Code("C", "element"), Code("O", "element")],
        ...     edges=[(0, 1, Code("single", "bond")), (1, 2)],
        ...     directed=False,
        ... )
    """

    nodes: list[Record]
    edges: list[tuple[int, int] | tuple[int, int, Record]]
    directed: bool = True

    def __post_init__(self) -> None:
        n = len(self.nodes)
        for edge in self.edges:
            if not isinstance(edge, tuple) or len(edge) not in (2, 3):
                raise ValueError(
                    "GraphNode edges must be tuples of length 2 or 3, "
                    f"got {edge!r}"
                )
            source, target = edge[0], edge[1]
            for idx in (source, target):
                if not isinstance(idx, int) or isinstance(idx, bool):
                    raise ValueError(  # noqa: TRY004
                        f"GraphNode edge indices must be ints, got {edge!r}"
                    )
            if not (0 <= source < n and 0 <= target < n):
                raise ValueError(
                    f"GraphNode edge indices ({source}, {target}) out of "
                    f"range for {n} nodes"
                )


@dataclass(eq=False)
class LeafNode(Record):
    """Base type for records that hold a single value of one modality.

    Large values (images, volumes, video, audio, signals) can be given as a
    file ``path`` with ``data=None``, so tasks stay fast and samples stay
    small; the input processor calls :meth:`load` when it needs the contents.

    Example:
        >>> isinstance(Code("I50.9", "ICD10CM"), LeafNode)
        True
    """

    def load(self) -> None:
        """Reads the value from its source if it is not already in memory.

        The base implementation does nothing. Subclasses that accept a
        ``path`` override it to read the file and fill in their data field.
        """


@dataclass(eq=False)
class Code(LeafNode):
    """Discrete symbol, such as a diagnosis, procedure, drug or lab item code.

    Attributes:
        code: The code as a string, such as ``"I50.9"`` or ``"50912"``.
        namespace: The vocabulary the code belongs to, such as ``"ICD10CM"``,
            ``"ICD9CM"``, ``"ATC"`` or ``"LOINC"``, or ``None`` when unknown.
            The same string can be a valid code in two vocabularies with
            different meanings, so give it whenever the source records it.

    Example:
        >>> Code("I50.9", "ICD10CM")
        Code(code='I50.9', namespace='ICD10CM')
    """

    code: str
    namespace: str | None = None


@dataclass(eq=False)
class Numeric(LeafNode):
    """Continuous value: a scalar or a fixed-length vector.

    Covers measurements such as a lab result, a set of vital signs, or a row
    of static covariates. Column names/units, when wanted, are carried
    directly on the record as a minimal :class:`ColumnSpec` of
    ``"label [unit]"`` strings.

    Attributes:
        data: The values, with shape ``()`` for a scalar or ``(n,)`` for a
            vector.
        spec: Column spec for ``data``; when given, a scalar requires one
            column and any other array requires ``len(spec.columns)``
            columns along its last axis.

    Example:
        >>> vital = Numeric(
        ...     np.array([72.0, 98.0]),
        ...     spec=ColumnSpec(("heart_rate [bpm]", "spo2 [%]")),
        ... )
        >>> vital.data.tolist()
        [72.0, 98.0]
        >>> vital.spec.units
        ('bpm', '%')
    """

    data: np.ndarray
    spec: ColumnSpec | None = None

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data)
        if self.spec is not None:
            if not isinstance(self.spec, ColumnSpec):
                raise TypeError(
                    f"spec must be a ColumnSpec or None, got {type(self.spec).__name__}"
                )
            arr = self.data
            if arr.ndim == 0:
                if len(self.spec.columns) != 1:
                    raise ValueError(
                        "Numeric scalar data requires a ColumnSpec with "
                        f"exactly 1 column, got {len(self.spec.columns)}"
                    )
            elif len(self.spec.columns) != arr.shape[-1]:
                raise ValueError(
                    f"Numeric spec has {len(self.spec.columns)} columns but "
                    f"data shape {arr.shape} has {arr.shape[-1]} along the last axis"
                )


@dataclass(eq=False)
class Text(LeafNode):
    """Free text, such as a clinical note or radiology report.

    Attributes:
        path: File the text came from, or ``None``.
        text: The text itself, or ``None`` until :meth:`load` reads ``path``.

    Example:
        >>> note = Text(text="Admitted with chest pain.")
        >>> note.text
        'Admitted with chest pain.'
        >>> note.path is None
        True
    """

    path: Path | str | None = None
    text: str | None = None

    def load(self) -> None:
        """Reads ``path`` (UTF-8) into ``text`` when text is not set."""
        if self.text is None and self.path is not None:
            self.text = Path(self.path).read_text(encoding="utf-8")


@dataclass(eq=False)
class Image(LeafNode):
    """2D image, such as a chest X-ray, fundus photo or pathology tile.

    Attributes:
        path: Image file to read, or ``None`` when ``data`` is given directly.
        data: Pixel array, or ``None`` until :meth:`load` reads ``path``.

    Example:
        >>> image = Image(path="cxr.png")
        >>> image.path
        'cxr.png'
        >>> image.data is None
        True
    """

    path: Path | str | None = None
    data: np.ndarray | None = None

    def load(self) -> None:
        """Read ``path`` into ``data``; decoding is not yet implemented.

        Lazy decoding is suffix-based at the IR level and will be
        filled in with decoders in future multimodal work. When ``data``
        is ``None`` and ``path`` is set, this raises
        ``NotImplementedError``; otherwise it is a safe no-op.

        Example:
            >>> image = Image(data=np.zeros((2, 2)))
            >>> image.load()
            >>> image.data.shape
            (2, 2)
        """
        if self.data is None and self.path is not None:
            raise NotImplementedError(
                f"{type(self).__name__}.load() is not yet implemented "
                f"for path {self.path!r}."
            )


@dataclass(eq=False)
class Volume(LeafNode):
    """3D scan, such as a CT or MRI.

    Processors need the voxel geometry to resample a scan to a target spacing
    and to put its axes in a consistent order; scans are often anisotropic
    (e.g. 0.8 x 0.8 x 5 mm). A file such as NIfTI or DICOM records it in its
    header, so with ``path`` the geometry fields can stay ``None``. A bare
    ``data`` array has no header, so give them with it.

    Attributes:
        path: Volume file to read, or ``None`` when ``data`` is given directly.
        data: Voxel array, or ``None`` until :meth:`load` reads ``path``.
        spacing: Voxel size in millimetres along each axis of ``data``, in
            the same order, or ``None`` to read it from ``path``.
        affine: ``4 x 4`` matrix from voxel indices to world coordinates in
            millimetres, as in NIfTI (RAS), or ``None`` to read it from
            ``path``. When given, its column norms must equal ``spacing``.

    Example:
        >>> scan = Volume(path="brain_mri.nii.gz", spacing=(1.0, 1.0, 5.0))
        >>> scan.spacing
        (1.0, 1.0, 5.0)
    """

    path: Path | str | None = None
    data: np.ndarray | None = None
    spacing: tuple[float, float, float] | None = None
    affine: np.ndarray | None = None

    def load(self) -> None:
        """Read ``path`` into ``data``; decoding is not yet implemented.

        Lazy decoding is suffix-based at the IR level and will be
        filled in with decoders in future multimodal work. When ``data``
        is ``None`` and ``path`` is set, this raises
        ``NotImplementedError``; otherwise it is a safe no-op.

        Example:
            >>> scan = Volume(data=np.zeros((2, 2)))
            >>> scan.load()
            >>> scan.data.shape
            (2, 2)
        """
        if self.data is None and self.path is not None:
            raise NotImplementedError(
                f"{type(self).__name__}.load() is not yet implemented "
                f"for path {self.path!r}."
            )


@dataclass(eq=False)
class Video(LeafNode):
    """Sequence of image frames, such as an ultrasound or endoscopy clip.

    Processors need the frame rate to sample frames by time (e.g. 2 frames
    per second) rather than by index. With ``path`` it can be read from the
    file; give it with a bare ``data`` array.

    Attributes:
        path: Video file to read, or ``None`` when ``data`` is given directly.
        data: Frame array, frames first, or ``None`` until :meth:`load` reads
            ``path``.
        fps: Frames per second, or ``None`` to read it from ``path``.

    Example:
        >>> clip = Video(data=np.zeros((2, 4, 4)), fps=2.0)
        >>> clip.data.shape
        (2, 4, 4)
        >>> clip.fps
        2.0
    """

    path: Path | str | None = None
    data: np.ndarray | None = None
    fps: float | None = None

    def load(self) -> None:
        """Read ``path`` into ``data``; decoding is not yet implemented.

        Lazy decoding is suffix-based at the IR level and will be
        filled in with decoders in future multimodal work. When ``data``
        is ``None`` and ``path`` is set, this raises
        ``NotImplementedError``; otherwise it is a safe no-op.

        Example:
            >>> clip = Video(data=np.zeros((2, 2)))
            >>> clip.load()
            >>> clip.data.shape
            (2, 2)
        """
        if self.data is None and self.path is not None:
            raise NotImplementedError(
                f"{type(self).__name__}.load() is not yet implemented "
                f"for path {self.path!r}."
            )


@dataclass(eq=False)
class Audio(LeafNode):
    """Sound recording, such as heart or lung sounds or speech.

    Processors need the sampling rate to resample a recording to the rate a
    model expects and to compute spectrograms with windows in seconds (heart
    sound datasets are recorded at 2 kHz, 4 kHz and more). With ``path`` it
    can be read from the file; give it with a bare ``data`` array.

    Attributes:
        path: Audio file to read, or ``None`` when ``data`` is given directly.
        data: Waveform samples shaped ``(channels, samples)``, or ``None``
            until :meth:`load` reads ``path``.
        sampling_rate: Samples per second (Hz), or ``None`` to read it from
            ``path``.

    Example:
        >>> sound = Audio(data=np.zeros((1, 16000)), sampling_rate=16000.0)
        >>> sound.data.shape
        (1, 16000)
        >>> sound.sampling_rate
        16000.0
    """

    path: Path | str | None = None
    data: np.ndarray | None = None
    sampling_rate: float | None = None

    def load(self) -> None:
        """Read ``path`` into ``data``; decoding is not yet implemented.

        Lazy decoding is suffix-based at the IR level and will be
        filled in with decoders in future multimodal work. When ``data``
        is ``None`` and ``path`` is set, this raises
        ``NotImplementedError``; otherwise it is a safe no-op.

        Example:
            >>> sound = Audio(data=np.zeros((1, 2)))
            >>> sound.load()
            >>> sound.data.shape
            (1, 2)
        """
        if self.data is None and self.path is not None:
            raise NotImplementedError(
                f"{type(self).__name__}.load() is not yet implemented "
                f"for path {self.path!r}."
            )


@dataclass(eq=False)
class Signal(LeafNode):
    """Physiological waveform sampled at a fixed rate, such as an ECG or EEG.

    This is a strictly uniform high-frequency waveform: samples are evenly
    spaced at ``sampling_rate``, unlike an irregularly timed
    :class:`SeriesNode` or :class:`EventSeries`. Processors need the sampling
    rate to resample to the rate a model expects (many EEG models take
    200 Hz, while recordings come at 250, 256 or 500 Hz) and to cut windows
    or spectrograms in seconds. They need the channel names to select and
    order leads or build a montage, since datasets differ in which channels
    they record and in what order. With ``path`` both can be read from the
    file (e.g. EDF); give them with a bare ``data`` array.

    Attributes:
        path: Signal file to read, or ``None`` when ``data`` is given directly.
        data: Samples shaped ``(channels, samples)``, or ``None`` until
            :meth:`load` reads ``path``.
        sampling_rate: Samples per second (Hz), or ``None`` to read it from
            ``path``.
        channels: One name per row of ``data``, such as ``"FP1-F7"`` or
            ``"V1"``, or ``None`` to read them from ``path``.

    Example:
        >>> ecg = Signal(
        ...     data=np.zeros((2, 500)), sampling_rate=500.0, channels=["I", "II"]
        ... )
        >>> ecg.channels
        ['I', 'II']
        >>> ecg.data.shape
        (2, 500)
    """

    path: Path | str | None = None
    data: np.ndarray | None = None
    sampling_rate: float | None = None
    channels: list[str] | None = None

    def load(self) -> None:
        """Read ``path`` into ``data``; decoding is not yet implemented.

        Lazy decoding is suffix-based at the IR level and will be
        filled in with decoders in future multimodal work. When ``data``
        is ``None`` and ``path`` is set, this raises
        ``NotImplementedError``; otherwise it is a safe no-op.

        Example:
            >>> signal = Signal(data=np.zeros((1, 2)))
            >>> signal.load()
            >>> signal.data.shape
            (1, 2)
        """
        if self.data is None and self.path is not None:
            raise NotImplementedError(
                f"{type(self).__name__}.load() is not yet implemented "
                f"for path {self.path!r}."
            )


@dataclass(eq=False)
class SpecializedLeafNode(LeafNode):
    """Base type for compact forms of common record trees.

    Some combinations of structure and leaf nodes appear in almost every EHR
    task and hold thousands of items per sample, such as a set of diagnosis
    codes or a stay's lab events. Built from general records, each item is
    one or more Python objects, which makes samples several times larger and
    much slower to pickle in ``set_task``. A specialized leaf stores the same
    data as a few flat columns instead.

    A specialized leaf means exactly the same as the tree it replaces, which
    :meth:`expand` returns. A processor can read the columns directly, or
    call :meth:`expand` and handle the result as general records.

    Example:
        >>> isinstance(CodeSet(["I50.9"]), SpecializedLeafNode)
        True
    """

    @abstractmethod
    def expand(self) -> Record:
        """Returns the general record tree this leaf stands for."""


@dataclass(eq=False)
class CodeSet(SpecializedLeafNode):
    """Compact form of a :class:`SetNode` of :class:`Code` from one vocabulary.

    Replaces ``SetNode([Code(c, namespace) for c in codes])``, the most common
    input in EHR tasks: the diagnoses, procedures or drugs of a patient or of
    one visit. Visits become a :class:`SeriesNode` of ``CodeSet``. Codes from
    several vocabularies go in separate ``CodeSet`` records, for example in a
    :class:`StructNode`.

    Attributes:
        codes: The codes, in no particular order; a code may repeat.
        namespace: The vocabulary of every code, as in :class:`Code`.

    Example:
        >>> CodeSet(codes=["I50.9", "E11.9"], namespace="ICD10CM").expand().data[0]
        Code(code='I50.9', namespace='ICD10CM')
    """

    codes: list[str]
    namespace: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.codes, (str, bytes)):
            raise TypeError(
                "CodeSet.codes must be a sequence of code strings, "
                "not a bare str/bytes"
            )

    def expand(self) -> SetNode:
        """Return ``SetNode([Code(c, namespace) for c in codes])``."""
        return SetNode([Code(code, self.namespace) for code in self.codes])


@dataclass(eq=False)
class EventSeries(SpecializedLeafNode):
    """Compact form of an axis-indexed series of coded events with optional values.

    Replaces ``SeriesNode`` of ``StructNode({"code": Code, "value": Numeric})``
    on one axis: long-format lab results, vital signs, chart events, a whole
    MEDS-style patient timeline, or any other axis-indexed coded measurements.
    These are the largest inputs PyHealth tasks build, often thousands of
    events per sample, and as general records each event costs three objects.

    An event with no value (a diagnosis code, say) has ``NaN`` in ``values``.
    This is the columnar form of leaving the value slot out: :meth:`expand`
    gives that event a ``StructNode`` with a ``"code"`` slot only. Events from
    several vocabularies go in separate ``EventSeries`` on the same ``axis``,
    which downstream views can align along that axis.

    Attributes:
        time: 1D array with one coordinate per event, in the same order as
            ``codes``. Named ``time`` for clinical EHR ergonomics, but may
            store coordinates along any physical or logical ``axis`` (e.g.,
            ``"icu_admission [hours]"``, ``"lung_apex [mm]"``, or
            ``"chr1 [kb]"``). Only datetime-based views such as
            :class:`EventView` restrict ``axis`` to a time dimension.
        axis: The axis of ``time``, as in :class:`SeriesNode`.
        codes: One code per event.
        namespace: The vocabulary of every code, as in :class:`Code`.
        values: 1D float array with one value per event, ``NaN`` where an
            event has none, or ``None`` when no event has a value.

    Example:
        Two creatinine results and one diagnosis code are two series:

        >>> labs = EventSeries(
        ...     time=np.array([1.0, 7.5]),
        ...     axis="icu_admission [hours]",
        ...     codes=["50912", "50912"],
        ...     namespace="MIMIC-IV d_labitems",
        ...     values=np.array([1.2, 1.4]),
        ... )
        >>> labs.expand().data[1].data["value"].data
        array(1.4)
    """

    time: np.ndarray
    axis: str
    codes: list[str]
    namespace: str | None = None
    values: np.ndarray | None = None

    def __post_init__(self) -> None:
        if isinstance(self.codes, (str, bytes)):
            raise TypeError(
                "EventSeries.codes must be a sequence of code strings, "
                "not a bare str/bytes"
            )
        time_arr = np.asarray(self.time)
        if time_arr.ndim != 1:
            raise ValueError(
                f"EventSeries time must be 1D, got shape {time_arr.shape}"
            )
        if len(time_arr) != len(self.codes):
            raise ValueError(
                f"EventSeries time length {len(time_arr)} does not match "
                f"codes length {len(self.codes)}"
            )
        if self.values is not None:
            val_arr = np.asarray(self.values)
            if val_arr.ndim != 1:
                raise ValueError(
                    f"EventSeries values must be 1D, got shape {val_arr.shape}"
                )
            if len(val_arr) != len(self.codes):
                raise ValueError(
                    f"EventSeries values length {len(val_arr)} does not match "
                    f"codes length {len(self.codes)}"
                )

    def expand(self) -> SeriesNode:
        """Return the equivalent ``SeriesNode`` of per-event ``StructNode``s."""
        events: list[Record] = []
        for index, code in enumerate(self.codes):
            slots: dict[str, Record] = {"code": Code(code, self.namespace)}
            if self.values is not None and not np.isnan(self.values[index]):
                slots["value"] = Numeric(np.array(self.values[index]))
            events.append(StructNode(slots))
        return SeriesNode(data=events, time=self.time, axis=self.axis)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def is_record(obj: Any) -> bool:
    """Whether ``obj`` is a :class:`Record`.

    Example:
        >>> is_record(Code("I50.9"))
        True
        >>> is_record(np.array([1.0]))
        False
    """
    return isinstance(obj, Record)


def _contains_record(value: Any) -> bool:
    if isinstance(value, Record):
        return True
    if isinstance(value, Mapping):
        return any(_contains_record(v) for v in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_record(v) for v in value)
    return False


def contains_records(
    sample: Mapping[str, Any] | Any,
    keys: Iterable[str] | str | None = None,
) -> bool:
    """Whether ``sample`` holds records, optionally restricted to ``keys``.

    With ``keys=None`` any value of the mapping is searched (recursively
    through nested mappings/sequences). With ``keys`` given, only those
    fields are searched; a single string is treated as one key. A non-mapping
    ``sample`` is checked with :func:`is_record` directly.

    Example:
        >>> sample = {"code": Code("I50.9", "ICD10CM"), "label": 1}
        >>> contains_records(sample)
        True
        >>> contains_records(sample, keys=["label"])
        False
    """
    if not isinstance(sample, Mapping):
        return is_record(sample)
    if keys is None:
        selected: Iterable[Any] = sample.values()
    else:
        if isinstance(keys, str):
            keys = [keys]
        selected = [sample[key] for key in keys if key in sample]
    return any(_contains_record(value) for value in selected)


def describe_record_shape(record: Record) -> str:
    """Human-readable one-line summary of a record tree's shape.

    Intended for manifests and error messages, e.g.
    ``StructNode{code: Code, value: Numeric(shape=(), dtype=float64)}``.
    Long series/sets are truncated after a few children (the total count is
    always shown).

    Example:
        >>> describe_record_shape(Code("50912", "d_labitems"))
        "Code(code='50912', namespace='d_labitems')"
    """
    if isinstance(record, Numeric):
        return f"Numeric(shape={record.data.shape}, dtype={record.data.dtype})"
    if isinstance(record, Code):
        return f"Code(code={record.code!r}, namespace={record.namespace!r})"
    if isinstance(record, Text):
        return f"Text(path={record.path!r}, has_text={record.text is not None})"
    if isinstance(record, CodeSet):
        return (
            f"CodeSet(n={len(record.codes)}, namespace={record.namespace!r})"
        )
    if isinstance(record, EventSeries):
        return (
            f"EventSeries(n={len(record.codes)}, axis={record.axis!r}, "
            f"namespace={record.namespace!r}, has_values="
            f"{record.values is not None})"
        )
    if isinstance(record, Signal):
        shape = None if record.data is None else record.data.shape
        return (
            f"Signal(path={record.path!r}, shape={shape}, "
            f"sampling_rate={record.sampling_rate!r}, "
            f"channels={record.channels!r})"
        )
    if isinstance(record, (Image, Volume, Video, Audio)):
        shape = None if record.data is None else record.data.shape
        return f"{type(record).__name__}(path={record.path!r}, shape={shape})"
    if isinstance(record, LeafNode):
        return type(record).__name__
    if isinstance(record, SetNode):
        children = ", ".join(describe_record_shape(c) for c in record.data[:3])
        suffix = ", ..." if len(record.data) > 3 else ""
        return f"SetNode[{len(record.data)}]({children}{suffix})"
    if isinstance(record, StructNode):
        slots = ", ".join(
            f"{name}: {describe_record_shape(child)}"
            for name, child in record.data.items()
        )
        return f"StructNode{{{slots}}}"
    if isinstance(record, SeriesNode):
        children = ", ".join(describe_record_shape(c) for c in record.data[:3])
        suffix = ", ..." if len(record.data) > 3 else ""
        return (
            f"SeriesNode[{len(record.data)}](axis={record.axis!r}, "
            f"{children}{suffix})"
        )
    if isinstance(record, GraphNode):
        return (
            f"GraphNode(nodes={len(record.nodes)}, edges={len(record.edges)}, "
            f"directed={record.directed})"
        )
    if isinstance(record, StructureNode):
        return type(record).__name__
    return type(record).__name__
