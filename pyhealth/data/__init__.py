from .data import Event, Patient
from .records import (
    Audio,
    Axis,
    Code,
    CodeSet,
    ColumnMeta,
    EventSeries,
    FieldMetadata,
    GraphNode,
    Image,
    LeafNode,
    Numeric,
    Record,
    SeriesNode,
    SetNode,
    Signal,
    SpecializedLeafNode,
    StructNode,
    StructureNode,
    Text,
    Video,
    Volume,
    axes_alignable,
    axis_dimension,
    contains_records,
    convert_axis_values,
    describe_record_shape,
    is_record,
    register_unit,
    unit_to_seconds,
)

__all__ = [
    "Audio",
    "Axis",
    "Code",
    "CodeSet",
    "ColumnMeta",
    "Event",
    "EventSeries",
    "FieldMetadata",
    "GraphNode",
    "Image",
    "LeafNode",
    "Numeric",
    "Patient",
    "Record",
    "SeriesNode",
    "SetNode",
    "Signal",
    "SpecializedLeafNode",
    "StructNode",
    "StructureNode",
    "Text",
    "Video",
    "Visit",
    "Volume",
    "axes_alignable",
    "axis_dimension",
    "contains_records",
    "convert_axis_values",
    "describe_record_shape",
    "is_record",
    "register_unit",
    "unit_to_seconds",
]


class Visit:
    """Removed in PyHealth 2.0; read visits with ``Patient.get_events``.

    Creating an instance raises at once with the replacement, instead of
    returning an object with none of its attributes set.

    Example:
        >>> from pyhealth.data import Visit
        >>> try:
        ...     Visit()
        ... except NotImplementedError as err:
        ...     print(str(err).split(";")[0])
        Visit was removed in PyHealth 2.0
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Visit was removed in PyHealth 2.0; use "
            "Patient.get_events(event_type=...) to read a patient's events. "
            "Event types are the dataset's table names, which differ by "
            "dataset."
        )
