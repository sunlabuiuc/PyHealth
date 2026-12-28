"""Independent TaskView layer: Record IR projections for models."""

from .base import (
    VIEW_REGISTRY,
    FieldPlan,
    TaskView,
    ViewManifest,
    _DenseVectorDescriptor,
    get_view,
    inspect_field_pattern,
    register_view,
)
from .dense import DenseView
from .events import EventView
from .jagged import JaggedView
from .llm import LLMTextView
from .tabular import TabularView
from .vocab import RuntimeVocab, format_code

__all__ = [
    "VIEW_REGISTRY",
    "DenseView",
    "EventView",
    "FieldPlan",
    "JaggedView",
    "LLMTextView",
    "RuntimeVocab",
    "TabularView",
    "TaskView",
    "ViewManifest",
    "_DenseVectorDescriptor",
    "format_code",
    "get_view",
    "inspect_field_pattern",
    "register_view",
]
