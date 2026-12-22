import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import polars as pl

if TYPE_CHECKING:
    from .task_card import TaskCard


class BaseTask(ABC):
    """A prediction task: turns one patient's events into samples.

    Subclasses set ``task_name``, ``output_schema`` and, for legacy tasks,
    ``input_schema``, and implement ``__call__``. They may also describe
    themselves with :meth:`task_card`.

    A task is view- and model-agnostic. Record-based tasks declare
    ``input_fields`` and/or ``field_metadata`` and emit lossless ``Record``
    values from ``__call__``; a ``TaskView`` chosen at
    ``dataset.set_task(task, view=...)`` time projects those records into
    model inputs.

    Examples:
        >>> class Mortality(BaseTask):
        ...     task_name = "mortality"
        ...     input_schema = {"labs": "tensor"}
        ...     output_schema = {"death": "binary"}
        ...     def __call__(self, patient):
        ...         return []
        >>> Mortality().task_name
        'mortality'
    """

    task_name: str
    input_schema: dict[str, Any] = {}
    output_schema: dict[str, Any] = {}

    #: Shared metadata for record fields, keyed by top-level field name or
    #: dot-path (e.g. ``"visit.vitals"``).
    field_metadata: ClassVar[Mapping[str, Any]] = {}
    #: Input fields emitted as ``Record`` values by record-based tasks.
    input_fields: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        code_mapping: dict[str, tuple[str, str]] | None = None,
    ):
        """Initialize a task, optionally with code mapping.

        Args:
            code_mapping: optional dict mapping feature keys to
                ``(source_vocab, target_vocab)`` tuples. For example::

                    code_mapping={
                        "conditions": ("ICD9CM", "CCSCM"),
                        "procedures": ("ICD9PROC", "CCSPROC"),
                        "drugs": ("NDC", "ATC"),
                    }

                When provided, the corresponding ``input_schema`` entries
                are upgraded from ``"sequence"`` to
                ``("sequence", {"code_mapping": (src, tgt)})`` so that the
                ``SequenceProcessor`` maps raw codes at fit/process time.
        """
        # Copy the (possibly class-level) schema, including nested dicts,
        # before mutating, so class attributes are never mutated.
        try:
            self.input_schema = copy.deepcopy(dict(self.input_schema))
        except Exception:
            self.input_schema = dict(getattr(self, "input_schema", {}) or {})
        if code_mapping is not None:
            schema = dict(self.input_schema)
            for field, mapping in code_mapping.items():
                if field in schema:
                    base = schema[field]
                    if isinstance(base, tuple):
                        base, kwargs = base
                        kwargs = copy.deepcopy(dict(kwargs)) if isinstance(kwargs, Mapping) else {}
                    else:
                        kwargs = {}
                    kwargs["code_mapping"] = mapping
                    schema[field] = (base, kwargs)
            self.input_schema = schema

    def get_field_metadata(self, path: str):
        """Returns the ``FieldMetadata`` for ``path``, or ``None``.

        Lookup tries the exact key first, then parent dot-paths (so
        ``"visit.vitals"`` can fall back to ``"visit"``).
        """
        metadata = getattr(self, "field_metadata", None) or {}
        if path in metadata:
            return metadata[path]
        # Walk dot-path parents: "a.b.c" -> "a.b" -> "a".
        parts = str(path).split(".")
        for end in range(len(parts) - 1, 0, -1):
            key = ".".join(parts[:end])
            if key in metadata:
                return metadata[key]
        # Traverse nested mappings, if metadata is nested.
        current: Any = metadata
        for part in parts:
            if isinstance(current, Mapping) and part in current:
                current = current[part]
            else:
                return None
        return current

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        return df

    def task_card(self) -> "TaskCard | None":
        """Optional: what the task predicts, for whom and when, and why.

        Override to return a :class:`~pyhealth.tasks.TaskCard`, with the
        rationale for the cohort, prediction time, outcome and exclusions,
        and a dictionary of the task's features. Reports, such as those of
        :mod:`pyhealth.autoimprove`, use it to explain a model in clinical
        terms. The default returns ``None``.

        Examples:
            >>> class Mortality(BaseTask):
            ...     task_name = "mortality"
            ...     input_schema = {"labs": "tensor"}
            ...     output_schema = {"death": "binary"}
            ...     def __call__(self, patient):
            ...         return []
            >>> Mortality().task_card() is None
            True
        """
        return None

    @abstractmethod
    def __call__(self, patient) -> list[dict]:
        raise NotImplementedError
