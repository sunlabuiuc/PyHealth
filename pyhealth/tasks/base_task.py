import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import polars as pl

if TYPE_CHECKING:
    from .task_card import TaskCard


class BaseTask(ABC):
    """A prediction task: turns one patient's events into samples.

    Subclasses set ``task_name``, ``input_schema`` and ``output_schema`` and
    implement ``__call__``. They may also describe themselves with
    :meth:`task_card`.

    **Views.** A task may offer several *views*: named alternatives for
    ``input_schema`` over the same samples. ``__call__`` runs once and its
    samples, labels and split are shared by every view; a view only decides
    which processor, with which settings, turns each field into model input.
    Set ``views`` (view name to input schema) and ``default_view`` instead of
    ``input_schema``, and choose a view when creating the task::

        task = MyTask(view="dense")   # by name
        task = MyTask(model=RETAIN)   # the first view RETAIN accepts
        task = MyTask()               # the default view

    A task without ``views`` has the one ``input_schema`` it declares.

    **Your own version of a view.** Samples, labels and split are fixed by
    the task; how a view processes them is yours to change:

    - change settings of a view with ``view_overrides``, field by field::

          MyTask(view="dense", view_overrides={"dynamic": {"normalize": False}})

      The given settings replace those of the field's processor (a nested
      setting is replaced whole); a processor spec (a name, class or
      ``(name, settings)`` pair) replaces the field's processor.
    - pass a whole input schema as ``view``; such a view is named
      ``"custom"`` and any model may be built on it.
    - subclass the task and add to ``views`` to give a view a name::

          class MyTaskPlus(MyTask):
              views = {**MyTask.views, "mine": {...}}

    Each version is cached separately; all of them read the task's one
    cache of samples. That cache is keyed by ``task_name``, so a subclass
    that changes the samples (for example by overriding ``__call__``) needs
    its own ``task_name``.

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
    input_schema: dict[str, str | type]
    output_schema: dict[str, str | type]

    #: View name to input schema. Empty for a task with a single input schema.
    views: ClassVar[Mapping[str, dict[str, Any]]] = {}
    #: The view used when neither ``view`` nor ``model`` is given.
    default_view: ClassVar[str | None] = None
    #: The name of the selected view (``"custom"`` for a schema passed as
    #: ``view``), or None for a task without views.
    view: str | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own = cls.__dict__
        if "input_schema" in own and "views" not in own and cls.views:
            # A subclass that declares its own input schema does not inherit
            # the views of its base, which describe other fields.
            cls.views = {}
            cls.default_view = None
            cls.view = None
        if "views" not in own and "default_view" not in own:
            return
        views = cls.views
        if not views:
            if own.get("default_view") is not None:
                raise TypeError(f"{cls.__name__} sets default_view but has no views.")
            cls.default_view = None
            cls.view = None
            return
        default = cls.default_view
        if default is None or ("default_view" not in own and default not in views):
            # No default given: the first view, unless the inherited default
            # is still one of the views.
            default = next(iter(views))
            cls.default_view = default
        if default not in views:
            raise TypeError(
                f"{cls.__name__}.default_view is {default!r}, which is not "
                f"one of its views: {sorted(views)}."
            )
        # Class-level access (``MyTask.input_schema``) gives the default view.
        cls.input_schema = views[default]
        cls.view = default

    def __init__(
        self,
        code_mapping: dict[str, tuple[str, str]] | None = None,
        view: str | dict[str, Any] | None = None,
        model: Any = None,
        view_overrides: Mapping[str, Any] | None = None,
    ):
        """Initialize a task, choosing its view and optional code mapping.

        Args:
            view: the name of one of the task's ``views``, or an input schema
                of your own for the task's fields. Defaults to
                ``default_view``.
            model: a model class (or instance) to choose the view for: the
                first of its ``accepted_views`` that the task offers. Give
                ``view`` or ``model``, not both.
            view_overrides: changes to the selected view, by input key: a
                dict of processor settings to replace, or a processor spec
                to use instead.
            code_mapping: optional dict mapping feature keys to
                ``(source_vocab, target_vocab)`` tuples.  For example::

                    code_mapping={
                        "conditions": ("ICD9CM", "CCSCM"),
                        "procedures": ("ICD9PROC", "CCSPROC"),
                        "drugs": ("NDC", "ATC"),
                    }

                When provided, the corresponding ``input_schema`` entries
                are upgraded from ``"sequence"`` to
                ``("sequence", {"code_mapping": (src, tgt)})`` so that the
                ``SequenceProcessor`` maps raw codes at fit/process time.

        Raises:
            ValueError: if ``view`` and ``model`` are both given, the task
                has no views, the view is unknown, or the model accepts none
                of the task's views.
        """
        self._select_view(view, model, view_overrides)
        if view_overrides:
            self._override_view(view_overrides)
        if code_mapping is not None:
            schema = dict(self.input_schema)
            for field, mapping in code_mapping.items():
                if field in schema:
                    base = schema[field]
                    if isinstance(base, tuple):
                        base, kwargs = base
                        kwargs = dict(kwargs)
                    else:
                        kwargs = {}
                    kwargs["code_mapping"] = mapping
                    schema[field] = (base, kwargs)
            self.input_schema = schema

    def _select_view(
        self, view: str | dict[str, Any] | None, model: Any, overrides: Any = None
    ) -> None:
        """Sets ``input_schema`` and ``view`` from the ``view``/``model`` arguments.

        ``overrides`` is only checked here: like ``view`` and ``model``, it
        needs a task with views.
        """
        name = type(self).__name__
        if view is not None and model is not None:
            raise ValueError(f"{name}: give view or model, not both.")
        if not self.views and (view is not None or model is not None or overrides):
            raise ValueError(
                f"{name} has a single input schema and no views, so view=, "
                "model= and view_overrides= do not apply."
            )
        if view is None and model is None:
            return  # the class-level default, set by __init_subclass__
        offered = ", ".join(repr(v) for v in self.views)
        if model is not None:
            model_name = getattr(model, "__name__", type(model).__name__)
            accepted = tuple(getattr(model, "accepted_views", ()) or ())
            if not accepted:
                raise ValueError(
                    f"{model_name} does not declare accepted_views, so {name} "
                    f"cannot choose a view for it. Pass view= instead; {name} "
                    f"offers {offered}."
                )
            view = next((v for v in accepted if v in self.views), None)
            if view is None:
                raise ValueError(
                    f"{model_name} reads the views "
                    f"{', '.join(repr(v) for v in accepted)}; {name} offers "
                    f"{offered}. No view fits both.{self._fitting_note()}"
                )
        if isinstance(view, str):
            if view not in self.views:
                raise ValueError(
                    f"{name} has no view {view!r}. It offers "
                    f"{offered}.{self._fitting_note()}"
                )
            self.input_schema = self.views[view]
            self.view = view
        elif isinstance(view, Mapping) and view:
            self.input_schema = dict(view)
            self.view = "custom"
        else:
            raise ValueError(
                f"{name}: view must be a view name or an input schema, got {view!r}."
            )

    def _per_step_labels(self) -> list[str]:
        """The output keys labelled per time step (``timeseries_*``)."""
        from ..processors import TimeseriesLabelProcessor

        keys = []
        for key, spec in self.output_schema.items():
            kind = spec[0] if isinstance(spec, tuple) else spec
            if isinstance(kind, str):
                per_step = kind.startswith("timeseries_")
            else:
                per_step = isinstance(kind, type) and issubclass(
                    kind, TimeseriesLabelProcessor
                )
            if per_step:
                keys.append(key)
        return keys

    def _fitting_note(self) -> str:
        """Names the models that fit this task, for the view errors."""
        from ..models.utils import models_reading

        per_step = self._per_step_labels()
        fitting = ", ".join(models_reading(self.views, per_step=bool(per_step)))
        note = ""
        if per_step:
            note = (
                f" Its labels ({', '.join(repr(k) for k in per_step)}) are per "
                "time step, so a model needs a prediction at every step."
            )
        return f"{note} Models that fit: {fitting or 'none'}."

    def _override_view(self, overrides: Mapping[str, Any]) -> None:
        """Applies ``view_overrides`` to a copy of the selected input schema."""
        name = type(self).__name__
        schema = copy.deepcopy(dict(self.input_schema))
        unknown = sorted(set(overrides) - set(schema))
        if unknown:
            raise ValueError(
                f"{name}: view_overrides names {unknown}, which are not inputs "
                f"of the view {self.view!r}; its inputs are {sorted(schema)}."
            )
        for key, change in overrides.items():
            if not isinstance(change, Mapping):
                schema[key] = change  # another processor for this field
                continue
            spec = schema[key]
            processor, settings = spec if isinstance(spec, tuple) else (spec, {})
            schema[key] = (processor, {**settings, **copy.deepcopy(dict(change))})
        self.input_schema = schema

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
