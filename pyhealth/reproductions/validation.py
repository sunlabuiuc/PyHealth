"""Resolve trusted targets and probe metric compatibility without training."""

import inspect

from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import BaseDataset
from pyhealth.models import BaseModel as PyHealthModel
from pyhealth.processors import PROCESSOR_REGISTRY, LabelProcessor
from pyhealth.tasks import BaseTask

from .config import Experiment
from .metrics import _probe


def _target(field: str, name: str, base: type, module: str | None = None) -> type:
    path = f"{module}.{name}" if module else name
    try:
        target = _resolve(path)
    except (ImportError, ValueError) as exc:
        raise ValueError(f"{field}: {exc}") from exc
    if (
        not inspect.isclass(target)
        or not issubclass(target, base)
        or target is base
        or inspect.isabstract(target)
    ):
        raise ValueError(f"{field}: {path} must be a concrete {base.__name__} subclass")
    return target


def preflight(experiment: Experiment) -> None:
    """Check the constructor signatures and probe the registered task scorer.

    Args:
        experiment: Trusted experiment. Resolving targets imports Python modules
            and constructs the task without loading a cohort.

    Raises:
        ValueError: Unsupported targets, label mode or scoring keys.

    Examples:
        >>> from pathlib import Path
        >>> path = Path("leaderboard/research/rq5/example.yaml")
        >>> from pyhealth.reproductions import load_experiment
        >>> preflight(load_experiment(path))
    """
    controls = experiment.controls
    dataset = _target(
        "controls.dataset", controls.dataset.name, BaseDataset, "pyhealth.datasets"
    )
    task = _target("controls.task", controls.task.name, BaseTask, "pyhealth.tasks")
    port = _target("reproduction.model", experiment.reproduction.model, PyHealthModel)
    baseline = experiment.baseline.benchmark_config()
    simple = _target("baseline.model", baseline["target"], PyHealthModel)
    for field, target, params in (
        (
            "controls.dataset",
            dataset,
            dict(root=None, dev=False, cache_dir=None, **controls.dataset.params),
        ),
        ("reproduction", port, dict(dataset=None, **experiment.reproduction.params)),
        ("baseline", simple, dict(dataset=None, **baseline.get("params", {}))),
    ):
        try:
            inspect.signature(target).bind(**params)
        except TypeError as exc:
            raise ValueError(f"{field}.params: {exc}") from exc

    try:
        schema = task(**controls.task.params).output_schema
    except (TypeError, ValueError, AttributeError, ImportError) as exc:
        raise ValueError(
            f"controls.task: unsupported preflight for {task.__name__}: {exc}"
        ) from exc
    output = (
        next(iter(schema.values()))
        if isinstance(schema, dict) and len(schema) == 1
        else None
    )
    # Processor specifications may include constructor options.
    if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict):
        output = output[0]
    processor = PROCESSOR_REGISTRY.get(output) if isinstance(output, str) else output
    if not inspect.isclass(processor) or not issubclass(processor, LabelProcessor):
        raise ValueError(
            f"controls.task: unsupported output for {task.__name__}, expected one label processor"
        )
    mode = getattr(processor, "mode", None)
    if mode not in (
        "binary",
        "multiclass",
        "multilabel",
        "regression",
        "timeseries_binary",
        "timeseries_regression",
    ):
        raise ValueError(f"controls.task: unsupported output mode {mode!r}")
    _probe(mode, experiment.metric_names)
