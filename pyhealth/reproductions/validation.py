"""Resolve trusted targets and probe metric compatibility without training."""

import inspect

import numpy as np

from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import BaseDataset
from pyhealth.models import BaseModel as PyHealthModel
from pyhealth.tasks import BaseTask
from pyhealth.trainer import get_metrics_fn

from .config import Experiment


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


def _probe(mode: str, names: list[str]) -> None:
    if mode == "binary":
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.6, 0.4, 0.8])
    elif mode == "multiclass":
        labels = np.array([0, 1, 2, 0, 1, 2])
        probabilities = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.2, 0.6, 0.2],
                [0.1, 0.2, 0.7],
                [0.3, 0.5, 0.2],
                [0.2, 0.7, 0.1],
                [0.4, 0.3, 0.3],
            ]
        )
    elif mode == "multilabel":
        if "ddi" in names:
            raise ValueError(
                f"paper.metrics[{names.index('ddi')}].name: ddi requires model-specific adjacency"
            )
        labels = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]])
        probabilities = np.array(
            [[0.7, 0.3, 0.6], [0.2, 0.6, 0.4], [0.8, 0.4, 0.1], [0.6, 0.1, 0.9]]
        )
    else:
        labels = np.array([1.0, 2.0, 3.0, 4.0])
        probabilities = np.array([0.9, 2.2, 2.7, 4.1])
    scorer = get_metrics_fn(mode)
    try:
        scores = scorer(labels, probabilities, metrics=names)
    except Exception as exc:
        # Only retry on failure. A scorer may need additional model context.
        for index, name in enumerate(names):
            try:
                scorer(labels, probabilities, metrics=[name])
            except Exception as cause:
                raise ValueError(
                    f"paper.metrics[{index}].name ({name}): {mode} preflight unsupported: {cause}"
                ) from cause
        raise ValueError(f"paper.metrics: {mode} preflight unsupported: {exc}") from exc
    for index, name in enumerate(names):
        if name not in scores:
            raise ValueError(f"paper.metrics[{index}].name: scorer omitted {name!r}")


def preflight(experiment: Experiment) -> None:
    """Resolve targets and check shared scoring without data or model instances."""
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
    if output not in ("binary", "multiclass", "multilabel", "regression"):
        raise ValueError(
            f"controls.task: unsupported output for {task.__name__}, "
            "expected a single binary, multiclass, multilabel or regression label"
        )
    _probe(output, experiment.metric_names)
