"""Resolve trusted targets and probe metric compatibility without training."""

import inspect
import math

import torch

from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import BaseDataset
from pyhealth.models import BaseModel as PyHealthModel
from pyhealth.processors import PROCESSOR_REGISTRY, LabelProcessor
from pyhealth.tasks import BaseTask

from .config import Experiment
from .metrics import DIRECTIONS, _probe
from .training import _role_training, _shared_training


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


def _optimizer(field: str, plan: dict) -> None:
    """Check optimizer construction and the closure-free step signature.

    The loop passes parameter groups to the constructor, calls ``step()``
    without a closure and supplies no default learning rate of its own.
    """
    spec = plan["optimizer"]
    try:
        target = _resolve(spec["target"])
    except (ImportError, ValueError) as exc:
        raise ValueError(f"{field}: {exc}") from exc
    # Schedulers also live under torch.optim. Optimizer.step itself is a
    # stub, so class membership alone does not guarantee a usable step.
    if (
        not inspect.isclass(target)
        or not issubclass(target, torch.optim.Optimizer)
        or target.step is torch.optim.Optimizer.step
    ):
        raise ValueError(
            f"{field}: {spec['target']} must be a concrete torch.optim.Optimizer subclass"
        )
    try:
        # Bind only self to catch required closures (LBFGS) without fitting.
        inspect.signature(target.step).bind(None)
    except TypeError as exc:
        raise ValueError(
            f"{field}: {spec['target']} cannot step without {exc}"
        ) from exc
    if (
        plan["trainer"]["weight_decay"] > 0
        and "weight_decay" not in inspect.signature(target).parameters
    ):
        raise ValueError(
            f"{field}: {spec['target']} does not support trainer.weight_decay"
        )
    lr = spec["params"].get("lr")
    if lr is None:
        raise ValueError(
            f"{field}.params: lr must be a positive finite number. "
            f"Set lr for {spec['target']}. Changing the optimizer class resets inherited parameters."
        )
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError(
            f"{field}.params: lr must be a positive finite number, got {lr!r}"
        )
    try:
        # Constructor checks catch invalid values and combinations that
        # signature binding misses. Mirror Trainer's two parameter groups.
        groups = [
            {
                "params": [torch.nn.Parameter(torch.zeros(1, 1))],
                "weight_decay": plan["trainer"]["weight_decay"],
            },
            {"params": [torch.nn.Parameter(torch.zeros(1))], "weight_decay": 0.0},
        ]
        target(groups, **spec["params"])
    except (TypeError, ValueError, IndexError, RuntimeError) as exc:
        raise ValueError(f"{field}.params: {exc}") from exc


def _selection(field: str, monitor, criterion, mode: str) -> None:
    """Check the shared checkpoint selection rule against the task scorer.

    Trainer supplies the validation ``loss``. Any other monitor is a scorer
    key that must exist for the task and have a known better direction.
    """
    if not monitor or not criterion:
        raise ValueError(f"{field}: monitor and monitor_criterion are required")
    if monitor == "loss":
        expected = "min"
    else:
        direction = DIRECTIONS.get(monitor)
        if direction not in ("higher", "lower"):
            # A target distance has no matching selection rule yet.
            raise ValueError(
                f"{field}.monitor: {monitor!r} has no supported selection direction"
            )
        expected = "max" if direction == "higher" else "min"
        try:
            _probe(mode, [monitor])
        except ValueError as exc:
            raise ValueError(f"{field}.monitor: {exc}") from exc
    if criterion != expected:
        raise ValueError(
            f"{field}.monitor_criterion: use {expected!r} to select the best {monitor}"
        )


def preflight(experiment: Experiment) -> None:
    """Check the constructors, training plans and registered task scorer.

    Args:
        experiment: Trusted experiment. Resolving targets imports Python modules
            and constructs the task without loading a cohort.

    Raises:
        ValueError: Unsupported targets, label mode, training plan or scoring keys.

    Examples:
        >>> from pathlib import Path
        >>> path = Path("leaderboard/research/rq5/example.yaml")
        >>> from pyhealth.reproductions import load_experiment
        >>> preflight(load_experiment(path))
    """
    mode = _preflight_scoring(experiment)
    _preflight_training(experiment, mode)


def _preflight_scoring(experiment: Experiment) -> str:
    """Check requested constructors and metrics without resolving an optimizer."""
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
    return mode


def _preflight_training(experiment: Experiment, mode: str) -> tuple[dict, dict]:
    """Resolve and check exactly the settings a new fit would use."""
    shared = _shared_training(experiment)
    roles = _role_training(experiment)
    options = shared["trainer"]
    _selection(
        "controls.training.trainer",
        options["monitor"],
        options["monitor_criterion"],
        mode,
    )
    # The shared plan is reported even when both roles override it.
    _optimizer("controls.training.optimizer", shared)
    for role, plan in roles.items():
        override = getattr(experiment, role).controls_override
        if (
            override
            and override.training
            and (
                override.training.optimizer is not None
                or plan["trainer"]["weight_decay"] != options["weight_decay"]
            )
        ):
            _optimizer(f"{role}.controls_override.training.optimizer", plan)
    return shared, roles
