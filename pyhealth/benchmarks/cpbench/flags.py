"""Describe a run with command-line flags instead of a suite file.

The flags become the same document a suite YAML holds, so a flag run and a suite run
share the protocol, the records and the reports. Choices that cannot work are
rejected before anything is trained, in two steps: from the names alone
(:func:`suite_from_flags`), then from the data and each model (:func:`preflight`).

Examples:
    >>> import argparse
    >>> parser = argparse.ArgumentParser()
    >>> add_selection_flags(parser)
    >>> arguments = parser.parse_args(
    ...     "--dataset mimic4 --task LengthOfStayPredictionMIMIC4 --model RNN --method LABEL aps".split())
    >>> selection = suite_from_flags(arguments)
    >>> [method.name for method in selection.suite.methods]
    ['LABEL', 'aps']
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

from pyhealth.benchmarks import Evaluation
from pyhealth.calib.predictionset import (
    SCRIB,
    BaseConformal,
    CovariateLabel,
    GroupConditionalConformal,
    LabelShift,
)
from pyhealth.calib.predictionset.scores import SUPPORTED_SCORE_TYPES
from pyhealth.utils import preserve_rng_state

from .adapters import ADAPTERS, required_model_outputs, supported_kinds
from .protocol import parse_suite, resolve
from .protocol.grid import accepted_parameters
from .registry.datasets import PROFILES, dataset_block, load_specs
from .shared.label_shift import SOURCES

__all__ = [
    "Selection",
    "add_selection_flags",
    "given_flags",
    "method_catalogue",
    "preflight",
    "suite_from_flags",
    "task_kind",
]

#: Metrics reported when none are named, by kind of task.
DEFAULT_METRICS = {
    "multiclass": ("accuracy", "miscoverage_overall_ps", "miscoverage_ps", "set_size", "rejection_rate"),
    "multilabel": ("tp", "fp", "fp_cost", "set_size", "miscoverage_overall_ps", "fp_cost_violation_rate"),
}
DEFAULT_METRICS["binary"] = DEFAULT_METRICS["multiclass"]  # scored as two classes

#: Flags that describe a run, by argparse destination. ``--data`` also goes with ``--suite``.
_FLAGS = (
    "dataset", "task", "model", "method", "profile", "task_arg", "dataset_arg", "model_arg",
    "method_arg", "method_option", "alpha", "seed", "ratios", "splitter", "split_arg",
    "batch_size", "device", "epochs", "train_arg", "metrics", "risk", "target_label_dist",
    "group_key", "weights",
)

_LABELS = {
    "binary": "binary",
    "multiclass": "multiclass",
    "multilabel": "multilabel",
    "regression": "regression",
    "BinaryLabelProcessor": "binary",
    "MultiClassLabelProcessor": "multiclass",
    "MultiLabelProcessor": "multilabel",
    "RegressionLabelProcessor": "regression",
}


@dataclass(frozen=True)
class Selection:
    """What the flags describe.

    Attributes:
        document: The suite as a mapping, as a suite YAML would hold it.
        suite: The same, parsed.
        dataset_blocks: Dataset blocks for datasets the flags configure directly
            (unregistered classes, or ``--dataset-arg``), for
            :func:`~pyhealth.benchmarks.cpbench.protocol.expand`.
        registered: Whether the document alone can be run again with ``--suite``.

    Examples:
        >>> selection.document["seeds"]  # doctest: +SKIP
        [0]
    """

    document: Mapping[str, Any]
    suite: Any
    dataset_blocks: Mapping[str, Any] = field(default_factory=dict)
    registered: bool = True


def add_selection_flags(parser: argparse.ArgumentParser) -> None:
    """Add the flags that describe a run; every one defaults to "not given".

    ``--data``, which also goes with ``--suite``, is left to the caller.

    Examples:
        >>> parser = argparse.ArgumentParser()
        >>> add_selection_flags(parser)
        >>> parser.parse_args(["--alpha", "0.1", "0.2"]).alpha
        [0.1, 0.2]
    """
    what = parser.add_argument_group(
        "what to run (instead of --suite)",
        "Several models, methods, alphas and seeds run every combination.",
    )
    what.add_argument("--dataset", help="registered dataset (see list-datasets) or a pyhealth.datasets class")
    what.add_argument("--task", help="a pyhealth.tasks class (name or dotted path)")
    what.add_argument("--model", nargs="+", help="pyhealth.models classes")
    what.add_argument("--method", nargs="+", help="CP methods (see list-methods)")
    what.add_argument("--profile", choices=PROFILES, help="smoke (small dev subset) or full (default)")

    protocol = parser.add_argument_group("protocol")
    protocol.add_argument("--alpha", nargs="+", type=float, help="target miscoverage levels (default 0.1)")
    protocol.add_argument("--seed", nargs="+", type=int, help="seeds for split and training (default 0)")
    protocol.add_argument("--ratios", nargs="+", type=float,
                          help="patient split: train [validation] calibration test (default 0.6 0.2 0.2)")
    protocol.add_argument("--splitter", help="another split class, for example a temporal split")
    protocol.add_argument("--metrics", nargs="+", help="metrics to report (default: by task)")

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, help="training epochs (default 5)")
    training.add_argument("--batch-size", type=int, help="default 32")
    training.add_argument("--device", help="cpu, cuda, cuda:1, ... (default: cuda if there is one)")

    method = parser.add_argument_group("options of particular methods")
    method.add_argument("--risk", nargs="+", type=float, help="SCRIB: target risk (required)")
    method.add_argument("--target-label-dist", nargs="+",
                        help="LabelShift: bbse or oracle to estimate the target label distribution, "
                        "or one value per class (required)")
    method.add_argument("--weights", nargs="+", choices=("kde", "kmm", "logistic", "forest"),
                        help="CovariateLabel: how covariate-shift weights are estimated (default kde)")
    method.add_argument("--group-key", help="GroupConditionalConformal: sample field that defines the groups")

    other = parser.add_argument_group(
        "any other setting",
        "KEY=VALUE, repeatable; values are read as YAML. Prefix with a name to apply "
        "it to one model or method only (RNN.hidden_dim=64).",
    )
    for flag, text in (
        ("--task-arg", "task constructor argument"),
        ("--dataset-arg", "dataset constructor argument"),
        ("--model-arg", "model constructor argument"),
        ("--method-arg", "method constructor argument"),
        ("--method-option", "method option, as under 'options' in a suite file"),
        ("--train-arg", "argument of Trainer.train"),
        ("--split-arg", "argument of --splitter"),
    ):
        other.add_argument(flag, action="append", metavar="KEY=VALUE", help=text)


def given_flags(arguments) -> list[str]:
    """The flags the user gave that only mean something without ``--suite``.

    Examples:
        >>> given_flags(argparse.Namespace(alpha=[0.1], seed=None))
        ['--alpha']
    """
    return ["--" + name.replace("_", "-") for name in _FLAGS if getattr(arguments, name, None) is not None]


def task_kind(task) -> str | None:
    """The kind of prediction a task asks for, or None if its schema does not say.

    Args:
        task: A task class, task instance or sample dataset; anything with
            ``output_schema``.

    Returns:
        ``binary``, ``multiclass``, ``multilabel``, ``regression``, ``survival``,
        ``segmentation``, ``forecast``, or None (some tasks only know their outputs
        once built).

    Examples:
        >>> from pyhealth.tasks import MortalityPredictionMIMIC3
        >>> task_kind(MortalityPredictionMIMIC3)
        'binary'
    """
    schema = getattr(task, "output_schema", None)
    if not isinstance(schema, dict) or not schema:
        return None
    if "event" in schema and {"duration", "time"} & set(schema):
        return "survival"
    if set(schema) == {"mask"}:
        return "segmentation"
    if set(schema) == {"y"}:
        return "forecast"
    if len(schema) != 1:
        return None
    value = next(iter(schema.values()))
    if isinstance(value, tuple):
        value = value[0]
    return _LABELS.get(value if isinstance(value, str) else getattr(value, "__name__", ""))


def _close(name: str, choices) -> str:
    lowered = {choice.lower(): choice for choice in choices}
    matches = difflib.get_close_matches(name.lower(), list(lowered), n=4, cutoff=0.5)
    return f" Did you mean: {', '.join(lowered[m] for m in matches)}?" if matches else ""


def _lookup(name: str, choices: Mapping[str, Any], what: str) -> tuple[str, Any]:
    """``name`` among ``choices``, ignoring case; a dotted path is imported."""
    if name in choices:
        return name, choices[name]
    folded = [key for key in choices if key.lower() == name.lower()]
    if len(folded) == 1:
        return folded[0], choices[folded[0]]
    if "." in name:
        return name.rsplit(".", 1)[-1], resolve(name)
    raise ValueError(f"unknown {what} {name!r}.{_close(name, choices)}")


def _classes(module_name: str, base_name: str) -> dict[str, type]:
    module = resolve(module_name)
    base = getattr(module, base_name)
    found = {}
    for name in dir(module):
        value = getattr(module, name, None)
        if inspect.isclass(value) and issubclass(value, base) and value is not base:
            found[name] = value
    return found


def _path(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def method_catalogue() -> dict[str, tuple[type, dict[str, Any]]]:
    """Every name ``--method`` accepts, with its class and the arguments the name implies.

    The score names of :class:`~pyhealth.calib.predictionset.BaseConformal` (``aps``,
    ``raps``, ...) stand for it with that score.

    Examples:
        >>> method_catalogue()["aps"][1]
        {'score_type': 'aps'}
    """
    catalogue: dict[str, tuple[type, dict[str, Any]]] = {cls.__name__: (cls, {}) for cls in ADAPTERS}
    for score in SUPPORTED_SCORE_TYPES:
        catalogue[score] = (BaseConformal, {"score_type": score})
    return catalogue


def _value(text: str) -> Any:
    value = yaml.safe_load(text) if text.strip() else text
    if isinstance(value, str):  # YAML 1.1 reads 1e-3 as a string
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _assignments(items, flag: str) -> list[tuple[str | None, str, str]]:
    parsed = []
    for item in items or ():
        left, separator, value = item.partition("=")
        if not separator or not left:
            raise ValueError(f"{flag} takes KEY=VALUE, got {item!r}")
        scope, _, key = left.rpartition(".")
        parsed.append((scope or None, key, value))
    return parsed


def _takes(cls: type, key: str) -> bool:
    parameters = inspect.signature(cls.__init__).parameters
    if key in parameters and key != "self":
        return True
    return any(p.kind is p.VAR_KEYWORD for p in parameters.values())


def _scoped(items, flag: str, targets: Mapping[str, type], accepts=_takes) -> dict[str, dict[str, str]]:
    """Split ``[NAME.]KEY=VALUE`` items into ``{target name: {key: text}}``."""
    values: dict[str, dict[str, str]] = {name: {} for name in targets}
    for scope, key, text in _assignments(items, flag):
        if scope is None:
            chosen = [name for name, cls in targets.items() if accepts(cls, key)]
            if not chosen:
                raise ValueError(f"{flag} {key}: none of {', '.join(targets)} takes {key!r}")
        else:
            name, _ = _lookup(scope, {n: n for n in targets}, f"name in {flag} {scope}.{key}")
            if not accepts(targets[name], key):
                raise ValueError(f"{flag} {scope}.{key}: {name} does not take {key!r}")
            chosen = [name]
        for name in chosen:
            values[name][key] = text
    return values


def _plain(items, flag: str) -> dict[str, Any]:
    result = {}
    for scope, key, text in _assignments(items, flag):
        result[f"{scope}.{key}" if scope else key] = _value(text)
    return result


def _methods(arguments) -> tuple[list[dict[str, Any]], dict[str, type]]:
    """Method entries of the suite document, and the class of each selected name."""
    catalogue = method_catalogue()
    selected: dict[str, type] = {}
    params: dict[str, dict[str, Any]] = {}
    for given in arguments.method:
        name, found = _lookup(given, catalogue, "method")
        cls, implied = found if isinstance(found, tuple) else (found, {})
        if cls not in ADAPTERS:
            raise ValueError(f"{given!r} is not a CP method CPBench can run; see list-methods")
        if name in selected:
            raise ValueError(f"--method names {name} twice")
        selected[name], params[name] = cls, dict(implied)

    def users(flag, owner):
        names = [name for name, cls in selected.items() if cls is owner]
        if not names:
            raise ValueError(f"{flag} applies only to {owner.__name__}, which is not among --method")
        return names

    options: dict[str, dict[str, Any]] = {name: {} for name in selected}

    def accepts(cls, key):
        return key in accepted_parameters(cls)

    for name, values in _scoped(arguments.method_arg, "--method-arg", selected, accepts).items():
        params[name].update({key: _value(text) for key, text in values.items()})
    for scope, key, text in _assignments(arguments.method_option, "--method-option"):
        if scope is None and len(selected) > 1:
            raise ValueError(f"--method-option {key}: with several methods write METHOD.{key}=VALUE")
        name = next(iter(selected)) if scope is None else _lookup(scope, {n: n for n in selected}, "method")[0]
        options[name][key] = _value(text)
    if arguments.group_key is not None:
        for name in users("--group-key", GroupConditionalConformal):
            params[name]["group_key"] = arguments.group_key

    # A flag with several values runs one variant of its method per value:
    # name -> [(label, extra params, extra options)]
    variants: dict[str, list[tuple[str, dict, dict]]] = {}
    if arguments.risk is not None:
        for name in users("--risk", SCRIB):
            variants[name] = [(f"risk={risk}", {"risk": risk}, {}) for risk in arguments.risk]
    if arguments.weights is not None:
        for name in users("--weights", CovariateLabel):
            variants[name] = [
                (f"weights={kind}", {}, {} if kind == "kde" else {"weights": kind}) for kind in arguments.weights]
    if arguments.target_label_dist is not None:
        given = list(arguments.target_label_dist)
        names = users("--target-label-dist", LabelShift)
        if set(given) <= set(SOURCES):
            for name in names:
                variants[name] = [(f"target={source}", {}, {"target_label_dist": source}) for source in given]
        else:
            distribution = _distribution(given)
            for name in names:
                calibration = dict(options[name].get("calibration_kwargs") or {})
                options[name]["calibration_kwargs"] = {**calibration, "target_label_dist": distribution}

    entries = []
    for name, cls in selected.items():
        several = variants.get(name, [("", {}, {})])
        for label, extra_params, extra_options in several:
            entry = {"name": name + (f"[{label}]" if len(several) > 1 else ""), "class": _path(cls),
                     "params": {**params[name], **extra_params},
                     "options": {**options[name], **extra_options}}
            _check_required(name, cls, entry)
            entries.append({key: value for key, value in entry.items() if value or key in ("name", "class")})
    return entries, selected


def _distribution(values) -> list[float]:
    """The label distribution written as ``--target-label-dist`` values."""
    try:
        distribution = [float(value) for value in values]
    except ValueError:
        raise ValueError(
            f"--target-label-dist takes {' or '.join(SOURCES)}, or one number per class, got {values}"
        ) from None
    if min(distribution) < 0 or not math.isclose(sum(distribution), 1.0, abs_tol=1e-6):
        raise ValueError(f"--target-label-dist must be non-negative values summing to 1, got {distribution}")
    return distribution


def _check_required(name: str, cls: type, entry: Mapping[str, Any]) -> None:
    supplied = {"self", "model", "alpha", "random_state", *entry["params"]}
    for parameter in inspect.signature(cls.__init__).parameters.values():
        if parameter.name in supplied or parameter.kind in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL):
            continue
        if parameter.default is parameter.empty:
            flag = f"--{parameter.name}" if parameter.name in _FLAGS else f"--method-arg {name}.{parameter.name}=..."
            raise ValueError(f"{name} needs {parameter.name}: add {flag}")
    options = entry["options"]
    if cls is LabelShift and not (
        "target_label_dist" in options or "target_label_dist" in (options.get("calibration_kwargs") or {})
    ):
        raise ValueError(
            f"{name} needs the target label distribution: add --target-label-dist bbse (or oracle), "
            "or one value per class")


def _check_kind(selected: Mapping[str, type], kind: str | None, task_name: str) -> None:
    if kind is None:
        return
    wrong = [name for name, cls in selected.items() if kind not in supported_kinds(cls)]
    if not wrong:
        return
    fitting = sorted(cls.__name__ for cls in ADAPTERS if kind in supported_kinds(cls))
    choice = f"Methods for {kind} tasks: {', '.join(fitting)}." if fitting else (
        f"CPBench has no method for {kind} tasks yet.")
    raise ValueError(f"{', '.join(wrong)} cannot be used with {task_name}, which is a {kind} task. {choice}")


def _static_kind(task: type, task_params: Mapping[str, Any]) -> str | None:
    kind = task_kind(task)
    if kind is None:  # some tasks only declare their outputs once built
        try:
            kind = task_kind(task(**task_params))
        except Exception:  # noqa: BLE001 - checked again on the built dataset
            kind = None
    return kind


def _dataset(arguments) -> tuple[str, dict[str, Any], bool]:
    """``(entry name, dataset blocks, registered)``."""
    specs = load_specs()
    profile = arguments.profile or "full"
    data = getattr(arguments, "data", None)
    overrides = _plain(arguments.dataset_arg, "--dataset-arg")
    folded = {name.lower(): name for name in specs}
    if arguments.dataset.lower() in folded:
        name = folded[arguments.dataset.lower()]
        if not overrides:
            return name, {}, True
        roots = {name: data} if data else None
        return name, {name: dataset_block(name, profile=profile, roots=roots, **overrides)}, False

    classes = _classes("pyhealth.datasets", "BaseDataset")
    try:
        name, cls = _lookup(arguments.dataset, classes, "dataset")
    except ValueError as error:
        raise ValueError(f"{error}{_close(arguments.dataset, specs)} (see list-datasets)") from None
    params = dict(overrides)
    for key in params:
        if not _takes(cls, key):
            raise ValueError(f"--dataset-arg {key}: {cls.__name__} does not take {key!r}")
    if data:
        if not Path(data).expanduser().is_dir():
            raise ValueError(f"--data {data!r} is not a folder")
        if not _takes(cls, "root"):
            raise ValueError(
                f"{cls.__name__} has no 'root' argument: give its folder as --dataset-arg NAME=PATH")
        params["root"] = str(Path(data).expanduser().resolve())
    if profile == "smoke" and _takes(cls, "dev"):
        params["dev"] = True
    required = [
        key for key, p in inspect.signature(cls.__init__).parameters.items()
        if key != "self" and p.default is p.empty
        and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL) and key not in params
    ]
    if required:
        flags = " ".join("--data PATH" if key == "root" else f"--dataset-arg {key}=..." for key in required)
        raise ValueError(f"{cls.__name__} needs {', '.join(required)}: add {flags}")
    return name, {name: {"class": cls, "params": params}}, False


def suite_from_flags(arguments) -> Selection:
    """Build and check the suite the flags describe.

    Args:
        arguments: Parsed flags of :func:`add_selection_flags`, with an optional
            ``data`` folder.

    Raises:
        ValueError: A name is unknown, a required flag is missing, a flag does not
            apply, or a method cannot be used with the task.
        FileNotFoundError: The data folder is not the dataset's.

    Examples:
        >>> selection = suite_from_flags(arguments)  # doctest: +SKIP
    """
    missing = [f"--{name}" for name in ("dataset", "task", "model", "method") if not getattr(arguments, name)]
    if missing:
        raise ValueError(f"give --suite, or all of --dataset --task --model --method (missing {' '.join(missing)})")

    dataset_name, blocks, registered = _dataset(arguments)
    task_name, task_class = _lookup(arguments.task, _classes("pyhealth.tasks", "BaseTask"), "task")
    task_params = _plain(arguments.task_arg, "--task-arg")
    for key in task_params:
        if not _takes(task_class, key):
            raise ValueError(f"--task-arg {key}: {task_name} does not take {key!r}")

    models: dict[str, type] = {}
    available = _classes("pyhealth.models", "BaseModel")
    for given in arguments.model:
        name, cls = _lookup(given, available, "model")
        if name in models:
            raise ValueError(f"--model names {name} twice")
        models[name] = cls

    entries, methods = _methods(arguments)
    kind = _static_kind(task_class, task_params)
    _check_kind(methods, kind, task_name)
    if arguments.alpha is not None and not any("alpha" in accepted_parameters(c) for c in methods.values()):
        raise ValueError(f"--alpha does not apply to {', '.join(methods)}")

    split: dict[str, Any] = {}
    split_params = _plain(arguments.split_arg, "--split-arg")
    if arguments.splitter:
        cls = resolve(arguments.splitter) if "." in arguments.splitter else _lookup(
            arguments.splitter, _classes("pyhealth.datasets", "Split"), "splitter")[1]
        split["class"] = _path(cls)
        if split_params:
            if arguments.ratios is not None:
                split_params["ratios"] = list(arguments.ratios)
            split["params"] = split_params
    elif split_params:
        raise ValueError("--split-arg needs --splitter")
    if "params" not in split:
        split["ratios"] = list(arguments.ratios) if arguments.ratios is not None else [0.6, 0.2, 0.2]

    if arguments.metrics is not None:
        metrics = list(arguments.metrics)
    elif kind in DEFAULT_METRICS:
        metrics = list(DEFAULT_METRICS[kind])
    else:
        raise ValueError(f"cannot tell what kind of task {task_name} is: name the metrics with --metrics")

    training = _plain(arguments.train_arg, "--train-arg")
    if arguments.epochs is not None:
        training["epochs"] = arguments.epochs
    model_values = _scoped(arguments.model_arg, "--model-arg", models)
    model_entries = []
    for name, cls in models.items():
        entry = {"name": name, "class": _path(cls)}
        if model_values[name]:
            entry["params"] = {key: _value(text) for key, text in model_values[name].items()}
        if training:
            entry["training"] = training
        model_entries.append(entry)

    task: dict[str, Any] = {"class": _path(task_class)}
    if task_params:
        task["params"] = task_params
    document: dict[str, Any] = {
        "name": "command-line",
        "seeds": list(arguments.seed if arguments.seed is not None else [0]),
        "alphas": list(arguments.alpha if arguments.alpha is not None else [0.1]),
        "split": split,
        "batch_size": arguments.batch_size if arguments.batch_size is not None else 32,
        "device": arguments.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        "metrics": metrics,
        "methods": entries,
        "datasets": [{"name": dataset_name, "profile": arguments.profile or "full",
                      "task": task, "models": model_entries}],
    }
    return Selection(document, parse_suite(document), blocks, registered)


def _first_line(error: Exception) -> str:
    text = str(error).strip().splitlines()
    return f"{type(error).__name__}: {text[0][:300] if text else ''}"


def _needs_embeddings(method_class, options) -> bool:
    evaluation = Evaluation({"method": {"class": method_class, "options": dict(options)}})
    return any("embed" in fields for fields in required_model_outputs(evaluation).values())


def preflight(selection: Selection, runs, cache_dir) -> None:
    """Build the data and each model once, without training, and try one batch.

    This finds what names cannot show: a task that does not fit the dataset, a model
    that cannot read the task's inputs or return the embeddings a method needs, a
    missing group field, and a label distribution of the wrong length. The processed
    dataset is cached where the runs look for it.

    Raises:
        ValueError: One of those, saying what to change.

    Examples:
        >>> preflight(selection, runs, "cache")  # doctest: +SKIP
    """
    from pyhealth.datasets import get_dataloader

    from .shared.evaluation_preparation import load_splits

    params = runs[0].evaluation.params
    protocol = params["protocol"]
    entry = selection.suite.datasets[0]
    task_name = entry.task.path.rsplit(".", 1)[-1]
    methods = {m.name: (resolve(m.cls), m) for m in selection.suite.methods}
    with preserve_rng_state():
        try:
            splits = load_splits(
                params["dataset"], params["task"], protocol["split"],
                cache_dir=Path(cache_dir) / "cpbench" / "datasets",
            )
        except Exception as error:  # reported to the user as one line
            raise ValueError(f"could not build {task_name} on {entry.name}: {_first_line(error)}") from error
        train = splits["train"]
        _check_kind({name: cls for name, (cls, _) in methods.items()}, task_kind(train), task_name)

        for name, (cls, spec) in methods.items():
            key = spec.params.get("group_key", "subgroup")
            if cls is GroupConditionalConformal and key not in train[0]:
                raise ValueError(
                    f"{name}: the samples of {task_name} have no field {key!r} to group by: "
                    "name one with --group-key")

        embedding_users = [name for name, (cls, spec) in methods.items() if _needs_embeddings(cls, spec.options)]
        for model_spec in entry.models:
            try:
                model = resolve(model_spec.cls)(dataset=train, **model_spec.params)
                if hasattr(model, "fit"):  # fitted in one call: it cannot predict yet
                    continue
                model.to(protocol["device"]).eval()
                batch = next(iter(get_dataloader(train, min(4, len(train)))))
                with torch.no_grad():
                    output = model(**batch, **({"embed": True} if embedding_users else {}))
            except Exception as error:  # reported to the user as one line
                raise ValueError(
                    f"model {model_spec.name} does not work with {task_name}: {_first_line(error)}") from error
            if embedding_users and "embed" not in output:
                raise ValueError(
                    f"{', '.join(embedding_users)} need embeddings, which model {model_spec.name} does not return")
            for name, (cls, spec) in methods.items():
                distribution = (spec.options.get("calibration_kwargs") or {}).get("target_label_dist")
                if cls is LabelShift and distribution is not None:
                    given = len(distribution)
                    classes = max(2, output["y_prob"].shape[-1])  # a binary model has one column
                    if given != classes:
                        raise ValueError(
                            f"{name}: --target-label-dist has {given} values, but {task_name} has "
                            f"{classes} classes")
