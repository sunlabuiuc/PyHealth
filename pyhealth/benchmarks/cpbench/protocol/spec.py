"""Declarative benchmark suites: what to run, loaded from reviewable YAML.

A suite names the datasets (from the registry) and, for each, the task and the
models; the CP methods; and the shared protocol: seeds, target miscoverage levels,
split, batch size, device and metrics. :func:`pyhealth.benchmarks.cpbench.protocol.
grid.expand` turns it into one Evaluation per dataset x model x method x alpha x
seed. Classes are referenced by dotted import path, so adding a method, model or
task to PyHealth needs no change here beyond naming it.

Examples:
    >>> suite = load_suite()
    >>> suite.name
    'smoke'
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from ..registry.datasets import PROFILES, _UniqueKeyLoader

_SUITE_KEYS = {
    "name", "description", "seeds", "alphas", "split", "batch_size", "device",
    "metrics", "methods", "datasets",
}
_SUITE_REQUIRED = {"name", "seeds", "alphas", "metrics", "methods", "datasets"}


@dataclass(frozen=True)
class ClassRef:
    """A class named by dotted import path, with constructor parameters.

    Examples:
        >>> ClassRef("pyhealth.models.MLP", {"hidden_dim": 8}).path
        'pyhealth.models.MLP'
    """

    path: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSpec:
    """A base model: its class, constructor parameters and training settings.

    Examples:
        >>> ModelSpec("mlp", "pyhealth.models.MLP").name
        'mlp'
    """
    name: str
    cls: str
    params: Mapping[str, Any] = field(default_factory=dict)
    training: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MethodSpec:
    """A CP method: its class, constructor parameters and adapter options.

    Examples:
        >>> MethodSpec("label", "pyhealth.calib.predictionset.LABEL").name
        'label'
    """
    name: str
    cls: str
    params: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetEntry:
    """A registered dataset with the task, models and methods run on it.

    Examples:
        >>> entry = DatasetEntry("mimic3", task, models)  # doctest: +SKIP
    """
    name: str
    task: ClassRef
    models: tuple[ModelSpec, ...]
    profile: str = "full"
    methods: tuple[str, ...] | None = None


@dataclass(frozen=True)
class SplitSpec:
    """How patients are split: the split class, and its ratios or parameters.

    Examples:
        >>> SplitSpec().ratios
        (0.6, 0.2, 0.2)
    """
    cls: str = "pyhealth.datasets.PatientSplit"
    ratios: tuple[float, ...] = (0.6, 0.2, 0.2)
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SuiteSpec:
    """A validated suite: what to run and the protocol its runs share.

    Examples:
        >>> suite = load_suite()  # doctest: +SKIP
    """
    name: str
    seeds: tuple[int, ...]
    alphas: tuple[float, ...]
    metrics: tuple[str, ...]
    methods: tuple[MethodSpec, ...]
    datasets: tuple[DatasetEntry, ...]
    split: SplitSpec = SplitSpec()
    batch_size: int = 32
    device: str = "cpu"
    description: str = ""


def default_suite_path(name: str = "smoke") -> Path:
    """Path of a suite packaged under ``configs/suites``.

    Examples:
        >>> default_suite_path().name
        'smoke.yaml'
    """
    root = Path(str(resources.files("pyhealth.benchmarks.cpbench").joinpath("configs")))
    return root / "suites" / f"{name}.yaml"


def _only(mapping: Mapping, allowed: set, required: set, where: str) -> None:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(mapping).__name__}")  # noqa: TRY004 - a bad config value is a ValueError here
    missing = required - set(mapping)
    if missing:
        raise ValueError(f"{where}: missing required keys {sorted(missing)}")
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")


def _dotted(value: Any, where: str) -> str:
    if not isinstance(value, str) or "." not in value or value.startswith("."):
        raise ValueError(f"{where}: expected a dotted import path, got {value!r}")
    return value


def _unique(names, where: str) -> None:
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: duplicate names in {names}")


def _model(raw: Mapping) -> ModelSpec:
    _only(raw, {"name", "class", "params", "training"}, {"name", "class"}, "model")
    return ModelSpec(
        name=str(raw["name"]),
        cls=_dotted(raw["class"], f"model {raw['name']!r}"),
        params=dict(raw.get("params") or {}),
        training=dict(raw.get("training") or {}),
    )


def _method(raw: Mapping) -> MethodSpec:
    _only(raw, {"name", "class", "params", "options"}, {"name", "class"}, "method")
    options = raw.get("options") or {}
    if not isinstance(options, Mapping):
        raise ValueError(f"method {raw['name']!r}: options must be a mapping")  # noqa: TRY004 - a bad config value is a ValueError here
    return MethodSpec(
        name=str(raw["name"]),
        cls=_dotted(raw["class"], f"method {raw['name']!r}"),
        params=dict(raw.get("params") or {}),
        options=dict(options),
    )


def _dataset(raw: Mapping) -> DatasetEntry:
    where = f"dataset {raw.get('name')!r}"
    allowed = {"name", "profile", "task", "models", "methods"}
    _only(raw, allowed, {"name", "task", "models"}, where)
    profile = raw.get("profile", "full")
    if profile not in PROFILES:
        raise ValueError(f"{where}: profile must be one of {PROFILES}, got {profile!r}")
    task = raw["task"]
    _only(task, {"class", "params"}, {"class"}, f"{where} task")
    models = tuple(_model(m) for m in raw["models"])
    if not models:
        raise ValueError(f"{where}: needs at least one model")
    _unique((m.name for m in models), f"{where} models")
    methods = raw.get("methods")
    return DatasetEntry(
        name=str(raw["name"]),
        task=ClassRef(_dotted(task["class"], f"{where} task"), dict(task.get("params") or {})),
        models=models,
        profile=profile,
        methods=None if methods is None else tuple(str(m) for m in methods),
    )


def parse_suite(document: Mapping) -> SuiteSpec:
    """Validate a parsed suite document and build the spec.

    Raises:
        ValueError: On unknown or missing keys, bad seeds, alphas, ratios, names,
            profiles or import paths, or a dataset naming an undeclared method.

    Examples:
        >>> suite = parse_suite(yaml.safe_load(text))  # doctest: +SKIP
    """
    _only(document, _SUITE_KEYS, _SUITE_REQUIRED, "suite")
    seeds = tuple(document["seeds"])
    if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError(f"suite: seeds must be a non-empty list of integers, got {seeds!r}")
    _unique(seeds, "suite seeds")
    alphas = tuple(float(a) for a in document["alphas"])
    if not alphas or not all(0.0 < a < 1.0 for a in alphas):
        raise ValueError(f"suite: alphas must be a non-empty list in (0, 1), got {alphas!r}")
    _unique(alphas, "suite alphas")
    metrics = tuple(str(m) for m in document["metrics"])
    if not metrics:
        raise ValueError("suite: metrics must not be empty")
    methods = tuple(_method(m) for m in document["methods"])
    if not methods:
        raise ValueError("suite: needs at least one method")
    _unique((m.name for m in methods), "suite methods")
    datasets = tuple(_dataset(d) for d in document["datasets"])
    if not datasets:
        raise ValueError("suite: needs at least one dataset")
    # one dataset may appear with several tasks; this is the identity of a result cell
    _unique(
        (f"{d.name}/{d.profile}/{d.task.path.rsplit('.', 1)[-1]}" for d in datasets),
        "suite datasets",
    )
    declared = {m.name for m in methods}
    for entry in datasets:
        unknown = set(entry.methods or ()) - declared
        if unknown:
            raise ValueError(f"dataset {entry.name!r}: methods {sorted(unknown)} are not declared")

    split_raw = document.get("split") or {}
    _only(split_raw, {"class", "ratios", "params"}, set(), "suite split")
    split_params = split_raw.get("params")
    if split_params is not None and "ratios" in split_raw:
        raise ValueError("suite split: give ratios or params, not both")
    if split_params is not None and not isinstance(split_params, Mapping):
        raise ValueError("suite split: params must be a mapping")
    ratios = tuple(float(r) for r in split_raw.get("ratios", SplitSpec().ratios))
    lengths = (3, 4)  # (train, calibration, test), or with a validation part
    if split_params is None and (
        len(ratios) not in lengths or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-9
    ):
        raise ValueError(
            f"suite split: ratios must be {lengths[0]} or {lengths[1]} positive values "
            f"summing to 1, got {ratios}"
        )
    split = SplitSpec(
        _dotted(split_raw.get("class", SplitSpec().cls), "suite split"),
        ratios,
        dict(split_params or {}),
    )

    batch_size = document.get("batch_size", 32)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"suite: batch_size must be a positive integer, got {batch_size!r}")
    return SuiteSpec(
        name=str(document["name"]),
        seeds=seeds,
        alphas=alphas,
        metrics=metrics,
        methods=methods,
        datasets=datasets,
        split=split,
        batch_size=batch_size,
        device=str(document.get("device", "cpu")),
        description=str(document.get("description", "")),
    )


def load_suite(path: os.PathLike | None = None) -> SuiteSpec:
    """Read a suite from YAML (default: the packaged smoke suite).

    Raises:
        ValueError: If the file is malformed or fails validation, including
            duplicate keys.

    Examples:
        >>> suite = load_suite()  # doctest: +SKIP
    """
    path = Path(path) if path is not None else default_suite_path()
    with open(path, "r", encoding="utf-8") as handle:
        document = yaml.load(handle, Loader=_UniqueKeyLoader)
    return parse_suite(document)
