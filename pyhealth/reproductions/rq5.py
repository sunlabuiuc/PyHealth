"""Validate a trusted RQ5 reproduction YAML before benchmarking.

Run with python -m pyhealth.reproductions FILE --validate-only.
Target resolution imports Python modules. Only use configurations you trust.
"""

import argparse
import inspect
import keyword
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import BaseDataset, PatientSplit
from pyhealth.models import BaseModel as PyHealthModel
from pyhealth.tasks import BaseTask
from pyhealth.trainer import get_metrics_fn


class _Loader(yaml.SafeLoader):
    """Reject duplicate fields before PyYAML silently overwrites them."""

    def construct_mapping(self, node, deep=False):
        fields = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in fields:
                raise ValueError(
                    f"Expected a unique string key at line {key_node.start_mark.line + 1}, got {key!r}"
                )
            fields[key] = self.construct_object(value_node, deep=deep)
        return fields


class _Config(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True, str_min_length=1
    )


class Metric(_Config):
    name: str
    reported_value: FiniteFloat


class Paper(_Config):
    title: str
    citation: str
    locator: str | None = None
    dataset: str
    task: str
    metrics: list[Metric] = Field(min_length=1)

    @field_validator("metrics")
    @classmethod
    def unique_names(cls, metrics):
        if len({metric.name for metric in metrics}) != len(metrics):
            raise ValueError("metric names must be unique")
        return metrics


def _public_name(name: str) -> str:
    if not name.isidentifier() or name.startswith("_") or keyword.iskeyword(name):
        raise ValueError(f"expected a public Python identifier, got {name!r}")
    return name


class PatientSplitConfig(_Config):
    """RQ5 requires all three partitions, even though PatientSplit allows fewer."""

    strategy: Literal["patient"]
    ratios: list[Annotated[FiniteFloat, Field(gt=0, lt=1)]] = Field(
        min_length=3, max_length=3
    )

    @field_validator("ratios")
    @classmethod
    def check_ratios(cls, ratios: list[float]) -> list[float]:
        # Use the same sum tolerance as the splitter during execution.
        PatientSplit(ratios=ratios)
        return ratios


class Controls(_Config):
    dataset: str
    task: str
    split: PatientSplitConfig
    seeds: list[Annotated[int, Field(ge=0, lt=2**32)]] = Field(min_length=1)
    deviations: list[str] = Field(default_factory=list)

    @field_validator("dataset", "task")
    @classmethod
    def check_name(cls, name: str) -> str:
        return _public_name(name)

    @field_validator("seeds")
    @classmethod
    def unique_seeds(cls, seeds):
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be unique")
        return seeds

    def benchmark_split(self) -> dict:
        """ModelBenchmark passes one seed at a time to the splitter."""
        return {
            "target": "pyhealth.datasets.PatientSplit",
            "params": {"ratios": self.split.ratios.copy(), "seeds": self.seeds.copy()},
        }


class Reproduction(_Config):
    model: str

    @field_validator("model")
    @classmethod
    def check_path(cls, path: str) -> str:
        if "." not in path:
            raise ValueError("expected a fully qualified public class path")
        for part in path.split("."):
            _public_name(part)
        return path


class Baseline(_Config):
    model: Literal["logistic_regression", "gru"]

    def benchmark_config(self) -> dict:
        """Expand the shortcut into a ModelBenchmark model specification."""
        if self.model == "gru":
            return {"target": "pyhealth.models.RNN", "params": {"rnn_type": "GRU"}}
        return {"target": "pyhealth.models.LogisticRegression"}


class Experiment(_Config):
    paper: Paper
    controls: Controls
    reproduction: Reproduction
    baseline: Baseline

    @property
    def metric_names(self) -> list[str]:
        """The ordered scoring list shared by both roles."""
        return [metric.name for metric in self.paper.metrics]


def load_experiment(path: Path) -> Experiment:
    """Parse the four sections without importing targets from the file."""
    with path.open(encoding="utf-8") as stream:
        return Experiment.model_validate(yaml.load(stream, Loader=_Loader))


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


def _probe_binary(names: list[str]) -> None:
    # Both classes with overlapping scores, including an incorrectly ranked pair.
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.8])
    scorer = get_metrics_fn("binary")
    try:
        scores = scorer(labels, probabilities, metrics=names)
    except Exception as exc:
        # Only retry on failure. A scorer may need additional model context.
        for index, name in enumerate(names):
            try:
                scorer(labels, probabilities, metrics=[name])
            except Exception as cause:
                raise ValueError(
                    f"paper.metrics[{index}].name ({name}): binary preflight unsupported: {cause}"
                ) from cause
        raise ValueError(f"paper.metrics: binary preflight unsupported: {exc}") from exc
    for index, name in enumerate(names):
        if name not in scores:
            raise ValueError(f"paper.metrics[{index}].name: scorer omitted {name!r}")


def preflight(experiment: Experiment) -> None:
    """Resolve targets and check shared scoring without data or model instances."""
    controls = experiment.controls
    _target("controls.dataset", controls.dataset, BaseDataset, "pyhealth.datasets")
    task = _target("controls.task", controls.task, BaseTask, "pyhealth.tasks")
    _target("reproduction.model", experiment.reproduction.model, PyHealthModel)
    baseline = experiment.baseline.benchmark_config()
    _target("baseline.model", baseline["target"], PyHealthModel)

    try:
        schema = task().output_schema
    except (TypeError, ValueError, AttributeError) as exc:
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
    if output != "binary":
        raise ValueError(
            f"controls.task: unsupported output for {task.__name__}, "
            "expected a single binary label"
        )
    _probe_binary(experiment.metric_names)


def main(argv: list[str] | None = None) -> None:
    """Validate one experiment and exit before benchmarking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        required=True,
        help="Check targets and binary metrics without training.",
    )
    args = parser.parse_args(argv)
    try:
        experiment = load_experiment(args.experiment)
        print(experiment.paper.title, flush=True)
        preflight(experiment)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"{args.experiment}: {exc}")
    controls = experiment.controls
    print(f"Patient split (train, validation, test): {controls.split.ratios}")
    print(f"Seeds: {controls.seeds}")
    print(f"Metrics: {', '.join(experiment.metric_names)}")
    for deviation in controls.deviations:
        print(f"Deviation: {deviation}")
    print("Binary preflight passed. No models trained.")


if __name__ == "__main__":
    main()
