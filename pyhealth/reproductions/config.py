"""Strict YAML schema and loading for a single published experiment."""

import keyword
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

from pyhealth.datasets import PatientSplit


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
    """Reproduction requires all three partitions, even though PatientSplit allows fewer."""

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


_Scalar = str | bool | int | FiniteFloat


class _Parameterized(_Config):
    params: dict[str, _Scalar | list[_Scalar]] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def check_params(cls, params):
        for key, value in params.items():
            _public_name(key)
            if key in {
                "dataset",
                "target",
                "dev",
                "device",
                "seed",
                "seeds",
                "split",
                "training",
                "rnn_type",
            } or key.lower().endswith(
                (
                    "root",
                    "path",
                    "dir",
                    "password",
                    "secret",
                    "api_key",
                    "token",
                    "credentials",
                )
            ):
                raise ValueError(f"Reserved or local argument: {key}")
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, str) and ("/" in item or chr(92) in item):
                    raise ValueError(f"Paths are not supported in params: {key}")
        return params


class _Component(_Parameterized):
    name: str

    @field_validator("name")
    @classmethod
    def check_name(cls, name: str) -> str:
        return _public_name(name)


class Controls(_Config):
    dataset: _Component
    task: _Component
    split: PatientSplitConfig
    seeds: list[Annotated[int, Field(ge=0, lt=2**32)]] = Field(min_length=1)
    deviations: list[str] = Field(default_factory=list)

    @field_validator("dataset", "task", mode="before")
    @classmethod
    def named_component(cls, value):
        return {"name": value} if isinstance(value, str) else value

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


class Port(_Parameterized):
    model: str

    @field_validator("model")
    @classmethod
    def check_path(cls, path: str) -> str:
        if "." not in path:
            raise ValueError("expected a fully qualified public class path")
        for part in path.split("."):
            _public_name(part)
        return path


class Baseline(_Parameterized):
    model: Literal["logistic_regression", "gru"]

    def benchmark_config(self) -> dict:
        """Expand the shortcut into a ModelBenchmark model specification."""
        if self.model == "gru":
            return {
                "target": "pyhealth.models.RNN",
                "params": {"rnn_type": "GRU", **self.params},
            }
        return {
            "target": "pyhealth.models.LogisticRegression",
            **({"params": self.params.copy()} if self.params else {}),
        }


class Experiment(_Config):
    paper: Paper
    controls: Controls
    reproduction: Port
    baseline: Baseline

    @property
    def metric_names(self) -> list[str]:
        """The ordered scoring list shared by both roles."""
        return [metric.name for metric in self.paper.metrics]


def load_experiment(path: Path) -> Experiment:
    """Parse the four sections without importing targets from the file."""
    with path.open(encoding="utf-8") as stream:
        return Experiment.model_validate(yaml.load(stream, Loader=_Loader))
