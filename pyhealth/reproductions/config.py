"""Strict YAML schema and loading for a single published experiment."""

import keyword
import math
from pathlib import Path
from typing import Annotated, Literal, get_args

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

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
    """A scorer key and the published value on the same scale.

    Examples:
        >>> Metric(name="roc_auc", reported_value=0.84).name
        'roc_auc'
    """

    name: str
    reported_value: FiniteFloat


class PaperTraining(_Config):
    """Training settings that the source of the cited result reports.

    The runner does not read these values. Record only what the paper states,
    cite the section in ``comment`` and leave unreported settings out.

    Examples:
        >>> PaperTraining(epochs=50, comment="Section 4.2").model_dump()
        {'comment': 'Section 4.2', 'epochs': 50}
    """

    model_config = ConfigDict(
        strict=True, extra="allow", str_strip_whitespace=True, str_min_length=1
    )

    comment: str | None = None

    @model_validator(mode="after")
    def check_reported(self):
        for key, value in self.model_extra.items():
            _reported(value, f"paper.training.{_public_name(key)}")
        return self


class Paper(_Config):
    """Citation, cohort, outcome and metrics from a single fitted checkpoint.

    Examples:
        >>> paper = Paper(title="Study", citation="Example, 2025", dataset="Cohort",
        ...               task="Mortality", metrics=[Metric(name="roc_auc", reported_value=0.84)])
    """

    title: str
    citation: str
    locator: str | None = None
    dataset: str
    task: str
    metrics: list[Metric] = Field(min_length=1)
    training: PaperTraining | None = None

    @field_validator("metrics")
    @classmethod
    def unique_names(cls, metrics):
        if len({metric.name for metric in metrics}) != len(metrics):
            raise ValueError("metric names must be unique")
        return metrics


def _public_name(name: object) -> str:
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or name.startswith("_")
        or keyword.iskeyword(name)
    ):
        raise ValueError(f"expected a public Python identifier, got {name!r}")
    return name


def _public_path(path: str) -> str:
    """Require a fully qualified path made of public Python names."""
    if "." not in path:
        raise ValueError("expected a fully qualified public class path")
    for part in path.split("."):
        _public_name(part)
    return path


def _reported(value, field: str) -> None:
    """Keep paper records portable with native YAML scalars, lists and mappings."""
    if isinstance(value, dict):
        for key, item in value.items():
            _reported(item, f"{field}.{_public_name(key)}")
        return
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, str) and ("/" in item or chr(92) in item):
            raise ValueError(f"{field}: paths are not supported")
        if isinstance(item, str) and not item.strip():
            raise ValueError(f"{field}: expected nonblank text")
        if type(item) not in (str, bool, int, float) or (
            type(item) is float and not math.isfinite(item)
        ):
            raise ValueError(f"{field}: expected a finite scalar or a list of them")


class PatientSplitConfig(_Config):
    """Positive fractions in train, validation and test order.

    Examples:
        >>> split = PatientSplitConfig(strategy="patient", ratios=[0.8, 0.1, 0.1])
    """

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

_RESERVED = frozenset(
    {"dataset", "target", "dev", "device", "seed", "seeds", "split", "training"}
)
_LOCAL = (
    "root",
    "path",
    "dir",
    "password",
    "secret",
    "api_key",
    "token",
    "credentials",
)


def _portable(params: dict) -> dict:
    """Reject arguments that would shadow the runner or carry a local path."""
    for key, value in params.items():
        _public_name(key)
        if key in _RESERVED or key.lower().endswith(_LOCAL):
            raise ValueError(f"Reserved or local argument: {key}")
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str) and ("/" in item or chr(92) in item):
                raise ValueError(f"Paths are not supported in params: {key}")
    return params


class _Parameterized(_Config):
    params: dict[str, _Scalar | list[_Scalar]] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def check_params(cls, params):
        return _portable(params)


class _Component(_Parameterized):
    name: str

    @field_validator("name")
    @classmethod
    def check_name(cls, name: str) -> str:
        return _public_name(name)


class Optimizer(_Config):
    """Optimizer class and portable constructor parameters.

    Omit ``target`` to keep the inherited optimizer class. An override that
    uses a different target path starts a fresh parameter set.

    Examples:
        >>> Optimizer(target="torch.optim.SGD", params={"lr": 0.1}).params
        {'lr': 0.1}
        >>> Optimizer(params={"lr": 0.0005}).target is None
        True
    """

    target: str | None = None
    params: dict[str, _Scalar | list[_Scalar]] = Field(default_factory=dict)

    @field_validator("target")
    @classmethod
    def check_target(cls, target):
        # Pydantic skips this validator for an omitted (inherited) target.
        if target is None:
            raise ValueError("Omit target to inherit it; null is not a class")
        return _public_path(target)

    @field_validator("params")
    @classmethod
    def check_params(cls, params):
        # Trainer fixes weight decay for every parameter group, so an optimizer
        # default here would be ignored.
        if "weight_decay" in params:
            raise ValueError("Set weight decay with trainer.weight_decay")
        return _portable(params)


class RoleTrainer(_Config):
    """Trainer options that one role may override. Omitted fields are inherited.

    ``max_grad_norm: null`` disables clipping. Omitting it keeps the inherited
    norm.

    Examples:
        >>> RoleTrainer(max_grad_norm=None).model_dump(exclude_unset=True)
        {'max_grad_norm': None}
    """

    weight_decay: Annotated[FiniteFloat, Field(ge=0)] | None = None
    max_grad_norm: Annotated[FiniteFloat, Field(gt=0)] | None = None

    @field_validator("weight_decay")
    @classmethod
    def check_weight_decay(cls, value):
        if value is None:
            raise ValueError("Omit weight_decay to inherit it or use 0 to disable it")
        return value


class TrainingTrainer(RoleTrainer):
    """Trainer options shared by both roles, including checkpoint selection.

    Examples:
        >>> TrainingTrainer(monitor="roc_auc", monitor_criterion="max").monitor
        'roc_auc'
    """

    monitor: str | None = None
    monitor_criterion: Literal["min", "max"] | None = None

    @field_validator("monitor", "monitor_criterion")
    @classmethod
    def check_selection(cls, value):
        if value is None:
            raise ValueError("Omit the setting to inherit it instead of using null")
        return value


class TrainingOverride(_Config):
    """Settings applied to one role after the shared settings.

    Checkpoint selection and scoring keys stay shared and cannot appear here.

    Examples:
        >>> TrainingOverride(optimizer=Optimizer(params={"lr": 0.0005})).epochs is None
        True
    """

    epochs: Annotated[int, Field(gt=0)] | None = None
    batch_size: Annotated[int, Field(gt=0)] | None = None
    optimizer: Optimizer | None = None
    trainer: RoleTrainer | None = None

    @field_validator("epochs", "batch_size", "optimizer", "trainer")
    @classmethod
    def check_setting(cls, value):
        if value is None:
            raise ValueError("Omit the setting to inherit it instead of using null")
        return value


class Training(TrainingOverride):
    """Shared settings applied to both roles after the runner defaults.

    Examples:
        >>> Training(epochs=50).model_dump(exclude_unset=True)
        {'epochs': 50}
    """

    trainer: TrainingTrainer | None = None


class ControlsOverride(_Config):
    """Settings that one role applies after the shared settings.

    Training is the only section. Cohort, split, seeds, labels and scoring
    keys stay shared.

    Examples:
        >>> ControlsOverride(training=TrainingOverride(epochs=5)).training.epochs
        5
    """

    training: TrainingOverride | None = None


class Controls(_Config):
    """Dataset, task and patient assignments shared by both roles.

    Examples:
        >>> controls = Controls(dataset="PhysioNet2012Dataset", task="PhysioNet2012Mortality",
        ...                     split={"strategy": "patient", "ratios": [0.8, 0.1, 0.1]}, seeds=[42])
    """

    dataset: _Component
    task: _Component
    split: PatientSplitConfig
    seeds: list[Annotated[int, Field(ge=0, lt=2**32)]] = Field(min_length=1)
    training: Training | None = None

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
    """Public model path, portable constructor arguments and training overrides.

    Examples:
        >>> port = Port(model="pyhealth.models.RNN", params={"hidden_dim": 64})
    """

    model: str
    controls_override: ControlsOverride | None = None

    @field_validator("model")
    @classmethod
    def check_path(cls, path: str) -> str:
        return _public_path(path)


class Baseline(_Parameterized):
    """Simple comparison model with optional constructor arguments.

    Examples:
        >>> Baseline(model="gru").benchmark_config()["params"]
        {'rnn_type': 'GRU'}
    """

    model: Literal["logistic_regression", "gru"]
    controls_override: ControlsOverride | None = None

    @field_validator("params")
    @classmethod
    def check_baseline_params(cls, params):
        if "rnn_type" in params:
            raise ValueError("Baseline shortcuts do not accept an rnn_type override")
        return params

    def benchmark_config(self) -> dict:
        """Expand the shortcut into a ModelBenchmark model specification."""
        if self.model == "gru":
            return {
                "target": "pyhealth.models.RNN",
                "params": {**self.params, "rnn_type": "GRU"},
            }
        return {
            "target": "pyhealth.models.LogisticRegression",
            **({"params": self.params.copy()} if self.params else {}),
        }


class _ExperimentNote(_Config):
    """A decision about one part of the experiment, optionally tied to a field."""

    scope: Literal["paper", "controls", "reproduction", "baseline"]
    parameter: str | None = None
    reference: str | None = None

    @field_validator("parameter")
    @classmethod
    def check_parameter(cls, value):
        if value is not None:
            for part in value.split("."):
                _public_name(part)
        return value

    @property
    def location(self) -> str:
        return f"{self.scope}.{self.parameter}" if self.parameter else self.scope


class Assumption(_ExperimentNote):
    """A current choice made with incomplete or inconsistent source evidence.

    Examples:
        >>> note = Assumption(scope="controls", parameter="training.batch_size",
        ...                   availability="unreported", reason="Use the default.")
        >>> note.location
        'controls.training.batch_size'
    """

    availability: Literal["unreported", "code_unavailable", "ambiguous", "conflicting"]
    reason: str


class Deviation(_ExperimentNote):
    """A known difference between the current reproduction and its reference.

    Examples:
        >>> Deviation(scope="reproduction", reason="Encoder dropout disabled.").location
        'reproduction'
    """

    reason: str


class Change(_ExperimentNote):
    """A selected finding and the decision it informed, independent of run history.

    Examples:
        >>> change = Change(scope="paper", finding="Definitions differ.",
        ...                 decision="Withhold the gap.")
        >>> change.decision
        'Withhold the gap.'
    """

    finding: str
    decision: str


class Documentation(_Config):
    """A complete record of the three optional lists at the start of a run.

    Examples:
        >>> note = Deviation(scope="controls", reason="Different cohort")
        >>> notes = Documentation(assumptions=[], deviations=[note], changelog=[])
        >>> notes.deviation_summaries
        ['controls: Different cohort']
    """

    assumptions: list[Assumption]
    deviations: list[Deviation]
    changelog: list[Change]

    @property
    def deviation_summaries(self) -> list[str]:
        """Format each deviation for the CLI and aggregate report."""
        return [f"{note.location}: {note.reason}" for note in self.deviations]


def _check_location(note: Assumption | Deviation, section: type[_Config]) -> None:
    """Check current references against the schema even for inherited settings."""
    if note.parameter is None:
        return
    parts = note.parameter.split(".")
    for index, part in enumerate(parts):
        # Paper training fields are author-defined. Constructor options vary
        # by target and may be omitted when documenting an inherited default.
        if section is PaperTraining:
            return
        field = section.model_fields.get(part)
        if field is None:
            break
        if index == len(parts) - 1 or (part == "params" and index == len(parts) - 2):
            return
        annotation = field.annotation
        if type(None) in get_args(annotation):
            annotation = next(t for t in get_args(annotation) if t is not type(None))
        if not isinstance(annotation, type) or not issubclass(annotation, _Config):
            break
        section = annotation
    raise ValueError(f"Unknown experiment parameter: {note.location}")


ExperimentId = Annotated[
    str, Field(strict=True, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
]


class Experiment(_Config):
    """One cited outcome and the shared conditions for a paired comparison.

    Examples:
        >>> from pathlib import Path
        >>> path = Path("leaderboard/research/rq5/example.yaml")
        >>> experiment = Experiment.model_validate(yaml.safe_load(path.read_text()))
    """

    experiment_id: ExperimentId | None = None
    paper: Paper
    controls: Controls
    reproduction: Port
    baseline: Baseline
    assumptions: list[Assumption] = Field(default_factory=list)
    deviations: list[Deviation] = Field(default_factory=list)
    changelog: list[Change] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_documentation(self):
        # Historical entries may refer to fields that no longer exist.
        for note in (*self.assumptions, *self.deviations):
            _check_location(note, type(getattr(self, note.scope)))
        return self

    @property
    def documentation(self) -> Documentation:
        """Select only the author notes for inclusion in a report."""
        return Documentation.model_validate(self, from_attributes=True)

    @property
    def deviation_summaries(self) -> list[str]:
        """Format each deviation for the CLI and aggregate report."""
        return self.documentation.deviation_summaries

    @property
    def metric_names(self) -> list[str]:
        """The ordered scoring list shared by both roles."""
        return [metric.name for metric in self.paper.metrics]


def load_experiment(path: Path) -> Experiment:
    """Read and validate an experiment before resolving any targets.

    Args:
        path: UTF-8 YAML file with paper, controls, reproduction and baseline.

    Returns:
        A structurally validated experiment.

    Raises:
        ValueError: Duplicate fields or invalid configuration.
        yaml.YAMLError: Malformed YAML.

    Examples:
        >>> from pathlib import Path
        >>> path = Path("leaderboard/research/rq5/example.yaml")
        >>> load_experiment(path).metric_names
        ['roc_auc', 'pr_auc']
    """
    with path.open(encoding="utf-8") as stream:
        return Experiment.model_validate(yaml.load(stream, Loader=_Loader))
