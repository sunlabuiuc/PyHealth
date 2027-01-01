"""Named exploratory changes to a single reproduction experiment."""

from pathlib import Path

import yaml
from pydantic import Field, field_validator

from .config import (
    ControlsOverride,
    Experiment,
    ExperimentId,
    Training,
    _Config,
    _Loader,
    _Parameterized,
)
from .training import _role_training, _shared_training


class _Shared(_Config):
    training: Training


class _Role(_Parameterized):
    controls_override: ControlsOverride | None = None


def _overlay(base: dict, changes: dict, optimizer_target: str) -> None:
    """Merge explicit fields only. Lists and explicit nulls replace prior values."""
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            if (
                key == "optimizer"
                and value.get("target", optimizer_target) != optimizer_target
            ):
                base[key] = value
            else:
                _overlay(base[key], value, optimizer_target)
        else:
            base[key] = value


class Variant(_Config):
    """One named trial. A name alone requests an unchanged reference fit.

    Examples:
        >>> from pyhealth.reproductions import load_experiment
        >>> base = load_experiment(Path("leaderboard/research/rq5/example.yaml"))
        >>> trial = Variant(name="short", controls={"training": {"epochs": 1}})
        >>> trial.apply(base).controls.training.epochs
        1
    """

    name: ExperimentId
    description: str | None = None
    controls: _Shared | None = None
    reproduction: _Role | None = None
    baseline: _Role | None = None

    @field_validator("controls", "reproduction", "baseline")
    @classmethod
    def check_section(cls, value):
        if value is None:
            raise ValueError("Omit unchanged variant sections instead of using null")
        return value

    def apply(self, experiment: Experiment) -> Experiment:
        """Build an independent experiment while retaining unset training fields."""
        return self._apply(experiment, defaults=None)

    def _apply(self, experiment: Experiment, defaults: dict | None) -> Experiment:
        """Use the fit-time optimizer targets when interpreting replay overrides."""
        data = experiment.model_dump(exclude_unset=True)
        changes = self.model_dump(exclude_unset=True, exclude={"name", "description"})
        plans = {
            "controls": _shared_training(experiment, defaults),
            **_role_training(experiment, defaults),
        }
        for section, settings in changes.items():
            _overlay(data[section], settings, plans[section]["optimizer"]["target"])
        return Experiment.model_validate(data)


class _Variants(_Config):
    variants: list[Variant] = Field(min_length=1)

    @field_validator("variants")
    @classmethod
    def unique_names(cls, variants):
        if len({v.name for v in variants}) != len(variants):
            raise ValueError("Variant names must be unique")
        return variants


def load_variants(path: Path) -> list[Variant]:
    """Read a nonempty list of named trials in declaration order.

    Examples:
        >>> trials = load_variants(Path("leaderboard/research/rq5/variants.yaml"))
        >>> trials[0].name
        'reference'
    """
    with path.open(encoding="utf-8") as stream:
        return _Variants.model_validate(yaml.load(stream, Loader=_Loader)).variants
