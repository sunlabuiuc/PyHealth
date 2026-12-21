"""A run's settings, as one typed object that reads from and writes to YAML.

:class:`RunConfig` groups every setting of an
:class:`~pyhealth.autoimprove.AutoImprover` run into sections (``search``, ``budget``, ``evaluation``, ...). It is written
in YAML, or built in Python, and every key is checked: a misspelled key or a
value of the wrong type is an error, not a silently ignored setting::

    search:
      metric: pr_auc
      proposals_per_round: 3
      instructions: Prefer models a clinician can read.
    budget: {rounds: 5, patience: 2}
    baseline: {model: RNN, model_params: {hidden_dim: 128}, train_params: {epochs: 5}}
    proposer: {type: llm, backend: claude}
    evaluation: {cv_folds: 5}
    output: {run_dir: runs/mortality}

Objects that YAML cannot describe (the datasets, a custom proposer, a
:class:`~pyhealth.autoimprove.SearchSpace` or
:class:`~pyhealth.autoimprove.FeatureSpace`, the task) are passed to the
improver in Python and take precedence over the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .search.space import (
    DEFAULT_MODELS,
    TRAIN_PARAMS,
    XGBOOST,
    Param,
    PipelineConfig,
    SearchSpace,
)


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchConfig(_Section):
    """What the search optimizes and how each round is made.

    Attributes:
        metric: The metric selection is based on. Defaults by task type
            (``pr_auc`` for binary, ``f1_macro`` for multiclass, ...).
        report_metrics: Other metrics recorded for every trial.
        plan: Kinds of round, repeated in order: ``model`` (a config from the
            search space), ``features`` (engineered inputs) and ``code`` (a
            model the proposer writes). Evaluations and analyses are not
            rounds: see the ``guardrails`` and ``analysis`` sections. Defaults to ``[model]``, or two
            feature rounds then a model round when a FeatureSpace is given.
        proposals_per_round: How many agents propose in each round.
        mode: ``batched``: all of a round's proposals are made from the
            results before the round, then scored. ``sequential``: each agent
            proposes after the previous one's trial is scored.
        workers: Trials scored at once in batched mode; above 1 they run in
            separate processes.
        instructions: A plain-text strategy from you, added to every prompt.
        strategies: The strategies agents rotate through after the first
            round (where all explore): some of ``explore``, ``refine``,
            ``crossover``, ``contrastive``. Defaults to all four.
        seed: Seed for folds, training and sampling.
        device: Torch device; defaults to CUDA when available.

    Examples:
        >>> SearchConfig(proposals_per_round=4, workers=2).mode
        'batched'
    """

    metric: str | None = None
    report_metrics: list[str] = Field(default_factory=list)
    plan: list[str] | None = None
    proposals_per_round: int = Field(3, ge=1)
    mode: Literal["batched", "sequential"] = "batched"
    workers: int = Field(1, ge=1)
    instructions: str = ""
    strategies: list[str] | None = None
    seed: int = 0
    device: str | None = None

    @field_validator("plan")
    @classmethod
    def _known_plan(cls, plan):
        if plan is None:
            return plan
        tools = [k for k in plan if k in ("evaluation", "analysis")]
        if tools:
            raise ValueError(
                f"{tools} are not kinds of round: enable them with "
                "guardrails.enabled / analysis.enabled instead"
            )
        allowed = ("model", "features", "code")
        unknown = [k for k in plan if k not in allowed]
        if unknown or not plan:
            raise ValueError(
                f"search.plan needs kinds from {list(allowed)}; got {list(plan)}"
            )
        return plan

    @field_validator("strategies")
    @classmethod
    def _known_strategies(cls, names):
        from .search.prompts import STRATEGIES

        unknown = [n for n in names or [] if n not in STRATEGIES]
        if unknown or names == []:
            raise ValueError(
                f"strategies must be some of {list(STRATEGIES)}; got {names}"
            )
        return names


class BudgetConfig(_Section):
    """When the search stops: whichever limit is reached first.

    Attributes:
        rounds: Most rounds to run; 0 scores only the baseline.
        patience: Rounds without a better selection before stopping.
        max_trials: Most trials to score, baseline included.
        time_budget: Most seconds to search.
        early_stop: Stop a trial's folds after 2 folds when every fold so far
            is behind the baseline by more than this raw score margin.

    Examples:
        >>> BudgetConfig(rounds=8, time_budget=3600).patience
        2
    """

    rounds: int = Field(5, ge=0)
    patience: int = Field(2, ge=1)
    max_trials: int | None = Field(None, ge=1)
    time_budget: float | None = Field(None, gt=0)
    early_stop: float | None = None


class BaselineConfig(_Section):
    """The starting pipeline every trial is compared with.

    Examples:
        >>> BaselineConfig(model="RNN", train_params={"epochs": 5}).to_pipeline().model
        'RNN'
    """

    model: str
    model_params: dict[str, Any] = Field(default_factory=dict)
    train_params: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    code: str = ""

    def to_pipeline(self) -> PipelineConfig:
        return PipelineConfig(self.model, dict(self.model_params),
                              dict(self.train_params), rationale=self.rationale,
                              code=self.code)


class ParamConfig(_Section):
    """One searchable setting: see :class:`~pyhealth.autoimprove.Param`.

    Examples:
        >>> ParamConfig(kind="float", low=1e-4, high=1e-2, log=True).to_param().log
        True
    """

    kind: Literal["int", "float", "choice"]
    low: float | None = None
    high: float | None = None
    choices: list[Any] | None = None
    log: bool = False
    default: Any = None
    meaning: str = ""

    @model_validator(mode="after")
    def _check_bounds(self) -> ParamConfig:
        if self.kind in ("int", "float"):
            if self.low is None or self.high is None:
                raise ValueError(f"{self.kind} param requires both low and high")
            if self.low > self.high:
                raise ValueError(f"low ({self.low}) must be <= high ({self.high})")
            if self.log and self.low <= 0:
                raise ValueError("log-scaled param requires low > 0")
        elif not self.choices:
            raise ValueError("choice param requires a non-empty choices list")
        return self

    def to_param(self) -> Param:
        return Param(
            self.kind, self.low, self.high, choices=tuple(self.choices or ()),
            log=self.log, default=self.default, meaning=self.meaning,
        )


class SpaceConfig(_Section):
    """Which models, and which training settings, the search may use.

    Attributes:
        models: Model names from the default space (plus ``XGBoost``).
            Defaults to all default models.
        train_params: Training settings to add or override, by name.

    Examples:
        >>> sorted(SpaceConfig(models=["MLP", "XGBoost"]).build().models)
        ['MLP', 'XGBoost']
    """

    models: list[str] | None = None
    train_params: dict[str, ParamConfig] = Field(default_factory=dict)

    @field_validator("models")
    @classmethod
    def _known(cls, models):
        if models is None:
            return models
        if not models:
            raise ValueError("space.models must not be empty")
        known = {**DEFAULT_MODELS, "XGBoost": XGBOOST}
        unknown = [m for m in models if m not in known]
        if unknown:
            raise ValueError(f"unknown models {unknown}; known: {sorted(known)}")
        return models

    def build(self) -> SearchSpace:
        known = {**DEFAULT_MODELS, "XGBoost": XGBOOST}
        models = None if self.models is None else {m: known[m] for m in self.models}
        changed = {k: v.to_param() for k, v in self.train_params.items()}
        train = {**TRAIN_PARAMS, **changed}
        return SearchSpace(models=models, train_params=train)


class ProposerConfig(_Section):
    """Who proposes: random search, or an LLM.

    Attributes:
        type: ``random`` or ``llm``.
        backend: For ``llm``: ``claude``, ``openai`` or ``gemini``.
        model: The LLM's model id; defaults to the backend's default.
        seed: For ``random``.
        options: Other keyword arguments for the LLM client (``effort``,
            ``max_tokens``, ``base_url``...).

    Examples:
        >>> type(ProposerConfig(type="random", seed=1).build()).__name__
        'RandomProposer'
        >>> ProposerConfig(type="llm", backend="claude").build()  # doctest: +SKIP
    """

    type: Literal["random", "llm"] = "random"
    backend: Literal["claude", "openai", "gemini"] | None = None
    model: str | None = None
    seed: int = 0
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_backend(self) -> ProposerConfig:
        if self.type == "random":
            if self.backend is not None or self.model is not None or self.options:
                raise ValueError(
                    "proposer.backend, model and options require type='llm'"
                )
        elif self.backend is None:
            self.backend = "claude"
        return self

    def build(self):
        from .search.proposers import LLMProposer, RandomProposer

        if self.type == "random":
            return RandomProposer(seed=self.seed)
        from .utils.llm import ClaudeLLM, GeminiLLM, OpenAILLM

        clients = {"claude": ClaudeLLM, "openai": OpenAILLM, "gemini": GeminiLLM}
        client = clients[self.backend or "claude"]
        kwargs = dict(self.options)
        if self.model:
            kwargs["model"] = self.model
        return LLMProposer(client(**kwargs))


class EvaluationConfig(_Section):
    """How trials are scored and the deployed one is chosen.

    Attributes:
        cv_folds: Patient-grouped folds of the training split; without them
            each trial is scored once on the validation split.
        promote_se: A trial is a candidate when it beats the baseline by this
            many paired standard errors.
        one_se: Among candidates, select the simplest within one SE of the best.
        check: Remove models that cannot read the inputs before searching.
        suspicion_auc: An engineered feature that alone separates the labels
            this well is flagged as possible leakage.
        min_events_per_fold: With ``cv_folds`` on a binary task, warn and
            raise a ``few_events`` flag when a fold has fewer positive
            samples than this. With so few events one lucky fold can carry a
            trial's whole gain, so the search's gains are unconfirmed.

    Examples:
        >>> EvaluationConfig(cv_folds=5).promote_se
        1.0
    """

    cv_folds: int | None = Field(None, ge=2)
    promote_se: float | None = Field(1.0, ge=0)
    one_se: bool = True
    check: bool = True
    suspicion_auc: float = Field(0.95, ge=0.5, le=1.0)
    min_events_per_fold: int = Field(10, ge=1)


class ConfirmConfig(_Section):
    """Re-scoring the leaders on new folds and seeds after the search.

    Examples:
        >>> ConfirmConfig(enabled=True).seeds
        3
    """

    enabled: bool = False
    top: int = Field(3, ge=1)
    seeds: int = Field(3, ge=1)
    se: float = Field(2.0, ge=0)
    prune: bool = True


class CodeConfig(_Section):
    """Code rounds: models the proposer writes.

    Attributes:
        timeout: Seconds a generated-code trial may take.
        require_network_isolation: If ``True``, fail closed when Linux kernel
            network namespaces are unavailable instead of falling back to
            Python-level network blocking.

    Examples:
        >>> CodeConfig(timeout=900).timeout
        900.0
    """

    timeout: float = Field(1800.0, gt=0)
    require_network_isolation: bool = False


class GuardrailConfig(_Section):
    """Evaluations the proposer writes, adopted as guardrails.

    Attributes:
        enabled: After rounds, the proposer writes new ways to score
            predictions; one that passes the checks becomes a guardrail, which
            removes candidates clearly worse than the baseline on it. Needs
            ``evaluation.cv_folds``.
        every: Propose evaluations after every this many rounds.
        turns: Evaluations proposed each time.
        max: Most guardrails active at once; more are kept for the report.
        se: Standard errors by which a trial must be worse than the baseline
            on a guardrail to be removed.
        timeout: Seconds one evaluation may take.

    Examples:
        >>> GuardrailConfig(enabled=True, every=2).turns
        1
    """

    enabled: bool = False
    every: int = Field(1, ge=1)
    turns: int = Field(1, ge=1)
    max: int = Field(3, ge=1)
    se: float = Field(1.0, ge=0)
    timeout: float = Field(300.0, gt=0)


class AnalysisConfig(_Section):
    """Analyses of the training data the proposer writes.

    Attributes:
        enabled: Before rounds, the proposer asks a question of the training
            data in code; only aggregate tables (groups under 11 patients
            withheld) come back, and its findings go into later prompts.
        every: Run analyses before every this many rounds, starting with the
            first.
        turns: Analyses each time.
        max_findings: Most findings kept for prompts.

    Examples:
        >>> AnalysisConfig(enabled=True).max_findings
        12
    """

    enabled: bool = False
    every: int = Field(1, ge=1)
    turns: int = Field(1, ge=1)
    max_findings: int = Field(12, ge=1)


class OutputConfig(_Section):
    """Where a run is kept.

    Attributes:
        run_dir: The run's directory; a run there is resumed.
        lessons_path: A file of lessons shared across runs.

    Examples:
        >>> OutputConfig(run_dir="runs/mortality").lessons_path is None
        True
    """

    run_dir: str | None = None
    lessons_path: str | None = None

    @field_validator("run_dir", "lessons_path", mode="before")
    @classmethod
    def _coerce_path(cls, value):
        return str(value) if isinstance(value, Path) else value


class RunConfig(_Section):
    """Every setting of an AutoImprover run.

    Examples:
        >>> config = RunConfig(budget={"rounds": 3}, evaluation={"cv_folds": 5})
        >>> config.budget.rounds, config.search.proposals_per_round
        (3, 3)
        >>> RunConfig.from_yaml_text(config.to_yaml()) == config
        True
    """

    search: SearchConfig = Field(default_factory=SearchConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    baseline: BaselineConfig | None = None
    space: SpaceConfig | None = None
    proposer: ProposerConfig = Field(default_factory=ProposerConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    confirm: ConfirmConfig = Field(default_factory=ConfirmConfig)
    code: CodeConfig = Field(default_factory=CodeConfig)
    guardrails: GuardrailConfig = Field(default_factory=GuardrailConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @field_validator("baseline", mode="before")
    @classmethod
    def _baseline(cls, value):
        if isinstance(value, PipelineConfig):
            return {"model": value.model, "model_params": dict(value.model_params),
                    "train_params": dict(value.train_params),
                    "rationale": value.rationale, "code": value.code}
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        """Reads a config from a YAML file."""
        return cls.from_yaml_text(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_yaml_text(cls, text: str) -> RunConfig:
        return cls.model_validate(yaml.safe_load(text) or {})

    def to_yaml(self) -> str:
        """The config as YAML, leaving out settings at their defaults."""
        return yaml.safe_dump(self.model_dump(exclude_defaults=True), sort_keys=False)

    def with_overrides(self, **sections: Any) -> RunConfig:
        """A copy with some settings changed, checked like the original.

        Each keyword is a section; a dict is merged into that section, any
        other value replaces it.

        Examples:
            >>> RunConfig().with_overrides(budget={"rounds": 2}).budget.rounds
            2
        """
        data = self.model_dump()
        for name, value in sections.items():
            if isinstance(value, dict) and isinstance(data.get(name), dict):
                data[name] = {**data[name], **value}
            else:
                data[name] = value
        return RunConfig.model_validate(data)

    @classmethod
    def load(cls, config: RunConfig | str | Path | dict | None) -> RunConfig:
        """A RunConfig from itself, a YAML path, a dict, or ``None`` (defaults)."""
        if config is None:
            return cls()
        if isinstance(config, RunConfig):
            return config
        if isinstance(config, dict):
            return cls.model_validate(config)
        return cls.from_yaml(config)
