"""Automatic, guided improvement of PyHealth pipelines.

An :class:`AutoImprover` searches over model, argument and training choices,
guided by an LLM (:class:`LLMProposer`) or at random (:class:`RandomProposer`),
scoring every proposal on validation patients and keeping the test split for
one final comparison. Among the configs that beat the starting pipeline, it
selects the most interpretable one within noise of the best, and its report
(:meth:`AutoImprover.report`) explains the choice and how the search got there.
"""

from .config import (
    AnalysisConfig,
    BaselineConfig,
    BudgetConfig,
    CodeConfig,
    ConfirmConfig,
    EvaluationConfig,
    GuardrailConfig,
    OutputConfig,
    ParamConfig,
    ProposerConfig,
    RunConfig,
    SearchConfig,
    SpaceConfig,
)
from .evaluation.guardrails import EvaluationSpec, clearly_worse, metrics_menu
from .evaluation.records import ImproveResult, Trial
from .evaluation.report import Report, build_report, load_run, unverified_numbers
from .evaluation.selection import (
    paired_gain,
    select_simplest,
    select_trial,
    signal_check,
)
from .evaluation.training import (
    chance_fold_scores,
    check_models,
    fit_predict,
    fold_parts,
    out_of_fold,
    patient_folds,
    predict,
    run_config,
    run_config_cv,
    score,
    score_predictions,
    train_pipeline,
)
from .improver import DEFAULT_METRIC, AutoImprover
from .search.analysis import AnalysisSpec, sample_columns
from .search.features import EngineeredDataset, FeatureSpace, FeatureSpec
from .search.literature import (
    Document,
    Evidence,
    EvidenceProposer,
    KnowledgeBase,
    add_literature,
    evidence_lines,
    literature_section,
    parse_effect,
    pubmed_query,
)
from .search.prompts import CODE_CONTRACT, STRATEGIES, task_context
from .search.proposers import (
    LLMProposer,
    Proposer,
    ProposerExhausted,
    QueueProposer,
    RandomProposer,
)
from .search.space import (
    CODE_MODEL,
    DEFAULT_MODELS,
    LADDER,
    TRAIN_PARAMS,
    ModelSpec,
    Param,
    PipelineConfig,
    SearchSpace,
    config_diff,
    with_xgboost,
)
from .search.turns import PLAN_KINDS
from .utils.data import describe_error
from .utils.llm import LLM, ClaudeLLM, GeminiLLM, OpenAILLM
from .utils.sandbox import SandboxError, run_sandboxed, static_check

__all__ = [
    "CODE_CONTRACT",
    "CODE_MODEL",
    "DEFAULT_METRIC",
    "DEFAULT_MODELS",
    "LADDER",
    "LLM",
    "PLAN_KINDS",
    "STRATEGIES",
    "TRAIN_PARAMS",
    "AnalysisConfig",
    "AnalysisSpec",
    "AutoImprover",
    "BaselineConfig",
    "BudgetConfig",
    "ClaudeLLM",
    "CodeConfig",
    "ConfirmConfig",
    "Document",
    "EngineeredDataset",
    "EvaluationConfig",
    "EvaluationSpec",
    "Evidence",
    "EvidenceProposer",
    "FeatureSpace",
    "FeatureSpec",
    "GeminiLLM",
    "GuardrailConfig",
    "ImproveResult",
    "KnowledgeBase",
    "LLMProposer",
    "ModelSpec",
    "OpenAILLM",
    "OutputConfig",
    "Param",
    "ParamConfig",
    "PipelineConfig",
    "Proposer",
    "ProposerConfig",
    "ProposerExhausted",
    "QueueProposer",
    "RandomProposer",
    "Report",
    "RunConfig",
    "SandboxError",
    "SearchConfig",
    "SearchSpace",
    "SpaceConfig",
    "Trial",
    "add_literature",
    "build_report",
    "chance_fold_scores",
    "check_models",
    "clearly_worse",
    "config_diff",
    "describe_error",
    "evidence_lines",
    "fit_predict",
    "fold_parts",
    "literature_section",
    "load_run",
    "metrics_menu",
    "out_of_fold",
    "paired_gain",
    "parse_effect",
    "patient_folds",
    "predict",
    "pubmed_query",
    "run_config",
    "run_config_cv",
    "run_sandboxed",
    "sample_columns",
    "score",
    "score_predictions",
    "select_simplest",
    "select_trial",
    "signal_check",
    "static_check",
    "task_context",
    "train_pipeline",
    "unverified_numbers",
    "with_xgboost",
]
