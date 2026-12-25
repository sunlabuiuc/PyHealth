"""Interpretability metrics for evaluating feature attribution methods."""

from .base import RemovalBasedMetric
from .comprehensiveness import ComprehensivenessMetric
from .evaluator import Evaluator, evaluate_attribution
from .feature_recovery import (
    DEFAULT_RECOVERY_KS,
    FeatureRecoveryMetric,
    clean_eval_model,
    evaluate_feature_recovery,
    f1_at_k,
    precision_at_k,
    recall_at_k,
)
from .sufficiency import SufficiencyMetric
from .utils import (
    SampleClass,
    SampleFilterFn,
    get_model_predictions,
    threshold_sample_filter,
)

__all__ = [
    "ComprehensivenessMetric",
    "SufficiencyMetric",
    "RemovalBasedMetric",
    "Evaluator",
    "evaluate_attribution",
    "DEFAULT_RECOVERY_KS",
    "FeatureRecoveryMetric",
    "clean_eval_model",
    "evaluate_feature_recovery",
    "f1_at_k",
    "precision_at_k",
    "recall_at_k",
    # Sample classification
    "SampleClass",
    "SampleFilterFn",
    "threshold_sample_filter",
    # Utility functions
    "get_model_predictions",
]
