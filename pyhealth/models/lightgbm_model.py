# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Scope: reusable LightGBM adapter; partial LOS predictor reproduction only.
"""LightGBM trees using PyHealth's shared gradient-boosted-tree interface."""

from __future__ import annotations

import importlib
import json
from collections.abc import Sequence
from numbers import Integral
from types import ModuleType
from typing import Any

import numpy as np

from ..datasets import SampleDataset
from .gradient_boosted_trees import GradientBoostedTreeModel


def _import_lightgbm() -> ModuleType:
    """Load the optional tree library on construction, not package import."""
    try:
        return importlib.import_module("lightgbm")
    except ImportError as exc:
        raise ImportError(
            "LightGBMModel needs the optional lightgbm package: "
            "pip install 'pyhealth[lightgbm]' (or pip install lightgbm)."
        ) from exc


class LightGBMModel(GradientBoostedTreeModel):
    """LightGBM with PyHealth datasets, Trainer evaluation and checkpoints.

    Use ``model.fit(train_data, val_data=None)``, not ``Trainer.train``.
    Inherits fixed-width feature construction, bag-of-codes support, forward
    outputs, patient-agnostic batching and TreeSHAP aggregation from
    :class:`GradientBoostedTreeModel`. The caller must split patients and fit
    dataset processors on training data only; this model does not split data.

    Supports regression (squared error), binary, multiclass and multilabel
    (one binary booster per label). Objectives and links are fixed from the
    output processor so that raw margins match PyHealth's loss interface.
    Prediction never clips regression values or probabilities.

    Args:
        dataset: Dataset with fitted processors defining features and one label.
        n_estimators: Maximum boosting rounds, default 100.
        num_leaves: Maximum leaves per tree, default 31.
        learning_rate: Shrinkage, default 0.1.
        n_jobs: CPU threads, default 1 (also avoids competing OpenMP runtimes
            on macOS when PyTorch and LightGBM are loaded together).
        random_state: LightGBM seed, default 0.
        categorical_feature: Zero-based column indices in the concatenated
            feature matrix. Supply training-derived integer codes; NaN and
            negative codes are missing. Unseen categories should be -1.
            Numeric NaNs are passed through without imputation.
        early_stopping_rounds: Optional positive patience; requires validation
            data. Predictions and checkpoints use the best iteration.
        eval_metric: Optional LightGBM metric name for validation.
        bag_of_codes: Encode code sequences as counts using the shared base.
        feature_names: Optional mapping of input fields to flattened names.
        scale_pos_weight: Binary/multilabel positive weights, including
            ``"balanced"`` estimated from training labels by the shared base.
        **lgb_params: Other native LightGBM parameters, e.g. ``min_data_in_leaf``.
            Objective, iteration, thread, metric, seed and categorical aliases
            are rejected: use the explicit arguments. CPU is used by default.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import LightGBMModel
        >>> ds = create_sample_dataset(
        ...     [{"x": [float(i)], "los": float(30 + i)} for i in range(40)],
        ...     {"x": "tensor"}, {"los": "regression"},
        ... )
        >>> model = LightGBMModel(ds, n_estimators=5, min_data_in_leaf=2).fit(ds)
        >>> model.is_fitted
        True
    """

    def __init__(
        self,
        dataset: SampleDataset,
        n_estimators: int = 100,
        num_leaves: int = 31,
        learning_rate: float = 0.1,
        n_jobs: int = 1,
        random_state: int = 0,
        categorical_feature: Sequence[int] = (),
        early_stopping_rounds: int | None = None,
        eval_metric: str | None = None,
        bag_of_codes: bool = False,
        feature_names: dict[str, Sequence[str]] | None = None,
        scale_pos_weight: float | Sequence[float] | str | None = None,
        **lgb_params: Any,
    ) -> None:
        super().__init__(dataset, bag_of_codes, feature_names, scale_pos_weight)
        lgb = _import_lightgbm()
        # Reject aliases too: a hidden num_iterations/objective alias can silently
        # override the declared comparison or break forward's probability shape.
        managed = (
            "objective",
            "num_iterations",
            "num_threads",
            "seed",
            "metric",
            "categorical_feature",
            "num_class",
            "scale_pos_weight",
            "early_stopping_round",
            "sigmoid",
            "num_leaves",
            "learning_rate",
        )
        reserved = set(lgb.basic._ConfigAliases.get(*managed)) | set(managed)
        conflict = reserved.intersection(lgb_params)
        if conflict:
            raise ValueError(
                f"Use explicit LightGBMModel arguments; reserved: {sorted(conflict)}"
            )
        for name, value, minimum in (
            ("n_estimators", n_estimators, 1),
            ("n_jobs", n_jobs, 1),
            ("num_leaves", num_leaves, 2),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if early_stopping_rounds is not None:
            if (
                isinstance(early_stopping_rounds, bool)
                or not isinstance(early_stopping_rounds, Integral)
                or early_stopping_rounds < 1
            ):
                raise ValueError("early_stopping_rounds must be a positive integer")
            aliases = lgb.basic._ConfigAliases.get("boosting")
            if any(str(lgb_params.get(k, "")).lower() == "dart" for k in aliases):
                raise ValueError("DART does not support early stopping")
        if lgb_params.get("linear_tree", False):
            raise ValueError("linear_tree is incompatible with the shared TreeSHAP API")
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.categorical_feature = list(categorical_feature)
        if any(
            not isinstance(i, int) or isinstance(i, bool) or i < 0
            for i in self.categorical_feature
        ):
            raise ValueError(
                "categorical_feature must contain nonnegative integer indices"
            )
        if len(set(self.categorical_feature)) != len(self.categorical_feature):
            raise ValueError("Duplicate categorical column indices")
        self.lgb_params = {
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "num_threads": n_jobs,
            "seed": random_state,
            "verbosity": -1,
            **lgb_params,
        }
        if eval_metric is not None:
            self.lgb_params["metric"] = eval_metric

    def _make_estimator(self, scale_pos_weight: float | None) -> dict[str, Any]:
        """Build native parameters for one output using the label mode."""
        params = dict(self.lgb_params)
        params["objective"] = {
            "regression": "regression",
            "binary": "binary",
            "multilabel": "binary",
            "multiclass": "multiclass",
        }[self.mode]
        if self.mode == "multiclass":
            params["num_class"] = self.label_processor.output_size()
        if scale_pos_weight is not None:
            params["scale_pos_weight"] = scale_pos_weight
        return {"params": params, "booster": None}

    def _fit_estimator(
        self,
        estimator: dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None,
    ) -> None:
        """Fit one booster on the supplied training matrix and optional validation."""
        lgb = _import_lightgbm()
        if self.early_stopping_rounds and eval_set is None:
            raise ValueError("early_stopping_rounds needs val_data in fit().")
        self._validate_categories(X)
        if eval_set is not None:
            self._validate_categories(eval_set[0])
        train = lgb.Dataset(X, label=y, categorical_feature=self.categorical_feature)
        valid = (
            None
            if eval_set is None
            else [lgb.Dataset(eval_set[0], label=eval_set[1], reference=train)]
        )
        callbacks = [lgb.log_evaluation(0)]
        if self.early_stopping_rounds:
            callbacks.append(
                lgb.early_stopping(
                    self.early_stopping_rounds, first_metric_only=True, verbose=False
                )
            )
        estimator["booster"] = lgb.train(
            estimator["params"],
            train,
            num_boost_round=self.n_estimators,
            valid_sets=valid,
            callbacks=callbacks,
        )

    def _validate_categories(self, X: np.ndarray) -> None:
        """Reject invalid category codes during fitting and prediction."""
        if any(i >= X.shape[1] for i in self.categorical_feature):
            raise ValueError("Categorical column index exceeds feature matrix width")
        for i in self.categorical_feature:
            col = X[:, i]
            known = col[np.isfinite(col)]
            if (
                np.isinf(col).any()
                or (known != np.floor(known)).any()
                or (np.abs(known) >= 2**24).any()
            ):
                raise ValueError(
                    "Categorical codes must be integers with abs(code) < 2**24"
                )

    def _predict_margin(self, estimator: dict[str, Any], X: np.ndarray) -> np.ndarray:
        """Return native predictions/contributions in the shared base layout."""
        self._validate_categories(X)
        return estimator["booster"].predict(
            X, raw_score=True, num_threads=self.lgb_params["num_threads"]
        )

    def _predict_value(self, estimator: dict[str, Any], X: np.ndarray) -> np.ndarray:
        """Return native predictions/contributions in the shared base layout."""
        self._validate_categories(X)
        value = estimator["booster"].predict(
            X, num_threads=self.lgb_params["num_threads"]
        )
        return np.column_stack((1 - value, value)) if self.mode == "binary" else value

    def _contributions(self, estimator: dict[str, Any], X: np.ndarray) -> np.ndarray:
        """Return native predictions/contributions in the shared base layout."""
        self._validate_categories(X)
        value = estimator["booster"].predict(
            X, pred_contrib=True, num_threads=self.lgb_params["num_threads"]
        )
        if self.mode == "multiclass":
            return value.reshape(
                len(X), self.label_processor.output_size(), X.shape[1] + 1
            )
        return value

    def _to_bytes(self, estimator: dict[str, Any]) -> bytes:
        """Serialize the best-iteration ensemble as UTF-8 native model text."""
        return estimator["booster"].model_to_string().encode("utf-8")

    def _from_bytes(self, raw: bytes) -> dict[str, Any]:
        """Restore the native booster without pickle or custom Python objects."""
        return {
            "params": {},
            "booster": _import_lightgbm().Booster(model_str=raw.decode("utf-8")),
        }

    def get_extra_state(self) -> dict[str, Any]:
        """Save trees and LightGBM column metadata in a weights-only checkpoint.

        >>> state = model.get_extra_state()  # doctest: +SKIP
        """
        state = super().get_extra_state()
        state["lightgbm_metadata"] = json.dumps(
            {
                "custom_names": self._custom_names,
                "categorical_feature": self.categorical_feature,
            }
        )
        return state

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Restore the fitted ensemble and column metadata.

        >>> model.set_extra_state(state)  # doctest: +SKIP
        """
        if "lightgbm_metadata" not in state:
            raise ValueError("Checkpoint is not a LightGBMModel checkpoint")
        super().set_extra_state(state)
        metadata = json.loads(state["lightgbm_metadata"])
        self._custom_names = metadata["custom_names"]
        self.categorical_feature = metadata["categorical_feature"]
