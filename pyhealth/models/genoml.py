"""GenoML Multimodal Parkinson's Disease Classifier.

Paper:
    Mary B. Makarious, Hampton L. Leonard, Dan Vitale, Hirotaka Iwaki,
    Lana Sargent, Anant Dadu, Ivo Violich, Elizabeth Hutchins, David Saffo,
    Sara Bandres-Ciga, Jonggeol Jeffrey Kim, Yeajin Song, Melina Maleknia,
    Matt Bookman, Wael Nojpour, George D. Mellick, Juan A. Botia,
    John F. Carter, Eimear Repetto, ... Mike A. Nalls, and Faraz Faghri.
    "Multi-modality machine learning predicting Parkinson's disease."
    npj Parkinson's Disease, 8, 35 (2022).
    https://doi.org/10.1038/s41531-022-00288-w

Official code:
    https://github.com/GenoML/GenoML_multimodal_PD
    https://github.com/GenoML/genoml2

This module implements the GenoML discrete supervised multimodal workflow
used by Makarious et al. (2022) to predict Parkinson's disease from
clinico-demographic, genetic (polygenic risk score + GWAS SNPs), and
whole-blood transcriptomic features inside PyHealth 2.0:

1. **Leakage-free GenoML munging** (:class:`GenoMLPreprocessor`), fitted
   strictly on the training split:
   - Column mean or median imputation (handling both entry-level ``NaN``
     values and completely missing modalities at inference time).
   - Zero-variance feature removal and GenoML selective Z-scaling (leaving
     ``[0, 1]`` binary/proportion indicators and raw genotype dosages
     unscaled unless covariate-residualized).
   - Optional OLS confounder residualization against ancestry/WGS principal
     components with optional residual Z-normalization
     (``genoml2/preprocessing/adjuster.py``).
   - Optional ExtraTrees embedded feature selection
     (``genoml2/preprocessing/featureselection.py``, default 500 trees).
   - Optional iterative chunked Variance Inflation Factor (VIF)
     multicollinearity pruning (``genoml2/preprocessing/vif.py``).
2. **Automated algorithm competition** (:class:`GenoMLClassifier`) across
   the 12 GenoML discrete supervised classifiers (``LogisticRegression``,
   ``RandomForestClassifier``, ``AdaBoostClassifier``,
   ``GradientBoostingClassifier``, ``SGDClassifier``, ``SVC``,
   ``MLPClassifier``, ``KNeighborsClassifier``,
   ``LinearDiscriminantAnalysis``, ``QuadraticDiscriminantAnalysis``,
   ``BaggingClassifier``, and optional ``XGBClassifier`` when ``xgboost``
   is installed), filtered by GenoML's overfitting/degeneracy guard and
   ranked by validation ROC-AUC or balanced accuracy.
3. **Optional hyperparameter tuning** via ``RandomizedSearchCV`` over
   GenoML's parameter search distributions, adopting the tuned estimator
   only when its cross-validation score improves upon the untuned baseline.
4. **Optional post-hoc probability threshold optimization** via Youden's J
   statistic on validation predictions (Table 5 of Makarious et al., 2022).
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from scipy import stats
from sklearn import (
    discriminant_analysis,
    ensemble,
    feature_selection,
    linear_model,
    metrics,
    model_selection,
    neighbors,
    neural_network,
    svm,
)
from sklearn.base import clone
from torch.utils.data import DataLoader, RandomSampler

from ..datasets import SampleDataset, get_dataloader
from .base_model import BaseModel

logger = logging.getLogger(__name__)

_EPS = 1e-6


def _optional_xgb_classifier(random_state: int) -> Any | None:
    """Returns an ``XGBClassifier`` if optional ``xgboost`` is installed."""
    try:
        xgb = importlib.import_module("xgboost")
    except ImportError:
        return None
    return xgb.XGBClassifier(random_state=random_state, eval_metric="logloss")


def get_genoml_candidate_algorithms(
    algorithms: Sequence[str] | None = None,
    random_state: int = 3,
    include_xgboost: bool = True,
) -> dict[str, Any]:
    """Builds the GenoML discrete supervised candidate classifier pool.

    Matches ``CANDIDATE_ALGORITHMS["discrete_supervised"]`` in
    ``genoml2/genoml/models.py`` (``random_state=3`` by default). ``XGBClassifier``
    is included automatically when the optional ``xgboost`` package is
    available and ``include_xgboost=True``.

    Args:
        algorithms: Optional subset of algorithm class names to retain (e.g.
            ``["AdaBoostClassifier", "LogisticRegression"]``). If None, uses
            all available GenoML candidates.
        random_state: Seed passed to stochastic estimators. Defaults to 3
            (matching ``genoml2``).
        include_xgboost: Whether to include ``XGBClassifier`` if installed.
            Defaults to True.

    Returns:
        Dictionary mapping estimator class name to unfitted estimator.

    Raises:
        ValueError: If ``algorithms`` contains an unknown name or requests
            ``XGBClassifier`` when ``xgboost`` is not installed.

    Examples:
        >>> from pyhealth.models.genoml import get_genoml_candidate_algorithms
        >>> pool = get_genoml_candidate_algorithms(
        ...     algorithms=["AdaBoostClassifier", "LogisticRegression"]
        ... )
        >>> sorted(pool.keys())
        ['AdaBoostClassifier', 'LogisticRegression']
    """
    candidates: dict[str, Any] = {
        "LinearDiscriminantAnalysis": (
            discriminant_analysis.LinearDiscriminantAnalysis()
        ),
        "QuadraticDiscriminantAnalysis": (
            discriminant_analysis.QuadraticDiscriminantAnalysis()
        ),
        "AdaBoostClassifier": ensemble.AdaBoostClassifier(
            random_state=random_state
        ),
        "BaggingClassifier": ensemble.BaggingClassifier(
            random_state=random_state
        ),
        "GradientBoostingClassifier": ensemble.GradientBoostingClassifier(
            random_state=random_state
        ),
        "RandomForestClassifier": ensemble.RandomForestClassifier(
            n_estimators=100, random_state=random_state
        ),
        "LogisticRegression": linear_model.LogisticRegression(
            solver="lbfgs", max_iter=1000, random_state=random_state
        ),
        "SGDClassifier": linear_model.SGDClassifier(
            loss="modified_huber", random_state=random_state
        ),
        "KNeighborsClassifier": neighbors.KNeighborsClassifier(),
        "MLPClassifier": neural_network.MLPClassifier(
            max_iter=500, random_state=random_state
        ),
        "SVC": svm.SVC(
            probability=True, gamma="scale", random_state=random_state
        ),
    }

    if include_xgboost:
        xgb_clf = _optional_xgb_classifier(random_state=random_state)
        if xgb_clf is not None:
            candidates["XGBClassifier"] = xgb_clf

    if algorithms is None:
        return candidates

    selected: dict[str, Any] = {}
    for name in algorithms:
        if name == "XGBClassifier" and name not in candidates:
            xgb_clf = _optional_xgb_classifier(random_state=random_state)
            if xgb_clf is None:
                raise ValueError(
                    "XGBClassifier requested, but optional package 'xgboost' "
                    "is not installed. Install with: pip install 'pyhealth[xgboost]'."
                )
            selected[name] = xgb_clf
        elif name in candidates:
            selected[name] = candidates[name]
        else:
            raise ValueError(
                f"Unknown GenoML algorithm {name!r}. Available: "
                f"{sorted(candidates.keys())}"
            )
    return selected


def _tuning_param_distributions(algorithm_name: str) -> dict[str, Any]:
    """Hyperparameter search spaces from ``genoml2/genoml/utils.py``."""
    spaces: dict[str, dict[str, Any]] = {
        "LogisticRegression": {
            "C": stats.loguniform(1e-2, 10.0),
        },
        "SGDClassifier": {
            "alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3],
            "loss": ["log_loss", "modified_huber"],
        },
        "RandomForestClassifier": {
            "n_estimators": stats.randint(10, 1000),
        },
        "AdaBoostClassifier": {
            "n_estimators": stats.randint(10, 1000),
        },
        "GradientBoostingClassifier": {
            "n_estimators": stats.randint(10, 1000),
        },
        "BaggingClassifier": {
            "n_estimators": stats.randint(10, 1000),
        },
        "SVC": {
            "kernel": ["linear", "poly", "rbf", "sigmoid"],
            "C": stats.randint(1, 10),
        },
        "MLPClassifier": {
            "alpha": stats.uniform(0.0, 1.0),
            "learning_rate": ["constant", "invscaling", "adaptive"],
            "max_iter": [1000],
        },
        "XGBClassifier": {
            "max_depth": stats.randint(1, 20),
            "learning_rate": stats.uniform(0.01, 0.99),
            "n_estimators": stats.randint(10, 200),
            "gamma": stats.uniform(0.0, 1.0),
        },
        "KNeighborsClassifier": {
            "leaf_size": stats.randint(1, 100),
            "n_neighbors": stats.randint(1, 10),
        },
        "LinearDiscriminantAnalysis": {
            "tol": stats.uniform(1e-5, 0.5),
        },
        "QuadraticDiscriminantAnalysis": {
            "reg_param": stats.uniform(0.0, 1.0),
        },
    }
    return spaces.get(algorithm_name, {})


def _compute_vif_for_chunk(X_chunk: np.ndarray) -> np.ndarray:
    """Computes variance inflation factors for columns of ``X_chunk``."""
    n_samples, n_cols = X_chunk.shape
    if n_cols <= 1:
        return np.ones(n_cols, dtype=np.float64)
    # Standardize chunk columns; constant columns get VIF = inf.
    Xc = X_chunk.astype(np.float64, copy=False)
    mean = Xc.mean(axis=0, keepdims=True)
    centered = Xc - mean
    std = centered.std(axis=0)
    vifs = np.empty(n_cols, dtype=np.float64)
    for j in range(n_cols):
        if std[j] <= 1e-12:
            vifs[j] = np.inf
            continue
        other_idx = [k for k in range(n_cols) if k != j]
        A = np.column_stack([np.ones(n_samples), Xc[:, other_idx]])
        y_col = Xc[:, j]
        coef, *_ = np.linalg.lstsq(A, y_col, rcond=None)
        pred = A @ coef
        ss_res = float(np.sum((y_col - pred) ** 2))
        ss_tot = float(np.sum((y_col - y_col.mean()) ** 2))
        if ss_tot <= 1e-12:
            vifs[j] = np.inf
        else:
            r2 = 1.0 - ss_res / ss_tot
            if r2 >= 1.0 - 1e-12:
                vifs[j] = np.inf
            else:
                vifs[j] = 1.0 / (1.0 - r2)
    return vifs


class GenoMLPreprocessor:
    """Training-split-only preprocessing pipeline matching GenoML munging.

    Implements the five preprocessing stages of ``genoml2/preprocessing``
    (Makarious et al., 2022) while fitting all parameters strictly on the
    training matrix to prevent data leakage:

    1. **Imputation**: replaces ``NaN`` and ``±inf`` with training column
       means (default in Makarious et al., 2022) or medians.
    2. **Zero-variance removal & selective Z-scaling**: drops constant
       training columns and Z-scales continuous features while keeping
       ``[0, 1]`` binary/proportion indicators and designated unscaled
       genotype columns in their original units.
    3. **Confounder OLS residualization** (optional): regresses target
       columns on training confounders (e.g. ancestry/WGS PCs) via OLS and
       replaces them with (optionally Z-normalized) residuals.
    4. **ExtraTrees feature selection** (optional): ranks features with
       ``ExtraTreesClassifier`` and keeps those above threshold (default
       ``"mean"`` importance).
    5. **Iterative chunked VIF pruning** (optional): drops collinear columns
       whose Variance Inflation Factor exceeds ``vif_threshold``.

    Args:
        impute_strategy: ``"mean"`` (default in Makarious et al., 2022) or
            ``"median"``.
        normalize: Whether to apply GenoML selective Z-scaling to continuous
            non-binary columns. Defaults to True.
        adjust_normalize: Whether to Z-normalize OLS confounder residuals
            (matches ``--adjust_normalize yes``). Defaults to True.
        feature_selection_estimators: Number of ``ExtraTreesClassifier``
            trees for embedded feature selection (``500`` in Makarious et al.,
            2022). Set to ``0`` to disable feature selection.
        feature_selection_threshold: Threshold passed to
            ``sklearn.feature_selection.SelectFromModel``. Defaults to
            ``"mean"``.
        vif_iterations: Number of randomized chunked VIF pruning passes.
            Defaults to ``0`` (disabled, matching the LD-pruned Makarious et
            al., 2022 notebook); set ``> 0`` to enable VIF pruning.
        vif_threshold: Maximum allowed VIF before dropping a column. Defaults
            to ``5.0``.
        vif_chunk_size: Column chunk size per VIF pass. Defaults to ``100``.
        random_state: Random seed for ExtraTrees and VIF chunk shuffling.
            Defaults to 3.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.models.genoml import GenoMLPreprocessor
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(40, 6))
        >>> X[0, 0] = np.nan
        >>> y = (X[:, 1] > 0).astype(int)
        >>> prep = GenoMLPreprocessor(feature_selection_estimators=20, random_state=0)
        >>> X_tr = prep.fit_transform(X, y)
        >>> bool(np.isnan(X_tr).any())
        False
    """

    def __init__(
        self,
        impute_strategy: str = "mean",
        normalize: bool = True,
        adjust_normalize: bool = True,
        feature_selection_estimators: int = 500,
        feature_selection_threshold: str | float = "mean",
        vif_iterations: int = 0,
        vif_threshold: float = 5.0,
        vif_chunk_size: int = 100,
        random_state: int = 3,
    ) -> None:
        if impute_strategy not in ("mean", "median"):
            raise ValueError(
                f"impute_strategy must be 'mean' or 'median', got {impute_strategy!r}."
            )
        if feature_selection_estimators < 0:
            raise ValueError("feature_selection_estimators must be >= 0.")
        if vif_iterations < 0:
            raise ValueError("vif_iterations must be >= 0.")
        if vif_threshold <= 1.0:
            raise ValueError("vif_threshold must be > 1.0.")

        self.impute_strategy = impute_strategy
        self.normalize = normalize
        self.adjust_normalize = adjust_normalize
        self.feature_selection_estimators = feature_selection_estimators
        self.feature_selection_threshold = feature_selection_threshold
        self.vif_iterations = vif_iterations
        self.vif_threshold = vif_threshold
        self.vif_chunk_size = vif_chunk_size
        self.random_state = random_state

        self.is_fitted_: bool = False
        self.n_features_in_: int = 0
        self.input_feature_names_: list[str] = []
        self.impute_values_: np.ndarray | None = None
        self.confounder_impute_values_: np.ndarray | None = None
        self.non_constant_indices_: np.ndarray | None = None
        self.scale_mask_: np.ndarray | None = None
        self.scale_mean_: np.ndarray | None = None
        self.scale_std_: np.ndarray | None = None
        self.adjust_target_positions_: list[int] = []
        self.adjust_coefs_: dict[int, np.ndarray] = {}
        self.adjust_resid_mean_: dict[int, float] = {}
        self.adjust_resid_std_: dict[int, float] = {}
        self.selected_indices_: np.ndarray | None = None
        self.selected_feature_names_: list[str] = []
        self.feature_importances_: list[tuple[str, float]] = []

    @staticmethod
    def _clean_inf(arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float64).copy()
        out[~np.isfinite(out)] = np.nan
        return out

    def _fit_imputer(self, X: np.ndarray) -> np.ndarray:
        all_nan = np.isnan(X).all(axis=0)
        safe = np.where(all_nan, 0.0, X)
        if self.impute_strategy == "mean":
            stats_vals = np.nanmean(safe, axis=0)
        else:
            stats_vals = np.nanmedian(safe, axis=0)
        stats_vals = np.where(np.isfinite(stats_vals), stats_vals, 0.0)
        return stats_vals

    @staticmethod
    def _apply_imputer(X: np.ndarray, fill_values: np.ndarray) -> np.ndarray:
        if not np.isnan(X).any():
            return X
        return np.where(np.isnan(X), fill_values[None, :], X)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
        unscaled_mask: np.ndarray | None = None,
        confounders: np.ndarray | None = None,
        adjust_mask: np.ndarray | None = None,
    ) -> GenoMLPreprocessor:
        """Fits imputation, scaling, confounder OLS, ExtraTrees, and VIF."""
        X_clean = self._clean_inf(X)
        if X_clean.ndim != 2 or X_clean.shape[0] == 0 or X_clean.shape[1] == 0:
            raise ValueError(
                f"X must be a non-empty 2D array, got shape {X_clean.shape}."
            )
        y_arr = np.asarray(y).reshape(-1)
        if y_arr.shape[0] != X_clean.shape[0]:
            raise ValueError(
                f"X has {X_clean.shape[0]} rows but y has {y_arr.shape[0]}."
            )

        self.n_features_in_ = X_clean.shape[1]
        if feature_names is not None:
            if len(feature_names) != self.n_features_in_:
                raise ValueError(
                    f"feature_names length ({len(feature_names)}) does not "
                    f"match X width ({self.n_features_in_})."
                )
            self.input_feature_names_ = list(feature_names)
        else:
            self.input_feature_names_ = [
                f"f{j}" for j in range(self.n_features_in_)
            ]

        # 1. Training-split imputation.
        self.impute_values_ = self._fit_imputer(X_clean)
        X_imp = self._apply_imputer(X_clean, self.impute_values_)

        # 2. Drop zero-variance columns (guarding against all-constant input).
        stds = X_imp.std(axis=0, ddof=0)
        keep_var = np.flatnonzero(stds > 1e-12)
        if keep_var.size == 0:
            keep_var = np.arange(self.n_features_in_)
        self.non_constant_indices_ = keep_var
        X_cur = X_imp[:, keep_var].copy()
        cur_names = [self.input_feature_names_[i] for i in keep_var]

        if unscaled_mask is not None:
            unscaled_cur = np.asarray(unscaled_mask, dtype=bool)[keep_var]
        else:
            unscaled_cur = np.zeros(keep_var.size, dtype=bool)

        # 3. GenoML selective Z-scaling (leave [0, 1] binary/proportions and
        # unscaled genotype columns untouched).
        n_cur = X_cur.shape[1]
        scale_mask = np.zeros(n_cur, dtype=bool)
        scale_mean = np.zeros(n_cur, dtype=np.float64)
        scale_std = np.ones(n_cur, dtype=np.float64)
        if self.normalize:
            for j in range(n_cur):
                if unscaled_cur[j]:
                    continue
                col = X_cur[:, j]
                col_min = float(col.min())
                col_max = float(col.max())
                col_std = float(col.std(ddof=0))
                if col_std <= 1e-12:
                    continue
                # GenoML skips Z-scaling binary indicators / [0, 1] proportions.
                if col_min == 0.0 and col_max == 1.0:
                    continue
                scale_mask[j] = True
                scale_mean[j] = float(col.mean())
                scale_std[j] = col_std
                X_cur[:, j] = (col - scale_mean[j]) / scale_std[j]
        self.scale_mask_ = scale_mask
        self.scale_mean_ = scale_mean
        self.scale_std_ = scale_std

        # 4. Optional OLS confounder residualization (genoml2 Adjuster).
        self.confounder_impute_values_ = None
        self.adjust_target_positions_ = []
        self.adjust_coefs_ = {}
        self.adjust_resid_mean_ = {}
        self.adjust_resid_std_ = {}
        if confounders is not None:
            C_clean = self._clean_inf(confounders)
            if C_clean.ndim == 1:
                C_clean = C_clean.reshape(-1, 1)
            if C_clean.shape[0] != X_cur.shape[0]:
                raise ValueError(
                    f"confounders has {C_clean.shape[0]} rows, expected "
                    f"{X_cur.shape[0]}."
                )
            self.confounder_impute_values_ = self._fit_imputer(C_clean)
            C_imp = self._apply_imputer(C_clean, self.confounder_impute_values_)
            design = np.column_stack([np.ones(C_imp.shape[0]), C_imp])

            if adjust_mask is not None:
                adj_cur = np.asarray(adjust_mask, dtype=bool)[keep_var]
                target_positions = np.flatnonzero(adj_cur).tolist()
            else:
                target_positions = list(range(n_cur))
            self.adjust_target_positions_ = target_positions

            for pos in target_positions:
                target = X_cur[:, pos]
                coef, *_ = np.linalg.lstsq(design, target, rcond=None)
                resid = target - design @ coef
                self.adjust_coefs_[pos] = coef
                if self.adjust_normalize:
                    r_mean = float(resid.mean())
                    r_std = float(resid.std(ddof=1)) if resid.size > 1 else 1.0
                    if r_std <= 1e-12:
                        r_std = 1.0
                    resid = (resid - r_mean) / r_std
                    self.adjust_resid_mean_[pos] = r_mean
                    self.adjust_resid_std_[pos] = r_std
                X_cur[:, pos] = resid

        # 5. ExtraTrees embedded feature selection (genoml2 FeatureSelection).
        active_pos = np.arange(n_cur)
        self.feature_importances_ = []
        if (
            self.feature_selection_estimators > 0
            and active_pos.size > 1
            and np.unique(y_arr).size >= 2
        ):
            et = ensemble.ExtraTreesClassifier(
                n_estimators=self.feature_selection_estimators,
                random_state=self.random_state,
            )
            et.fit(X_cur, y_arr)
            importances = et.feature_importances_
            ranked = sorted(
                zip(cur_names, importances.tolist()),
                key=lambda pair: -pair[1],
            )
            self.feature_importances_ = ranked
            selector = feature_selection.SelectFromModel(
                et,
                prefit=True,
                threshold=self.feature_selection_threshold,
            )
            support = selector.get_support()
            if support.any():
                active_pos = active_pos[support]

        # 6. Optional iterative chunked VIF pruning (genoml2 VIF).
        if self.vif_iterations > 0 and active_pos.size > 1:
            rng = np.random.default_rng(self.random_state)
            sample_n = min(X_cur.shape[0], 100)
            row_idx = rng.choice(X_cur.shape[0], size=sample_n, replace=False)
            for _ in range(self.vif_iterations):
                if active_pos.size <= 1:
                    break
                perm = rng.permutation(active_pos)
                kept_chunks: list[np.ndarray] = []
                for start in range(0, perm.size, self.vif_chunk_size):
                    chunk = perm[start : start + self.vif_chunk_size].tolist()
                    while len(chunk) > 1:
                        vifs = _compute_vif_for_chunk(
                            X_cur[np.ix_(row_idx, chunk)]
                        )
                        max_idx = int(np.argmax(vifs))
                        if vifs[max_idx] > self.vif_threshold:
                            chunk.pop(max_idx)
                        else:
                            break
                    kept_chunks.append(np.array(chunk, dtype=int))
                active_pos = np.sort(np.concatenate(kept_chunks))
                if active_pos.size == 0:
                    active_pos = np.array([0], dtype=int)
                    break

        self.selected_indices_ = np.sort(active_pos)
        self.selected_feature_names_ = [
            cur_names[i] for i in self.selected_indices_
        ]
        self.is_fitted_ = True
        return self

    def transform(
        self,
        X: np.ndarray,
        confounders: np.ndarray | None = None,
    ) -> np.ndarray:
        """Applies the fitted GenoML preprocessing pipeline to ``X``."""
        if not self.is_fitted_:
            raise RuntimeError(
                "GenoMLPreprocessor must be fitted before calling transform()."
            )
        X_clean = self._clean_inf(X)
        if X_clean.ndim != 2 or X_clean.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} columns, "
                f"got shape {X_clean.shape}."
            )

        X_imp = self._apply_imputer(X_clean, self.impute_values_)
        X_cur = X_imp[:, self.non_constant_indices_].copy()

        if self.scale_mask_.any():
            m = self.scale_mask_
            X_cur[:, m] = (X_cur[:, m] - self.scale_mean_[m]) / self.scale_std_[m]

        if self.adjust_target_positions_:
            if confounders is None:
                raise ValueError(
                    "This GenoMLPreprocessor was fitted with confounders, "
                    "so confounders must be provided at transform() time."
                )
            C_clean = self._clean_inf(confounders)
            if C_clean.ndim == 1:
                C_clean = C_clean.reshape(-1, 1)
            C_imp = self._apply_imputer(C_clean, self.confounder_impute_values_)
            design = np.column_stack([np.ones(C_imp.shape[0]), C_imp])
            for pos in self.adjust_target_positions_:
                resid = X_cur[:, pos] - design @ self.adjust_coefs_[pos]
                if self.adjust_normalize:
                    resid = (
                        resid - self.adjust_resid_mean_[pos]
                    ) / self.adjust_resid_std_[pos]
                X_cur[:, pos] = resid

        return X_cur[:, self.selected_indices_].astype(np.float32)

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
        unscaled_mask: np.ndarray | None = None,
        confounders: np.ndarray | None = None,
        adjust_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fits the preprocessor on ``(X, y)`` and returns transformed ``X``."""
        self.fit(
            X,
            y,
            feature_names=feature_names,
            unscaled_mask=unscaled_mask,
            confounders=confounders,
            adjust_mask=adjust_mask,
        )
        return self.transform(X, confounders=confounders)


def _predict_pos_proba(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Returns positive-class probabilities in ``[0, 1]`` for ``estimator``."""
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            p = probs[:, 1]
        else:
            p = probs.reshape(-1)
    elif hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=np.float64)
        p = 1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0)))
    else:
        p = np.asarray(estimator.predict(X), dtype=np.float64).reshape(-1)
    return np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)


def _evaluate_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Computes the 8 GenoML binary classification metrics."""
    y_t = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), _EPS, 1.0 - _EPS)
    y_hat = (y_p >= threshold).astype(np.int64)

    auc = (
        float(metrics.roc_auc_score(y_t, y_p))
        if np.unique(y_t).size == 2
        else 0.5
    )
    acc = float(metrics.accuracy_score(y_t, y_hat))
    bal_acc = float(metrics.balanced_accuracy_score(y_t, y_hat))
    ll = float(metrics.log_loss(y_t, y_p, labels=[0, 1]))

    cm = metrics.confusion_matrix(y_t, y_hat, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    return {
        "AUC": auc,
        "Accuracy": acc,
        "Balanced_Accuracy": bal_acc,
        "Log_Loss": ll,
        "Sensitivity": sens,
        "Specificity": spec,
        "PPV": ppv,
        "NPV": npv,
    }


class GenoMLClassifier(BaseModel):
    """GenoML multimodal Parkinson's disease classifier for PyHealth 2.0.

    Implements the multi-modality automated machine learning classifier of
    Makarious et al. (2022), *"Multi-modality machine learning predicting
    Parkinson's disease"* (*npj Parkinson's Disease*, 8, 35;
    https://doi.org/10.1038/s41531-022-00288-w), integrating
    clinico-demographic, genetic (PRS + SNPs), and whole-blood transcriptomic
    modalities through GenoML's munging, algorithm competition, optional
    hyperparameter tuning, and threshold optimization pipeline.

    Like :class:`~pyhealth.models.XGBoostModel` and
    :class:`~pyhealth.models.CaliForest`, this model sets
    ``fit_outside_trainer = True``: fit once with :meth:`fit`, then run
    ``Trainer.evaluate`` and ``Trainer.inference`` as usual.

    **Missing values and missing modalities.** ``NaN`` entries and completely
    missing modalities at inference time (either an all-``NaN`` modality
    tensor or an omitted modality key in a batch) are imputed with the
    training-split statistics learned by :class:`GenoMLPreprocessor`.

    **Confounder adjustment.** When ``confounder_key`` (e.g.
    ``"confounders"``) is present in the dataset's ``input_schema``, those
    columns are excluded from direct model inputs and instead used for
    training-split OLS residualization of ``adjust_modalities`` (default
    ``("genetics", "transcriptomics")`` when present).

    Args:
        dataset: A PyHealth :class:`~pyhealth.datasets.SampleDataset` with a
            binary label and one or more fixed-width numeric modality fields.
        algorithms: Optional subset of GenoML algorithm names to compete (see
            :func:`get_genoml_candidate_algorithms`). Defaults to None (all
            available GenoML discrete classifiers).
        metric_max: Validation metric maximized during algorithm selection
            and tuning: ``"AUC"`` (default in Makarious et al., 2022) or
            ``"Balanced_Accuracy"``.
        tune: Whether to run ``RandomizedSearchCV`` hyperparameter tuning on
            the winning algorithm and retain it when CV improves over
            baseline. Defaults to False for fast default fitting; set True
            with ``max_tune=25`` to mirror the paper's full tuning stage.
        max_tune: Number of ``RandomizedSearchCV`` iterations when
            ``tune=True``. Defaults to 25 (matching the paper).
        cv_folds: Cross-validation folds for tuning comparison. Defaults to 5.
        val_size: Internal stratified validation fraction used when
            ``val_data`` is not passed to :meth:`fit`. Defaults to 0.3
            (matching ``genoml2``).
        impute_strategy: ``"mean"`` (default in paper) or ``"median"``.
        normalize: Whether to apply GenoML selective Z-scaling. Defaults to
            True.
        unscaled_modalities: Modality keys left unscaled during selective
            Z-scaling (e.g. raw allele-dosage ``"genetics"`` when not
            confounder-residualized). Defaults to ``()``.
        confounder_key: Optional input key holding ancestry/WGS PCs for OLS
            confounder residualization. Defaults to ``"confounders"`` if that
            key exists in ``dataset.input_schema``, else None.
        adjust_modalities: Modalities to OLS-residualize against
            ``confounder_key``. Defaults to ``("genetics", "transcriptomics")``
            intersected with present modalities (or all predictive modalities
            if none of those names match).
        adjust_normalize: Whether to Z-normalize confounder residuals.
            Defaults to True.
        feature_selection_estimators: Number of ``ExtraTreesClassifier``
            estimators for embedded feature selection (``500`` in paper).
            Set to ``0`` to disable.
        feature_selection_threshold: Threshold for ``SelectFromModel``.
            Defaults to ``"mean"``.
        vif_iterations: Number of chunked VIF pruning passes. Defaults to 0.
        vif_threshold: Maximum allowed VIF. Defaults to 5.0.
        include_xgboost: Whether to include optional ``XGBClassifier`` in the
            default candidate pool when installed. Defaults to True.
        feature_names: Optional ``{modality_key: [col_name, ...]}`` mapping
            for human-readable feature importances and column tracking.
        random_state: Random seed for internal splits, ExtraTrees, and
            candidate algorithms. Defaults to 3 (matching ``genoml2``).
        n_jobs: Parallel jobs for ``RandomizedSearchCV`` and CV evaluation.
            Defaults to 1 for deterministic, low-overhead execution.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import GenoMLClassifier
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "clinical": [60.0 + i % 10, 35.0 - 12.0 * (i % 2)],
        ...         "genetics": [0.8 * (i % 2) - 0.3, float(i % 3)],
        ...         "label": int(i % 2),
        ...     }
        ...     for i in range(40)
        ... ]
        >>> ds = create_sample_dataset(
        ...     samples,
        ...     {"clinical": "tensor", "genetics": "tensor"},
        ...     {"label": "binary"},
        ... )
        >>> model = GenoMLClassifier(
        ...     ds,
        ...     algorithms=["AdaBoostClassifier", "LogisticRegression"],
        ...     feature_selection_estimators=20,
        ...     random_state=0,
        ... )
        >>> loader = get_dataloader(ds, batch_size=16, shuffle=False)
        >>> _ = model.fit(loader)
        >>> out = model(**next(iter(loader)))
        >>> out["y_prob"].shape
        torch.Size([16, 1])
    """

    #: Tells ``Trainer.train`` that this model is fit via ``model.fit``.
    fit_outside_trainer = True

    def __init__(
        self,
        dataset: SampleDataset,
        algorithms: Sequence[str] | None = None,
        metric_max: str = "AUC",
        tune: bool = False,
        max_tune: int = 25,
        cv_folds: int = 5,
        val_size: float = 0.3,
        impute_strategy: str = "mean",
        normalize: bool = True,
        unscaled_modalities: Sequence[str] = (),
        confounder_key: str | None = None,
        adjust_modalities: Sequence[str] | None = None,
        adjust_normalize: bool = True,
        feature_selection_estimators: int = 500,
        feature_selection_threshold: str | float = "mean",
        vif_iterations: int = 0,
        vif_threshold: float = 5.0,
        include_xgboost: bool = True,
        feature_names: dict[str, Sequence[str]] | None = None,
        random_state: int = 3,
        n_jobs: int = 1,
    ) -> None:
        super().__init__(dataset)
        if len(self.label_keys) != 1:
            raise ValueError(
                f"GenoMLClassifier supports exactly one label key, got "
                f"{self.label_keys}."
            )
        self.label_key = self.label_keys[0]
        if self.mode != "binary":
            raise ValueError(
                "GenoMLClassifier supports binary classification only; "
                f"got mode {self.mode!r}."
            )
        if metric_max not in ("AUC", "Balanced_Accuracy"):
            raise ValueError(
                f"metric_max must be 'AUC' or 'Balanced_Accuracy', "
                f"got {metric_max!r}."
            )
        if not (0.0 < val_size < 1.0):
            raise ValueError(f"val_size must be in (0, 1), got {val_size}.")

        if confounder_key is None and "confounders" in self.feature_keys:
            confounder_key = "confounders"
        if confounder_key is not None and confounder_key not in self.feature_keys:
            raise ValueError(
                f"confounder_key {confounder_key!r} is not in dataset "
                f"input_schema keys {self.feature_keys}."
            )
        self.confounder_key = confounder_key
        self.modality_keys: list[str] = [
            k for k in self.feature_keys if k != self.confounder_key
        ]
        if not self.modality_keys:
            raise ValueError(
                "Dataset must have at least one predictive modality feature key."
            )

        self.algorithms = list(algorithms) if algorithms is not None else None
        self.metric_max = metric_max
        self.tune = bool(tune)
        self.max_tune = int(max_tune)
        self.cv_folds = int(cv_folds)
        self.val_size = float(val_size)
        self.unscaled_modalities = tuple(unscaled_modalities)
        self.adjust_modalities = (
            tuple(adjust_modalities) if adjust_modalities is not None else None
        )
        self.include_xgboost = bool(include_xgboost)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self._custom_feature_names = {
            k: list(v) for k, v in (feature_names or {}).items()
        }

        # Validate algorithm names eagerly so typos fail at construction.
        get_genoml_candidate_algorithms(
            algorithms=self.algorithms,
            random_state=self.random_state,
            include_xgboost=self.include_xgboost,
        )

        self.preprocessor = GenoMLPreprocessor(
            impute_strategy=impute_strategy,
            normalize=normalize,
            adjust_normalize=adjust_normalize,
            feature_selection_estimators=feature_selection_estimators,
            feature_selection_threshold=feature_selection_threshold,
            vif_iterations=vif_iterations,
            vif_threshold=vif_threshold,
            random_state=random_state,
        )

        self.modality_widths_: dict[str, int] = {}
        self.feature_names_: list[str] = []
        self.best_algorithm_: Any = None
        self.best_algorithm_name_: str | None = None
        self.competition_results_: list[dict[str, Any]] = []
        self.tuning_summary_: dict[str, Any] | None = None
        self.decision_threshold_: float = 0.5

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has been called."""
        return self.best_algorithm_ is not None and self.preprocessor.is_fitted_

    @property
    def selected_feature_names(self) -> list[str]:
        """Feature names retained after preprocessing and selection."""
        return list(self.preprocessor.selected_feature_names_)

    @property
    def feature_importances(self) -> list[tuple[str, float]]:
        """Ranked feature importances from ExtraTrees selection or winning model."""
        if self.preprocessor.feature_importances_:
            return list(self.preprocessor.feature_importances_)
        if self.best_algorithm_ is not None and hasattr(
            self.best_algorithm_, "feature_importances_"
        ):
            imp = np.asarray(
                self.best_algorithm_.feature_importances_, dtype=float
            )
            return sorted(
                zip(self.selected_feature_names, imp.tolist()),
                key=lambda p: -p[1],
            )
        if self.best_algorithm_ is not None and hasattr(
            self.best_algorithm_, "coef_"
        ):
            coef = np.abs(
                np.asarray(self.best_algorithm_.coef_, dtype=float).reshape(-1)
            )
            return sorted(
                zip(self.selected_feature_names, coef.tolist()),
                key=lambda p: -p[1],
            )
        return []

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(
                "GenoMLClassifier is not fitted. Call "
                "model.fit(train_loader, val_loader) first."
            )

    @staticmethod
    def _to_2d_numpy(x: Any) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            arr = x.detach().cpu().numpy()
        else:
            arr = np.asarray(x)
        arr = arr.astype(np.float64, copy=False)
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        if arr.ndim > 2:
            return arr.reshape(arr.shape[0], -1)
        return arr

    def _infer_batch_size(self, batch: dict[str, Any]) -> int:
        for key in self.modality_keys:
            if key in batch and batch[key] is not None:
                return int(self._to_2d_numpy(batch[key]).shape[0])
        if self.confounder_key and self.confounder_key in batch:
            return int(self._to_2d_numpy(batch[self.confounder_key]).shape[0])
        raise KeyError(
            f"Batch contains none of the expected modality keys: {self.modality_keys}."
        )

    def build_feature_matrix(
        self,
        *,
        allow_missing_modalities: bool = True,
        **batch: Any,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Builds the concatenated multimodal matrix and optional confounders.

        If a modality key is absent from ``batch`` (or ``None``) after the
        model has been fitted and ``allow_missing_modalities=True``, its
        columns are filled with ``NaN`` so :class:`GenoMLPreprocessor` imputes
        them using training-split statistics.

        Args:
            allow_missing_modalities: Whether absent modalities during
                inference are NaN-filled using recorded training widths.
            **batch: Batch dictionary from a PyHealth ``DataLoader``.

        Returns:
            Tuple ``(X, confounders)`` where ``X`` has shape
            ``(batch_size, total_features)`` and ``confounders`` is either a
            2D array or ``None``.

        Examples:
            >>> import torch
            >>> from pyhealth.datasets import create_sample_dataset
            >>> from pyhealth.models import GenoMLClassifier
            >>> ds = create_sample_dataset(
            ...     [{"patient_id": "p0", "clinical": [60.0, 30.0], "label": 0},
            ...      {"patient_id": "p1", "clinical": [68.0, 18.0], "label": 1}],
            ...     {"clinical": "tensor"}, {"label": "binary"},
            ... )
            >>> m = GenoMLClassifier(ds, algorithms=["LogisticRegression"])
            >>> X, C = m.build_feature_matrix(
            ...     clinical=torch.tensor([[60.0, 30.0], [68.0, 18.0]])
            ... )
            >>> X.shape, C is None
            ((2, 2), True)
        """
        batch_size = self._infer_batch_size(batch)
        blocks: list[np.ndarray] = []

        for key in self.modality_keys:
            raw = batch.get(key)
            if raw is None:
                if allow_missing_modalities and key in self.modality_widths_:
                    blocks.append(
                        np.full(
                            (batch_size, self.modality_widths_[key]),
                            np.nan,
                            dtype=np.float64,
                        )
                    )
                    continue
                raise KeyError(f"Batch is missing modality field {key!r}.")

            arr = self._to_2d_numpy(raw)
            if arr.shape[0] != batch_size:
                raise ValueError(
                    f"Modality {key!r} has batch size {arr.shape[0]}, "
                    f"expected {batch_size}."
                )
            width = arr.shape[1]
            if key not in self.modality_widths_:
                self.modality_widths_[key] = width
            elif self.modality_widths_[key] != width:
                raise ValueError(
                    f"Modality {key!r} has width {width}, expected "
                    f"{self.modality_widths_[key]} from training."
                )
            blocks.append(arr)

        X = np.concatenate(blocks, axis=1)

        confounders = None
        if self.confounder_key is not None:
            raw_c = batch.get(self.confounder_key)
            if raw_c is not None:
                confounders = self._to_2d_numpy(raw_c)
            elif (
                allow_missing_modalities
                and self.preprocessor.confounder_impute_values_ is not None
            ):
                c_width = self.preprocessor.confounder_impute_values_.shape[0]
                confounders = np.full((batch_size, c_width), np.nan, dtype=np.float64)
            else:
                raise KeyError(
                    f"Batch is missing confounder field {self.confounder_key!r}."
                )

        return X, confounders

    def _collect(
        self,
        data: DataLoader | SampleDataset,
        name: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if isinstance(data, DataLoader):
            loader = data
            if loader.drop_last:
                raise ValueError(
                    f"{name} has drop_last=True; GenoMLClassifier needs every "
                    "sample. Use drop_last=False."
                )
            shuffles = getattr(loader, "shuffle_samples", None)
            if shuffles is None:
                shuffles = isinstance(loader.sampler, RandomSampler) or bool(
                    getattr(loader.dataset, "shuffle", False)
                    or getattr(loader.dataset, "_shuffle", False)
                )
            if shuffles:
                logger.warning(
                    "%s shuffles; use an unshuffled loader "
                    "(get_dataloader(..., shuffle=False)) for reproducible fits.",
                    name,
                )
        else:
            loader = get_dataloader(data, batch_size=1024, shuffle=False)

        X_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        c_parts: list[np.ndarray] = []
        for batch in loader:
            X_b, C_b = self.build_feature_matrix(
                allow_missing_modalities=False, **batch
            )
            X_parts.append(X_b)
            y_raw = batch[self.label_key]
            y_np = (
                y_raw.detach().cpu().numpy()
                if isinstance(y_raw, torch.Tensor)
                else np.asarray(y_raw)
            )
            y_parts.append(y_np.reshape(-1).astype(np.int64))
            if C_b is not None:
                c_parts.append(C_b)

        if not X_parts:
            raise ValueError(f"{name} is empty.")
        X = np.concatenate(X_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
        C = np.concatenate(c_parts, axis=0) if c_parts else None
        return X, y, C

    def _build_column_metadata(
        self,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        names: list[str] = []
        unscaled: list[bool] = []
        adjust: list[bool] = []

        if self.adjust_modalities is not None:
            adj_set = set(self.adjust_modalities)
        else:
            default_adj = {"genetics", "transcriptomics"} & set(self.modality_keys)
            adj_set = default_adj if default_adj else set(self.modality_keys)
        unscaled_set = set(self.unscaled_modalities)

        for key in self.modality_keys:
            width = self.modality_widths_[key]
            custom = self._custom_feature_names.get(key)
            if custom is not None:
                if len(custom) != width:
                    raise ValueError(
                        f"feature_names[{key!r}] has {len(custom)} names "
                        f"but modality width is {width}."
                    )
                names.extend(custom)
            elif width == 1:
                names.append(key)
            else:
                names.extend(f"{key}[{j}]" for j in range(width))
            unscaled.extend([key in unscaled_set] * width)
            adjust.extend([key in adj_set] * width)

        return (
            names,
            np.asarray(unscaled, dtype=bool),
            np.asarray(adjust, dtype=bool),
        )

    def _select_winner(
        self,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Applies GenoML's overfitting filter and selects the best algorithm."""
        filtered = [
            r
            for r in records
            if (
                r["AUC"] > 0.5
                and r["Balanced_Accuracy"] > 0.5
                and abs(r["Sensitivity"] - r["Specificity"]) < 0.85
                and 0.0 < r["Sensitivity"] < 1.0
                and 0.0 < r["Specificity"] < 1.0
            )
        ]
        pool = filtered if filtered else records
        if not filtered:
            logger.warning(
                "All GenoML candidates triggered the overfitting filter; "
                "falling back to highest validation %s.",
                self.metric_max,
            )
        return max(pool, key=lambda r: (r[self.metric_max], r["AUC"]))

    def fit(
        self,
        train_data: DataLoader | SampleDataset,
        val_data: DataLoader | SampleDataset | None = None,
    ) -> GenoMLClassifier:
        """Fits GenoML preprocessing, competes algorithms, and optionally tunes.

        Preprocessing statistics (imputation, scaling, confounder OLS
        residualization, ExtraTrees feature selection, and optional VIF
        pruning) are fitted strictly on the training fold before evaluating
        candidates on the validation fold.

        Args:
            train_data: Training ``DataLoader`` or ``SampleDataset``.
            val_data: Optional validation ``DataLoader`` or ``SampleDataset``.
                If None, uses an internal stratified split of ``train_data``
                with fraction ``val_size`` (default 0.3, matching ``genoml2``).

        Returns:
            The fitted :class:`GenoMLClassifier`.

        Raises:
            ValueError: If training data is empty or contains fewer than two
                classes.
        """
        import time

        self.modality_widths_ = {}
        X_all, y_all, C_all = self._collect(train_data, "train_data")
        if np.unique(y_all).size < 2:
            raise ValueError(
                "GenoMLClassifier requires both classes (0 and 1) in train_data."
            )

        if val_data is not None:
            X_tr, y_tr, C_tr = X_all, y_all, C_all
            X_va, y_va, C_va = self._collect(val_data, "val_data")
            use_external_val = True
        else:
            use_external_val = False
            idx = np.arange(X_all.shape[0])
            class_counts = np.bincount(y_all)
            stratify = y_all if class_counts.min() >= 2 else None
            tr_idx, va_idx = model_selection.train_test_split(
                idx,
                test_size=self.val_size,
                random_state=self.random_state,
                stratify=stratify,
            )
            X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
            X_va, y_va = X_all[va_idx], y_all[va_idx]
            C_tr = C_all[tr_idx] if C_all is not None else None
            C_va = C_all[va_idx] if C_all is not None else None

        col_names, unscaled_mask, adjust_mask = self._build_column_metadata()
        self.feature_names_ = col_names

        # Fit preprocessing strictly on X_tr / y_tr (zero leakage into X_va).
        X_tr_proc = self.preprocessor.fit_transform(
            X_tr,
            y_tr,
            feature_names=col_names,
            unscaled_mask=unscaled_mask,
            confounders=C_tr,
            adjust_mask=adjust_mask,
        )
        X_va_proc = self.preprocessor.transform(X_va, confounders=C_va)

        candidates = get_genoml_candidate_algorithms(
            algorithms=self.algorithms,
            random_state=self.random_state,
            include_xgboost=self.include_xgboost,
        )

        fitted_models: dict[str, Any] = {}
        records: list[dict[str, Any]] = []
        for name, est in candidates.items():
            t0 = time.perf_counter()
            try:
                est_copy = clone(est)
                est_copy.fit(X_tr_proc, y_tr)
                y_prob_va = _predict_pos_proba(est_copy, X_va_proc)
                elapsed = time.perf_counter() - t0
                scores = _evaluate_binary_metrics(y_va, y_prob_va)
                records.append(
                    {
                        "Algorithm": name,
                        "Runtime_Seconds": elapsed,
                        **scores,
                    }
                )
                fitted_models[name] = est_copy
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                logger.warning("Candidate %s failed during fit: %s", name, exc)

        if not records:
            raise RuntimeError("All candidate GenoML algorithms failed to fit.")

        records.sort(key=lambda r: -r[self.metric_max])
        self.competition_results_ = records
        winner_row = self._select_winner(records)
        winner_name = winner_row["Algorithm"]
        best_est = fitted_models[winner_name]

        # Optional GenoML RandomizedSearchCV tuning with CV-vs-baseline guard.
        self.tuning_summary_ = None
        if self.tune:
            param_dist = _tuning_param_distributions(winner_name)
            X_tune = (
                X_tr_proc
                if use_external_val
                else np.vstack([X_tr_proc, X_va_proc])
            )
            y_tune = y_tr if use_external_val else np.concatenate([y_tr, y_va])
            min_class = int(np.bincount(y_tune).min())
            effective_cv = min(self.cv_folds, min_class)
            if param_dist and effective_cv >= 2:
                scoring = (
                    "roc_auc"
                    if self.metric_max == "AUC"
                    else "balanced_accuracy"
                )
                cv_splitter = model_selection.StratifiedKFold(
                    n_splits=effective_cv,
                    shuffle=True,
                    random_state=self.random_state,
                )
                base_est = clone(candidates[winner_name])
                search = model_selection.RandomizedSearchCV(
                    estimator=base_est,
                    param_distributions=param_dist,
                    scoring=scoring,
                    n_iter=self.max_tune,
                    cv=cv_splitter,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs,
                    error_score=np.nan,
                )
                search.fit(X_tune, y_tune)
                cv_baseline = model_selection.cross_val_score(
                    clone(candidates[winner_name]),
                    X_tune,
                    y_tune,
                    scoring=scoring,
                    cv=cv_splitter,
                    n_jobs=self.n_jobs,
                )
                cv_tuned = model_selection.cross_val_score(
                    clone(search.best_estimator_),
                    X_tune,
                    y_tune,
                    scoring=scoring,
                    cv=cv_splitter,
                    n_jobs=self.n_jobs,
                )
                tuned_wins = float(np.nanmean(cv_tuned)) > float(
                    np.nanmean(cv_baseline)
                )
                self.tuning_summary_ = {
                    "algorithm": winner_name,
                    "scoring": scoring,
                    "cv_folds": effective_cv,
                    "baseline_cv_mean": float(np.nanmean(cv_baseline)),
                    "baseline_cv_std": float(np.nanstd(cv_baseline)),
                    "tuned_cv_mean": float(np.nanmean(cv_tuned)),
                    "tuned_cv_std": float(np.nanstd(cv_tuned)),
                    "best_params": dict(search.best_params_),
                    "adopted_tuned": tuned_wins,
                }
                if tuned_wins:
                    best_est = search.best_estimator_
                    best_est.fit(X_tr_proc, y_tr)

        self.best_algorithm_ = best_est
        self.best_algorithm_name_ = winner_name
        self.decision_threshold_ = 0.5
        return self

    def optimize_threshold(
        self,
        val_data: DataLoader | SampleDataset,
    ) -> float:
        """Optimizes the binary decision threshold on validation data (Youden's J).

        Implements the post-hoc ROC threshold optimization reported in Table 5
        of Makarious et al. (2022) (maximizing ``sensitivity + specificity - 1``
        on withheld validation probabilities). Updates and returns
        :attr:`decision_threshold_`.

        Args:
            val_data: Held-out validation ``DataLoader`` or ``SampleDataset``.

        Returns:
            Optimal probability threshold in ``(0, 1)``.
        """
        self._check_fitted()
        X_va, y_va, C_va = self._collect(val_data, "val_data")
        _, y_prob = self.predict_numpy(X_va, confounders=C_va)
        fpr, tpr, thresholds = metrics.roc_curve(y_va, y_prob[:, 0])
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        thresh = float(thresholds[best_idx])
        if not np.isfinite(thresh):
            thresh = 0.5
        self.decision_threshold_ = float(np.clip(thresh, _EPS, 1.0 - _EPS))
        return self.decision_threshold_

    def predict_numpy(
        self,
        X: np.ndarray,
        confounders: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns ``(logit, y_prob)`` NumPy arrays of shape ``(n, 1)``."""
        self._check_fitted()
        X_proc = self.preprocessor.transform(X, confounders=confounders)
        probs = _predict_pos_proba(self.best_algorithm_, X_proc)
        probs_clipped = np.clip(probs, _EPS, 1.0 - _EPS)
        logits = np.log(probs_clipped / (1.0 - probs_clipped))
        return (
            logits.reshape(-1, 1).astype(np.float32),
            probs.reshape(-1, 1).astype(np.float32),
        )

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Runs inference on a PyHealth batch and returns standard outputs.

        Missing modality keys or ``NaN`` entries are imputed using the
        training-split statistics stored in :attr:`preprocessor`.

        Args:
            **kwargs: Batch dictionary containing modality tensors and
                optionally the binary label tensor (and ``embed=True`` to
                return preprocessed features).

        Returns:
            Dictionary with ``"logit"`` and ``"y_prob"`` (both shape
            ``(batch, 1)``), plus ``"loss"`` and ``"y_true"`` when the label
            key is present, and ``"embed"`` when ``embed=True``.
        """
        self._check_fitted()
        X, C = self.build_feature_matrix(
            allow_missing_modalities=True, **kwargs
        )
        X_proc = self.preprocessor.transform(X, confounders=C)
        probs = _predict_pos_proba(self.best_algorithm_, X_proc)
        probs_clipped = np.clip(probs, _EPS, 1.0 - _EPS)
        logits_np = np.log(probs_clipped / (1.0 - probs_clipped))

        logit = torch.as_tensor(
            logits_np.reshape(-1, 1), dtype=torch.float32, device=self.device
        )
        y_prob = torch.as_tensor(
            probs.reshape(-1, 1), dtype=torch.float32, device=self.device
        )
        results: dict[str, torch.Tensor] = {"logit": logit, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["y_true"] = y_true
            results["loss"] = self.label_processor.loss(logit, y_true)
        if kwargs.get("embed", False):
            results["embed"] = torch.as_tensor(
                X_proc, dtype=torch.float32, device=self.device
            )
        return results

    def save(self, path: str | Path) -> Path:
        """Exports the fitted GenoML model and preprocessor to a ``.joblib`` file.

        Matches the ``.joblib`` export format of ``GenoML_multimodal_PD``.
        Because ``joblib`` uses pickle serialization, only load files from
        trusted sources.

        Args:
            path: Destination file path.

        Returns:
            Resolved path to the written file.
        """
        self._check_fitted()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "modality_keys": self.modality_keys,
            "confounder_key": self.confounder_key,
            "modality_widths": self.modality_widths_,
            "feature_names": self.feature_names_,
            "preprocessor": self.preprocessor,
            "best_algorithm": self.best_algorithm_,
            "best_algorithm_name": self.best_algorithm_name_,
            "competition_results": self.competition_results_,
            "tuning_summary": self.tuning_summary_,
            "decision_threshold": self.decision_threshold_,
            "metric_max": self.metric_max,
        }
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        dataset: SampleDataset,
    ) -> GenoMLClassifier:
        """Loads a previously saved :class:`GenoMLClassifier` ``.joblib`` artifact.

        Only load artifacts created by trusted sources.

        Args:
            path: Path to the ``.joblib`` file written by :meth:`save`.
            dataset: :class:`~pyhealth.datasets.SampleDataset` with a matching
                input/output schema.

        Returns:
            Restored fitted :class:`GenoMLClassifier`.

        Raises:
            ValueError: If the saved modality schema does not match ``dataset``.
        """
        payload = joblib.load(Path(path))
        model = cls(
            dataset=dataset,
            metric_max=payload["metric_max"],
            confounder_key=payload["confounder_key"],
            algorithms=[payload["best_algorithm_name"]],
        )
        if model.modality_keys != payload["modality_keys"]:
            raise ValueError(
                f"Saved model expects modalities {payload['modality_keys']}, "
                f"but dataset provides {model.modality_keys}."
            )
        model.modality_widths_ = dict(payload["modality_widths"])
        model.feature_names_ = list(payload["feature_names"])
        model.preprocessor = payload["preprocessor"]
        model.best_algorithm_ = payload["best_algorithm"]
        model.best_algorithm_name_ = payload["best_algorithm_name"]
        model.competition_results_ = list(payload["competition_results"])
        model.tuning_summary_ = payload["tuning_summary"]
        model.decision_threshold_ = float(payload["decision_threshold"])
        return model
