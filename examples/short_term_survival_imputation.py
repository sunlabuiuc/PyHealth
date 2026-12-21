# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Missing laboratory measurement imputation strategies.

"""Imputation strategies for short-term mortality experiments.

Inspired by Jeanselme et al. (2022), Imputation Strategies Under
Clinical Presence: Impact on Algorithmic Fairness.

Imputation parameters are estimated exclusively from training
samples. Demographic covariates used during group-aware imputation
are excluded from downstream clinical features.
"""

from collections.abc import Iterator

import numpy as np
from sklearn.linear_model import LinearRegression

STRATEGIES = (
    # the paper says that they used median imputation, but the code uses mean imputation
    "mean",
    "median",
    "mice",
    "group_mice",
    "group_mice_missing",
)


def _validate_inputs(
    X: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate the feature matrix and training indices."""
    X = np.asarray(X, dtype=float).copy()
    train_indices = np.asarray(train_indices)
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X must be a nonempty 2D matrix.")
    if (
        train_indices.ndim != 1
        or not np.issubdtype(train_indices.dtype, np.integer)
        or train_indices.size == 0
    ):
        raise ValueError("Provide nonempty integer training indices.")
    if train_indices.min() < 0 or train_indices.max() >= X.shape[0]:
        raise ValueError("Training indices are out of bounds.")
    if np.unique(train_indices).size != train_indices.size:
        raise ValueError("Duplicate training indices.")
    X[~np.isfinite(X)] = np.nan
    return X, train_indices


def get_observed_feature_mask(
    X: np.ndarray,
    train_indices: np.ndarray,
) -> np.ndarray:
    """Identify features observed at least once during training."""
    X, train_indices = _validate_inputs(X, train_indices)

    return np.isfinite(X[train_indices]).any(axis=0)


def impute_once(
    X: np.ndarray,
    train_indices: np.ndarray,
    strategy: str,
    groups: np.ndarray | None = None,
    max_iter: int = 10,
    seed: int = 0,
) -> np.ndarray:
    """Produce one completed clinical feature matrix.

    Args:
        X: Clinical feature matrix containing missing values.
        train_indices: Integer row indices for training samples.
        strategy: Imputation strategy.
        groups: Numeric demographic covariates for group MICE.
        max_iter: Number of chained regression iterations.
        seed: Random seed.

    Returns:
        Completed feature matrix. Features entirely missing during
        training are excluded. Demographic covariates are removed.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive.")
    X, train_indices = _validate_inputs(X, train_indices)
    keep = np.isfinite(X[train_indices]).any(axis=0)
    if not keep.any():
        raise ValueError("No observed training features.")
    X = X[:, keep]
    original_missing = np.isnan(X)
    n_clinical = X.shape[1]
    # Mean and median baselines.
    if strategy in {"mean", "median"}:
        statistic = np.nanmean if strategy == "mean" else np.nanmedian
        fill_values = statistic(
            X[train_indices],
            axis=0,
        )
        return np.where(
            original_missing,
            fill_values,
            X,
        )
    # Group-aware strategies include demographic information
    # during imputation, but not during downstream prediction.
    if strategy.startswith("group_"):
        if groups is None:
            raise ValueError("Group-aware MICE requires demographic covariates.")
        groups = np.asarray(groups, dtype=float)
        if groups.ndim == 1:
            groups = groups.reshape(-1, 1)
        if (
            groups.ndim != 2
            or groups.shape[0] != X.shape[0]
            or groups.shape[1] == 0
            or not np.isfinite(groups).all()
        ):
            raise ValueError("Invalid demographic covariates.")
        working = np.concatenate([X, groups], axis=1)
    else:
        working = X.copy()
    missing = np.isnan(working)
    # Mean initialization, matching the released research code.
    initial_means = np.nanmean(
        working[train_indices],
        axis=0,
    )
    completed = np.where(
        missing,
        initial_means,
        working,
    )
    # Determine processing order from training missingness only.
    missing_counts = missing[train_indices, :n_clinical].sum(axis=0)
    order = np.argsort(
        missing_counts,
        kind="stable",
    )
    # Independent random streams prevent held-out missingness
    # from affecting stochastic training imputations.
    train_seed, heldout_seed = np.random.SeedSequence(seed).spawn(2)
    train_rng = np.random.default_rng(train_seed)
    heldout_rng = np.random.default_rng(heldout_seed)
    is_train = np.zeros(len(X), dtype=bool)
    is_train[train_indices] = True
    for _ in range(max_iter):
        for column in order:
            target_missing = missing[:, column]
            if not target_missing.any():
                continue
            observed_train = train_indices[~missing[train_indices, column]]
            predictor_columns = np.arange(completed.shape[1]) != column
            # Fall back to a training mean when regression
            # cannot be fitted with sufficient observations.
            if observed_train.size < 2 or not predictor_columns.any():
                completed[target_missing, column] = initial_means[column]
                continue
            X_fit = completed[observed_train][:, predictor_columns]
            y_fit = completed[observed_train, column]
            regression = LinearRegression()
            regression.fit(X_fit, y_fit)
            fitted = regression.predict(X_fit)
            # Stochastic noise based on the standard deviation
            # of absolute training residuals.
            residuals = np.abs(fitted - y_fit)
            sigma = float(np.std(residuals))
            missing_train = target_missing & is_train
            missing_heldout = target_missing & ~is_train
            partitions = (
                (missing_train, train_rng),
                (missing_heldout, heldout_rng),
            )
            for rows, rng in partitions:
                if not rows.any():
                    continue
                predictors = completed[rows][:, predictor_columns]
                predictions = regression.predict(predictors)
                noise = rng.normal(
                    loc=0.0,
                    scale=sigma,
                    size=predictions.shape[0],
                )
                completed[rows, column] = predictions + noise
            if not np.isfinite(completed[:, column]).all():
                raise FloatingPointError(f"Nonfinite imputation in feature {column}.")
    # Remove demographic covariates.
    result = completed[:, :n_clinical]
    # Preserve information about originally missing values.
    if strategy == "group_mice_missing":
        result = np.concatenate(
            [
                result,
                original_missing.astype(float),
            ],
            axis=1,
        )
    return result


def multiple_imputations(
    X: np.ndarray,
    train_indices: np.ndarray,
    strategy: str,
    groups: np.ndarray | None = None,
    n_imputations: int = 10,
    max_iter: int = 10,
    seed: int = 0,
) -> Iterator[np.ndarray]:
    """Generate independently imputed feature matrices.

    Mean and median produce one deterministic dataset.
    MICE strategies produce multiple stochastic datasets.

    Downstream models should be trained separately on each
    imputed dataset, and predicted probabilities averaged.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if n_imputations <= 0:
        raise ValueError("n_imputations must be positive.")
    count = 1 if strategy in {"mean", "median"} else n_imputations
    seeds = np.random.SeedSequence(seed).spawn(count)
    for child_seed in seeds:
        yield impute_once(
            X=X,
            train_indices=train_indices,
            strategy=strategy,
            groups=groups,
            max_iter=max_iter,
            seed=int(child_seed.generate_state(1)[0]),
        )
