# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Shared preprocessing, perturbation, and scoring for the DRL-Cox example."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from time import perf_counter
from types import ModuleType
from typing import Sequence
import warnings

import numpy as np
import pandas as pd


def import_optional(module: str, package: str) -> ModuleType:
    """Load an example dependency only when used, with an installation hint."""
    try:
        return import_module(module)
    except ImportError as exc:
        raise ImportError(f"Install {package} with 'pip install {package}'.") from exc


@dataclass(frozen=True)
class TrainScaling:
    """Min/max covariate parameters and a positive duration scaling factor."""

    continuous: np.ndarray
    minimum: np.ndarray
    span: np.ndarray
    duration_factor: float

    def features(self, x: np.ndarray) -> np.ndarray:
        """Transform only continuous predictors; do not clip held-out values."""
        result = np.asarray(x, dtype=np.float64).copy()
        result[:, self.continuous] = (
            result[:, self.continuous] - self.minimum
        ) / self.span
        return result

    def duration(self, t: np.ndarray) -> np.ndarray:
        """Keep follow-up positive, with one common time scale for all splits."""
        return np.asarray(t, dtype=np.float64) * self.duration_factor


def fit_train_scaling(
    x_train: np.ndarray,
    t_train: np.ndarray,
    feature_names: Sequence[str],
    continuous_names: Sequence[str],
) -> TrainScaling:
    """Fit the reference min/max transformation without held-out information.

    The authors multiply follow-up differences by 2 / train_duration_std.
    An additive shift in duration cancels from every Eq. (5) time difference,
    so we retain positive times without using the full dataset's minimum.
    """
    x = np.asarray(x_train, dtype=np.float64)
    t = np.asarray(t_train, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape != (len(t), len(feature_names)) or not len(t):
        raise ValueError("invalid training arrays for scaling")
    if not np.isfinite(x).all() or not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("scaling requires finite covariates and positive times")
    mask = np.array([name in continuous_names for name in feature_names], dtype=bool)
    numeric = x[:, mask]
    low = numeric.min(axis=0)
    span = numeric.max(axis=0) - low
    span[span == 0.0] = 1.0
    std = t.std()
    factor = 2.0 / std if std > 0 else 1.0
    return TrainScaling(mask, low, span, float(factor))


def split_patients(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One row per patient: independent seeded 60/20/20 split.

    WHAS500 therefore uses exactly 300 training, 100 validation, and 100 test
    patients, matching the default sizes in the authors' code.
    """
    if n < 10:
        raise ValueError("the experiment requires at least ten patients")
    ids = np.random.default_rng(seed).permutation(n)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def shift_covariates(x: np.ndarray, level: int, seed: int) -> np.ndarray:
    """Replace the first `level` covariates by shifted normal draws.

    The paper's WHAS500 code uses N(1, 1) plus a per-column Laplace(0, 1)
    directional offset, for all held-out rows. The RNG generates the full
    replacement matrix each time so levels are nested for a given seed.
    Original features, durations, event labels, and the split are not altered.
    This is deliberate artificial distribution shift, not a realistic patient
    data generator.
    """
    shifted = np.asarray(x, dtype=np.float64).copy()
    if shifted.ndim != 2 or not 0 <= level <= shifted.shape[1]:
        raise ValueError("shift level must be between zero and the feature count")
    if level == 0:
        return shifted
    rng = np.random.default_rng(seed)
    direction = rng.laplace(loc=0.0, scale=1.0, size=shifted.shape[1])
    replacement = rng.normal(loc=1.0, scale=1.0, size=shifted.shape) + direction
    shifted[:, :level] = replacement[:, :level]
    return shifted


def strict_c_index(t: np.ndarray, e: np.ndarray, risk: np.ndarray) -> float:
    """Reference-compatible concordance over strictly ordered event times.

    For each observed event, compare its predicted risk with all patients
    having strictly longer follow-up. Equal scores earn half credit. This
    matches the authors' comparison (same-time pairs are excluded).
    """
    times = np.asarray(t, dtype=float).reshape(-1)
    event_values = np.asarray(e, dtype=float).reshape(-1)
    if not np.isin(event_values, (0, 1)).all():
        raise ValueError("event must contain only 0 and 1")
    events = event_values.astype(bool)
    scores = np.asarray(risk, dtype=float).reshape(-1)
    if len(times) != len(events) or len(times) != len(scores):
        raise ValueError("event, duration, and score arrays must have equal lengths")
    if not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError("durations must be finite and positive")
    if not np.isfinite(scores).all():
        raise ValueError("risk scores must be finite")
    comparable = events[:, None] & (times[:, None] < times[None, :])
    denominator = int(comparable.sum())
    if not denominator:
        raise ValueError("C-index undefined: no strictly comparable pairs")
    difference = scores[:, None] - scores[None, :]
    correct = (comparable & (difference > 0)).sum()
    ties = (comparable & (difference == 0)).sum()
    return float((correct + 0.5 * ties) / denominator)


@dataclass(frozen=True)
class AUCDesign:
    """A fixed censoring reference and time grid for a held-out cohort."""

    reference: np.ndarray
    outcome: np.ndarray
    times: np.ndarray
    mode: str
    horizon: float | None

    def score(self, risk: np.ndarray) -> float:
        """Return scikit-survival's integrated cumulative/dynamic AUC."""
        cumulative_dynamic_auc = import_optional(
            "sksurv.metrics", "scikit-survival"
        ).cumulative_dynamic_auc

        scores = np.asarray(risk, dtype=np.float64).reshape(-1)
        if len(scores) != len(self.outcome) or not np.isfinite(scores).all():
            raise ValueError("invalid risk vector for the fixed AUC cohort")
        _, mean_auc = cumulative_dynamic_auc(
            self.reference, self.outcome, scores, self.times
        )
        if not np.isfinite(mean_auc):
            raise ValueError("integrated AUC is undefined for this time grid")
        return float(mean_auc)


def prepare_auc_design(
    t_train: np.ndarray,
    e_train: np.ndarray,
    t_eval: np.ndarray,
    e_eval: np.ndarray,
    mode: str = "train",
) -> AUCDesign:
    """Define a common, censor-aware AUC protocol before scoring any model.

    Args:
        t_train: Positive durations of training patients, in experiment units.
        e_train: Training event flags.
        t_eval: Positive held-out durations (same units).
        e_eval: Held-out event flags.
        mode: 'reference' uses the published code's evaluation-cohort
            censoring reference and ten interior time points. 'train' uses
            a training-derived censoring distribution with administrative
            censoring at the 90th percentile of training follow-up, to keep
            evaluation within supported follow-up. Both use the same grid
            for every model on that trial/split.

    Returns:
        AUCDesign ready to evaluate different risk scores.
    """
    Surv = import_optional("sksurv.util", "scikit-survival").Surv

    train_t = np.asarray(t_train, dtype=float).reshape(-1)
    train_e_values = np.asarray(e_train, dtype=float).reshape(-1)
    eval_t = np.asarray(t_eval, dtype=float).reshape(-1)
    eval_e_values = np.asarray(e_eval, dtype=float).reshape(-1)
    if not np.isin(train_e_values, (0, 1)).all() or not np.isin(
        eval_e_values, (0, 1)
    ).all():
        raise ValueError("AUC event indicators must be 0 or 1")
    train_e = train_e_values.astype(bool)
    eval_e = eval_e_values.astype(bool)
    if len(eval_t) != len(eval_e) or not len(eval_t) or not eval_e.any():
        raise ValueError("AUC requires a held-out cohort with an observed event")
    if len(train_t) != len(train_e) or not len(train_t):
        raise ValueError("AUC requires nonempty training outcomes")
    if (
        not np.isfinite(eval_t).all()
        or not np.isfinite(train_t).all()
        or (eval_t <= 0).any()
        or (train_t <= 0).any()
    ):
        raise ValueError("AUC durations must be finite and positive")

    horizon: float | None = None
    if mode == "reference":
        reference = Surv.from_arrays(event=eval_e, time=eval_t)
        times = eval_t.copy()
        events = eval_e.copy()
        lo, hi = times.min() + 0.5, times.max() - 0.5
    elif mode == "train":
        reference = Surv.from_arrays(event=train_e, time=train_t)
        horizon = float(
            min(np.quantile(train_t, 0.9), np.nextafter(train_t.max(), -np.inf))
        )
        # Do not delete longer-followed test patients. Beyond the supported
        # horizon they count as administratively right-censored controls.
        times = np.minimum(eval_t, horizon)
        events = eval_e & (eval_t <= horizon)
        lo, hi = np.quantile(times, (0.1, 0.9))
    else:
        raise ValueError("AUC mode must be 'train' or 'reference'")

    if not events.any() or times.min() >= times.max():
        raise ValueError("AUC undefined within the supported follow-up range")
    # Avoid evaluating a time before the first event or at/after the last
    # patient's follow-up. In reference mode retain the authors' grid unless
    # an endpoint would yield no cases or no controls.
    earliest_event = times[events].min()
    upper_limit = np.nextafter(times.max(), -np.inf)
    lo = max(float(lo), float(earliest_event), float(times.min()))
    hi = min(float(hi), float(upper_limit))
    if lo >= hi:
        lo = max(float(earliest_event), float(times.min()))
        hi = float(upper_limit)
    if lo >= hi:
        raise ValueError("AUC undefined: no time with both cases and controls")
    grid = np.linspace(lo, hi, min(10, len(np.unique(times))))
    outcome = Surv.from_arrays(event=events, time=times)
    return AUCDesign(reference, outcome, grid, mode, horizon)


@dataclass(frozen=True)
class CoxBaselineFit:
    """One fitted conventional Cox baseline and the actual elapsed time."""

    beta: np.ndarray
    seconds: float
    warning: str


def fit_cox_baselines(
    x: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[dict[str, CoxBaselineFit], dict[str, str]]:
    """Fit the four Cox baselines in the proposal on the same training data.

    Lifelines uses its normal Cox partial-likelihood implementation. Ridge,
    Lasso, and Elastic Net use the paper repository's penalizer 0.5 and
    L1 ratios 0, 1, and 0.5. Constant training columns receive zero
    coefficients. An unsuccessful unpenalized fit is never substituted with
    a regularized result.
    """
    CoxPHFitter = import_optional("lifelines", "lifelines").CoxPHFitter

    names = np.asarray(feature_names, dtype=str)
    keep = np.ptp(x, axis=0) > 0
    variants = {
        "Regular Cox": (0.0, 0.0),
        "Ridge Cox": (0.5, 0.0),
        "Lasso Cox": (0.5, 1.0),
        "Elastic-Net Cox": (0.5, 0.5),
    }
    fits: dict[str, CoxBaselineFit] = {}
    errors: dict[str, str] = {}
    if not keep.any():
        return fits, {name: "all training features are constant" for name in variants}
    frame = pd.DataFrame(x[:, keep], columns=names[keep])
    frame["duration"] = t
    frame["event"] = e.astype(int)
    for name, (penalty, ratio) in variants.items():
        started = perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fitted = CoxPHFitter(penalizer=penalty, l1_ratio=ratio)
                fitted.fit(frame, duration_col="duration", event_col="event")
            beta = np.zeros(x.shape[1], dtype=float)
            beta[keep] = fitted.params_.reindex(names[keep]).to_numpy(dtype=float)
            if not np.isfinite(beta).all():
                raise ValueError("Cox fitter returned nonfinite coefficients")
            messages = [str(item.message) for item in caught]
            if not keep.all():
                messages.append(f"constant features excluded: {names[~keep].tolist()}")
            fits[name] = CoxBaselineFit(
                beta, perf_counter() - started, " | ".join(messages)
            )
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return fits, errors
