# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Numerical core for the Wasserstein DRL-Cox model of Jin et al. (2025).

This module is deliberately independent of PyTorch and PyHealth's dataset
classes. CVXPY is imported only when a fit is requested. The formulation is
Eq. (5) of https://arxiv.org/abs/2506.01348, with a cumulative-logsumexp
epigraph to share the risk-set calculation between constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any, Literal, Sequence

import numpy as np

TieMode = Literal["inclusive", "prefix"]


@dataclass(frozen=True)
class RiskConstraints:
    """Indices for the event-specific DRL epigraph constraints.

    All indices refer to patients sorted by decreasing observed duration.
    ``owner`` indexes an observed event's epigraph variable, not a patient ID.
    ``end`` is the inclusive last index of the candidate risk set.
    """

    order: np.ndarray
    event_indices: np.ndarray
    owner: np.ndarray
    patient: np.ndarray
    end: np.ndarray
    time_gap: np.ndarray


@dataclass(frozen=True)
class DRLCoxSolution:
    """A fitted coefficient vector and solver diagnostics for one radius."""

    beta: np.ndarray
    alpha: float
    epsilon: float
    objective: float
    solver_objective: float
    status: str
    solver: str
    seconds: float
    constraint_count: int
    attempts: tuple[str, ...] = ()


@dataclass(frozen=True)
class DRLCoxPath:
    """Successful solutions and explicit failures along an epsilon grid."""

    solutions: dict[float, DRLCoxSolution]
    errors: dict[float, str]
    seconds: float


def validate_survival_arrays(
    features: Any, duration: Any, event: Any, *, require_event: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert and validate a fixed-width, right-censored survival cohort.

    Args:
        features: Finite matrix of shape (patients, covariates).
        duration: Strictly positive observed follow-up times.
        event: Binary event indicators (1 = event, 0 = right censoring).
        require_event: Require an observed event for fitting.

    Returns:
        Float64 covariates, float64 times, and boolean event indicators.

    Raises:
        ValueError: For invalid dimensions, missing values, or outcomes.
    """
    x = np.asarray(features, dtype=np.float64)
    t = np.asarray(duration, dtype=np.float64).reshape(-1)
    e = np.asarray(event, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError("features must have shape (n_samples, n_features)")
    if len(t) == 0 or len(x) != len(t) or len(t) != len(e):
        raise ValueError("features, duration, and event need the same nonzero size")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("duration must be finite and strictly positive")
    if not np.isin(e, (0.0, 1.0)).all():
        raise ValueError("event must contain only 0 (censored) or 1 (observed)")
    if require_event and (len(t) < 2 or not e.any()):
        raise ValueError("fitting requires at least two patients and one event")
    return x, t, e.astype(bool)


def validate_config(gamma: int | None, q: float, tie_mode: str) -> None:
    """Validate the constraint window, dual norm, and handling of time ties."""
    if gamma is not None and (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, np.integer))
        or gamma < 1
    ):
        raise ValueError("gamma must be a positive integer or None (full program)")
    if q not in (1, 2, np.inf):
        raise ValueError("q must be 1, 2, or infinity")
    if tie_mode not in ("inclusive", "prefix"):
        raise ValueError("tie_mode must be 'inclusive' or 'prefix'")


def build_risk_constraints(
    duration: Any,
    event: Any,
    gamma: int | None = 3,
    tie_mode: TieMode = "inclusive",
) -> RiskConstraints:
    """Construct the candidate risk sets used in the paper's Eq. (5).

    ``gamma`` retains candidates k = i, ..., min(i + gamma - 1, n - 1).
    Censored patients contribute to risk sets but have no event-specific
    epigraph term. In inclusive mode all observations tied at a candidate
    follow-up time are included in that candidate's risk set, as in Eq. (3).
    Prefix mode follows the published reference code's index-based risk set.

    Args:
        duration: Observed follow-up times, before sorting.
        event: Binary right-censoring indicators.
        gamma: Positive window size, or None for all candidates.
        tie_mode: Inclusive (tie-aware) or prefix (reference-compatible).

    Returns:
        Sorted row order and flattened risk-set constraint indices.
    """
    validate_config(gamma, 2, tie_mode)
    t0 = np.asarray(duration, dtype=np.float64).reshape(-1)
    e0 = np.asarray(event, dtype=np.float64).reshape(-1)
    _, t0, e0 = validate_survival_arrays(
        np.zeros((len(t0), 1)), t0, e0
    )
    order = np.argsort(-t0, kind="stable")
    t = t0[order]
    event_indices = np.flatnonzero(e0[order])
    n = len(t)
    stops = (
        np.full(len(event_indices), n, dtype=np.int64)
        if gamma is None
        else np.minimum(n, event_indices + gamma)
    )
    lengths = stops - event_indices
    owner = np.repeat(np.arange(len(event_indices)), lengths)
    patient = event_indices[owner]
    candidate = np.concatenate(
        [np.arange(i, stop) for i, stop in zip(event_indices, stops)]
    )
    if tie_mode == "inclusive":
        end = np.searchsorted(-t, -t[candidate], side="right") - 1
    else:
        end = candidate
    return RiskConstraints(
        order=order,
        event_indices=event_indices,
        owner=owner,
        patient=patient,
        end=end,
        time_gap=t[patient] - t[candidate],
    )


def _objective_from_indices(
    sorted_features: np.ndarray,
    indices: RiskConstraints,
    beta: np.ndarray,
    alpha: float,
    epsilon: float,
    q: float,
) -> float:
    """Evaluate Eq. (5) directly, without using CVXPY or auxiliary variables."""
    scores = sorted_features @ beta
    prefix = np.logaddexp.accumulate(scores)
    loss = (
        np.logaddexp(scores[indices.patient], prefix[indices.end])
        - scores[indices.patient]
        - alpha * indices.time_gap
    )
    worst = np.full(len(indices.event_indices), -np.inf)
    np.maximum.at(worst, indices.owner, loss)
    norm = np.linalg.norm(np.r_[beta, alpha], ord=q)
    return float(epsilon * norm + worst.sum() / len(sorted_features))


def drl_cox_objective(
    features: Any,
    duration: Any,
    event: Any,
    beta: Any,
    alpha: float,
    epsilon: float,
    gamma: int | None = 3,
    q: float = 2,
    tie_mode: TieMode = "inclusive",
) -> float:
    """Numerically evaluate the reduced DRL-Cox objective at fixed parameters.

    The event loss contains the extra query-patient exponential in Eq. (3);
    the empirical loss is divided by all patients (including censored ones).
    This is useful for checking the optimum returned by a conic solver.

    Args:
        features: Covariate matrix.
        duration: Positive follow-up times.
        event: Event indicators.
        beta: Cox log-risk coefficients.
        alpha: Nonnegative duration-transport coefficient.
        epsilon: Nonnegative Wasserstein ambiguity radius.
        gamma: Constraint window, or None for the full program.
        q: Dual norm (1, 2, or infinity).
        tie_mode: Risk-set handling for tied follow-up times.

    Returns:
        Objective value with the epigraph variables minimized analytically.
    """
    x, t, e = validate_survival_arrays(features, duration, event)
    validate_config(gamma, q, tie_mode)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    if len(b) != x.shape[1] or not np.isfinite(b).all():
        raise ValueError("beta must be finite and match the feature dimension")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    indices = build_risk_constraints(t, e, gamma, tie_mode)
    return _objective_from_indices(x[indices.order], indices, b, alpha, epsilon, q)


def _require_cvxpy(solver: str) -> Any:
    """Import the optional optimization backend and check the requested solver."""
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError(
            "DRL-Cox fitting requires cvxpy; install it with "
            "'pip install cvxpy clarabel'."
        ) from exc
    installed = cp.installed_solvers()
    if solver.upper() not in installed:
        package = {"CLARABEL": "clarabel", "SCS": "scs"}.get(solver.upper())
        hint = (
            f"Install it with 'pip install {package}'."
            if package is not None
            else "Install a compatible solver or use CLARABEL ('pip install clarabel')."
        )
        raise ImportError(
            f"CVXPY solver {solver.upper()!r} is not installed. {hint} "
            f"Available solvers: {installed}"
        )
    return cp


def _build_conic_problem(
    cp: Any, x_sorted: np.ndarray, indices: RiskConstraints, q: float
) -> tuple[Any, Any, Any, Any]:
    """Build the shared epigraph and return its problem and fit variables.

    Keeping the backend-specific construction separate allows the retry and
    objective-verification logic to be tested without importing CVXPY.
    """
    n, d = x_sorted.shape
    beta = cp.Variable(d, name="beta")
    alpha = cp.Variable(nonneg=True, name="alpha")
    risk_log = cp.Variable(n, name="log_cumulative_risk")
    slack = cp.Variable(len(indices.event_indices), nonneg=True, name="event_slack")
    radius = cp.Parameter(nonneg=True, name="epsilon")
    scores = x_sorted @ beta

    constraints = [risk_log[0] == scores[0]]
    if n > 1:
        previous_and_current = cp.vstack([risk_log[:-1], scores[1:]])
        constraints.append(cp.log_sum_exp(previous_and_current, axis=0) <= risk_log[1:])

    event_scores = scores[indices.patient]
    two_terms = cp.vstack([event_scores, risk_log[indices.end]])
    robust_loss = (
        cp.log_sum_exp(two_terms, axis=0)
        - event_scores
        - cp.multiply(indices.time_gap, alpha)
    )
    constraints.append(robust_loss <= slack[indices.owner])
    objective = radius * cp.norm(cp.hstack([beta, alpha]), p=q) + cp.sum(slack) / n
    problem = cp.Problem(cp.Minimize(objective), constraints)
    return problem, beta, alpha, radius


def solve_drl_cox_path(
    features: Any,
    duration: Any,
    event: Any,
    epsilons: Sequence[float],
    *,
    gamma: int | None = 3,
    q: float = 2,
    tie_mode: TieMode = "inclusive",
    solver: str = "CLARABEL",
    solver_options: dict[str, Any] | None = None,
    objective_tolerance: float = 5e-3,
) -> DRLCoxPath:
    """Solve the paper's exponential-cone program for multiple radii.

    Instead of re-expanding a long logsumexp for each (i, k), introduce
    r[k] >= logsumexp(r[k-1], x[k] @ beta). The event constraint then is
    s[i] >= logaddexp(x[i] @ beta, r[k]) - x[i] @ beta - alpha*(t[i]-t[k]).
    Since these constraints are nondecreasing in r, setting every r to its
    true cumulative logsumexp is feasible and is never worse. This is an
    equivalent epigraph, not a different loss or a stochastic approximation.
    With fixed gamma it uses O(n + gamma*n) two-argument exponential cones.

    Args:
        features: Full training-set feature matrix.
        duration: Full training-set positive follow-up durations.
        event: Full training-set event indicators.
        epsilons: Candidate nonnegative ambiguity radii.
        gamma: Retained candidate count per event; None retains all.
        q: Dual norm (1, 2, or infinity).
        tie_mode: Inclusive ties or source-compatible sorted prefixes.
        solver: Installed CVXPY exponential-cone solver (e.g. CLARABEL, SCS).
        solver_options: Additional keyword arguments for the solver.
        objective_tolerance: Relative tolerance for an independent objective
            check. Poor or nonfinite solutions are not returned as valid fits.

    Numerical recovery:
        Retry an unsuccessful or inaccurate fit without warm starting. For
        CLARABEL, use a more conservative interior-point step for this retry.
        If neither attempt produces a verified solution, try SCS when it is
        installed. Preserve the actual solver status and every attempt, and
        include all retries in the reported time. No objective or training
        data are changed by a retry.

    Returns:
        Successful fits, failed radii with their reasons, and elapsed seconds.

    Raises:
        ImportError: If CVXPY or the requested solver is unavailable.
        ValueError: For invalid training arrays or configuration.
    """
    x, t, e = validate_survival_arrays(features, duration, event)
    validate_config(gamma, q, tie_mode)
    try:
        radii = sorted(set(float(v) for v in epsilons), reverse=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("epsilons must be a sequence of real numbers") from exc
    if not radii or any(not np.isfinite(v) or v < 0 for v in radii):
        raise ValueError("supply at least one finite, nonnegative epsilon")
    if not np.isfinite(objective_tolerance) or objective_tolerance <= 0:
        raise ValueError("objective_tolerance must be finite and positive")
    solver = solver.upper()
    cp = _require_cvxpy(solver)
    options = dict(solver_options or {})
    if "solver" in options or "warm_start" in options:
        raise ValueError("set solver separately; warm_start is managed internally")
    cold_options = dict(options)
    if solver == "CLARABEL":
        cold_options.setdefault("max_iter", 400)
        cold_options.setdefault("max_step_fraction", 0.9)
    attempts = [(solver, True, options), (solver, False, cold_options)]
    if solver == "CLARABEL" and "SCS" in cp.installed_solvers():
        attempts.append(("SCS", False, {"eps": 1e-5, "max_iters": 50000}))

    started = perf_counter()
    indices = build_risk_constraints(t, e, gamma, tie_mode)
    x_sorted = x[indices.order]
    problem, beta, alpha, radius = _build_conic_problem(cp, x_sorted, indices, q)
    if not problem.is_dcp():
        raise RuntimeError("internal error: DRL-Cox formulation is not convex")

    solutions: dict[float, DRLCoxSolution] = {}
    errors: dict[float, str] = {}
    for epsilon in radii:
        radius.value = epsilon
        fit_started = perf_counter()
        candidates: list[DRLCoxSolution] = []
        notes: list[str] = []
        for actual_solver, warm_start, attempt_options in attempts:
            # If the primary solver has returned a valid approximate fit,
            # avoid a potentially expensive cross-solver fallback.
            if actual_solver != solver and candidates:
                break
            label = f"{actual_solver} ({'warm' if warm_start else 'cold'})"
            try:
                problem.solve(
                    solver=actual_solver, warm_start=warm_start, **attempt_options
                )
                if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                    raise RuntimeError(f"solver returned status {problem.status!r}")
                if beta.value is None or alpha.value is None or problem.value is None:
                    raise RuntimeError("solver did not return a primal solution")
                coefficient = np.asarray(beta.value, dtype=np.float64)
                coefficient = coefficient.reshape(-1).copy()
                alpha_value = max(float(alpha.value), 0.0)
                reported = float(problem.value)
                checked = _objective_from_indices(
                    x_sorted, indices, coefficient, alpha_value, epsilon, q
                )
                if not (
                    np.isfinite(coefficient).all()
                    and np.isfinite(alpha_value)
                    and np.isfinite(reported)
                    and np.isfinite(checked)
                ):
                    raise RuntimeError("solver returned nonfinite values")
                tolerance = objective_tolerance * max(1.0, abs(checked))
                if abs(checked - reported) > tolerance:
                    raise RuntimeError(
                        f"objective verification failed: direct={checked:.8g}, "
                        f"solver={reported:.8g}"
                    )
                notes.append(f"{label}: {problem.status}")
                candidates.append(DRLCoxSolution(
                    beta=coefficient,
                    alpha=alpha_value,
                    epsilon=epsilon,
                    objective=checked,
                    solver_objective=reported,
                    status=str(problem.status),
                    solver=actual_solver,
                    seconds=0.0,  # Set to the complete elapsed time below.
                    constraint_count=len(indices.owner),
                ))
                if problem.status == cp.OPTIMAL:
                    break
            except (cp.error.SolverError, RuntimeError, ValueError) as exc:
                notes.append(f"{label}: {type(exc).__name__}: {exc}")

        if candidates:
            # Prefer a solver-reported optimal solution. If all acceptable
            # candidates are approximate, keep the best direct objective.
            best = min(candidates, key=lambda fit: (
                fit.status != cp.OPTIMAL, fit.objective
            ))
            solutions[epsilon] = replace(
                best, seconds=perf_counter() - fit_started, attempts=tuple(notes)
            )
        else:
            errors[epsilon] = " | ".join(notes)

    return DRLCoxPath(solutions, errors, perf_counter() - started)
