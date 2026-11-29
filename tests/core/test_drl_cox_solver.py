# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Mathematical checks for the indexed, shared-logsumexp conic program."""

import numpy as np
import pytest
from scipy.special import logsumexp

from pyhealth.models._drl_cox_solver import (
    build_risk_constraints,
    drl_cox_objective,
    solve_drl_cox_path,
    validate_survival_arrays,
)


def cohort() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Five synthetic patients, censored risk-set members and tied durations."""
    x = np.array([[0.4, -0.4], [1.1, 0.2], [0.2, 0.5], [-0.7, 0.1], [0.1, 0.8]])
    return x, np.array([3.0, 5.0, 1.0, 3.0, 7.0]), np.array([1, 0, 1, 1, 0])


def dense_objective(x, duration, event, beta, alpha, epsilon, gamma, tie_mode):
    """Literal, independent definition; no precomputed indices or prefix sums."""
    order = np.argsort(-duration, kind="stable")
    times = duration[order]
    risk = x[order] @ beta
    losses = []
    for i, observed in enumerate(event[order]):
        if observed:
            stop = len(times) if gamma is None else min(len(times), i + gamma)
            candidates = []
            for k in range(i, stop):
                subset = (
                    risk[times >= times[k]]
                    if tie_mode == "inclusive"
                    else risk[:k + 1]
                )
                candidates.append(logsumexp(np.r_[risk[i], subset]) - risk[i]
                                  - alpha * (times[i] - times[k]))
            losses.append(max(candidates))
    return epsilon * np.linalg.norm(np.r_[beta, alpha]) + sum(losses) / len(times)


@pytest.mark.parametrize("gamma", [1, 3, 10, None])
@pytest.mark.parametrize("tie_mode", ["inclusive", "prefix"])
def test_objective_matches_literal_equation(gamma, tie_mode) -> None:
    x, t, e = cohort()
    b, alpha, epsilon = np.array([0.7, -0.2]), 0.25, 0.05
    expected = dense_objective(x, t, e, b, alpha, epsilon, gamma, tie_mode)
    actual = drl_cox_objective(x, t, e, b, alpha, epsilon, gamma, 2, tie_mode)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_censored_rows_and_tied_risk_sets() -> None:
    # One death and one censored patient at time 2; both belong to the risk set.
    x = np.zeros((2, 1))
    t, e = np.array([2.0, 2.0]), np.array([1, 0])
    actual = drl_cox_objective(x, t, e, [0.0], 0.0, 0.0, gamma=1)
    # The extra query exponential plus two risk-set members; divide by all n.
    assert actual == pytest.approx(np.log(3) / 2)
    constraints = build_risk_constraints(t, e, gamma=1)
    assert constraints.end.tolist() == [1]
    assert constraints.event_indices.tolist() == [0]


def test_window_monotonicity_at_fixed_parameters() -> None:
    x, t, e = cohort()
    values = [drl_cox_objective(x, t, e, [0.2, 0.1], 0.0, 0.01, gamma=g)
              for g in (1, 3, 5, None)]
    assert np.all(np.diff(values) >= -1e-12)
    assert values[-2] == pytest.approx(values[-1])
    with pytest.raises(ValueError, match="positive integer"):
        build_risk_constraints(t, e, gamma=0)
    with pytest.raises(ValueError, match="one event"):
        validate_survival_arrays(x, t, np.zeros(len(t)))


def test_conic_program_agrees_with_dense_formulation() -> None:
    """Independently construct literal exponential constraints on five patients."""
    cp = pytest.importorskip("cvxpy")
    if "CLARABEL" not in cp.installed_solvers():
        pytest.skip("CLARABEL is optional; install the drlcox extra")
    x, t, e = cohort()
    gamma, epsilon = 3, 0.1
    result = solve_drl_cox_path(x, t, e, [epsilon, 0.2], gamma=gamma)
    assert not result.errors, result.errors
    assert set(result.solutions) == {epsilon, 0.2}

    order = np.argsort(-t, kind="stable")
    xx, tt, ee = x[order], t[order], e[order]
    b, a = cp.Variable(xx.shape[1]), cp.Variable(nonneg=True)
    observed = np.flatnonzero(ee)
    s = cp.Variable(len(observed))
    constraints = []
    for owner, i in enumerate(observed):
        for k in range(i, min(i + gamma, len(tt))):
            risk = xx[tt >= tt[k]] @ b
            constraints.append(s[owner] >= cp.log_sum_exp(cp.hstack([xx[i] @ b, risk]))
                               - xx[i] @ b - a * (tt[i] - tt[k]))
    problem = cp.Problem(cp.Minimize(epsilon * cp.norm(cp.hstack([b, a]), 2)
                                    + cp.sum(s) / len(tt)), constraints)
    problem.solve(solver="CLARABEL")
    assert problem.status == cp.OPTIMAL
    fit = result.solutions[epsilon]
    assert fit.objective == pytest.approx(problem.value, abs=2e-5)
    assert fit.objective == pytest.approx(
        drl_cox_objective(x, t, e, fit.beta, fit.alpha, epsilon, gamma=gamma), abs=1e-10
    )
    assert fit.constraint_count == len(build_risk_constraints(t, e, gamma).owner)


@pytest.mark.parametrize("fail_count", [1, 2])
def test_solver_error_retries_without_warm_start(monkeypatch, fail_count) -> None:
    """Forced primary-solver failures exercise cold restart and SCS fallback."""
    cp = pytest.importorskip("cvxpy")
    if "CLARABEL" not in cp.installed_solvers():
        pytest.skip("CLARABEL is optional; install the drlcox extra")
    if fail_count == 2 and "SCS" not in cp.installed_solvers():
        pytest.skip("SCS fallback is optional")
    x, t, e = cohort()
    original = cp.Problem.solve
    calls = []

    def solve(problem, *args, **kwargs):
        calls.append((kwargs.get("solver"), kwargs.get("warm_start")))
        if len(calls) <= fail_count:
            raise cp.error.SolverError("simulated numerical failure")
        return original(problem, *args, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", solve)
    path = solve_drl_cox_path(x, t, e, [0.1], gamma=3)
    assert not path.errors, path.errors
    assert calls[:2] == [("CLARABEL", True), ("CLARABEL", False)]
    fit = path.solutions[0.1]
    assert len(fit.attempts) >= 2
    assert "simulated numerical failure" in fit.attempts[0]
    if fail_count == 2:
        assert calls[2] == ("SCS", False)
        assert fit.solver == "SCS"
    assert fit.objective == pytest.approx(
        drl_cox_objective(x, t, e, fit.beta, fit.alpha, 0.1, gamma=3), abs=1e-10
    )
