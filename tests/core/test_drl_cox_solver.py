# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Mathematical checks for the indexed, shared-logsumexp conic program."""

from typing import Any
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp

from pyhealth.models._drl_cox_solver import (
    TieMode,
    build_risk_constraints,
    drl_cox_objective,
    solve_drl_cox_path,
    validate_survival_arrays,
)


def cohort() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Five synthetic patients, censored risk-set members and tied durations."""
    x = np.array([[0.4, -0.4], [1.1, 0.2], [0.2, 0.5], [-0.7, 0.1], [0.1, 0.8]])
    return x, np.array([3.0, 5.0, 1.0, 3.0, 7.0]), np.array([1, 0, 1, 1, 0])


def dense_objective(
    x: np.ndarray, duration: np.ndarray, event: np.ndarray, beta: np.ndarray,
    alpha: float, epsilon: float, gamma: int | None, tie_mode: TieMode,
) -> float:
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
                candidates.append(
                    logsumexp(np.r_[risk[i], subset]) - risk[i]
                    - alpha * (times[i] - times[k])
                )
            losses.append(max(candidates))
    return float(
        epsilon * np.linalg.norm(np.r_[beta, alpha]) + sum(losses) / len(times)
    )


class TestDRLCoxSolver(unittest.TestCase):
    """Check the objective, convex formulation, and numerical recovery."""

    def _assert_objective_matches_literal(
        self, gamma: int | None, tie_mode: TieMode
    ) -> None:
        x, t, e = cohort()
        b, alpha, epsilon = np.array([0.7, -0.2]), 0.25, 0.05
        expected = dense_objective(x, t, e, b, alpha, epsilon, gamma, tie_mode)
        actual = drl_cox_objective(x, t, e, b, alpha, epsilon, gamma, 2, tie_mode)
        self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_objective_matches_literal_inclusive_1(self) -> None:
        """Inclusive risk sets, single candidate."""
        self._assert_objective_matches_literal(1, "inclusive")

    def test_objective_matches_literal_inclusive_3(self) -> None:
        """Inclusive risk sets, three candidates."""
        self._assert_objective_matches_literal(3, "inclusive")

    def test_objective_matches_literal_inclusive_10(self) -> None:
        """Inclusive risk sets, window exceeding the cohort size."""
        self._assert_objective_matches_literal(10, "inclusive")

    def test_objective_matches_literal_inclusive_full(self) -> None:
        """Inclusive risk sets, all candidates."""
        self._assert_objective_matches_literal(None, "inclusive")

    def test_objective_matches_literal_prefix_1(self) -> None:
        """Reference-prefix risk sets, single candidate."""
        self._assert_objective_matches_literal(1, "prefix")

    def test_objective_matches_literal_prefix_3(self) -> None:
        """Reference-prefix risk sets, three candidates."""
        self._assert_objective_matches_literal(3, "prefix")

    def test_objective_matches_literal_prefix_10(self) -> None:
        """Reference-prefix risk sets, window exceeding the cohort size."""
        self._assert_objective_matches_literal(10, "prefix")

    def test_objective_matches_literal_prefix_full(self) -> None:
        """Reference-prefix risk sets, all candidates."""
        self._assert_objective_matches_literal(None, "prefix")

    def test_censored_rows_and_tied_risk_sets(self) -> None:
        """A censored patient tied with an event remains in its risk set."""
        x = np.zeros((2, 1))
        t, e = np.array([2.0, 2.0]), np.array([1, 0])
        actual = drl_cox_objective(x, t, e, [0.0], 0.0, 0.0, gamma=1)
        # Extra query exponential plus two risk-set members; divide by all n.
        self.assertAlmostEqual(actual, np.log(3) / 2)
        constraints = build_risk_constraints(t, e, gamma=1)
        self.assertEqual(constraints.end.tolist(), [1])
        self.assertEqual(constraints.event_indices.tolist(), [0])

    def test_window_monotonicity_at_fixed_parameters(self) -> None:
        """Retaining additional constraints cannot reduce the fixed objective."""
        x, t, e = cohort()
        values = [
            drl_cox_objective(x, t, e, [0.2, 0.1], 0.0, 0.01, gamma=g)
            for g in (1, 3, 5, None)
        ]
        self.assertTrue(np.all(np.diff(values) >= -1e-12))
        self.assertAlmostEqual(values[-2], values[-1])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            build_risk_constraints(t, e, gamma=0)
        with self.assertRaisesRegex(ValueError, "one event"):
            validate_survival_arrays(x, t, np.zeros(len(t)))

    def _require_conic_solver(self) -> Any:
        """Skip dependency-specific checks when the optional extra is absent."""
        try:
            import cvxpy as cp
        except ImportError:
            self.skipTest("CVXPY is optional; install the drlcox extra")
        if "CLARABEL" not in cp.installed_solvers():
            self.skipTest("CLARABEL is optional; install the drlcox extra")
        return cp

    def test_conic_program_agrees_with_dense_formulation(self) -> None:
        """Independently construct literal constraints on five patients."""
        cp = self._require_conic_solver()
        x, t, e = cohort()
        gamma, epsilon = 3, 0.1
        result = solve_drl_cox_path(x, t, e, [epsilon, 0.2], gamma=gamma)
        self.assertFalse(result.errors, result.errors)
        self.assertEqual(set(result.solutions), {epsilon, 0.2})

        order = np.argsort(-t, kind="stable")
        xx, tt, ee = x[order], t[order], e[order]
        b, a = cp.Variable(xx.shape[1]), cp.Variable(nonneg=True)
        observed = np.flatnonzero(ee)
        s = cp.Variable(len(observed))
        constraints = []
        for owner, i in enumerate(observed):
            for k in range(i, min(i + gamma, len(tt))):
                risk = xx[tt >= tt[k]] @ b
                constraints.append(
                    s[owner] >= cp.log_sum_exp(cp.hstack([xx[i] @ b, risk]))
                    - xx[i] @ b - a * (tt[i] - tt[k])
                )
        problem = cp.Problem(
            cp.Minimize(epsilon * cp.norm(cp.hstack([b, a]), 2) + cp.sum(s) / len(tt)),
            constraints,
        )
        problem.solve(solver="CLARABEL")
        self.assertEqual(problem.status, cp.OPTIMAL)
        fit = result.solutions[epsilon]
        self.assertAlmostEqual(fit.objective, problem.value, delta=2e-5)
        self.assertAlmostEqual(
            fit.objective,
            drl_cox_objective(x, t, e, fit.beta, fit.alpha, epsilon, gamma=gamma),
            delta=1e-10,
        )
        self.assertEqual(
            fit.constraint_count, len(build_risk_constraints(t, e, gamma).owner)
        )

    def _assert_solver_retries(self, fail_count: int) -> None:
        """Force primary-solver failures and verify cold restart/fallback."""
        cp = self._require_conic_solver()
        if fail_count == 2 and "SCS" not in cp.installed_solvers():
            self.skipTest("SCS fallback is optional")
        x, t, e = cohort()
        original = cp.Problem.solve
        calls = []

        def solve(problem: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append((kwargs.get("solver"), kwargs.get("warm_start")))
            if len(calls) <= fail_count:
                raise cp.error.SolverError("simulated numerical failure")
            return original(problem, *args, **kwargs)

        with patch.object(cp.Problem, "solve", new=solve):
            path = solve_drl_cox_path(x, t, e, [0.1], gamma=3)
        self.assertFalse(path.errors, path.errors)
        self.assertEqual(calls[:2], [("CLARABEL", True), ("CLARABEL", False)])
        fit = path.solutions[0.1]
        self.assertGreaterEqual(len(fit.attempts), 2)
        self.assertIn("simulated numerical failure", fit.attempts[0])
        if fail_count == 2:
            self.assertEqual(calls[2], ("SCS", False))
            self.assertEqual(fit.solver, "SCS")
        self.assertAlmostEqual(
            fit.objective,
            drl_cox_objective(x, t, e, fit.beta, fit.alpha, 0.1, gamma=3),
            delta=1e-10,
        )

    def test_solver_error_retries_without_warm_start_1(self) -> None:
        """A single primary-solver error triggers a cold restart."""
        self._assert_solver_retries(1)

    def test_solver_error_retries_without_warm_start_2(self) -> None:
        """Two primary-solver errors trigger the optional SCS fallback."""
        self._assert_solver_retries(2)
