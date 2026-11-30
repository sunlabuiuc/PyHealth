# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Tests for the DRL-Cox objective, solver validation, and numerical recovery."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.special import logsumexp

from pyhealth.models import _drl_cox_solver as backend
from pyhealth.models._drl_cox_solver import (
    build_risk_constraints,
    drl_cox_objective,
    solve_drl_cox_path,
    validate_survival_arrays,
)


def cohort() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Five synthetic patients with tied times and censored risk-set members."""
    x = np.array([[0.4, -0.4], [1.1, 0.2], [0.2, 0.5], [-0.7, 0.1], [0.1, 0.8]])
    return x, np.array([3.0, 5.0, 1.0, 3.0, 7.0]), np.array([1, 0, 1, 1, 0])


def dense_objective(x, duration, event, beta, alpha, epsilon, gamma, tie_mode, q=2):
    """Literal independent definition with no shared indices or prefix sums."""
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
                    else risk[: k + 1]
                )
                candidates.append(
                    logsumexp(np.r_[risk[i], subset])
                    - risk[i]
                    - alpha * (times[i] - times[k])
                )
            losses.append(max(candidates))
    norm = np.linalg.norm(np.r_[beta, alpha], ord=q)
    return epsilon * norm + sum(losses) / len(times)


class FakeSolverError(Exception):
    """A simulated numerical solver failure."""


@contextmanager
def mock_conic_backend(replies, installed=("CLARABEL", "SCS"), convex=True):
    """Replace only the conic backend; leave real objective checks and retries in use.

    Successful mock answers report the independently computed literal objective.
    Tests can instead supply a bad status, missing primal values, bad objective,
    or an exception. No optional optimization package is imported.
    """
    cp = SimpleNamespace(
        installed_solvers=lambda: list(installed),
        OPTIMAL="optimal",
        OPTIMAL_INACCURATE="optimal_inaccurate",
        error=SimpleNamespace(SolverError=FakeSolverError),
    )
    beta, alpha, radius = (SimpleNamespace(value=None) for _ in range(3))
    problem = Mock()
    problem.is_dcp.return_value = convex
    answers = iter(replies)
    x, t, e = cohort()

    def solve(**kwargs):
        reply = next(answers)
        if isinstance(reply, Exception):
            raise reply
        problem.status = reply.get("status", "optimal")
        beta.value = reply.get("beta", np.array([0.7, -0.2]))
        alpha.value = reply.get("alpha", 0.25)
        if "objective" in reply:
            problem.value = reply["objective"]
        else:
            problem.value = dense_objective(
                x, t, e, beta.value, max(float(alpha.value), 0.0),
                radius.value, 3, "inclusive",
            )

    problem.solve.side_effect = solve
    with patch.dict(sys.modules, {"cvxpy": cp}), patch.object(
        backend, "_build_conic_problem", return_value=(problem, beta, alpha, radius)
    ) as build:
        yield problem, build


def require_clarabel(test: unittest.TestCase):
    """Keep real conic integration tests available when the solver is installed."""
    try:
        import cvxpy as cp
    except ImportError:
        test.skipTest("Install cvxpy and clarabel for conic integration tests")
    if "CLARABEL" not in cp.installed_solvers():
        test.skipTest("Install clarabel for conic integration tests")
    return cp


class TestDRLCoxObjective(unittest.TestCase):
    def test_objective_matches_literal_equation(self):
        """Check both tie conventions, finite/full windows and all dual norms."""
        x, t, e = cohort()
        b, alpha, epsilon = np.array([0.7, -0.2]), 0.25, 0.05
        for gamma in (1, 3, 10, None):
            for tie_mode in ("inclusive", "prefix"):
                for q in (1, 2, np.inf):
                    with self.subTest(gamma=gamma, tie_mode=tie_mode, q=q):
                        expected = dense_objective(
                            x, t, e, b, alpha, epsilon, gamma, tie_mode, q
                        )
                        actual = drl_cox_objective(
                            x, t, e, b, alpha, epsilon, gamma, q, tie_mode
                        )
                        self.assertAlmostEqual(actual, expected, places=12)

    def test_censored_rows_and_tied_risk_sets(self):
        """Include both equal-time subjects but only one event term."""
        t, e = [2.0, 2.0], [1, 0]
        actual = drl_cox_objective(np.zeros((2, 1)), t, e, [0.0], 0.0, 0.0, gamma=1)
        self.assertAlmostEqual(actual, np.log(3) / 2)
        indices = build_risk_constraints(t, e, gamma=1)
        self.assertEqual(indices.end.tolist(), [1])
        self.assertEqual(indices.event_indices.tolist(), [0])

    def test_window_monotonicity_at_fixed_parameters(self):
        """A larger candidate set cannot reduce its worst-case loss."""
        x, t, e = cohort()
        values = [
            drl_cox_objective(x, t, e, [0.2, 0.1], 0.0, 0.01, gamma=g)
            for g in (1, 3, 5, None)
        ]
        self.assertTrue(np.all(np.diff(values) >= -1e-12))
        self.assertAlmostEqual(values[-2], values[-1])

    def test_invalid_survival_arrays(self):
        """Reject malformed cohorts and allow all-censored prediction inputs."""
        invalid = [
            ([1, 2], [1, 2], [1, 0], "shape"),
            (np.empty((2, 0)), [1, 2], [1, 0], "shape"),
            ([[1], [2]], [1], [1], "same nonzero size"),
            ([[np.nan], [2]], [1, 2], [1, 0], "finite"),
            ([[1], [2]], [0, 2], [1, 0], "positive"),
            ([[1], [2]], [1, 2], [2, 0], "only 0"),
            ([[1], [2]], [1, 2], [0, 0], "one event"),
            ([[1]], [1], [1], "two patients"),
        ]
        for x, t, e, message in invalid:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                validate_survival_arrays(x, t, e)
        _, _, events = validate_survival_arrays([[1]], [1], [0], require_event=False)
        self.assertEqual(events.tolist(), [False])
        self.assertEqual(events.dtype, np.bool_)

    def test_invalid_configuration_and_coefficients(self):
        """Validate the window, norm, ties, and every parameter of the objective."""
        x, t, e = cohort()
        for kwargs, message in (
            ({"gamma": False}, "positive integer"),
            ({"gamma": 0}, "positive integer"),
            ({"gamma": 1.5}, "positive integer"),
            ({"q": 3}, "infinity"),
            ({"tie_mode": "bad"}, "tie_mode"),
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, message),
            ):
                drl_cox_objective(x, t, e, [0.2, 0.1], 0.0, 0.01, **kwargs)
        for b, alpha, eps, message in (
            ([0.1], 0, 0.1, "beta"),
            ([np.inf, 0.1], 0, 0.1, "beta"),
            ([0.2, 0.1], -1, 0.1, "alpha"),
            ([0.2, 0.1], np.nan, 0.1, "alpha"),
            ([0.2, 0.1], 0, -1, "epsilon"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                drl_cox_objective(x, t, e, b, alpha, eps)


class TestDRLCoxSolver(unittest.TestCase):
    def test_missing_optional_packages(self):
        """The default installation needs no CVXPY until fitting is requested."""
        x, t, e = cohort()
        with patch.dict(sys.modules, {"cvxpy": None}):
            with self.assertRaisesRegex(ImportError, "pip install cvxpy clarabel"):
                solve_drl_cox_path(x, t, e, [0.1])
        with mock_conic_backend([], installed=()):
            for solver, package in (
                ("clarabel", "clarabel"), ("SCS", "scs"), ("other", "clarabel")
            ):
                with (
                    self.subTest(solver=solver),
                    self.assertRaisesRegex(ImportError, f"pip install {package}"),
                ):
                    solve_drl_cox_path(x, t, e, [0.1], solver=solver)

    def test_invalid_solver_arguments(self):
        """Reject malformed radii/tolerances before making a solver call."""
        x, t, e = cohort()
        for radii, message in (
            ([None], "sequence"), ([], "epsilon"), ([-1], "epsilon"),
            ([np.inf], "epsilon"),
        ):
            with self.subTest(radii=radii), self.assertRaisesRegex(ValueError, message):
                solve_drl_cox_path(x, t, e, radii)
        with self.assertRaisesRegex(ValueError, "objective_tolerance"):
            solve_drl_cox_path(x, t, e, [0.1], objective_tolerance=0)
        with mock_conic_backend([]):
            for options in ({"solver": "CLARABEL"}, {"warm_start": True}):
                with (
                    self.subTest(options=options),
                    self.assertRaisesRegex(ValueError, "managed internally"),
                ):
                    solve_drl_cox_path(x, t, e, [0.1], solver_options=options)
        with mock_conic_backend([], convex=False):
            with self.assertRaisesRegex(RuntimeError, "not convex"):
                solve_drl_cox_path(x, t, e, [0.1])

    def test_solver_error_retries_without_warm_start(self):
        """Exercise cold restart and cross-solver fallback without CVXPY."""
        x, t, e = cohort()
        for fail_count in (1, 2):
            with self.subTest(fail_count=fail_count), mock_conic_backend(
                [FakeSolverError("simulated numerical failure")] * fail_count + [{}]
            ) as (problem, build):
                path = solve_drl_cox_path(
                    x, t, e, [0.1], solver_options={"max_iter": 50}
                )
                self.assertFalse(path.errors)
                fit = path.solutions[0.1]
                calls = [call.kwargs for call in problem.solve.call_args_list]
                expected = [("CLARABEL", True), ("CLARABEL", False), ("SCS", False)]
                self.assertEqual(
                    [(c["solver"], c["warm_start"]) for c in calls],
                    expected[:fail_count + 1],
                )
                self.assertEqual(calls[1]["max_iter"], 50)
                self.assertEqual(calls[1]["max_step_fraction"], 0.9)
                self.assertIn("simulated numerical failure", fit.attempts[0])
                self.assertEqual(fit.solver, calls[-1]["solver"])
                self.assertAlmostEqual(
                    fit.objective, drl_cox_objective(x, t, e, fit.beta, fit.alpha, 0.1)
                )
                indices = build_risk_constraints(t, e, 3)
                self.assertEqual(fit.constraint_count, len(indices.owner))
                self.assertGreaterEqual(fit.seconds, 0)
                build.assert_called_once()
                np.testing.assert_array_equal(build.call_args.args[1], x[indices.order])

    def test_alternate_solver(self):
        """A requested non-default solver does not receive CLARABEL options."""
        x, t, e = cohort()
        with mock_conic_backend([FakeSolverError("retry"), {}], installed=("SCS",)) as (
            problem, _
        ):
            path = solve_drl_cox_path(x, t, e, [0.1], solver="scs")
        self.assertEqual(path.solutions[0.1].solver, "SCS")
        self.assertEqual(problem.solve.call_count, 2)
        self.assertEqual(
            problem.solve.call_args.kwargs, {"solver": "SCS", "warm_start": False}
        )

    def test_solver_rejects_bad_solutions_and_records_failed_radii(self):
        """Reject infeasible, missing, nonfinite, and inconsistent solver outputs."""
        x, t, e = cohort()
        replies = [
            {"objective": 999.0}, {"status": "infeasible"}, {},
            {"beta": None, "objective": 1.0},
            {"beta": [np.nan, 0.2], "objective": 1.0},
            FakeSolverError("fallback failed"),
        ]
        with (
            mock_conic_backend(replies) as (problem, build),
            np.errstate(invalid="ignore"),
        ):
            path = solve_drl_cox_path(x, t, e, [0.1, 0.2, 0.1])
        self.assertEqual(set(path.solutions), {0.2})
        self.assertEqual(set(path.errors), {0.1})
        fit = path.solutions[0.2]
        self.assertIn("objective verification failed", fit.attempts[0])
        self.assertIn("infeasible", fit.attempts[1])
        self.assertIn("primal solution", path.errors[0.1])
        self.assertIn("nonfinite", path.errors[0.1])
        self.assertIn("fallback failed", path.errors[0.1])
        self.assertEqual(problem.solve.call_count, 6)
        self.assertGreaterEqual(path.seconds, fit.seconds)
        build.assert_called_once()

    def test_solver_preserves_status_and_selects_best_verified_candidate(self):
        """Prefer optimal fits, then the best verified approximate objective."""
        x, t, e = cohort()
        # The two approximate candidates have different direct objectives.
        b1, b2 = np.array([0.0, 0.0]), np.array([0.7, -0.2])
        a = 0.25
        for status in ("optimal", "optimal_inaccurate"):
            with self.subTest(status=status), mock_conic_backend([
                {"status": "optimal_inaccurate", "beta": b1, "alpha": a},
                {"status": status, "beta": b2, "alpha": a},
            ]) as (problem, _):
                fit = solve_drl_cox_path(x, t, e, [0.1]).solutions[0.1]
                expected = b2
                if status == "optimal_inaccurate":
                    expected = min(
                        (b1, b2), key=lambda b: drl_cox_objective(x, t, e, b, a, 0.1)
                    )
                np.testing.assert_array_equal(fit.beta, expected)
                self.assertEqual(fit.status, status)
                self.assertEqual(problem.solve.call_count, 2)  # No SCS fallback.

    def test_conic_program_agrees_with_dense_formulation(self):
        """Compare actual conic solutions when CVXPY and CLARABEL are installed."""
        cp = require_clarabel(self)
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
        objective = epsilon * cp.norm(cp.hstack([b, a]), 2) + cp.sum(s) / len(tt)
        problem = cp.Problem(cp.Minimize(objective), constraints)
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

    def test_real_solver_recovery(self):
        """Keep an integration check that really solves after forced failures."""
        cp = require_clarabel(self)
        x, t, e = cohort()
        original = cp.Problem.solve
        fail_counts = (1, 2) if "SCS" in cp.installed_solvers() else (1,)
        for fail_count in fail_counts:
            calls = []

            def solve(problem, *args, **kwargs):
                calls.append((kwargs["solver"], kwargs["warm_start"]))
                if len(calls) <= fail_count:
                    raise cp.error.SolverError("simulated numerical failure")
                return original(problem, *args, **kwargs)

            with (
                self.subTest(fail_count=fail_count),
                patch.object(cp.Problem, "solve", solve),
            ):
                path = solve_drl_cox_path(x, t, e, [0.1], gamma=3)
            self.assertFalse(path.errors, path.errors)
            self.assertEqual(calls[:2], [("CLARABEL", True), ("CLARABEL", False)])
            fit = path.solutions[0.1]
            self.assertIn("simulated numerical failure", fit.attempts[0])
            if fail_count == 2:
                self.assertEqual(calls[2], ("SCS", False))
                self.assertEqual(fit.solver, "SCS")
            self.assertAlmostEqual(
                fit.objective,
                drl_cox_objective(x, t, e, fit.beta, fit.alpha, 0.1),
                delta=1e-10,
            )


if __name__ == "__main__":
    unittest.main()
