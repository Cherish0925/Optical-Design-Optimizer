import numpy as np

from optical_design_optimizer import Bounds, DLSOptions, DampedLeastSquares
from optical_design_optimizer.evaluators import (
    AnalyticLeastSquares,
    FiniteDifferenceLeastSquares,
)


def _residual_source(residual, n, bounds=None):
    def unavailable(_x):
        raise RuntimeError("native Jacobian is intentionally unavailable")

    return AnalyticLeastSquares(residual, unavailable, n, bounds)


def test_central_difference_matches_analytic_jacobian():
    def residual(x):
        return np.array([x[0] ** 2 + 3.0 * x[1], np.sin(x[0] - x[1])])

    x = np.array([0.7, -0.3])
    expected = np.array(
        [[2.0 * x[0], 3.0], [np.cos(x[0] - x[1]), -np.cos(x[0] - x[1])]]
    )
    problem = FiniteDifferenceLeastSquares(_residual_source(residual, 2))
    problem.residual(x)
    actual = problem.jacobian(x)
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-8)
    assert problem.work.residual_evaluations == 5
    assert problem.work.jacobian_evaluations == 0
    assert problem.work.jacobian_requests == 1


def test_difference_respects_a_bound():
    def residual(x):
        return np.array([x[0] ** 2])

    bounds = Bounds(np.array([0.0]), np.array([1.0]))
    problem = FiniteDifferenceLeastSquares(_residual_source(residual, 1, bounds))
    x = np.array([0.0])
    problem.residual(x)
    jacobian = problem.jacobian(x)
    assert abs(jacobian[0, 0]) < 1e-6


def test_dls_runs_with_only_residual_access():
    def residual(x):
        return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])

    problem = FiniteDifferenceLeastSquares(_residual_source(residual, 2))
    result = DampedLeastSquares(
        DLSOptions(max_residual_evaluations=5000)
    ).solve(problem, np.array([-1.2, 1.0]))
    assert result.merit < 1e-14
    assert np.linalg.norm(result.x - np.ones(2)) < 1e-6
    assert result.jacobian_evaluations == 0
    assert result.jacobian_requests > 0
    assert result.residual_evaluations > result.jacobian_requests
