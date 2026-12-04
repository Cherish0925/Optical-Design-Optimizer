import numpy as np

from optical_design_optimizer import Bounds, DampedLeastSquares
from optical_design_optimizer.evaluators import AnalyticLeastSquares


def test_rosenbrock_reaches_minimum():
    def r(x):
        return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])

    def J(x):
        return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])

    problem = AnalyticLeastSquares(r, J, 2)
    result = DampedLeastSquares().solve(problem, np.array([-1.2, 1.0]))
    assert result.merit < 1e-18
    assert np.linalg.norm(result.x - np.ones(2)) < 1e-8
    assert result.residual_evaluations > 0
    assert result.jacobian_evaluations == result.jacobian_requests


def test_box_bound_is_respected():
    def r(x):
        return np.array([x[0] - 3.0])

    def J(x):
        return np.array([[1.0]])

    bounds = Bounds(np.array([-1.0]), np.array([2.0]))
    problem = AnalyticLeastSquares(r, J, 1, bounds)
    result = DampedLeastSquares().solve(problem, np.array([0.0]))
    assert result.x[0] <= 2.0 + 1e-12
    assert abs(result.x[0] - 2.0) < 1e-8


def test_variable_rescaling_preserves_physical_solution():
    for scale in (1e-4, 1e4):
        def r(x, scale=scale):
            return np.array([scale * x[0] - 2.0])

        def J(x, scale=scale):
            return np.array([[scale]])

        problem = AnalyticLeastSquares(r, J, 1)
        result = DampedLeastSquares().solve(problem, np.array([0.0]))
        assert abs(scale * result.x[0] - 2.0) < 1e-8


def test_active_bound_does_not_freeze_other_variables():
    def r(x):
        return np.array([x[0] + 1.0, x[1] - 3.0])

    def J(x):
        return np.eye(2)

    bounds = Bounds(np.array([0.0, -10.0]), np.array([10.0, 10.0]))
    problem = AnalyticLeastSquares(r, J, 2, bounds)
    result = DampedLeastSquares().solve(problem, np.array([0.0, 0.0]))
    assert abs(result.x[0]) < 1e-12
    assert abs(result.x[1] - 3.0) < 1e-8
