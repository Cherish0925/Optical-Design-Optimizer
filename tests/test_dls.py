import numpy as np

from optical_design_optimizer import Bounds, DampedLeastSquares
from optical_design_optimizer.evaluators import AnalyticLeastSquares


def test_rosenbrock_reaches_minimum():
    def r(x):
        return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])

    def J(x):
        return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])

    p = AnalyticLeastSquares(r, J, 2)
    out = DampedLeastSquares().solve(p, np.array([-1.2, 1.0]))
    assert out.merit < 1e-18
    assert np.linalg.norm(out.x - np.ones(2)) < 1e-8


def test_box_bound_is_respected():
    def r(x):
        return np.array([x[0] - 3.0])

    def J(x):
        return np.array([[1.0]])

    bounds = Bounds(np.array([-1.0]), np.array([2.0]))
    p = AnalyticLeastSquares(r, J, 1, bounds)
    out = DampedLeastSquares().solve(p, np.array([0.0]))
    assert out.x[0] <= 2.0 + 1e-12
    assert abs(out.x[0] - 2.0) < 1e-8


def test_variable_rescaling_preserves_physical_solution():
    for s in (1e-4, 1e4):
        def r(x, s=s):
            return np.array([s * x[0] - 2.0])

        def J(x, s=s):
            return np.array([[s]])

        p = AnalyticLeastSquares(r, J, 1)
        out = DampedLeastSquares().solve(p, np.array([0.0]))
        assert abs(s * out.x[0] - 2.0) < 1e-8


def test_active_bound_does_not_freeze_other_variables():
    def r(x):
        return np.array([x[0] + 1.0, x[1] - 3.0])

    def J(x):
        return np.eye(2)

    bounds = Bounds(np.array([0.0, -10.0]), np.array([10.0, 10.0]))
    p = AnalyticLeastSquares(r, J, 2, bounds)
    out = DampedLeastSquares().solve(p, np.array([0.0, 0.0]))
    assert abs(out.x[0]) < 1e-12
    assert abs(out.x[1] - 3.0) < 1e-8
