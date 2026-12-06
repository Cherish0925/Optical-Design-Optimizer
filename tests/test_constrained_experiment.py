import numpy as np
import pytest

from experiments.retracted_lm import Options, solve
from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceLeastSquares
from optical_design_optimizer.problem import Bounds, EvaluationFailure, EvaluationWork


class CircleProjection:
    n_variables = 2
    bounds = Bounds.unbounded(2)

    def __init__(self, units):
        self.units = np.asarray(units)
        self.work = EvaluationWork()

    def residual(self, x):
        self.work = EvaluationWork(residual_evaluations=self.work.residual_evaluations+1,
                                   jacobian_requests=self.work.jacobian_requests)
        p = self.units*x
        return np.array([p[0]-2, p[1]-1, p@p-1])

    def jacobian(self, x):
        self.work = EvaluationWork(residual_evaluations=self.work.residual_evaluations,
                                   jacobian_requests=self.work.jacobian_requests+1)
        p = self.units*x
        return np.array([[1., 0.], [0., 1.], [2*p[0], 2*p[1]]])*self.units


@pytest.mark.parametrize("units", [[1., 1.], [1e3, 1e-3]])
@pytest.mark.parametrize("curvature", [False, True])
def test_nonlinear_equality_optimum_is_independent_of_variable_units(units, curvature):
    evaluator = CircleProjection(units)
    result = solve(evaluator, np.array([1., 0.])/units, [2],
                   Options(gradient_tolerance=1e-8, residual_curvature=curvature))
    actual = np.asarray(result["x"])*units
    np.testing.assert_allclose(actual, np.array([2., 1.])/np.sqrt(5), atol=1e-7)
    assert abs(actual@actual-1) < 1e-9


def test_failed_forward_calls_remain_in_the_work_count():
    class Domain:
        n_variables = 1
        bounds = Bounds.unbounded(1)
        work = EvaluationWork()
        def residual(self, x):
            if x[0] < 0:
                raise EvaluationFailure("outside forward-model domain")
            return np.sqrt(x)
    evaluator = FiniteDifferenceLeastSquares(Domain())
    with pytest.raises(EvaluationFailure):
        evaluator.residual(np.array([-1.]))
    evaluator.residual(np.array([1.]))
    assert evaluator.work.residual_evaluations == 2


def test_learned_curvature_converges_with_nonzero_residual():
    class Problem:
        n_variables = 1
        bounds = Bounds.unbounded(1)
        work = EvaluationWork()
        def residual(self, x):
            return np.array([x[0]-2, x[0]**2+1])
    evaluator = FiniteDifferenceLeastSquares(Problem())
    result = solve(evaluator, np.array([0.]), [],
                   Options(damping=0., gradient_tolerance=1e-7, residual_curvature=True))
    x = result["x"][0]
    # The unique global optimum solves F'(x)=2*x^3+3*x-2=0,
    # because F''(x)=6*x^2+3 is positive everywhere.
    assert abs(2*x**3+3*x-2) < 1e-6
    assert result["status"] == "stationary"
