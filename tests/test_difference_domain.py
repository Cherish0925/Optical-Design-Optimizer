"""Differentiate at a valid point next to an implicit evaluator-domain edge."""
import numpy as np
import pytest

from optical_design_optimizer import Bounds
from optical_design_optimizer.evaluators import AnalyticLeastSquares, FiniteDifferenceLeastSquares
from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceOptions
from optical_design_optimizer.problem import EvaluationFailure


@pytest.mark.parametrize('method', ['central', 'forward', 'forward-first'])
@pytest.mark.parametrize('valid_sign', [-1, 1])
@pytest.mark.parametrize('unit', [1e-12, 1., 1e12])
def test_one_sided_domain_retains_derivative_units_and_failed_work(method, valid_sign, unit):
    points = []
    def residual(x):
        points.append(float(x[0]))
        if valid_sign*x[0] < 0:
            raise EvaluationFailure('ray misses the surface')
        return np.array([2.+3.*x[0]/unit])

    source = AnalyticLeastSquares(residual, None, 1)
    problem = FiniteDifferenceLeastSquares(source,
        FiniteDifferenceOptions(method=method, relative_step=1e-4), step_scale=np.array([unit]))
    problem.residual(np.zeros(1))
    actual = problem.jacobian(np.zeros(1))*unit
    np.testing.assert_allclose(actual, [[3.]], rtol=1e-11)
    expected = 4 if method == 'central' else (2 if method == 'forward-first' else 3) + int(valid_sign < 0)
    assert problem.work.residual_evaluations == expected == len(points) == len(set(points))
    assert problem.work.jacobian_requests == 1
    failures = [v for v in points if valid_sign*v < 0]
    assert [entry['offset'] for entry in problem.last_domain_failures] == failures
    assert all(entry['column'] == 0 for entry in problem.last_domain_failures)


@pytest.mark.parametrize('method', ['central', 'forward'])
def test_valid_first_point_is_retained_when_second_order_point_fails(method):
    points = []
    def residual(x):
        points.append(float(x[0]))
        if not 0 <= x[0] <= .15:
            raise EvaluationFailure('outside the ray domain')
        return np.array([x[0]**2])

    problem = FiniteDifferenceLeastSquares(AnalyticLeastSquares(residual, None, 1),
        FiniteDifferenceOptions(method=method, relative_step=.1))
    # The only usable side point gives the first-order, quadratic-biased slope.
    np.testing.assert_allclose(problem.jacobian(np.zeros(1)), [[.1]])
    assert problem.work.residual_evaluations == (4 if method == 'central' else 3)
    assert len(points) == len(set(points))


@pytest.mark.parametrize('method', ['central', 'forward', 'forward-first'])
def test_two_invalid_sides_raise_without_a_fabricated_zero_column(method):
    def residual(x):
        if x[0] != 0:
            raise EvaluationFailure('no valid neighbour')
        return np.array([1.])

    problem = FiniteDifferenceLeastSquares(AnalyticLeastSquares(residual, None, 1),
        FiniteDifferenceOptions(method=method))
    with pytest.raises(EvaluationFailure, match='column 0'):
        problem.jacobian(np.zeros(1))
    assert problem.work.residual_evaluations == 3
    assert len(problem.last_domain_failures) == 2


def test_domain_handling_respects_explicit_bounds():
    points = []
    def residual(x):
        points.append(float(x[0]))
        assert x[0] >= 0
        if x[0] > 0:
            raise EvaluationFailure('no feasible forward ray')
        return np.array([1.])

    problem = FiniteDifferenceLeastSquares(AnalyticLeastSquares(residual, None, 1,
        Bounds(np.zeros(1), np.ones(1))), FiniteDifferenceOptions(method='forward-first'))
    with pytest.raises(EvaluationFailure, match='column 0'):
        problem.jacobian(np.zeros(1))
    assert len(points) == problem.work.residual_evaluations == 2


def test_transport_and_programming_failures_do_not_switch_stencils():
    def residual(x):
        if x[0] != 0:
            raise ConnectionError('worker connection lost')
        return np.array([1.])

    problem = FiniteDifferenceLeastSquares(AnalyticLeastSquares(residual, None, 1))
    with pytest.raises(ConnectionError, match='connection lost'):
        problem.jacobian(np.zeros(1))
    assert problem.work.residual_evaluations == 2
    assert problem.last_domain_failures == []


def test_rounded_longer_side_can_be_invalid_even_without_box_bounds():
    centre = -2e-6
    h = np.finfo(float).eps**(1./3.)
    assert centre-(centre-h) > (centre+h)-centre
    def residual(x):
        if x[0] < centre:
            raise EvaluationFailure('negative perturbation leaves the valid domain')
        return np.array([x[0]-centre])

    problem = FiniteDifferenceLeastSquares(AnalyticLeastSquares(residual, None, 1),
        FiniteDifferenceOptions(method='forward-first', relative_step=h))
    np.testing.assert_allclose(problem.jacobian(np.array([centre])), [[1.]], atol=0, rtol=0)
    assert problem.work.residual_evaluations == 3
    assert len(problem.last_domain_failures) == 1
