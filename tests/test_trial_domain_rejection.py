"""A failed native trial rejects the point and refreshes only a stale model."""
from dataclasses import replace

import numpy as np
import pytest

from experiments.retracted_lm import Options, solve
from optical_design_optimizer.problem import Bounds, EvaluationFailure, EvaluationWork


class CountedProblem:
    """Analytic functions with native-style counting before each attempted call."""
    def __init__(self, residual, derivative, n=1, clock=None):
        self.function, self.derivative = residual, derivative
        self.n_variables, self.bounds = n, Bounds.unbounded(n)
        self.work = EvaluationWork()
        self.derivative_points = []
        self.clock = clock

    def residual(self, x):
        self.work = replace(self.work, residual_evaluations=self.work.residual_evaluations+1)
        if self.clock is not None:
            self.clock[0] += .1
        return self.function(x)

    def jacobian(self, x):
        self.work = replace(self.work, jacobian_requests=self.work.jacobian_requests+1,
                            jacobian_evaluations=self.work.jacobian_evaluations+1)
        self.derivative_points.append(x.copy())
        if self.clock is not None:
            self.clock[0] += .5
        return self.derivative(x)


def nonnegative_arctangent(clock=None):
    def residual(x):
        if x[0] < 0:
            raise EvaluationFailure('negative point lies outside the forward domain')
        return np.arctan(x)
    return CountedProblem(residual, lambda x: np.array([[1/(1+x[0]**2)]]), clock=clock)


def test_stale_domain_failure_rebuilds_at_retained_point_without_extra_contraction():
    problem = nonnegative_arctangent()
    result = solve(problem, [2.], [], Options(iterations=3, damping=2., jacobian_policy='secant',
                                             half_step_trial=True))
    first, failed, recovered = result['history']
    assert first['accepted'] and failed['evaluation_failure'] and recovered['accepted']
    assert not failed['jacobian_fresh'] and recovered['jacobian_fresh']
    np.testing.assert_array_equal(failed['x'], first['x'])
    assert failed['accepted_mf'] == np.linalg.norm(np.arctan(first['x']))
    np.testing.assert_array_equal(result['residual'], np.arctan(result['x']))
    np.testing.assert_array_equal(problem.derivative_points, [[2.], first['x']])
    assert failed['failed_trial_coordinate_x'][0] < 0 <= recovered['x'][0] < first['x'][0]
    assert recovered['damping'] == failed['damping']
    assert recovered['accepted_mf'] < failed['accepted_mf']
    assert result['work']['residual_evaluations'] == 4
    assert not {'ratio', 'actual_reduction', 'predicted_reduction', 'curvature_target',
                'largest_model_cost_errors', 'half_step_trial'} & failed.keys()


def test_fresh_domain_failure_contracts_without_rebuilding_or_learning_curvature():
    problem = nonnegative_arctangent()
    result = solve(problem, [2.], [], Options(iterations=3, damping=0.,
                                             jacobian_policy='secant', residual_curvature=True))
    np.testing.assert_array_equal(result['x'], [2.])
    assert all(r['jacobian_fresh'] and not r['accepted'] for r in result['history'])
    np.testing.assert_allclose([r['damping'] for r in result['history']], [0., .001, .004])
    assert len(problem.derivative_points) == 1
    assert result['work']['residual_evaluations'] == 4
    assert all('curvature_target' not in r for r in result['history'])


def test_failed_trial_uses_remaining_call_budget_before_refresh():
    problem = nonnegative_arctangent()
    result = solve(problem, [2.], [], Options(iterations=20, evaluations=3, damping=2.,
                                             jacobian_policy='secant'))
    assert result['status'] == 'evaluation_limit'
    assert result['work']['residual_evaluations'] == 3
    assert result['work']['jacobian_requests'] == 1
    assert len(result['history']) == 2 and 'evaluation_failure' in result['history'][-1]
    assert result['x'] == result['history'][0]['x']


def test_failed_trial_does_not_start_refresh_exceeding_last_measured_time(monkeypatch):
    clock = [0.]
    monkeypatch.setattr('experiments.retracted_lm.perf_counter', lambda: clock[0])
    problem = nonnegative_arctangent(clock)
    result = solve(problem, [2.], [], Options(iterations=20, seconds=1., damping=2.,
                                             jacobian_policy='secant'))
    assert result['status'] == 'time_limit'
    assert result['work']['residual_evaluations'] == 3
    assert result['work']['jacobian_requests'] == 1
    assert result['elapsed_seconds'] == pytest.approx(.8)
    assert 'evaluation_failure' in result['history'][-1]


def test_repeated_fresh_domain_failures_end_at_damping_limit():
    def residual(x):
        if x[0] < 0:
            raise EvaluationFailure('negative point lies outside the forward domain')
        return x+1.
    problem = CountedProblem(residual, lambda x: np.ones((1, 1)))
    result = solve(problem, [0.], [], Options(iterations=100, damping=1e14, jacobian_policy='secant'))
    assert result['status'] == 'damping_limit'
    assert result['iterations'] == 2 and result['work']['residual_evaluations'] == 3
    assert result['work']['jacobian_requests'] == 1
    assert result['x'] == [0.] and result['residual'] == [1.]


@pytest.mark.parametrize('budget', [2, 3])
def test_retraction_failure_keeps_the_original_state_and_counts_attempted_corrections(budget):
    def residual(x):
        if x[0] < 1.2:
            raise EvaluationFailure('retraction left the forward domain')
        return np.array([x[0]-.5, x[0]**2-1.])
    problem = CountedProblem(residual, lambda x: np.array([[1.], [2*x[0]]]))
    result = solve(problem, [2.], [1], Options(iterations=20, evaluations=budget))
    # The normal step reaches1.25, then a correction using the original
    # equality Jacobian would reach1.109375, outside the supplied domain.
    assert result['status'] == 'evaluation_limit'
    assert result['x'] == [2.] and result['residual'] == [1.5, 3.]
    assert result['work']['residual_evaluations'] == budget
    row = result['history'][0]
    assert row['retraction_evaluations'] == budget-2
    if budget == 3:
        assert row['evaluation_failure_stage'] == 'retraction'
        assert row['failed_trial_coordinate_x'] == pytest.approx([1.109375])
    else:
        assert 'evaluation_failure' not in row


def test_valid_exact_newton_steps_preserve_the_trajectory_without_an_unused_final_derivative():
    problem = CountedProblem(lambda x: x*x-1., lambda x: np.array([[2*x[0]]]))
    result = solve(problem, [2.], [], Options(iterations=2, damping=0., jacobian_policy='exact'))
    np.testing.assert_allclose([r['x'][0] for r in result['history']], [1.25, 1.025], atol=1e-14)
    assert all(r['accepted'] for r in result['history'])
    assert result['work']['jacobian_requests'] == 2
    assert result['work']['residual_evaluations'] == 3
