"""One cheap contracted trial preserves native cost and evaluation accounting."""
import numpy as np
import pytest

from experiments.retracted_lm import Options, solve
from experiments.composite_step import HingePenalties
from optical_design_optimizer.evaluators import AnalyticLeastSquares, FiniteDifferenceLeastSquares
from optical_design_optimizer.problem import EvaluationFailure


def options(**extra):
    return Options(iterations=1, damping=0., jacobian_policy="secant", **extra)


def test_full_step_can_fail_while_one_half_step_descends_without_another_jacobian():
    def problem():
        return AnalyticLeastSquares(lambda x: np.array([x[0]**2-1.]),
                                    lambda x: np.array([[2*x[0]]]), 1)
    baseline = solve(problem(), [.4], [], options())
    candidate = solve(problem(), [.4], [], options(half_step_trial=True))
    # The exact undamped GN step is1.05. Its full point1.45 increases cost;
    # the contracted point.925 reduces it. No new derivative is needed.
    assert baseline['x'][0] == .4
    assert candidate['x'][0] == pytest.approx(.925, abs=1e-14)
    assert candidate['mf'] == pytest.approx(1-.925**2)
    assert candidate['work']['residual_evaluations'] == 3
    assert candidate['work']['jacobian_requests'] == 1
    row = candidate['history'][0]
    assert row['accepted'] and row['half_step_trial']['accepted']
    assert row['half_step_trial']['full_ratio'] < 0 < row['ratio']


def test_successful_full_step_has_no_extra_call():
    def problem():
        return AnalyticLeastSquares(lambda x: np.array([x[0]-2.]),
                                    lambda x: np.ones((1,1)), 1)
    ordinary = solve(problem(), [0.], [], options())
    candidate = solve(problem(), [0.], [], options(half_step_trial=True))
    assert candidate['x'] == ordinary['x']
    assert candidate['mf'] == ordinary['mf'] == 0.
    assert candidate['work']['residual_evaluations'] == 2
    assert 'half_step_trial' not in candidate['history'][0]


@pytest.mark.parametrize('budget,accepted', [(100, True), (10, False)])
def test_half_step_retracts_nonlinear_equality_before_accepting_descent(budget, accepted):
    calls = []
    def residual(x):
        calls.append(x.copy())
        return np.array([x[0]-1+x[1]+10*x[1]**2-.2, x@x-1.])
    problem = AnalyticLeastSquares(
        residual, lambda x: np.array([[1., 1+20*x[1]], 2*x]), 2)
    result = solve(problem, [1., 0.], [1], options(
        half_step_trial=True, evaluations=budget))
    row = result['history'][0]
    assert row['accepted'] is accepted
    assert row['half_step_trial']['accepted'] is accepted
    assert result['work']['residual_evaluations'] == len(calls)
    assert result['work']['residual_evaluations'] <= budget
    assert result['work']['jacobian_requests'] == 1
    if accepted:
        # The full y=.2 trial raises the objective. A contracted point alone
        # is off the circle; its retraction reaches this feasible descent.
        np.testing.assert_allclose(result['x'], [np.sqrt(.99), .1], atol=1e-10)
        assert abs(np.dot(result['x'], result['x'])-1.) <= 1e-10
        assert result['mf'] < .006
        assert row['half_step_trial']['retraction_evaluations'] > 0
        assert len(calls) == 3+row['retraction_evaluations']
    else:
        # A lower objective with unfinished feasibility correction cannot be
        # accepted merely because the evaluation allowance has run out.
        assert result['x'] == [1., 0.]
        assert row['half_step_trial']['actual_reduction'] > 0
        assert abs(calls[-1]@calls[-1]-1.) > 1e-10


def test_shorter_descent_with_a_reused_model_rebuilds_at_the_accepted_point():
    derivative_points = []
    def jacobian(x):
        derivative_points.append(x.copy())
        return np.array([[-20*x[0], 10.], [-1., 0.]])
    problem = AnalyticLeastSquares(
        lambda x: np.array([10*(x[1]-x[0]**2), 1-x[0]]), jacobian, 2)
    result = solve(problem, [-1.2, 1.], [], Options(
        iterations=40, damping=.001, jacobian_policy='secant', half_step_trial=True))
    contracted = [row for row in result['history']
                  if not row['jacobian_fresh']
                  and row.get('half_step_trial', {}).get('accepted')]
    assert contracted
    for row in contracted:
        assert any(np.array_equal(point, row['x']) for point in derivative_points)
        assert row['accepted_mf'] < row['mf']
    assert result['mf'] < 1e-7
    assert np.allclose(result['x'], [1., 1.], atol=1e-7)


@pytest.mark.parametrize('auxiliary_scale', [1e-8, 1., 1e8])
def test_contracted_composite_model_preserves_hinge_and_excludes_observation(auxiliary_scale):
    problem = AnalyticLeastSquares(
        lambda x: np.array([x[0]**2-1., max(x[0]-1.3, 0.), auxiliary_scale*x[0]]),
        lambda x: np.array([[2*x[0]], [float(x[0]>1.3)], [auxiliary_scale]]), 1)
    penalties = HingePenalties([{'residual_index': 1, 'coefficient': 1.,
        'residual_sign': 1., 'matrix': [[1.]], 'offset': [-1.3]}], [2])
    result = solve(problem, [.4], [], options(half_step_trial=True), penalties=penalties)
    expected = .4+.5*(.672+.9)/1.64
    assert result['x'][0] == pytest.approx(expected, abs=2e-8)
    assert result['mf'] == pytest.approx(1-expected**2, abs=4e-8)
    assert result['history'][0]['half_step_trial']['accepted']
    assert result['work']['residual_evaluations'] == 3


@pytest.mark.parametrize('budget', [4, 5])
def test_half_trial_respects_call_budget_and_counts_a_forward_failure(budget):
    def residual(x):
        if abs(x[0]-.925) < 1e-7:
            raise EvaluationFailure('trial outside the optical domain')
        return np.array([x[0]**2-1.])
    problem = FiniteDifferenceLeastSquares(AnalyticLeastSquares(residual, lambda x: None, 1))
    result = solve(problem, [.4], [], options(half_step_trial=True, evaluations=budget))
    assert result['x'] == [.4]
    assert result['work']['residual_evaluations'] == budget
    row = result['history'][0]
    if budget == 4:
        assert 'half_step_trial' not in row
    else:
        assert 'evaluation_failure' in row['half_step_trial']
        assert not row['accepted']
