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
