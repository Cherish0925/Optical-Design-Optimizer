"""Reference descent, real uphill motion, and incumbent ownership."""
import numpy as np
import pytest

from experiments.composite_step import HingePenalties
from experiments.retracted_lm import Options, solve
from optical_design_optimizer.evaluators import AnalyticLeastSquares


def rosenbrock(auxiliary=False, derivative_points=None):
    def residual(x):
        values = [10*(x[1]-x[0]**2), 1-x[0]]
        return np.array(values+[1e8*x[0]] if auxiliary else values)
    def jacobian(x):
        if derivative_points is not None:
            derivative_points.append(x.copy())
        rows = [[-20*x[0], 10.], [-1., 0.]]
        return np.array(rows+[[1e8, 0.]] if auxiliary else rows)
    return AnalyticLeastSquares(residual, jacobian, 2)


def options(**changes):
    return Options(**dict(iterations=3, jacobian_policy='secant',
                          half_step_trial=True, nonmonotone_memory=.85, **changes))


def test_uphill_iterate_retains_best_incumbent_and_refreshes_inaccurate_model():
    derivatives = []
    result = solve(rosenbrock(derivative_points=derivatives), [-1.2, 1.], [], options())
    uphill = result['history'][-1]
    assert uphill['uphill_accepted'] and uphill['accepted']
    assert uphill['accepted_mf'] > uphill['mf']
    assert uphill['reference_cost_next'] < uphill['reference_cost']
    assert result['mf'] == min(row['accepted_mf'] for row in result['history'])
    assert result['x'] == uphill['best_x']
    assert result['terminal_x'] == uphill['x']
    assert result['terminal_mf'] > result['mf']
    assert result['best_iteration'] == 1
    # Continue once: poor prediction retains the original refresh response,
    # at the newly accepted point rather than at the old state.
    continued = solve(rosenbrock(derivative_points=derivatives), [-1.2, 1.], [],
                      Options(iterations=4, jacobian_policy='secant',
                              half_step_trial=True, nonmonotone_memory=.85))
    assert any(np.array_equal(point, uphill['x']) for point in derivatives)
    assert continued['history'][3]['jacobian_fresh']
    assert continued['history'][3]['damping'] == pytest.approx(4*uphill['damping'])


def test_reference_and_best_incumbent_descend_while_actual_path_can_rise():
    result = solve(rosenbrock(), [-1.2, 1.], [],
                   Options(iterations=80, jacobian_policy='secant',
                           half_step_trial=True, nonmonotone_memory=.85))
    history = result['history']
    assert any(row['uphill_accepted'] for row in history)
    assert np.all(np.diff([row['reference_cost_next'] for row in history]) <= 0)
    assert np.all(np.diff([row['best_mf'] for row in history]) <= 0)
    for row in history:
        current_cost = .5*row['accepted_mf']**2
        assert current_cost <= row['reference_cost_next']*(1+1e-14)
        if row['accepted']:
            assert row['reference_reduction'] > 1e-4*row['predicted_reduction'] > 0
        else:
            assert row['reference_cost_next'] == row['reference_cost']
    assert result['mf'] < 1e-7


def test_zero_memory_preserves_the_monotone_control():
    ordinary = solve(rosenbrock(), [-1.2, 1.], [],
                     Options(iterations=80, jacobian_policy='secant', half_step_trial=True))
    zero = solve(rosenbrock(), [-1.2, 1.], [],
                 Options(iterations=80, jacobian_policy='secant', half_step_trial=True,
                         nonmonotone_memory=0.))
    assert ordinary['x'] == zero['x']
    assert ordinary['mf'] == zero['mf']
    for a, b in zip(ordinary['history'], zero['history'], strict=True):
        for key in ['x', 'accepted_mf', 'accepted', 'damping', 'jacobian_fresh',
                    'residual_evaluations']:
            assert a[key] == b[key]
        assert 'best_x' not in b
        assert b['accepted_mf'] <= b['mf']


def test_auxiliary_observation_units_do_not_enter_reference_or_incumbent():
    ordinary = solve(rosenbrock(), [-1.2, 1.], [], options())
    augmented = solve(rosenbrock(auxiliary=True), [-1.2, 1.], [], options(),
                      penalties=HingePenalties([], [2]))
    np.testing.assert_allclose(augmented['x'], ordinary['x'], rtol=1e-12, atol=1e-12)
    assert augmented['mf'] == pytest.approx(ordinary['mf'], rel=1e-12)
    for a, b in zip(ordinary['history'], augmented['history'], strict=True):
        assert b['reference_cost'] == pytest.approx(a['reference_cost'], rel=1e-12)
        assert b['best_mf'] == pytest.approx(a['best_mf'], rel=1e-12)


@pytest.mark.parametrize('memory', [-.1, 1., np.inf, np.nan])
def test_reference_weight_has_finite_memory(memory):
    with pytest.raises(ValueError, match='nonmonotone_memory'):
        solve(rosenbrock(), [-1.2, 1.], [], Options(nonmonotone_memory=memory))
