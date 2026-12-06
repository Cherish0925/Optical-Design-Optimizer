"""The optional solve attains a composite lower bound, not a new objective."""
import numpy as np
import pytest

pytest.importorskip('osqp')
from experiments.composite_step import HingePenalties


def group(matrix, offset, index=2, coefficient=1., aggregation='sum'):
    return {'matrix':matrix, 'offset':offset, 'residual_index':index,
            'coefficient':coefficient, 'aggregation':aggregation, 'residual_sign':1.}


@pytest.mark.parametrize('units', [1e-12, 1., 1e12])
def test_inactive_solution_preserves_uniform_residual_units_and_weak_directions(units):
    groups = [group([[1., 0.], [0., 1.]], [-3., -3.], coefficient=units)]
    penalties = HingePenalties(groups, inactive_least_squares=True)
    r = units * np.array([-1e-7, -4e-7, 0.])
    J = units * np.array([[1e-7, 0.], [0., 2e-7], [0., 0.]])
    D = units * np.ones(2)
    step, info = penalties.step(np.zeros(2), r, J, [], D, 1e-15)
    expected = np.array([1e-14, 8e-14]) / np.array([1.1e-14, 4.1e-14])
    assert info['inactive_ls_used']
    np.testing.assert_allclose(step, expected, rtol=3e-15)


def test_active_composite_step_retains_the_original_qp():
    groups = [group(-np.eye(2), [0., 0.])]
    r, J = np.array([-1., 1., 0.]), np.array([[1., 0.], [0., 1.], [0., 0.]])
    args = (np.zeros(2), r, J, [], np.ones(2), 0.)
    old, _ = HingePenalties(groups).step(*args)
    new, info = HingePenalties(groups, inactive_least_squares=True).step(*args)
    assert not info['inactive_ls_used']
    np.testing.assert_array_equal(new, old)
    np.testing.assert_allclose(new, [1., -.5], atol=1e-8)


def test_certificate_preserves_hard_equalities_and_added_curvature():
    groups = [group(np.eye(2), [-5., -5.])]
    penalties = HingePenalties(groups, inactive_least_squares=True)
    r = np.array([-1., -2., 0., -1.])
    J = np.array([[1., 0.], [0., 1.], [0., 0.], [1., 1.]])
    step, info = penalties.step(np.zeros(2), r, J, [3], np.array([2., .5]), 0.,
                                curvature_factor=np.array([[np.sqrt(3.), 0.]]))
    assert info['inactive_ls_used']
    np.testing.assert_allclose(step, [0., 1.], atol=1e-15)
    np.testing.assert_allclose(J[3] @ step, -r[3], atol=1e-15)


def test_observation_rows_and_zero_weight_groups_do_not_change_certificate():
    groups = [{'residual_index':2, 'residual_sign':-1., 'coefficient':2.,
               'aggregation':'max', 'feature_indices':[3, 4], 'threshold':-3.},
              group(np.eye(2), [1e3, 1e3], index=5, coefficient=0.)]
    penalties = HingePenalties(groups, auxiliary_indices=[6], inactive_least_squares=True)
    r = np.array([-1., 2., 0., 0., 0., 0., 100.])
    J = np.vstack((np.eye(2), np.zeros((1, 2)), np.eye(2), np.zeros((1, 2)), [1., 1.]))
    step, info = penalties.step(np.zeros(2), r, J, [], np.ones(2), 0.)
    assert info['inactive_ls_used']
    np.testing.assert_allclose(step, [1., -2.], atol=1e-15)
