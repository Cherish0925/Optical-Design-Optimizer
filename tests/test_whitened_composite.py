"""Closed-form weak-direction models retain soft hinges and physical units."""
import numpy as np
import pytest

from experiments.composite_step import HingePenalties
from experiments.whitened_composite import shifted_whitened_step


DELTA = 1e-7
LAMBDA = 1e-15


def scalar_model(kind, units=1., damping=LAMBDA, variable_units=1.):
    if kind == 'single':
        matrix, offset, aggregation = [[1.]], [-.2], 'sum'
        expected = 1.2*DELTA**2/(2*DELTA**2+damping)
    elif kind == 'sum':
        matrix, offset, aggregation = [[1.], [2.]], [-.05, -.1], 'sum'
        expected = 1.45*DELTA**2/(10*DELTA**2+damping)
    else:
        matrix, offset, aggregation = [[1.], [2.]], [-.05, -.1], 'max'
        expected = 1.2*DELTA**2/(5*DELTA**2+damping)
    group = {'residual_index':1, 'coefficient':units*DELTA, 'residual_sign':1.,
             'matrix':(np.array(matrix)/variable_units).tolist(), 'offset':offset,
             'aggregation':aggregation}
    penalties = HingePenalties([group])
    r = np.array([-units*DELTA, 0.])
    J = np.array([[units*DELTA/variable_units], [0.]])
    D = np.array([units/variable_units])
    return penalties, r, J, D, np.array([variable_units*expected])


@pytest.mark.parametrize('kind', ['single', 'sum', 'max'])
@pytest.mark.parametrize('units', [1e-6, 1., 1e6])
def test_active_weak_hinge_has_closed_form_solution_in_all_residual_units(kind, units):
    penalties, r, J, D, expected = scalar_model(kind, units)
    point, info = shifted_whitened_step(penalties, np.zeros(1), r, J, [], D, LAMBDA)
    np.testing.assert_allclose(point, expected, rtol=2e-10, atol=1e-12)
    assert info['whitening_status'] == 'active_qp'
    assert info['qp_iterations'] <= 200


@pytest.mark.parametrize('objective_units', [1e-6, 1., 1e6])
@pytest.mark.parametrize('equality_units', [1e-9, 1., 1e9])
def test_hard_equality_units_are_independent_of_optical_residual_units(objective_units, equality_units):
    a, c = objective_units, equality_units
    penalties = HingePenalties([{'residual_index':1, 'coefficient':a*DELTA,
        'residual_sign':1., 'matrix':[[1.,0.]], 'offset':[-.2]}])
    r = np.array([-a*DELTA, 0., -.3*c])
    J = np.array([[a*DELTA, 0.], [0.,0.], [c,c]])
    D = np.full(2,a)
    expected = (1.2*DELTA**2+.3*LAMBDA)/(2*DELTA**2+2*LAMBDA)
    point, info = shifted_whitened_step(penalties, np.zeros(2), r, J, [2], D, LAMBDA)
    np.testing.assert_allclose(point, [expected,.3-expected], rtol=1e-10, atol=1e-12)
    assert sum(point) == pytest.approx(.3, abs=2e-15)
    assert info['whitening_status'] == 'active_qp'


def test_physical_variable_units_only_change_the_returned_coordinate_units():
    penalties, r, J, D, expected = scalar_model('sum', units=1e-6, variable_units=1e8)
    point, _ = shifted_whitened_step(penalties, np.zeros(1), r, J, [], D, LAMBDA)
    np.testing.assert_allclose(point, expected, rtol=1e-10, atol=0.)


@pytest.mark.parametrize('units', [1e-6, 1., 1e6])
def test_raw_observation_units_do_not_become_optical_objective_units(units):
    penalties = HingePenalties([{'residual_index':1, 'coefficient':units*DELTA,
        'residual_sign':1., 'feature_indices':[2], 'threshold':.2}])
    r = np.array([-units*DELTA, 0., 0.])
    J = np.array([[units*DELTA], [0.], [1.]])
    point, _ = shifted_whitened_step(penalties, np.zeros(1), r, J, [],
                                       np.array([units]), LAMBDA)
    expected = 1.2*DELTA**2/(2*DELTA**2+LAMBDA)
    np.testing.assert_allclose(point, [expected], rtol=1e-10, atol=1e-12)


def test_existing_curvature_factor_is_preserved_as_part_of_the_augmented_model():
    penalties, r, J, D, _ = scalar_model('single', units=1e-6)
    point, _ = shifted_whitened_step(penalties, np.zeros(1), r, J, [], D, LAMBDA,
                                       curvature_factor=np.array([[.5e-6*DELTA]]))
    expected = 1.2*DELTA**2/(2.25*DELTA**2+LAMBDA)
    np.testing.assert_allclose(point, [expected], rtol=1e-10, atol=1e-12)


def test_zero_damping_full_rank_model_retains_the_weak_singular_direction():
    penalties, r, J, D, expected = scalar_model('single', damping=0.)
    point, _ = shifted_whitened_step(penalties, np.zeros(1), r, J, [], D, 0.)
    np.testing.assert_allclose(point, expected, rtol=1e-10, atol=1e-12)


def test_rank_deficient_model_does_not_discard_a_hinge_only_direction():
    penalties = HingePenalties([{'residual_index':1, 'coefficient':1.,
        'residual_sign':1., 'matrix':[[0.,-1.]], 'offset':[1.]}])
    r, J = np.array([-1.,1.]), np.array([[1.,0.],[0.,-1.]])
    point, info = shifted_whitened_step(penalties,np.zeros(2),r,J,[],np.ones(2),0.)
    assert point is None
    assert info['whitening_status'] == 'rank_deficient_augmented_model'
    # The unmodified QP still has the original null direction and can remove
    # the hinge. Replacing it by the smooth minimum-norm point would be wrong.
    original, _ = penalties.step(np.zeros(2),r,J,[],np.ones(2),0.)
    np.testing.assert_allclose(penalties.model(np.zeros(2),r,J,original),0.,atol=1e-8)


def test_unique_hard_equalities_preserve_an_unavoidable_active_penalty():
    penalties, r, J, D, _ = scalar_model('single')
    r = np.r_[r,-.5]; J = np.vstack([J,[1.]])
    point, info = shifted_whitened_step(penalties,np.zeros(1),r,J,[2],D,LAMBDA)
    np.testing.assert_allclose(point,[.5],rtol=0.,atol=1e-15)
    assert info['whitening_status'] == 'equality_determined'
    assert penalties.model(np.zeros(1),r,J,point)[1] > 0


def test_inconsistent_hard_equalities_are_not_replaced_by_soft_least_squares():
    penalties, r, J, D, _ = scalar_model('single')
    r = np.r_[r,-.5,-.6]; J = np.vstack([J,[1.],[1.]])
    point, info = shifted_whitened_step(penalties,np.zeros(1),r,J,[2,3],D,LAMBDA)
    assert point is None
    assert info['whitening_status'] == 'inconsistent_equality'
