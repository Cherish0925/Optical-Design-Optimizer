import numpy as np
import pytest

pytest.importorskip('osqp')
from experiments.composite_step import HingePenalties


def test_active_option_retains_the_exact_inactive_certificate_path():
    groups = [{'matrix':[[1.,0.],[0.,1.]], 'offset':[-3.,-3.],
               'residual_index':2,'coefficient':1.,'residual_sign':1.}]
    r = np.array([-1e-7,-4e-7,0.])
    J = np.array([[1e-7,0.],[0.,2e-7],[0.,0.]])
    args = (np.zeros(2),r,J,[],np.ones(2),1e-15)
    control, old_info = HingePenalties(groups,inactive_least_squares=True).step(*args)
    candidate, new_info = HingePenalties(groups,whiten_active=True).step(*args)
    np.testing.assert_array_equal(candidate,control)
    assert old_info['inactive_ls_used'] and new_info['inactive_ls_used']
    assert 'whitening_status' not in new_info


@pytest.mark.parametrize('units',[1e-6,1.,1e6])
def test_active_option_reaches_the_same_composite_minimizer_in_residual_units(units):
    delta = 1e-7
    groups = [{'matrix':[[1.]], 'offset':[-.2], 'residual_index':1,
               'coefficient':units*delta,'residual_sign':1.}]
    penalties = HingePenalties(groups,whiten_active=True)
    candidate, info = penalties.step(np.zeros(1),units*np.array([-delta,0.]),
        units*np.array([[delta],[0.]]),[],units*np.ones(1),1e-15)
    assert not info['inactive_ls_used']
    assert info['whitening_status'] == 'active_qp'
    np.testing.assert_allclose(candidate,[1.2e-14/2.1e-14],rtol=1e-10,atol=1e-12)


def test_rank_deficient_active_option_keeps_original_hinge_only_direction():
    groups = [{'matrix':[[0.,-1.]], 'offset':[1.], 'residual_index':1,
               'coefficient':1.,'residual_sign':1.}]
    args = (np.zeros(2),np.array([-1.,1.]),np.array([[1.,0.],[0.,-1.]]),[],np.ones(2),0.)
    control,_ = HingePenalties(groups,inactive_least_squares=True).step(*args)
    candidate,info = HingePenalties(groups,whiten_active=True).step(*args)
    np.testing.assert_array_equal(candidate,control)
    assert info['whitening_status']=='rank_deficient_augmented_model'
    assert info['subproblem_method']=='original_qp'
    assert candidate[1] >= 1.-1e-8
