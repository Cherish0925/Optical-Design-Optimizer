import numpy as np
import pytest

from experiments.mapped_composite import MappedHingePenalties


class ParabolicCoordinates:
    def to_native(self, q):
        return np.array([q[0]**2+q[1], q[1]])

    def to_native_jacobian(self, q):
        return np.array([[2*q[0], 1.], [0., 1.]])


@pytest.mark.parametrize('aggregation, expected', [('sum', [-1., -1.2]), ('max', [-.5, -.8])])
def test_original_grouping_and_coordinate_chain_are_both_retained(aggregation, expected):
    penalties = MappedHingePenalties([dict(residual_index=1, coefficient=1.,
        residual_sign=-1., aggregation=aggregation, matrix=[[-1.,0.],[0.,-1.]],
        offset=[5.,1.])], ParabolicCoordinates())
    q = np.array([2.,.5]); p=np.array([.1,-.3])
    r=np.array([0.,expected[0]])
    assert penalties.residual(q, r)[0] == expected[0]
    assert penalties.model(q, r, np.zeros((2,2)), p)[1] == pytest.approx(expected[1])
    # The exact nonlinear point differs from the local model by p[0]^2;
    # no physical bound is redefined to become affine in q.
    actual = penalties.residual(q+p, r)[0]
    assert actual == pytest.approx(-1.19 if aggregation=='sum' else -.8)
    q[0] = 1.5
    assert penalties.residual(q, r)[0] == pytest.approx(-2.75 if aggregation=='sum' else -2.25)


@pytest.mark.parametrize('options',[{}, {'inactive_least_squares':True}, {'whiten_active':True}])
def test_composed_qp_has_the_analytic_local_minimum_with_nonlinear_length(options):
    class ExponentialLength:
        def to_native(self, q): return np.exp(q)
        def to_native_jacobian(self, q): return np.diag(np.exp(q))
    penalties=MappedHingePenalties([dict(residual_index=1, coefficient=1.,
        residual_sign=1., matrix=[[1.]], offset=[-2.])], ExponentialLength(), **options)
    q=np.array([np.log(2.)]); r=np.array([-1.,0.]); J=np.array([[2.],[0.]])
    p,_=penalties.step(q,r,J,np.array([],dtype=int),np.ones(1),0.)
    # min (2*p-1)^2 + max(2*p,0)^2 has p=1/4.
    np.testing.assert_allclose(p,[.25],atol=1e-8)
    np.testing.assert_allclose(penalties.model(q,r,J,p),[-.5,.5],atol=2e-8)
    physical=np.exp(q+p)[0]
    assert (physical-3)**2+max(physical-2,0)**2 < 1.


def test_observed_primitives_keep_their_solver_coordinate_jacobian():
    groups=[dict(residual_index=1,coefficient=.5,residual_sign=1.,
                 feature_indices=[2],threshold=3.)]
    penalties=MappedHingePenalties(groups,ParabolicCoordinates())
    q=np.array([2.,.5]);r=np.array([0.,.5,4.]);J=np.array([[0.,0.],[0.,0.],[2.,3.]])
    np.testing.assert_allclose(penalties.model(q,r,J,[-1.,1.]),[0.,1.,5.])
    np.testing.assert_array_equal(penalties.auxiliary_indices,[2])
