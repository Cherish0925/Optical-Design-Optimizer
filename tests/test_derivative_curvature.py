"""Measured derivative information, physical units and unchanged objectives."""
import numpy as np
import pytest

from experiments.retracted_lm import DerivativeCurvature, Options, solve
from optical_design_optimizer.evaluators import AnalyticLeastSquares


def test_rms_compression_preserves_cost_but_loses_gauss_newton_curvature():
    A = np.array([[3., 0.], [0., 2.], [1., -1.]])
    q = A @ np.array([.4, -.3]) + np.array([0., 0., 2.])
    u = q/np.linalg.norm(q)
    compressed = u @ A
    missing = A.T @ (np.eye(len(q))-np.outer(u, u)) @ A
    np.testing.assert_allclose(np.outer(compressed, compressed)+missing, A.T@A)
    assert np.linalg.eigvalsh(missing).min() > 0
    # An RMS vector and the scalar RMS have the same gradient. The missing
    # positive curvature is entirely a representation effect, even for affine q.
    np.testing.assert_allclose(np.linalg.norm(q)*compressed, A.T@q)


@pytest.mark.parametrize('units,residual_unit', [([1.,1.],1.), ([1e-4,1e6],1e-8), ([1e5,1e-3],1e8)])
def test_structured_secant_matches_quadratic_residual_curvature_in_changed_units(units,residual_unit):
    units = np.asarray(units)
    H = np.array([[[2., .5],[.5, 1.]], [[-.2, .1],[.1, 3.]]])
    def values(x):
        return np.array([1., -2.])+.5*np.einsum('i,kij,j->k',x,H,x)
    def derivative(x):
        return np.einsum('kij,j->ki',H,x)
    a, b = np.array([.4,-.2]), np.array([.6,.3])
    D0, D1 = np.array([2.,3.]), np.array([4.,5.])
    model=DerivativeCurvature()
    model.observe(a/units, residual_unit*derivative(a)*units,
                  residual_unit*values(a), residual_unit*D0*units)
    info=model.observe(b/units, residual_unit*derivative(b)*units,
                       residual_unit*values(b), residual_unit*D1*units)
    displacement=residual_unit*D1*(b-a)
    exact=np.einsum('k,kij->ij',values(b),H)
    target=residual_unit*(exact@(b-a))/D1
    np.testing.assert_allclose(model.matrix@displacement,target,rtol=2e-14,atol=1e-20)
    assert info['status']=='updated'
    assert info['secant_error'] < 2e-15


def norm_problem():
    def residual(x):
        return np.array([np.sqrt(1+25*x[0]**2+x[1]**2)])
    def jacobian(x):
        return np.array([[25*x[0],x[1]]])/residual(x)[0]
    return AnalyticLeastSquares(residual,jacobian,2)


@pytest.mark.parametrize('policy',['exact','secant'])
def test_nonzero_aggregate_minimum_uses_fewer_evaluations_without_new_sampling(policy):
    options=dict(iterations=100,jacobian_policy=policy,half_step_trial=True)
    baseline=solve(norm_problem(),[.4,3.],[],Options(**options))
    result=solve(norm_problem(),[.4,3.],[],Options(**options,derivative_curvature=True))
    assert result['mf']==pytest.approx(1.,abs=1e-14)
    assert np.linalg.norm(np.array(result['x'])*[5.,1.]) < 1e-8
    assert result['status']=='stationary'
    assert result['work']['residual_evaluations'] < baseline['work']['residual_evaluations']
    assert result['work']['jacobian_requests'] <= baseline['work']['jacobian_requests']
    for row in result['history']:
        observation=row['derivative_curvature']
        if not row['jacobian_fresh']:
            assert observation['status']=='reused_without_observation'
        if observation['status']=='updated':
            assert row['jacobian_fresh']
    # Every residual is still the original aggregate, including any half trial.
    assert all(row['accepted_mf'] >= 1. for row in result['history'])


def test_affine_residuals_retain_identical_steps_and_work():
    def problem():
        return AnalyticLeastSquares(lambda x: np.array([x[0]-2.,x[0]+1.]),
                                    lambda x: np.ones((2,1)),1)
    args=dict(iterations=4,jacobian_policy='exact',half_step_trial=True)
    baseline=solve(problem(),[7.],[],Options(**args))
    candidate=solve(problem(),[7.],[],Options(**args,derivative_curvature=True))
    assert candidate['x']==baseline['x']
    for field in ['residual_evaluations','jacobian_requests']:
        assert candidate['work'][field]==baseline['work'][field]
    for a,b in zip(candidate['history'],baseline['history']):
        assert a['x']==b['x']
        assert a['predicted_reduction']==b['predicted_reduction']
