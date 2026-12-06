"""Soft motion preserves the tangent and the original nonlinear objective."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from observable_retraction import (SoftObservableGeometry, RetractionFailure,
                                  optiland_focal_geometry, affine_primitive_matrix)
from retracted_lm import Options, solve
from optical_design_optimizer.evaluators import AnalyticLeastSquares


def coupled():
    value = lambda x: np.array([x[0]+x[1]**2, x[1]+x[2]**2, x[0]-.3, x[2]-.8])
    jacobian = lambda x: np.array([[1.,2*x[1],0.],[0.,1.,2*x[2]],[1.,0.,0.],[0.,0.,1.]])
    return value, jacobian


def test_coupled_observables_are_free_and_retraction_has_identity_tangent():
    value, jacobian = coupled()
    x = np.array([.2,.4,.3]);scale = np.array([2.,.7,3.])
    geometry = SoftObservableGeometry([0,1],lambda z:(value(z)[:2],jacobian(z)[:2]),
                                      max_corrections=12,absolute_tolerance=1e-15,relative_tolerance=1e-13)
    evaluator = AnalyticLeastSquares(value,jacobian,3)
    direction = np.array([.3,-.2,.4])
    errors=[]
    for h in [.01,.005,.0025]:
        y,r,info=geometry.trial(evaluator,x,value(x),h*direction,scale,lambda:True)
        np.testing.assert_allclose(r[:2],value(x)[:2]+jacobian(x)[:2]@(h*direction),atol=1e-13)
        assert np.linalg.norm(r[:2]-value(x)[:2])>1e-4
        errors.append(np.linalg.norm((y-x)/h-direction))
        correction=scale*(y-x-h*direction)
        _,_,vt=np.linalg.svd(jacobian(x)[:2]/scale,full_matrices=True)
        np.testing.assert_allclose(vt[2:]@correction,0.,atol=1e-15)
    assert errors[1]<.52*errors[0] and errors[2]<.52*errors[1]


def test_solver_prediction_uses_tangent_while_acceptance_uses_retracted_lens():
    value,jacobian=coupled();x=np.array([.2,.4,.3])
    evaluator=AnalyticLeastSquares(value,jacobian,3)
    geometry=SoftObservableGeometry([0,1],lambda z:(value(z)[:2],jacobian(z)[:2]),max_corrections=20)
    result=solve(evaluator,x,[],Options(iterations=1,damping=1.,half_step_trial=True),
                 observables=geometry,retract_observables=True)
    row=result['history'][0];assert row['accepted']
    p=np.asarray(row['tangent_step']);r=value(x)
    predicted=.5*(r@r-np.linalg.norm(r+jacobian(x)@p)**2)
    actual=.5*(r@r-np.linalg.norm(value(np.asarray(result['x'])))**2)
    assert row['predicted_reduction']==pytest.approx(predicted,abs=1e-14)
    assert row['actual_reduction']==pytest.approx(actual,abs=1e-14)
    assert np.linalg.norm(np.asarray(result['x'])-x-p)>1e-5
    assert result['work']['residual_evaluations']==1+row['soft_observable']['residual_evaluations']


def test_rank_failure_and_unfinished_correction_have_no_accepted_surrogate():
    value=lambda x:np.array([x[0]**2])
    jacobian=lambda x:np.array([[2*x[0]]])
    evaluator=AnalyticLeastSquares(value,jacobian,1)
    geometry=SoftObservableGeometry([0],lambda x:(value(x),jacobian(x)))
    with pytest.raises(RetractionFailure) as failed:
        geometry.trial(evaluator,np.array([0.]),value(np.array([0.])),np.array([.1]),np.ones(1),lambda:True)
    assert failed.value.information['status']=='rank_failure'
    assert evaluator.work.residual_evaluations==0
    with pytest.raises(RetractionFailure) as failed:
        geometry.trial(evaluator,np.array([1.]),value(np.array([1.])),np.array([.3]),np.ones(1),
                       lambda:False)
    assert failed.value.information['status']=='budget'
    assert evaluator.work.residual_evaluations==0
    geometry.max_corrections=0
    with pytest.raises(RetractionFailure) as failed:
        geometry.trial(evaluator,np.array([1.]),value(np.array([1.])),np.array([.3]),np.ones(1),lambda:True)
    assert failed.value.information['status']=='correction_limit'
    assert evaluator.work.residual_evaluations==0


def test_inner_corrections_use_oracle_and_full_merit_checks_final_point():
    value,jacobian=coupled();x=np.array([.2,.4,.3])
    evaluator=AnalyticLeastSquares(value,jacobian,3)
    geometry=SoftObservableGeometry([0,1],lambda z:(value(z)[:2],jacobian(z)[:2]),max_corrections=20)
    y,r,info=geometry.trial(evaluator,x,value(x),np.array([.03,-.02,.04]),np.ones(3),lambda:True)
    assert info['corrections']>0 and info['oracle_evaluations']>1
    assert info['residual_evaluations']==evaluator.work.residual_evaluations==1
    np.testing.assert_array_equal(r,value(y))
    wrong=AnalyticLeastSquares(lambda z:value(z)+.01,jacobian,3)
    with pytest.raises(RetractionFailure) as failed:
        geometry.trial(wrong,x,value(x),np.zeros(3),np.ones(3),lambda:True)
    assert failed.value.information['status']=='observable_mismatch'
    assert wrong.work.residual_evaluations==1


def test_half_trial_retracts_half_tangent_instead_of_halving_corrected_displacement():
    value=lambda x:np.array([.001*(x[0]+x[1]**2),x[1]**2-1.])
    jacobian=lambda x:np.array([[.001,.002*x[1]],[0.,2*x[1]]])
    x=np.array([-.16,.4])
    geometry=SoftObservableGeometry([0],lambda y:(value(y)[:1],jacobian(y)[:1]))
    evaluator=AnalyticLeastSquares(value,jacobian,2)
    result=solve(evaluator,x,[],Options(iterations=1,damping=0.,half_step_trial=True),
                 observables=geometry,retract_observables=True)
    row=result['history'][0]
    assert row['half_step_trial']['accepted']
    info=row['half_step_trial']['soft_observable']
    np.testing.assert_allclose(value(np.asarray(result['x']))[:1],info['target_phi'],atol=1e-12)
    np.testing.assert_allclose(info['target_phi'],value(x)[:1]+jacobian(x)[:1]@row['tangent_step'],atol=1e-15)
    assert result['work']['residual_evaluations']==1+row['soft_observable']['residual_evaluations']+info['residual_evaluations']


def test_affine_primitives_are_preserved_at_free_proposal_and_reduced_rank_is_explicit():
    from composite_step import HingePenalties
    value = lambda x: np.array([x[0]+x[1]**2+x[2]**2, x[0]-.2])
    jacobian = lambda x: np.array([[1.,2*x[1],2*x[2]],[1.,0.,0.]])
    groups=[{'matrix':[[0.,1.,0.],[0.,1.,1.]],'offset':[-.5,-.4],
             'coefficient':.7,'residual_sign':1.,'residual_index':0,'aggregation':'sum'},
            {'matrix':[[0.,-1.,0.],[0.,-1.,-1.]],'offset':[.2,.7],
             'coefficient':.3,'residual_sign':1.,'residual_index':1,'aggregation':'max'}]
    penalties=HingePenalties(groups)
    matrix=affine_primitive_matrix(groups,3)
    x=np.array([.2,.4,.3]);p=np.array([.01,.2,-.1])
    geometry=SoftObservableGeometry([0],lambda z:(value(z)[:1],jacobian(z)[:1]),
                                    affine_primitives=matrix)
    evaluator=AnalyticLeastSquares(value,jacobian,3)
    y,r,info=geometry.trial(evaluator,x,value(x),p,np.array([2.,.7,3.]),lambda:True)
    assert info['affine_primitive_rank']==2 and info['rank']==1
    np.testing.assert_allclose(matrix@(y-x-p),0.,atol=2e-16)
    np.testing.assert_allclose(penalties.residual(y),penalties.residual(x+p),atol=2e-16)
    assert np.linalg.norm(matrix@p)>.1
    np.testing.assert_allclose(r[:1],value(x)[:1]+jacobian(x)[:1]@p,atol=1e-12)
    geometry.affine_primitives=np.eye(3)
    with pytest.raises(RetractionFailure) as failed:
        geometry.trial(evaluator,x,value(x),p,np.ones(3),lambda:True)
    assert failed.value.information['status']=='rank_failure'
    assert evaluator.work.residual_evaluations==1


@pytest.mark.parametrize('sample',['DoubleGauss','Telephoto','ReverseTelephoto'])
def test_public_focal_observable_matches_independent_engine_and_derivative(sample):
    pytest.importorskip('optiland')
    from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
    evaluator=OptilandResidualEvaluator({'sample':sample,'pupil_rings':1})
    geometry=optiland_focal_geometry(evaluator)
    x=evaluator.x0+.0001*evaluator.step_scale*np.random.default_rng(3).normal(size=evaluator.n_variables)
    phi,gradient=geometry.at(x)
    actual=evaluator.residual(x)[geometry.indices]
    np.testing.assert_allclose(phi,actual,rtol=1e-10,atol=1e-12)
    direction=evaluator.step_scale*np.random.default_rng(7).normal(size=evaluator.n_variables)
    h=1e-6
    difference=(evaluator.residual(x+h*direction)-evaluator.residual(x-h*direction))[geometry.indices]/(2*h)
    np.testing.assert_allclose(gradient@direction,difference,rtol=1e-6,atol=1e-8)
