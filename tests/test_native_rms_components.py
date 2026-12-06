"""Objective equivalence must not exclude tiny, numerically noisy RMS groups."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from native_rms_components import require_objective_equivalence
from optical_design_optimizer.problem import EvaluationFailure
from native_rms_components import NativeRWCEComponents
from types import SimpleNamespace


def test_tiny_group_is_compared_in_the_complete_objective():
    # The group relative norm error is 1e-4, while its squared-cost error is
    # less than 3e-20 of the full objective.  No residual is rescaled.
    discrepancy=require_objective_equivalence(1.,[(1e-8,np.array([1.0001e-8]))])
    assert 0.<discrepancy<3e-20


def test_uniform_residual_units_preserve_the_decision():
    for unit in (1e-100,1.,1e100):
        require_objective_equivalence(unit,[(1e-8*unit,np.array([1.0001e-8*unit]))])
        with pytest.raises(EvaluationFailure):
            require_objective_equivalence(unit,[(.5*unit,np.array([.6*unit]))])


def test_opposing_group_errors_cannot_hide_a_definition_change():
    # Both total squared norms equal one, but their original groups differ.
    with pytest.raises(EvaluationFailure):
        require_objective_equivalence(1.,[(np.sqrt(.4),np.array([np.sqrt(.6)])),
                                         (np.sqrt(.6),np.array([np.sqrt(.4)]))])


def test_zero_original_objective_requires_zero_components():
    assert require_objective_equivalence(0.,[(0.,np.zeros(3))])==0.
    with pytest.raises(EvaluationFailure):
        require_objective_equivalence(0.,[(0.,np.array([1e-100]))])


def test_retained_reads_preserve_api_residuals_with_a_separate_bulk_scalar():
    exact=np.array([2.123456789012345,5.,.3333333333333333])
    bulk=np.array([2.123456789012,5.,.3333333333333,3.,4.])
    reads=[]
    calculations=[]
    def operand(row):
        reads.append(row)
        return SimpleNamespace(Value=exact[row-1])
    def calculate(source):
        calculations.append(source)
        return 123., None, [{'row':i+1,'value':value} for i,value in enumerate(bulk)]
    model=NativeRWCEComponents.__new__(NativeRWCEComponents)
    model.auxiliary=SimpleNamespace(_apply=lambda x:None,_calculate=calculate,
        system=SimpleNamespace(MFE=SimpleNamespace(GetOperandAt=operand)))
    model.original_positions=np.array([0,1,2])
    model.original_scales=np.ones(3)
    model.original_targets=np.zeros(3)
    model.retained_original_slots=np.array([0,2])
    model.components=[{'slot':1,'shadow_rows':[4,5],'factor':np.ones(2)}]
    api=model.evaluate_augmented([], 'merit_file', original_value_source='api')
    assert reads==[1,2,3]
    reads.clear()
    retained=model.evaluate_augmented([], 'merit_file', original_value_source='retained_api')
    assert reads==[1,3]
    assert len(calculations)==2
    np.testing.assert_array_equal(api[1],retained[1])
    assert retained[0]==np.linalg.norm(bulk[:3])
    assert retained[0]!=api[0]
