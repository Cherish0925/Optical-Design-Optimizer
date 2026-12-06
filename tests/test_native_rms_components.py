"""Objective equivalence must not exclude tiny, numerically noisy RMS groups."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from native_rms_components import require_objective_equivalence
from optical_design_optimizer.problem import EvaluationFailure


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
