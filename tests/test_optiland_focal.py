"""Verify the inferred chart against the independent optical engine."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('optiland')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from optiland_focal import TangentFocalGeometry
from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator


@pytest.mark.parametrize('sample',['CookeTriplet','Telephoto','AsphericSinglet'])
def test_focal_motion_retains_native_tangent_and_optical_power(sample):
    evaluator=OptilandResidualEvaluator({'sample':sample,'pupil_rings':1,
        'perturbation':{'seed':1,'bending':.01,'spacing':.01}})
    geometry=TangentFocalGeometry(evaluator)
    original=evaluator.residual(evaluator.x0)
    np.testing.assert_allclose(geometry.to_native_jacobian(evaluator.x0),
                               np.eye(evaluator.n_variables),rtol=0,atol=1e-12)
    np.testing.assert_allclose(evaluator.residual(geometry.to_native(evaluator.x0)),
                               original,rtol=1e-10,atol=1e-14)
    direction=np.random.default_rng(3).normal(size=evaluator.n_variables)
    direction*=evaluator.step_scale/np.linalg.norm(direction)
    for amount in [.002,-.002]:
        point=evaluator.x0+amount*direction
        native=geometry.to_native(point)
        evaluator.residual(native)
        focal=evaluator._scalar(evaluator.lens.paraxial.f2())
        expected=(geometry.chart_origin+geometry.forward@(point-geometry.origin))[geometry.pivot]
        np.testing.assert_allclose(focal,expected,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose((geometry.from_native(native)-point)/evaluator.step_scale,
                                   0.,rtol=0,atol=1e-12)
