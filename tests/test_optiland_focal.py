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


def test_native_automatic_derivative_composes_with_focal_motion():
    pytest.importorskip('torch')
    evaluator=OptilandResidualEvaluator({'sample':'CookeTriplet','pupil_rings':1,
                                         'backend':'torch'})
    geometry=TangentFocalGeometry(evaluator)
    rng=np.random.default_rng(4)
    point=evaluator.x0+.002*rng.normal(size=evaluator.n_variables)*evaluator.step_scale
    direction=rng.normal(size=evaluator.n_variables)*evaluator.step_scale
    native=geometry.to_native(point)
    actual=evaluator.jacobian(native,strategy='reverse-mode')@geometry.to_native_jacobian(point)
    h=1e-5
    expected=(evaluator.residual(geometry.to_native(point+h*direction))-
              evaluator.residual(geometry.to_native(point-h*direction)))/(2*h)
    np.testing.assert_allclose(actual@direction,expected,rtol=2e-5,atol=1e-8)


def test_vertex_definition_infers_fixed_a2_without_consuming_shape_directions():
    evaluator=OptilandResidualEvaluator({'sample':'AsphericSinglet','pupil_rings':1,
        'focal_definition':'vertex_curvature',
        'surface_parameters':[{'surface':1,'conic':True,'asphere_powers':[4,6,8],
                               'reference_radius':10.}]})
    surface=evaluator.lens.surfaces[1]
    wave=evaluator.lens.wavelengths.primary_wavelength.value
    index=evaluator._scalar(surface.material_post.n(wave))
    a2=evaluator._scalar(surface.geometry.coefficients[0])
    # This sample has one curved air/glass interface and a planar rear face.
    # Its independent surface-power formula checks the selected adapter API.
    expected_focal=1/((index-1)*(1/surface.geometry.radius+2*a2))
    np.testing.assert_allclose(evaluator._focal_length(),expected_focal,rtol=2e-15)
    geometry=TangentFocalGeometry(evaluator)
    np.testing.assert_allclose(geometry.model.curvature_offsets,[2*a2,0.],rtol=0,atol=0)
    np.testing.assert_allclose(geometry.to_native_jacobian(evaluator.x0),
                               np.eye(evaluator.n_variables),rtol=0,atol=1e-12)
    point=evaluator.x0.copy()
    point[0]+=1e-4*evaluator.step_scale[0]
    point[-4:]+=[.2,1e-7,1e-9,1e-11]
    native=geometry.to_native(point)
    evaluator._apply(evaluator.be.array(native))
    expected=(geometry.chart_origin+geometry.forward@(point-geometry.origin))[geometry.pivot]
    np.testing.assert_allclose(evaluator._focal_length(),expected,rtol=2e-15)
    np.testing.assert_array_equal(native[-4:],point[-4:])
