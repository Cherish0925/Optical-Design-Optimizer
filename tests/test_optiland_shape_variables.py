"""Declared surface freedoms preserve the seed and change real optical rays."""
import numpy as np
import pytest

pytest.importorskip('optiland')

from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
from optical_design_optimizer.evaluators.finite_difference import (
    FiniteDifferenceLeastSquares, FiniteDifferenceOptions,
)


def task(sample='AsphericSinglet', backend='numpy'):
    return {'sample':sample, 'pupil_rings':1, 'backend':backend,
            'surface_parameters':[{'surface':1, 'conic':True,
                                   'asphere_powers':[4,6,8,10,12],
                                   'reference_radius':10.}]}


def test_vertex_focal_length_matches_small_actual_rays_with_a_quadratic_sag_term():
    evaluator=OptilandResidualEvaluator({**task(),'focal_definition':'vertex_curvature'})
    lens=evaluator.lens
    model=evaluator._scalar(evaluator._focal_length())
    native=evaluator._scalar(lens.paraxial.f2())
    assert abs(model-native)>1e-3
    measured=[]
    for pupil_height in [1e-3,1e-4]:
        lens.trace_generic(0.,0.,0.,pupil_height,lens.wavelengths.primary_wavelength.value)
        first=float(np.asarray(lens.surfaces[1].y).reshape(-1)[0])
        last=lens.surfaces[-2]
        angle=float(np.asarray(last.M/last.N).reshape(-1)[0])
        measured.append(-first/angle)
    assert measured[-1]==pytest.approx(model,rel=1e-7)
    assert abs(measured[-1]-model)<.02*abs(measured[0]-model)


@pytest.mark.parametrize('sample',['AsphericSinglet','DoubleGauss','TessarLens'])
def test_declared_shape_space_preserves_seed_rays_and_paraxial_target(sample):
    base=OptilandResidualEvaluator({'sample':sample,'pupil_rings':1})
    original=base.residual(base.x0)
    expanded=OptilandResidualEvaluator(task(sample))
    np.testing.assert_allclose(expanded.residual(expanded.x0),original,rtol=1e-10,atol=1e-13)
    assert expanded.n_variables==base.n_variables+6
    assert expanded._focal_reference==pytest.approx(base._focal_reference,rel=1e-13)
    x=expanded.x0.copy()
    x[-5:]+=1e-5*expanded.step_scale[-5:]
    changed=expanded.residual(x)
    assert np.linalg.norm(changed-original)>1e-12
    np.testing.assert_allclose(expanded.residual(expanded.x0),original,rtol=1e-10,atol=1e-13)


def test_native_sag_uses_declared_power_and_aperture_normalization():
    evaluator=OptilandResidualEvaluator(task())
    geometry=evaluator.lens.surfaces[1].geometry
    radius=7.3
    original=float(geometry.sag(radius,0.))
    for j in range(evaluator.n_variables-5,evaluator.n_variables):
        x=evaluator.x0.copy()
        x[j]+=2e-5*evaluator.step_scale[j]
        evaluator._apply(x)
        power=evaluator.variables[j]['power']
        expected=2e-5*10.*(radius/10.)**power
        assert float(geometry.sag(radius,0.))-original==pytest.approx(expected,rel=1e-9,abs=1e-14)
    evaluator._apply(evaluator.x0)


def test_shape_ad_matches_independent_scaled_finite_differences():
    pytest.importorskip('torch')
    evaluator=OptilandResidualEvaluator({**task(backend='torch'),'focal_definition':'vertex_curvature'})
    point=evaluator.x0.copy()
    point[-5:]+=1e-6*evaluator.step_scale[-5:]
    difference=FiniteDifferenceLeastSquares(evaluator,
        FiniteDifferenceOptions(method='central',relative_step=1e-6),evaluator.step_scale)
    expected=difference.jacobian(point)*evaluator.step_scale
    actual=evaluator.jacobian(point,strategy='reverse-mode')*evaluator.step_scale
    np.testing.assert_allclose(actual,expected,rtol=2e-4,atol=2e-7)


def test_quadratic_asphere_term_is_not_silently_added_as_a_new_focal_variable():
    definition=task()
    definition['surface_parameters'][0]['asphere_powers']=[2,4]
    with pytest.raises(ValueError,match='at least four'):
        OptilandResidualEvaluator(definition)


def test_surface_coordinates_keep_all_directions_and_original_spacing_penalties():
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
    from optiland_shape_coordinates import shape_coordinates
    from mapped_composite import MappedHingePenalties

    evaluator=OptilandResidualEvaluator(task())
    coordinates=shape_coordinates(evaluator)
    origin=coordinates.from_native(evaluator.x0)
    np.testing.assert_array_equal(origin,np.zeros(evaluator.n_variables))
    direction=np.random.default_rng(7).normal(size=evaluator.n_variables)*1e-5
    physical=coordinates.to_native(origin+direction)
    np.testing.assert_allclose(coordinates.from_native(physical),origin+direction,rtol=1e-8,atol=1e-12)
    np.testing.assert_allclose(physical-evaluator.x0,
                               coordinates.to_native_jacobian(origin)@direction,rtol=1e-8,atol=1e-12)
    point=evaluator.x0.copy()
    point[evaluator._thickness_indices[-1]]=evaluator.thickness_upper[-1]*1.01
    y=coordinates.from_native(point)
    residual=evaluator.residual(point)
    model=MappedHingePenalties(evaluator.penalty_groups(),coordinates)
    np.testing.assert_allclose(model.residual(y,residual),residual[model.indices],rtol=1e-12,atol=1e-12)
