"""Actual ray-tracing and optical-state checks for the optional engine."""
import numpy as np
import pytest

pytest.importorskip('optiland')

from optical_design_optimizer.evaluators.optiland import (
    OptilandResidualEvaluator, HybridOptilandResidualEvaluator,
)
from optical_design_optimizer.evaluators.finite_difference import (
    FiniteDifferenceLeastSquares, FiniteDifferenceOptions,
)


def test_fixed_optical_state_and_spot_merit():
    evaluator = OptilandResidualEvaluator({'sample': 'CookeTriplet', 'pupil_rings': 2})
    x = evaluator.x0.copy()
    residual = evaluator.residual(x)
    # Independent unweighted assembly is equivalent here because the sample
    # has equal field/wavelength weights. Center across all colors per field.
    spots = []
    for wave in evaluator._waves:
        rays = evaluator.lens.trace_generic(evaluator._hx, evaluator._hy,
                                            evaluator._px, evaluator._py, wave)
        spots.append(np.stack([rays.x, rays.y], axis=-1).reshape(3, -1, 2))
    spots = np.asarray(spots)
    centers = spots.mean(axis=(0, 2), keepdims=True)
    rms = np.sqrt(np.mean(np.sum((spots-centers)**2, axis=-1)))
    np.testing.assert_allclose(np.linalg.norm(residual), rms/evaluator.length, rtol=1e-10)
    changed = x.copy(); changed[-1] *= 1.001
    assert not np.array_equal(evaluator.residual(changed), residual)
    np.testing.assert_array_equal(evaluator.residual(x), residual)
    assert evaluator.work.residual_evaluations == 3


def test_physical_perturbation_and_spacing_hinges():
    evaluator = OptilandResidualEvaluator({'sample': 'DoubleGauss', 'pupil_rings': 1,
        'perturbation': {'seed': 7, 'bending': .02, 'spacing': .02}})
    delta = evaluator.x0-evaluator.nominal
    np.testing.assert_allclose(delta@evaluator._power, 0., atol=1e-15)
    np.testing.assert_allclose(delta[evaluator._thickness_indices].sum(), 0., atol=1e-13)
    x = evaluator.nominal.copy()
    index = evaluator._thickness_indices[-1]
    x[index] = evaluator.thickness_upper[-1]+.1
    residual = evaluator.residual(x)
    for group in evaluator.penalty_groups():
        value = (np.asarray(group['matrix'])@x+group['offset']).sum()
        expected = group['coefficient']*max(value, 0.)
        np.testing.assert_allclose(residual[group['residual_index']], expected, atol=1e-15)
    assert evaluator.components(x, residual)['maximum_upper_spacing_violation_mm'] == pytest.approx(.1)


def test_actual_finite_difference_directional_derivative():
    evaluator = OptilandResidualEvaluator({'sample': 'CementedAchromat', 'pupil_rings': 1})
    difference = FiniteDifferenceLeastSquares(evaluator,
        FiniteDifferenceOptions(method='central', relative_step=1e-5), evaluator.step_scale)
    jacobian = difference.jacobian(evaluator.x0)
    direction = evaluator.step_scale/np.sqrt(evaluator.n_variables)
    h = 1e-5
    direct = (evaluator.residual(evaluator.x0+h*direction)-
              evaluator.residual(evaluator.x0-h*direction))/(2*h)
    np.testing.assert_allclose(jacobian@direction, direct, rtol=2e-4, atol=1e-8)


@pytest.mark.parametrize('sample', ['CookeTriplet', 'CementedAchromat', 'AsphericSinglet'])
def test_automatic_derivative_matches_physical_finite_difference(sample):
    pytest.importorskip('torch')
    evaluator = OptilandResidualEvaluator({'sample': sample, 'pupil_rings': 1,
                                           'backend': 'torch'})
    difference = FiniteDifferenceLeastSquares(evaluator,
        FiniteDifferenceOptions(method='central', relative_step=1e-5), evaluator.step_scale)
    expected = difference.jacobian(evaluator.x0)*evaluator.step_scale
    before = evaluator.work.residual_evaluations
    for strategy in ['forward-mode', 'reverse-mode']:
        actual = evaluator.jacobian(evaluator.x0, strategy=strategy)*evaluator.step_scale
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8)
    assert evaluator.work.residual_evaluations-before == 2
    assert evaluator.work.jacobian_evaluations == 2


def test_reflective_path_is_not_treated_as_forward_axial_spacing():
    with pytest.raises(ValueError, match='Reflected-path'):
        OptilandResidualEvaluator({'sample': 'HubbleTelescope'})


def test_hybrid_preserves_numpy_state_and_differentiates_same_residual():
    pytest.importorskip('torch')
    evaluator=HybridOptilandResidualEvaluator({'sample':'CookeTriplet','pupil_rings':1})
    point=evaluator.x0.copy()
    initial=evaluator.residual(point)
    derivative=evaluator.jacobian(point)
    np.testing.assert_array_equal(evaluator.residual(point),initial)
    direction=np.random.default_rng(6).normal(size=len(point))*evaluator.step_scale
    h=1e-5
    expected=(evaluator.residual(point+h*direction)-evaluator.residual(point-h*direction))/(2*h)
    np.testing.assert_allclose(derivative@direction,expected,rtol=2e-5,atol=1e-8)
    np.testing.assert_array_equal(evaluator.residual(point),initial)
    assert evaluator.work.residual_evaluations == 6
    assert evaluator.work.jacobian_evaluations == 1
    assert evaluator.work.residual_seconds > 0
    assert evaluator.work.jacobian_seconds > 0


def test_finite_conjugate_target_is_fixed_before_physical_perturbation():
    task={'sample':'UVProjectionLens','pupil_rings':1,
          'perturbation':{'seed':1,'bending':.02,'spacing':.02},
          'image_scale':{'type':'transverse_magnification','target':'nominal','weight':1.}}
    evaluator=OptilandResidualEvaluator(task)
    target=evaluator.magnification_target
    initial=evaluator.residual(evaluator.x0)
    nominal=evaluator.residual(evaluator.nominal)
    assert nominal[evaluator.n_image_residuals+1] == pytest.approx(0.,abs=1e-14)
    assert abs(initial[evaluator.n_image_residuals+1]) > 1e-6
    # Independently trace a paraxial marginal ray from the finite object.
    evaluator.residual(evaluator.x0)
    y,u=evaluator.object_distance,1.
    wave=evaluator.lens.wavelengths.primary_wavelength.value
    n_object=evaluator._scalar(evaluator.lens.surfaces[1].material_pre.n(wave))
    for surface in evaluator.lens.surfaces.surfaces[1:-1]:
        before=evaluator._scalar(surface.material_pre.n(wave))
        after=evaluator._scalar(surface.material_post.n(wave))
        radius=evaluator._scalar(surface.geometry.radius)
        u=before/after*u-(after-before)/(after*radius)*y
        index=evaluator.lens.surfaces.surfaces.index(surface)
        y+=evaluator._scalar(evaluator.lens.surfaces.get_thickness(index))*u
    expected=n_object/(after*u)
    actual=evaluator.components(evaluator.x0,initial)
    assert actual['transverse_magnification'] == pytest.approx(expected,rel=1e-11)
    assert actual['normalized_magnification_error'] == pytest.approx((expected-target)/abs(target),rel=1e-10)
    for group in evaluator.penalty_groups():
        assert group['residual_index'] >= evaluator.n_image_residuals+2


def test_magnification_automatic_derivative_includes_target_row():
    pytest.importorskip('torch')
    evaluator=HybridOptilandResidualEvaluator({'sample':'UVProjectionLens','pupil_rings':1,
        'image_scale':{'type':'transverse_magnification','target':'nominal','weight':1.}})
    point=evaluator.x0
    derivative=evaluator.jacobian(point)
    direction=np.random.default_rng(8).normal(size=len(point))*evaluator.step_scale
    h=1e-5
    expected=(evaluator.residual(point+h*direction)-evaluator.residual(point-h*direction))/(2*h)
    row=evaluator.n_image_residuals+1
    np.testing.assert_allclose(derivative[row]@direction,expected[row],rtol=2e-6,atol=1e-8)
