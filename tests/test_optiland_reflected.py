"""Real reflected rays, signed path motion and the original merit definition."""
import numpy as np
import pytest

pytest.importorskip('optiland')

from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
from optical_design_optimizer.evaluators.finite_difference import (
    FiniteDifferenceLeastSquares, FiniteDifferenceOptions,
)


def telescope_task(**extra):
    return {'sample': 'HubbleTelescope', 'axial_path': 'signed',
            'pupil_inner_radius': 177.80035/1200, 'pupil_rings': 3,
            'spacing_surfaces': [2, 3], 'focal_definition': 'vertex_curvature',
            'surface_parameters': [{'surface': 2, 'conic': True},
                                   {'surface': 3, 'conic': True}], **extra}


def test_reflected_paraxial_power_matches_small_real_rays():
    e = OptilandResidualEvaluator(telescope_task())
    nominal = e.residual(e.x0)
    np.testing.assert_allclose(e._focal_length(), e.lens.paraxial.f2(), rtol=2e-13)
    # A separate geometric paraxial probe removes the obscuration only for
    # these near-axis rays; the optimization objective keeps the aperture.
    surface = e.lens.surfaces[2]
    aperture = surface.aperture
    try:
        surface.aperture = None
        pupil = np.array([1e-5, 2e-5])
        zeros = np.zeros_like(pupil)
        rays = e.lens.trace_generic(zeros, zeros, pupil, zeros, .55)
        focal = -1200*pupil/(rays.L/rays.N)
        np.testing.assert_allclose(focal, e._scalar(e._focal_length()), rtol=1e-8)
    finally:
        surface.aperture = aperture
    np.testing.assert_array_equal(e.residual(e.x0), nominal)
    radius2 = np.sum(e._pupil**2, axis=1)
    assert np.all(radius2 > e.pupil_inner_radius**2)
    assert len(radius2) == 6*3**2
    assert e.variables == [
        {'kind': 'curvature', 'surface': 2}, {'kind': 'thickness', 'surface': 2},
        {'kind': 'curvature', 'surface': 3}, {'kind': 'thickness', 'surface': 3},
        {'kind': 'conic', 'surface': 2}, {'kind': 'conic', 'surface': 3}]


def test_mixed_reflected_path_includes_the_image_material_interface():
    e = OptilandResidualEvaluator({
        'sample': 'UVReflectingMicroscope', 'axial_path': 'signed',
        'pupil_inner_radius': .4, 'pupil_rings': 3,
        'focal_definition': 'vertex_curvature',
    })
    image = list(e.lens.surfaces)[-1]
    assert e._scalar(image.material_pre.n(.27)) == pytest.approx(1.498)
    assert e._scalar(image.material_post.n(.27)) == pytest.approx(1.)
    nominal = e.residual(e.x0)
    focal = e._scalar(e._focal_length())
    np.testing.assert_allclose(focal, e._scalar(e.lens.paraxial.f2()), rtol=2e-13)
    apertures = [surface.aperture for surface in e.lens.surfaces]
    try:
        # Only these independent near-axis rays bypass the central obscuration.
        for surface in e.lens.surfaces:
            surface.aperture = None
        pupil = np.array([1e-5, 2e-5])
        zeros = np.zeros_like(pupil)
        diameter = e._scalar(e.lens.paraxial.EPD())
        rays = e.lens.trace_generic(zeros, zeros, pupil, zeros, .27)
        ray_focal = -.5*diameter*pupil/(rays.L/rays.N)
        np.testing.assert_allclose(ray_focal, focal, rtol=2e-8)
    finally:
        for surface, aperture in zip(e.lens.surfaces, apertures):
            surface.aperture = aperture
    np.testing.assert_array_equal(e.residual(e.x0), nominal)


def test_return_leg_spacing_and_composite_penalties_have_same_sign():
    e = OptilandResidualEvaluator(telescope_task(
        spacing_lower_fraction=.99, spacing_upper_fraction=1.01,
        perturbation={'seed': 2, 'spacing': .001}))
    indices = e._thickness_indices
    signed_length_change = np.sign(e.nominal[indices]) @ (e.x0-e.nominal)[indices]
    assert abs(signed_length_change) < 1e-12
    x = e.nominal.copy()
    x[indices[0]] = e.thickness_lower[0]-1.
    residual = e.residual(x)
    assert e.components(x, residual)['maximum_lower_spacing_violation_mm'] == pytest.approx(1.)
    for group in e.penalty_groups():
        values = np.asarray(group['matrix'])@x + group['offset']
        expected = group['coefficient']*np.maximum(values, 0.).sum()
        assert residual[group['residual_index']] == pytest.approx(expected, abs=1e-15)
    for index in indices:
        surface = e.variables[index]['surface']
        assert e._scalar(e.lens.surfaces.get_thickness(surface)) == pytest.approx(x[index])


def test_reflected_full_residual_direction_matches_numerical_jacobian():
    e = OptilandResidualEvaluator(telescope_task())
    fd = FiniteDifferenceLeastSquares(e, FiniteDifferenceOptions(
        method='central', relative_step=1e-6), e.step_scale)
    jacobian = fd.jacobian(e.x0)
    direction = np.random.default_rng(2).normal(size=e.n_variables)*e.step_scale
    h = 1e-6
    derivative = (e.residual(e.x0+h*direction)-e.residual(e.x0-h*direction))/(2*h)
    np.testing.assert_allclose(jacobian@direction, derivative, rtol=2e-4, atol=1e-8)


def test_reflected_automatic_derivatives_keep_both_signed_legs():
    pytest.importorskip('torch')
    e = OptilandResidualEvaluator(telescope_task(backend='torch', pupil_rings=1))
    fd = FiniteDifferenceLeastSquares(e, FiniteDifferenceOptions(
        method='central', relative_step=1e-6), e.step_scale)
    expected = fd.jacobian(e.x0)*e.step_scale
    actual = e.jacobian(e.x0, strategy='reverse-mode')*e.step_scale
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=1e-8)
