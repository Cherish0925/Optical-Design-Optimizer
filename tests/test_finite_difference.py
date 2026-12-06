import numpy as np
import pytest

from optical_design_optimizer import Bounds, DLSOptions, DampedLeastSquares
from optical_design_optimizer.evaluators import (
    AnalyticLeastSquares,
    FiniteDifferenceLeastSquares,
)
from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceOptions


def _residual_source(residual, n, bounds=None):
    def unavailable(_x):
        raise RuntimeError("native Jacobian is intentionally unavailable")

    return AnalyticLeastSquares(residual, unavailable, n, bounds)


def test_central_difference_matches_analytic_jacobian():
    def residual(x):
        return np.array([x[0] ** 2 + 3.0 * x[1], np.sin(x[0] - x[1])])

    x = np.array([0.7, -0.3])
    expected = np.array(
        [[2.0 * x[0], 3.0], [np.cos(x[0] - x[1]), -np.cos(x[0] - x[1])]]
    )
    problem = FiniteDifferenceLeastSquares(_residual_source(residual, 2))
    problem.residual(x)
    actual = problem.jacobian(x)
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-8)
    assert problem.work.residual_evaluations == 5
    assert problem.work.jacobian_evaluations == 0
    assert problem.work.jacobian_requests == 1


def test_difference_respects_a_bound():
    def residual(x):
        return np.array([x[0] ** 2])

    bounds = Bounds(np.array([0.0]), np.array([1.0]))
    problem = FiniteDifferenceLeastSquares(_residual_source(residual, 1, bounds))
    x = np.array([0.0])
    problem.residual(x)
    jacobian = problem.jacobian(x)
    assert abs(jacobian[0, 0]) < 1e-6


def test_dls_runs_with_only_residual_access():
    def residual(x):
        return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])

    problem = FiniteDifferenceLeastSquares(_residual_source(residual, 2))
    result = DampedLeastSquares(
        DLSOptions(max_residual_evaluations=5000)
    ).solve(problem, np.array([-1.2, 1.0]))
    assert result.merit < 1e-14
    assert np.linalg.norm(result.x - np.ones(2)) < 1e-6
    assert result.jacobian_evaluations == 0
    assert result.jacobian_requests > 0
    assert result.residual_evaluations > result.jacobian_requests


@pytest.mark.parametrize("length_unit", [1.0, 1e-3, 1e3])
@pytest.mark.parametrize("last_coefficient", [0.0, 0.03])
@pytest.mark.parametrize("method", ["central", "forward", "forward-first"])
def test_asphere_derivatives_preserve_physical_units_and_bounds(length_unit, last_coefficient, method):
    # A polynomial sag z(r) = sum A_p r**p. beta_p = A_p a**(p-1)
    # describes z/a on the same normalized aperture under any length unit.
    powers = np.array([4, 8, 12, 16])
    aperture = 100.0 * length_unit
    scales = aperture ** (1 - powers)
    rho = np.linspace(0.1, 1.0, 9)
    sag_basis = rho[:, None] ** powers
    slope_basis = powers * rho[:, None] ** (powers - 1)
    beta = np.array([-0.02, 0.015, 0.03, last_coefficient])
    bounds = Bounds(
        np.array([-0.02, -0.1, -0.1, -0.1]) * scales,
        np.array([0.1, 0.015, 0.1, 0.1]) * scales,
    )

    def residual(x):
        assert np.all(x >= bounds.lower) and np.all(x <= bounds.upper)
        sag = sag_basis @ (x / scales)
        slope = slope_basis @ (x / scales)
        # Smooth optical-like observables: phase and the radial component of
        # the surface normal. Their derivatives are independently analytic.
        return np.r_[np.sin(sag), slope / np.sqrt(1.0 + slope**2)]

    sag = sag_basis @ beta
    slope = slope_basis @ beta
    expected = np.vstack([
        np.cos(sag)[:, None] * sag_basis,
        (1.0 + slope**2)[:, None] ** -1.5 * slope_basis,
    ])
    problem = FiniteDifferenceLeastSquares(
        _residual_source(residual, 4, bounds),
        FiniteDifferenceOptions(method=method), step_scale=scales
    )
    actual = problem.jacobian(beta * scales) * scales
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-9)
    assert problem.work.residual_evaluations == (5 if method == "forward-first" else 9)


@pytest.mark.parametrize("scale", [None, 1.0, 1e-30])
def test_minimum_step_uses_caller_coordinates(scale):
    # Deliberately make the requested minimum dominate the relative step.
    # This also checks that an unscaled caller retains its absolute minimum.
    unit = 1.0 if scale is None else scale
    points = []

    def residual(x):
        points.append(float(x[0] / unit))
        return np.array([np.sin(x[0] / unit)])

    problem = FiniteDifferenceLeastSquares(
        _residual_source(residual, 1),
        FiniteDifferenceOptions(relative_step=1e-8, minimum_step=1e-3),
        step_scale=None if scale is None else np.array([scale]),
    )
    actual = problem.jacobian(np.zeros(1)) * unit
    np.testing.assert_allclose(actual, [[1.0]], rtol=2e-7)
    np.testing.assert_allclose(points, [0.0, 1e-3, -1e-3], rtol=1e-15)


@pytest.mark.parametrize("side", ["both", "lower", "upper"])
@pytest.mark.parametrize("method", ["central", "forward-first"])
@pytest.mark.parametrize("explicit", [False, True])
def test_sub_ulp_requests_use_actual_bounded_points(side, method, explicit):
    centre = 1.0
    spacing = np.spacing(centre)
    lower = centre if side == "lower" else centre - 2 * spacing
    upper = centre if side == "upper" else centre + 2 * spacing
    bounds = Bounds(np.array([lower]), np.array([upper]))
    points = []

    def residual(x):
        assert lower <= x[0] <= upper
        points.append(x[0])
        local = (x[0] - centre) / spacing
        return np.array([local + local**2])

    problem = FiniteDifferenceLeastSquares(
        _residual_source(residual, 1, bounds),
        FiniteDifferenceOptions(method=method, relative_step=.1 if explicit else 1e-20,
                                minimum_step=.5 if explicit else 1e-22),
    )
    # An explicit underflowed interval bypasses both the abs(x) rule and its
    # minimum. It still differentiates using representable bounded neighbours.
    actual = problem.jacobian(np.array([centre]),
                              absolute_steps=np.zeros(1) if explicit else None) * spacing
    # The first-order secant has the expected quadratic bias. At x=1 the
    # preceding float is half as far away as the following float, so using the
    # requested sub-ULP h instead of the actual displacement cannot pass.
    expected = (0.5 if side == "upper" else 2.) if method == "forward-first" else 1.
    np.testing.assert_allclose(actual, [[expected]], rtol=1e-14)
    calls = 2 if method == "forward-first" else 3
    assert len(set(points)) == calls
    assert problem.work.residual_evaluations == calls


@pytest.mark.parametrize("method,side_calls,tolerance", [("central", 2, 1e-7), ("forward-first", 1, 5e-4)])
@pytest.mark.parametrize("cached_centre", [False, True])
def test_response_intervals_resolve_rapid_smooth_variation_without_extra_calls(method, side_calls, tolerance, cached_centre):
    frequency = 1e6
    relative = np.cbrt(np.finfo(float).eps)
    bounds = Bounds(np.array([1.]), np.array([2.]))

    def residual(x):
        assert bounds.lower[0] <= x[0] <= bounds.upper[0]
        return np.array([1. + np.sin(frequency*(x[0]-1.))])

    ordinary = FiniteDifferenceLeastSquares(
        _residual_source(residual, 1, bounds),
        FiniteDifferenceOptions(method=method, relative_step=relative),
    )
    adaptive = FiniteDifferenceLeastSquares(
        _residual_source(residual, 1, bounds),
        FiniteDifferenceOptions(method=method, relative_step=relative, response_scaled=True),
    )
    first = adaptive.jacobian(np.array([1.]))
    np.testing.assert_array_equal(first, ordinary.jacobian(np.array([1.])))
    assert first[0, 0] < 0.  # The coarse ordinary stencil aliases a positive derivative.
    previous_norm = abs(first[0, 0])
    first *= 1e12  # An in-place solver secant update must not change the policy.

    x = np.array([1. + np.pi/(6*frequency)])
    if cached_centre:
        adaptive.residual(x)
    actual = adaptive.jacobian(x)
    expected = frequency*np.cos(frequency*(x[0]-1.))
    np.testing.assert_allclose(actual, [[expected]], rtol=tolerance)
    np.testing.assert_allclose(adaptive.last_requested_steps,
                               relative*np.linalg.norm(residual(x))/previous_norm, rtol=1e-14)
    assert adaptive.work.jacobian_requests == 2
    assert adaptive.work.residual_evaluations == 2*(1+side_calls)


@pytest.mark.parametrize("coordinate_unit", [1e-30, 1., 1e12])
@pytest.mark.parametrize("residual_unit", [1e-170, 1., 1e170])
def test_response_intervals_preserve_variable_and_uniform_residual_units(coordinate_unit, residual_unit):
    scales = coordinate_unit*np.array([1., 3.])
    z = np.array([.1, -.2])

    def residual(x):
        u, v = x/scales
        return residual_unit*np.array([3.+np.exp(20*u), np.sin(4*v), u-v])

    problem = FiniteDifferenceLeastSquares(
        _residual_source(residual, 2),
        FiniteDifferenceOptions(relative_step=2e-4, response_scaled=True), step_scale=scales,
    )
    first = problem.jacobian(z*scales)*scales/residual_unit
    actual = problem.jacobian(z*scales)*scales/residual_unit
    expected = np.array([[20*np.exp(20*z[0]), 0.], [0., 4*np.cos(4*z[1])], [1., -1.]])
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=1e-9)
    # Compute in ordinary units, independently of the extreme magnitudes used
    # in the evaluator. Squaring those physical J columns would overflow.
    r = np.array([3.+np.exp(20*z[0]), np.sin(4*z[1]), z[0]-z[1]])
    expected_h = 2e-4*np.minimum(1., np.linalg.norm(r)/np.linalg.norm(first, axis=0))
    np.testing.assert_allclose(problem.last_requested_steps/scales, expected_h, rtol=2e-10)
    assert problem.work.residual_evaluations == 9  # One cached centre, eight sides.


def test_response_intervals_ignore_appended_auxiliary_values_and_derivatives():
    def primary(x):
        return np.array([1.+100*x[0], 2.+x[1]])

    def augmented(x):
        return np.r_[primary(x), 1e12+1e16*x[0]]

    options = FiniteDifferenceOptions(response_scaled=True)
    plain = FiniteDifferenceLeastSquares(_residual_source(primary, 2), options)
    observed = FiniteDifferenceLeastSquares(_residual_source(augmented, 2), options,
                                           primary_residual_count=2)
    x = np.zeros(2)
    plain.jacobian(x)
    observed.jacobian(x)
    np.testing.assert_array_equal(observed.jacobian(x)[:2], plain.jacobian(x))
    np.testing.assert_array_equal(observed.last_requested_steps, plain.last_requested_steps)
    assert plain.work.residual_evaluations == observed.work.residual_evaluations == 9


@pytest.mark.parametrize("zero_total", [False, True])
def test_response_zero_norms_retain_geometric_intervals(zero_total):
    scales = np.array([1e-30, 1e2])
    residual = lambda x: np.array([20*x[0]/scales[0], 0. if zero_total else 2.])
    problem = FiniteDifferenceLeastSquares(
        _residual_source(residual, 2),
        FiniteDifferenceOptions(relative_step=1e-4, minimum_step=1e-2, response_scaled=True),
        step_scale=scales,
    )
    problem.jacobian(np.zeros(2))
    problem.jacobian(np.zeros(2))
    # A nonzero response uses its absolute request even below minimum_step;
    # a zero column or a zero complete primary residual retains geometric h.
    expected = [1e-2 if zero_total else 1e-5, 1e-2]
    np.testing.assert_allclose(problem.last_requested_steps/scales, expected, rtol=1e-14)


@pytest.mark.parametrize("steps", [[-1.], [np.nan], [np.inf], [1., 2.]])
def test_invalid_absolute_intervals_do_not_spend_evaluations(steps):
    problem = FiniteDifferenceLeastSquares(_residual_source(lambda x: x, 1))
    with pytest.raises(ValueError, match="absolute_steps"):
        problem.jacobian(np.zeros(1), absolute_steps=np.array(steps))
    assert problem.work.residual_evaluations == problem.work.jacobian_requests == 0


def test_failed_response_sweep_keeps_previous_measured_response_and_counts_the_call():
    fail = False
    current = np.array([.1, 0.])

    def residual(x):
        if fail and not np.array_equal(x, current):
            raise RuntimeError("invalid trial")
        return np.array([1.+100*x[0], 2.+x[1]])

    problem = FiniteDifferenceLeastSquares(
        _residual_source(residual, 2),
        FiniteDifferenceOptions(relative_step=1e-4, response_scaled=True),
    )
    previous = problem.jacobian(np.zeros(2))
    fail = True
    with pytest.raises(RuntimeError, match="invalid trial"):
        problem.jacobian(current)
    assert problem.work.residual_evaluations == 7  # First sweep + new centre + failed side.
    fail = False
    actual = problem.jacobian(current)
    np.testing.assert_allclose(actual, [[100., 0.], [0., 1.]], rtol=1e-9, atol=1e-9)
    expected = 1e-4*np.minimum(1., np.linalg.norm(residual(current))/np.linalg.norm(previous, axis=0))
    np.testing.assert_allclose(problem.last_requested_steps, expected, rtol=1e-14)
    assert problem.work.residual_evaluations == 11  # Retry reuses the valid centre.
    assert problem.work.jacobian_requests == 3
