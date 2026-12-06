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
def test_sub_ulp_requests_use_actual_bounded_points(side, method):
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
        FiniteDifferenceOptions(method=method, relative_step=1e-20, minimum_step=1e-22),
    )
    actual = problem.jacobian(np.array([centre])) * spacing
    # The first-order secant has the expected quadratic bias. At x=1 the
    # preceding float is half as far away as the following float, so using the
    # requested sub-ULP h instead of the actual displacement cannot pass.
    expected = (0.5 if side == "upper" else 2.) if method == "forward-first" else 1.
    np.testing.assert_allclose(actual, [[expected]], rtol=1e-14)
    calls = 2 if method == "forward-first" else 3
    assert len(set(points)) == calls
    assert problem.work.residual_evaluations == calls
