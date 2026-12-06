import numpy as np
import pytest

from optical_design_optimizer import Bounds
from optical_design_optimizer.evaluators import (
    AnalyticLeastSquares,
    FiniteDifferenceLeastSquares,
    LinearCoordinateResidual,
    sag_slope_factor,
)


def _source(residual, n, bounds=None):
    def unavailable(_x):
        raise AssertionError("this test requires direct residual perturbations")
    return AnalyticLeastSquares(residual, unavailable, n, bounds)


@pytest.mark.parametrize("powers", [[4, 6, 8, 10, 12, 14, 16], [3, 7, 11], [4, 8, 14]])
@pytest.mark.parametrize("slope_weight", [0.0, 1.0])
def test_basis_energy_matches_exact_integral_on_the_allowed_span(powers, slope_weight):
    powers = np.array(powers)
    factor = sag_slope_factor(powers, slope_weight)
    coefficients = np.linspace(-0.4, 0.7, len(powers))
    # Closed-form integrals, independent of the quadrature/QR construction.
    total_power = powers[:, None] + powers[None, :]
    gram = 2.0 / (total_power + 2)
    gram += slope_weight * 2 * powers[:, None] * powers[None, :] / total_power
    expected = coefficients @ gram @ coefficients
    actual = np.linalg.norm(factor @ coefficients)**2
    assert actual == pytest.approx(expected, rel=2e-13)

    # Sparse allowed powers remain sparse; recovering a physical coefficient
    # vector must neither discard a direction nor insert a missing power.
    restored = np.linalg.solve(factor, factor @ coefficients)
    np.testing.assert_allclose(restored, coefficients, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("length_unit", [1.0, 1e-3, 1e3])
def test_direct_basis_differences_match_optical_observables_under_unit_changes(length_unit):
    powers = np.array([4, 8, 12])
    aperture = 20.0 * length_unit
    scales = aperture**(1 - powers)
    beta0 = np.array([0.01, -0.005, 0.002])
    rho = np.linspace(0.1, 1.0, 13)
    sag_basis = rho[:, None] ** powers
    slope_basis = powers * rho[:, None] ** (powers - 1)
    # This fixed sixth-order term is outside the optimized coefficient span.
    fixed_sag = 0.003 * rho**6
    fixed_slope = 0.018 * rho**5
    seen = []

    def residual(native):
        seen.append(native.copy())
        beta = native / scales
        sag = fixed_sag + sag_basis @ beta
        slope = fixed_slope + slope_basis @ beta
        return np.r_[np.sin(sag), slope / np.sqrt(1 + slope**2)]

    source = _source(residual, len(powers))
    factor = sag_slope_factor(powers)
    coordinates = LinearCoordinateResidual(source, beta0 * scales, scales, factor)
    np.testing.assert_array_equal(coordinates.to_native(np.zeros(3)), beta0 * scales)
    y = np.array([0.002, -0.001, 0.0003])
    native = coordinates.to_native(y)
    np.testing.assert_allclose(coordinates.from_native(native), y, rtol=2e-13, atol=1e-16)
    np.testing.assert_array_equal(coordinates.residual(y), residual(native))

    beta = native / scales
    sag = fixed_sag + sag_basis @ beta
    slope = fixed_slope + slope_basis @ beta
    physical_jacobian = np.vstack([
        np.cos(sag)[:, None] * sag_basis,
        (1 + slope**2)[:, None]**-1.5 * slope_basis,
    ])
    expected = np.linalg.solve(factor.T, physical_jacobian.T).T
    differenced = FiniteDifferenceLeastSquares(coordinates, step_scale=np.ones(3))
    actual = differenced.jacobian(y)
    np.testing.assert_allclose(actual, expected, rtol=3e-8, atol=3e-9)
    assert differenced.work.residual_evaluations == 7
    assert coordinates.work == source.work
    assert coordinates.n_variables == len(powers)
    # A non-leading basis direction really perturbs multiple native values.
    direction = np.array([0.0, 1e-5, 0.0])
    assert np.count_nonzero(coordinates.to_native(direction) != coordinates.offset) == 2


def test_mixing_cannot_silently_relax_native_box_constraints():
    bounds = Bounds(np.array([0.0, -1.0]), np.array([2.0, 3.0]))
    source = _source(lambda x: x, 2, bounds)
    with pytest.raises(ValueError, match="coupled coordinate map"):
        LinearCoordinateResidual(source, np.ones(2), np.ones(2), np.array([[1, 1], [0, 1]]))

    coordinates = LinearCoordinateResidual(
        source, np.ones(2), np.array([0.5, 2.0]), np.diag([2.0, -3.0])
    )
    np.testing.assert_array_equal(coordinates.bounds.lower, [-4.0, -3.0])
    np.testing.assert_array_equal(coordinates.bounds.upper, [4.0, 3.0])
    for y in [coordinates.bounds.lower, coordinates.bounds.upper, np.zeros(2)]:
        native = coordinates.to_native(y)
        assert np.all(native >= bounds.lower) and np.all(native <= bounds.upper)


def test_singular_maps_fail_without_dropping_variables():
    source = _source(lambda x: x, 2)
    with pytest.raises(ValueError, match="nonsingular"):
        LinearCoordinateResidual(source, np.zeros(2), np.ones(2), np.ones((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        LinearCoordinateResidual(source, np.zeros(2), np.ones(2), np.ones((2, 1)))
