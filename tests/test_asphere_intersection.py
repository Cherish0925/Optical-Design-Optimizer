import numpy as np
import pytest

from experiments.analyze_asphere_intersection import intersect_even_asphere


def test_local_intersection_matches_known_sphere_branch():
    result = intersect_even_asphere([.3, .4, -2.], [0., 0., 1.], 5., 0., [])
    expected = .25 / (5. + np.sqrt(25.-.25))
    assert result['position'][2] == pytest.approx(expected, rel=2e-15)
    assert result['equation_derivative'] == 1.
    assert abs(float(result['equation_residual'])) < 1e-55


def test_local_intersection_handles_plane_and_preserves_length_units():
    plane = intersect_even_asphere([.1, .2, -2.], [0., 0., 1.], None, 0., [])
    np.testing.assert_array_equal(plane['position'], [.1, .2, 0.])
    coefficients = [.02, -.01, .003]
    position = np.array([.1, .2, -.8])
    direction = np.array([.02, .1, np.sqrt(1-.02**2-.1**2)])
    original = intersect_even_asphere(position, direction, 5., -.3, coefficients)
    unit = 1000.
    converted = intersect_even_asphere(position*unit, direction, 5.*unit, -.3,
        [value*unit**(1-2*(i+1)) for i, value in enumerate(coefficients)])
    np.testing.assert_allclose(converted['position'], np.asarray(original['position'])*unit, rtol=2e-15)
    assert converted['equation_derivative'] == pytest.approx(original['equation_derivative'], rel=2e-15)
