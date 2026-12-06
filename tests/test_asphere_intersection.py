import numpy as np
import pytest

from experiments.analyze_asphere_intersection import intersect_even_asphere, snell_margin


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


def test_local_refraction_distinguishes_normal_incidence_and_total_reflection():
    assert snell_margin([0., 0., 1.], [0., 0., -1.], 1.5, 1.) == 1.
    direction = [np.sqrt(3)/2, 0., .5]
    assert snell_margin(direction, [0., 0., 1.], 1.5, 1.) == pytest.approx(-.6875)
    assert snell_margin(direction, [0., 0., -1.], 1.5, 1.) == pytest.approx(-.6875)


def test_different_seeds_can_identify_distinct_roots_of_one_asphere():
    # A paraboloid and this oblique line intersect at distances 1 and 2.
    position, direction = [0., 0., -2.], [1., 0., 3.]
    first = intersect_even_asphere(position, direction, None, 0., [1.])
    second = intersect_even_asphere(position, direction, None, 0., [1.], initial_distance=3.)
    assert first['distance'] == pytest.approx(1.)
    assert second['distance'] == pytest.approx(2.)
    assert first['equation_derivative'] == pytest.approx(1.)
    assert second['equation_derivative'] == pytest.approx(-1.)
