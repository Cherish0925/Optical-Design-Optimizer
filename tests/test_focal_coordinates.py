import numpy as np

from experiments.focal_coordinates import ParaxialFocalMap


def test_thick_lens_focal_coordinate_retains_bending_thickness_and_extra_variables():
    # The thick-lens maker formula supplies an independent closed-form value.
    n, thickness = 1.6, 5.
    first, second = .03, -.02
    model = ParaxialFocalMap([first, second], [thickness, 10.], [1., n, 1.],
                            {0: 0, 1: 1}, {2: 0}, pivot=0)
    native = np.array([first, second, thickness, 1.234])
    expected = 1. / ((n-1)*(first-second+(n-1)*thickness*first*second/n))
    np.testing.assert_allclose(model.focal_length(native), expected, rtol=2e-15)
    coordinates = model.from_native(native)
    coordinates += [3., -.004, 1., .7]
    converted = model.to_native(coordinates)
    np.testing.assert_allclose(model.focal_length(converted), coordinates[0], rtol=2e-15)
    np.testing.assert_array_equal(converted[1:], coordinates[1:])
    np.testing.assert_allclose(model.from_native(converted), coordinates, rtol=2e-15)
    jacobian = model.to_native_jacobian(coordinates)
    steps = [1e-4, 1e-7, 1e-4, 1e-4]
    for j, h in enumerate(steps):
        offset = np.zeros(4); offset[j] = h
        actual = (model.to_native(coordinates+offset)-model.to_native(coordinates-offset))/(2*h)
        np.testing.assert_allclose(jacobian[:, j], actual, rtol=1e-7, atol=1e-10)


def test_focal_coordinate_is_consistent_under_length_unit_change():
    x = np.array([.02, -.03, 4.])
    original = ParaxialFocalMap(x[:2], [x[2], 8.], [1., 1.5, 1.],
                               {0: 0, 1: 1}, {2: 0}, pivot=1)
    z = original.from_native(x) + [.002, 5., 1.]
    for unit in [1e-3, 1e3]:
        converted = ParaxialFocalMap(x[:2]/unit, np.array([x[2], 8.])*unit,
                                    [1., 1.5, 1.], {0: 0, 1: 1}, {2: 0}, pivot=1)
        z_scaled = z * [1/unit, unit, unit]
        expected = original.to_native(z) * [1/unit, 1/unit, unit]
        np.testing.assert_allclose(converted.to_native(z_scaled), expected, rtol=3e-15)
