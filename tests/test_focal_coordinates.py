import numpy as np
import pytest

from experiments.focal_coordinates import IndependentFocalMaps, ParaxialFocalMap
from optical_design_optimizer.problem import EvaluationFailure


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


@pytest.mark.parametrize('pivot', [1, 2])
def test_focal_coordinate_is_consistent_under_length_unit_change(pivot):
    x = np.array([.02, -.03, 4.])
    original = ParaxialFocalMap(x[:2], [x[2], 8.], [1., 1.5, 1.],
                               {0: 0, 1: 1}, {2: 0}, pivot=pivot)
    z = original.from_native(x)*.99
    z[pivot] *= 1.03
    for unit in [1e-3, 1e3]:
        converted = ParaxialFocalMap(x[:2]/unit, np.array([x[2], 8.])*unit,
                                    [1., 1.5, 1.], {0: 0, 1: 1}, {2: 0}, pivot=pivot)
        native_units = np.array([1/unit, 1/unit, unit])
        chart_units = native_units.copy(); chart_units[pivot] = unit
        z_scaled = z * chart_units
        expected = original.to_native(z) * native_units
        np.testing.assert_allclose(converted.to_native(z_scaled), expected, rtol=2e-14)
        expected_jacobian = native_units[:, None]*original.to_native_jacobian(z)/chart_units
        np.testing.assert_allclose(converted.to_native_jacobian(z_scaled), expected_jacobian, rtol=2e-14)


def test_thickness_pivot_matches_lensmaker_inverse_and_analytic_derivatives():
    n, c1, c2, thickness = 1.6, .03, -.02, 5.
    model = ParaxialFocalMap([c1, c2], [thickness, 10.], [1., n, 1.],
                            {0: 0, 1: 1}, {2: 0}, pivot=2)
    native = np.array([c1, c2, thickness, 1.234])
    a, b = n-1, (n-1)**2/n
    z = model.from_native(native)
    np.testing.assert_allclose(z[2], 1/(a*(c1-c2)+b*thickness*c1*c2), rtol=2e-15)
    np.testing.assert_allclose(model.to_native(z), native, rtol=2e-14)
    z += [.00002, -.00001, .1, .7]
    c1, c2, focal = z[:3]
    expected_t = (1/focal-a*(c1-c2))/(b*c1*c2)
    expected = z.copy(); expected[2] = expected_t
    np.testing.assert_allclose(model.to_native(z), expected, rtol=2e-14)
    jacobian = np.eye(4)
    jacobian[2] = [-(a+b*expected_t*c2)/(b*c1*c2),
                    -(-a+b*expected_t*c1)/(b*c1*c2), -1/(b*c1*c2*focal**2), 0.]
    np.testing.assert_allclose(model.to_native_jacobian(z), jacobian, rtol=2e-14)


@pytest.mark.parametrize('pivot', [0, 2])
def test_fixed_quadratic_sag_offsets_survive_variable_writes_inverse_and_units(pivot):
    n = 1.6
    offsets = np.array([.0017, -.0023])
    native = np.array([.031, -.019, 4.7, -.6, 2.e-5])
    # Authored nominal curvatures deliberately differ from the native point.
    model = ParaxialFocalMap([.02,-.03], [5.,11.], [1.,n,1.],
                            {0:0,1:1}, {2:0}, pivot, curvature_offsets=offsets)
    def lensmaker(x):
        first,second=x[:2]+offsets
        return 1/((n-1)*(first-second+(n-1)*x[2]*first*second/n))
    np.testing.assert_allclose(model.focal_length(native),lensmaker(native),rtol=2e-15)
    coordinates=model.from_native(native)
    coordinates[pivot]*=1.003
    coordinates[3:]+=[.2,1e-5]  # Conic and r^4 directions pass through.
    point=model.to_native(coordinates)
    np.testing.assert_allclose(lensmaker(point),coordinates[pivot],rtol=3e-15)
    np.testing.assert_allclose(model.from_native(point),coordinates,rtol=3e-15)
    np.testing.assert_array_equal(point[3:],coordinates[3:])
    derivative=model.to_native_jacobian(coordinates)
    for j,h in enumerate([1e-7,1e-7,1e-4,1e-4,1e-7]):
        delta=np.zeros(len(native));delta[j]=h
        actual=(model.to_native(coordinates+delta)-model.to_native(coordinates-delta))/(2*h)
        np.testing.assert_allclose(derivative[:,j],actual,rtol=3e-7,atol=1e-8)
    for unit in [1e-3,1e3]:
        converted=ParaxialFocalMap(np.array([.02,-.03])/unit,np.array([5.,11.])*unit,
            [1.,n,1.],{0:0,1:1},{2:0},pivot,curvature_offsets=offsets/unit)
        native_units=np.array([1/unit,1/unit,unit,1.,unit**-3])
        chart_units=native_units.copy();chart_units[pivot]=unit
        np.testing.assert_allclose(converted.to_native(coordinates*chart_units),
                                   point*native_units,rtol=3e-13)
        expected=native_units[:,None]*derivative/chart_units
        np.testing.assert_allclose(converted.to_native_jacobian(coordinates*chart_units),
                                   expected,rtol=3e-13)


def test_vertex_power_uses_image_index_and_ignores_final_translation():
    native=np.array([.04,7.])
    model=ParaxialFocalMap([.03],[3.],[1.2,1.7],{0:0},{1:0},0,
                          curvature_offsets=[.003])
    expected=1.7/((1.7-1.2)*(.04+.003))
    np.testing.assert_allclose(model.focal_length(native),expected,rtol=2e-15)
    native[1]=70.
    np.testing.assert_allclose(model.focal_length(native),expected,rtol=2e-15)


def independent_configurations(unit=1.):
    # Three thin refracting groups: the independent polynomial below supplies
    # a second route to system power. Each configuration has two local gaps.
    native = np.zeros(25)
    native[:3] = [.04/unit, -.025/unit, .03/unit]
    native[23:] = [.1, .9]  # Unmodeled directions stay free.
    models = []
    for k in range(10):
        pivot, second_gap = 3+2*k, 4+2*k
        native[pivot:second_gap+1] = np.array([3+.2*k, 5+.3*k])*unit
        models.append(ParaxialFocalMap(
            np.array([.04, 0., -.025, 0., .03, 0.])/unit,
            np.array([0., 3., 0., 5., 0., 8.])*unit,
            [1., 1.5, 1., 1.6, 1., 1.4, 1.],
            {0: 0, 1: 2, 2: 4}, {pivot: 1, second_gap: 3}, pivot=pivot))
    return IndependentFocalMaps(models), native


def three_group_focals(native):
    p1, p2, p3 = native[:3]*[.5, .6, .4]
    d1, d2 = native[3:23:2], native[4:23:2]
    c = -(p1+p2+p3)+d1*p1*(p2+p3)+d2*p3*(p1+p2)-d1*d2*p1*p2*p3
    return -1/c


def test_independent_configuration_charts_preserve_all_directions_and_coupling():
    chart, native = independent_configurations()
    pivots = np.array(chart.pivots)
    z = chart.from_native(native)
    np.testing.assert_allclose(z[pivots], three_group_focals(native), rtol=2e-15)
    # The weak gap power subtracts nearly equal C and C0; allow its expected
    # roundoff amplification without relaxing the independent power check.
    np.testing.assert_allclose(chart.to_native(z), native, rtol=1e-12)
    # Shared curvature motion must be compensated in every independent gap.
    # Nonpivot local gaps and all unrelated variables remain independent.
    z[:3] += [1e-5, -2e-5, 1e-5]
    z[pivots] += np.linspace(-.04, .04, 10)
    z[4:23:2] += .1
    z[-1] += .3
    converted = chart.to_native(z)
    unchanged = np.ones(len(z), dtype=bool); unchanged[pivots] = False
    np.testing.assert_array_equal(converted[unchanged], z[unchanged])
    np.testing.assert_allclose(three_group_focals(converted), z[pivots], rtol=3e-15)
    np.testing.assert_allclose(chart.from_native(converted), z, rtol=3e-15)
    jacobian = chart.to_native_jacobian(z)
    reordered = IndependentFocalMaps(reversed(chart.maps))
    np.testing.assert_array_equal(reordered.to_native(z), converted)
    np.testing.assert_array_equal(reordered.to_native_jacobian(z), jacobian)
    assert jacobian.shape == (len(native), len(native))
    assert np.all(jacobian[pivots, 0] != 0.)
    for k, pivot in enumerate(pivots):
        # No configuration consumes another configuration's F or second gap.
        other_local = [j for j in range(3, 23) if j not in (pivot, pivot+1)]
        np.testing.assert_array_equal(jacobian[pivot, other_local], 0.)
        changed = z.copy(); changed[pivot] += .03
        next_native = chart.to_native(changed)
        same = np.arange(len(z)) != pivot
        np.testing.assert_array_equal(next_native[same], converted[same])
    # Differentiate the complete simultaneous inverse, including shared and
    # retained local variables, rather than only the diagonal pivot entries.
    for j in [*range(23), len(z)-1]:
        h = 1e-7 if j < 3 else 1e-4
        offset = np.zeros(len(z)); offset[j] = h
        actual = (chart.to_native(z+offset)-chart.to_native(z-offset))/(2*h)
        np.testing.assert_allclose(jacobian[:, j], actual, rtol=2e-7, atol=1e-8)


@pytest.mark.parametrize('unit', [1e-3, 1e3])
def test_configuration_chart_and_jacobian_follow_length_units(unit):
    chart, native = independent_configurations()
    scaled, _ = independent_configurations(unit)
    native_units = np.ones(len(native)); native_units[:3] = 1/unit
    native_units[3:23] = unit
    chart_units = native_units.copy(); chart_units[list(chart.pivots)] = unit
    z = chart.from_native(native)
    z[list(chart.pivots)] *= 1.001
    z[4:23:2] += .1
    np.testing.assert_allclose(scaled.to_native(z*chart_units), chart.to_native(z)*native_units, rtol=1e-12)
    expected = native_units[:, None]*chart.to_native_jacobian(z)/chart_units
    np.testing.assert_allclose(scaled.to_native_jacobian(z*chart_units), expected, rtol=1e-12)


def test_independent_maps_allow_a_curvature_and_a_thickness_pivot():
    a = ParaxialFocalMap([.03, -.02], [5., 10.], [1., 1.6, 1.], {0: 0}, {1: 0}, pivot=0)
    b = ParaxialFocalMap([.02, -.03], [4., 8.], [1., 1.5, 1.], {2: 1}, {3: 0}, pivot=3)
    chart = IndependentFocalMaps([a, b])
    native = np.array([.03, 5., -.03, 4.])
    z = chart.from_native(native)
    z[[0, 3]] *= 1.01
    np.testing.assert_allclose(chart.from_native(chart.to_native(z)), z, rtol=2e-15)


def test_coupled_pivots_and_zero_sensitivity_are_not_independent_focal_charts():
    a = ParaxialFocalMap([.03, -.02], [5., 10.], [1., 1.6, 1.], {0: 0}, {1: 0}, pivot=0)
    b = ParaxialFocalMap([.03, -.02], [5., 10.], [1., 1.6, 1.], {0: 0}, {1: 0}, pivot=1)
    with pytest.raises(ValueError, match='another configuration pivot'):
        IndependentFocalMaps([a, b])
    with pytest.raises(ValueError, match='distinct native pivots'):
        IndependentFocalMaps([a, a])
    # Translation after the final refractor cannot change effective power.
    insensitive = ParaxialFocalMap([.03, -.02], [5., 10.], [1., 1.6, 1.], {}, {0: 1}, pivot=0)
    with pytest.raises(EvaluationFailure, match='cannot set focal length'):
        insensitive.to_native([40.])
