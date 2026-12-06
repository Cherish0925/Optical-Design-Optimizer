"""Physical scale behavior across length units and allowed surface terms."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('prepare_native_problems',
    Path(__file__).parents[1]/'experiments/prepare_native_problems.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_length_unit_change_preserves_dimensionless_surface_motion():
    variables = [
        {'id':'LDE:0:2','coordinate':'curvature'},
        {'id':'LDE:0:3','coordinate':'cell'},
        {'id':'LDE:0:9','coordinate':'cell'},
        {'id':'LDE:0:13','coordinate':'cell'},
        {'id':'LDE:0:14','coordinate':'cell'},
    ]
    surfaces = [{'semi_diameter':7.,'type':'EvenAspheric'}]
    scales = np.array(module.physical_scales(variables,surfaces))
    factor = 1000.
    changed = np.array(module.physical_scales(variables,
        [{'semi_diameter':7.*factor,'type':'EvenAspheric'}]))
    conversion = factor**np.array([-1.,1.,0.,-3.,-5.])
    np.testing.assert_allclose(changed,scales*conversion,rtol=2e-15)
    # Unit coefficients produce one aperture of edge sag for either power.
    np.testing.assert_allclose(scales[3:]*7.**np.array([4,6]),7.)


def test_unsupported_dependency_does_not_get_an_arbitrary_scale():
    with pytest.raises(NotImplementedError):
        module.physical_scales([{'id':'MCE:1:2','coordinate':'cell'}],[])


def test_zero_aperture_requires_explicit_physical_information():
    with pytest.raises(ValueError):
        module.physical_scales([{'id':'LDE:0:2','coordinate':'curvature'}],
                               [{'semi_diameter':0.,'type':'Standard'}])


def test_shared_shape_and_configuration_owned_spacing_use_their_apertures():
    configurations = {'mce': [{'type': 'THIC', 'parameters': [0, 0, 0]}],
                      'configurations': [
                          {'configuration': 1, 'surfaces': [{'semi_diameter': 7., 'type': 'Standard'}]},
                          {'configuration': 2, 'surfaces': [{'semi_diameter': 11., 'type': 'Standard'}]}]}
    variables = [{'id': 'LDE:0:2', 'coordinate': 'curvature'},
                 {'id': 'MCE:0:1', 'coordinate': 'cell'},
                 {'id': 'MCE:0:2', 'coordinate': 'cell'}]
    np.testing.assert_allclose(module.physical_scales(
        variables, configurations['configurations'][0]['surfaces'], configurations), [1/11., 7., 11.])
    configurations['mce'][0]['type'] = 'PRAM'
    with pytest.raises(NotImplementedError):
        module.physical_scales(variables, configurations['configurations'][0]['surfaces'], configurations)


def test_binary_phase_and_sag_keep_distinct_length_dimensions():
    # R2, k2, A1, A2, then inner/outer sag and phase powers 2 and 4.
    columns = [12, 13, 14, 15, 25, 26, 27, 28, 29, 30, 31, 32]
    variables = [{'id': f'LDE:0:{column}', 'coordinate': 'cell'} for column in columns]
    original = np.array(module.physical_scales(variables, [{'semi_diameter': 2.3, 'type': 'Binary3'}]))
    factor = 1000.
    converted = np.array(module.physical_scales(variables, [{'semi_diameter': 2.3*factor, 'type': 'Binary3'}]))
    dimensions = np.array([1, 0, 1, 1, -1, 0, -1, 0, -3, 0, -3, 0])
    np.testing.assert_allclose(converted, original*factor**dimensions, rtol=2e-15)
    # A unit coefficient displacement has one aperture of sag, or one radian
    # of normalized phase coefficient, for either zone and polynomial order.
    np.testing.assert_allclose(original[[4, 6, 8, 10]]*2.3**np.array([2, 2, 4, 4]), 2.3)
    np.testing.assert_array_equal(original[[5, 7, 9, 11]], np.ones(4))


def test_system_aperture_owner_retains_its_native_meaning():
    configured = {'mce': [{'type': 'APER', 'parameters': [0, 0, 0]}],
                  'configurations': [
                      {'configuration': 1, 'system_aperture': {'type': 'EntrancePupilDiameter', 'value': 3.}},
                      {'configuration': 2, 'system_aperture': {'type': 'FloatByStopSize', 'value': 2.}}]}
    variables = [{'id': 'MCE:0:1', 'coordinate': 'cell'}, {'id': 'MCE:0:2', 'coordinate': 'cell'}]
    np.testing.assert_array_equal(module.physical_scales(variables, [], configured), [3., 2.])
    configured['configurations'][1]['system_aperture']['type'] = 'ObjectSpaceNA'
    with pytest.raises(NotImplementedError):
        module.physical_scales(variables, [], configured)
