import numpy as np
import pytest

from experiments.aggregate_components import AggregateComponents, original_opdx_groups


def test_compression_preserves_original_objective_and_unselected_constraint_slots():
    class Evaluator:
        def residual(self, x):
            return np.array([2.-x[0], x[0], 2*x[0]+1., -3., x[0]**2])

    original = Evaluator()
    compressed = AggregateComponents(original, [[1, 2, 4]])
    for x in (np.array([0.]), np.array([-2.]), np.array([.7])):
        before, after = original.residual(x), compressed.residual(x)
        np.testing.assert_allclose(after@after, before@before, rtol=3e-16)
        np.testing.assert_array_equal(after[[0, 3]], before[[0, 3]])


def test_norm_compression_loses_tangential_curvature_without_changing_cost():
    class Evaluator:
        def residual(self, x):
            return np.array([1., x[0]])

    original = Evaluator()
    compressed = AggregateComponents(original, [[0, 1]])
    h = 1e-4
    jacobian = (compressed.residual([h])-compressed.residual([-h]))/(2*h)
    np.testing.assert_array_equal(jacobian, [0., 0.])
    value = lambda x: .5*np.dot(compressed.residual([x]), compressed.residual([x]))
    assert (value(h)-2*value(0)+value(-h))/h**2 == pytest.approx(1., rel=1e-7)


def test_original_native_equalities_cannot_be_absorbed_into_component_groups():
    description = {'operands': [
        {'row': 1, 'active': True, 'type': 'OPDX', 'weight': -1.},
        {'row': 2, 'active': True, 'type': 'OPDX', 'weight': 1.}]}
    with pytest.raises(ValueError, match='positive-weight'):
        original_opdx_groups(description, [[1, 2]])
