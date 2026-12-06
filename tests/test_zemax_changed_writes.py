"""Live engine snapshots, coupled setters and full failure rollback."""
import numpy as np
import pytest

from optical_design_optimizer.problem import EvaluationFailure
from optical_design_optimizer.zemax.zosapi import Variable, ZOSAPIBackend


def backend_fixture(initial, on_write=None):
    writes = []
    cells = []
    class Cell:
        def __init__(self, index, value):
            self.index, self.value = index, value
        @property
        def DoubleValue(self):
            return self.value
        @DoubleValue.setter
        def DoubleValue(self, value):
            writes.append((self.index, value))
            self.value = value
            if on_write:
                on_write(cells, self.index, value)
    cells.extend(Cell(i, value) for i, value in enumerate(initial))
    backend = ZOSAPIBackend.__new__(ZOSAPIBackend)
    backend.variables = [Variable(str(i), cell, "value") for i, cell in enumerate(cells)]
    backend.trace = None
    def calculate(value_source):
        residual = np.array([cell.value for cell in cells])
        return float(np.linalg.norm(residual)), residual, []
    backend._calculate = calculate
    return backend, cells, writes


def test_changed_point_writes_only_changed_cells_and_retains_tiny_perturbations():
    backend, _, writes = backend_fixture([1e-30, 2.])
    perturbed = np.nextafter(1e-30, np.inf)
    result = backend.evaluate([perturbed, 2.])
    assert writes == [(0, perturbed)]
    np.testing.assert_array_equal(result["residual"], [perturbed, 2.])
    backend.evaluate([perturbed, 2.])
    assert writes == [(0, perturbed)]


def test_external_state_change_is_not_hidden_by_the_last_requested_vector():
    backend, cells, writes = backend_fixture([1., 2.])
    backend.evaluate([1., 3.])
    cells[0].value = 7.
    result = backend.evaluate([1., 3.])
    assert writes == [(1, 3.), (0, 1.)]
    np.testing.assert_array_equal(result["residual"], [1., 3.])


@pytest.mark.parametrize("side_effect", [99., float("nan")])
def test_cross_variable_solve_effect_falls_back_to_full_original_write_order(side_effect):
    def coupled(cells, index, value):
        if index == 0:
            cells[1].value = side_effect
    backend, _, writes = backend_fixture([1., 3.], coupled)
    result = backend.evaluate([2., 3.])
    # The initially unchanged second cell needs its original setter after the
    # first cell's solve side effect. A full readback detects both finite and
    # nonfinite intermediate corruption before any merit evaluation occurs.
    assert writes == [(0, 2.), (0, 2.), (1, 3.)]
    np.testing.assert_array_equal(result["residual"], [2., 3.])


def test_failed_evaluation_uses_full_rollback_even_if_the_engine_changed_other_cells():
    backend, cells, writes = backend_fixture([1., 2.])
    def failed(value_source):
        cells[0].value = 99.
        raise EvaluationFailure("failed native calculation")
    backend._calculate = failed
    with pytest.raises(EvaluationFailure, match="failed native calculation"):
        backend.evaluate([1., 3.])
    assert writes == [(1, 3.), (0, 1.), (1, 2.)]
    np.testing.assert_array_equal(backend._x(), [1., 2.])
