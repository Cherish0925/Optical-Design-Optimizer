import numpy as np
import pytest
import json
from pathlib import Path
import runpy

from experiments.aggregate_components import AggregateComponents, original_opdx_groups
from optical_design_optimizer.evaluators.finite_difference import (
    FiniteDifferenceLeastSquares, FiniteDifferenceOptions)
from optical_design_optimizer.problem import Bounds, EvaluationWork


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


def test_compressed_residual_reaches_the_bounded_finite_difference_consumer():
    class Evaluator:
        n_variables = 1
        bounds = Bounds(np.array([0.]), np.array([1.]))
        work = EvaluationWork()

        def residual(self, x):
            assert 0. <= x[0] <= 1.
            self.work = EvaluationWork(residual_evaluations=self.work.residual_evaluations+1)
            return np.array([1., x[0], 2.*x[0]])

    original = Evaluator()
    compressed = AggregateComponents(original, [[0, 1]])
    evaluator = FiniteDifferenceLeastSquares(
        compressed,
        FiniteDifferenceOptions(method='forward-first', relative_step=1e-6))
    np.testing.assert_array_equal(evaluator.residual(np.array([0.])), [1., 0., 0.])
    jacobian = evaluator.jacobian(np.array([0.]))
    np.testing.assert_allclose(jacobian[:, 0], [0., 0., 2.], atol=1e-6)
    assert evaluator.work.residual_evaluations == 2
    assert compressed.work is original.work
    assert compressed.work.residual_evaluations == 2


def test_paired_runner_compression_keeps_native_merits_and_counts_each_call_once(tmp_path):
    from experiments.paired_retracted import argument_parser, run
    from optical_design_optimizer.zemax.worker import Worker

    fixture = Path(__file__).parent/'fixtures/optical_worker.py'
    analytic = runpy.run_path(str(fixture))['AnalyticBackend']

    class Backend(analytic):
        def describe(self):
            result = super().describe()
            for operand in result['operands']:
                operand['type'] = 'OPDX'
            return result

    class Client:
        evaluations = 0

        def __init__(self):
            self.worker = Worker(tmp_path/'worker', Backend)

        def request(self, operation, **arguments):
            self.evaluations += int(operation == 'evaluate')
            return self.worker.dispatch(operation, arguments)

    source = tmp_path/'source.txt'
    source.write_text('analytic transport input, not a lens')
    aggregation = tmp_path/'aggregation.json'
    aggregation.write_text(json.dumps({'operand_rows': [[1, 2]]}))
    args = argument_parser().parse_args([
        '--lens', str(source), '--output', str(tmp_path/'result'),
        '--command-file', str(tmp_path/'unused.json'), '--aggregate-opdx', str(aggregation),
        '--iterations', '10', '--evaluations', '100', '--fd-method', 'forward-first'])
    client = Client()
    result = run(args, client)
    assert result['status'] == 'finished'
    assert result['full_precision_final_mf'] < result['initial_mf']
    assert client.evaluations == result['independent']['work']['residual_evaluations'] + 1
    for row in result['independent']['history']:
        x = row['x']
        native = np.linalg.norm([x[0]-2., 2.*(x[1]+1.)])
        assert row['native_accepted_mf'] == pytest.approx(native, abs=1e-15)
