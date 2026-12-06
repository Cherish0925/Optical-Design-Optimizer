"""Application lifetime and original-state restoration across optical tasks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from optical_design_optimizer.zemax.worker import Worker


def test_released_lens_cannot_mutate_next_session_and_application_is_reused(tmp_path):
    created = []

    class Backend:
        closed = False
        releases = 0

        def __init__(self):
            created.append(self)

        def open(self, source, directory):
            self.state = source.name
            self.directory = directory
            return {'state': self.state}

        def describe(self):
            return {'state': self.state}

        def close_lens(self):
            self.releases += 1

        def close(self):
            self.closed = True

    worker = Worker(tmp_path, Backend)
    first = worker.dispatch('open', {'lens_path': 'first.zos'})
    worker.dispatch('close_lens', {'session': first['session']})
    second = worker.dispatch('open', {'lens_path': 'second.zos'})
    assert len(created) == 1 and not created[0].closed
    assert first['session'] != second['session']
    assert worker.dispatch('describe', {'session': second['session']}) == {'state': 'second.zos'}
    with pytest.raises(ValueError, match='closed lens session'):
        worker.dispatch('describe', {'session': first['session']})
    worker.close()
    assert created[0].closed and created[0].releases == 1


@pytest.mark.parametrize('missing_middle', [False, True])
def test_campaign_keeps_one_process_and_restores_each_native_start(tmp_path, missing_middle):
    root = Path(__file__).parents[1]
    command = tmp_path/'command.json'
    command.write_text(json.dumps([sys.executable, str(root/'tests/fixtures/optical_worker.py'),
                                  str(tmp_path/'worker')]))
    tasks = []
    for name in ('first', 'second'):
        path = tmp_path/(name+'.txt')
        path.write_text('unchanged test input')
        tasks.append({'id': name, 'lens': str(path)})
    if missing_middle:
        tasks.insert(1, {'id': 'missing', 'lens': str(tmp_path/'missing.txt')})
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'tasks': tasks, 'arguments': [
        '--reference-time-multiplier', '1000', '--iterations', '10',
        '--fd-method', 'forward-first', '--jacobian-policy', 'secant']}))
    output = tmp_path/'campaign'
    process = subprocess.run([sys.executable, str(root/'experiments/run_native_campaign.py'),
        '--manifest', str(manifest), '--command-file', str(command), '--output', str(output)],
        env={**os.environ, 'PYTHONPATH': str(root/'src')},
        capture_output=True, text=True, timeout=30)
    assert process.returncode == int(missing_middle)
    assert process.stderr.count('fixture closed') == 1+int(missing_middle)
    result = json.loads((output/'result.json').read_text())
    assert result['status'] == 'finished' and len(result['tasks']) == len(tasks)
    sessions = []
    for task in result['tasks']:
        if task['id'] == 'missing':
            assert task['status'] == 'failed' and 'FileNotFoundError' in task['error']
            continue
        assert task['status'] == 'finished'
        report = json.loads((output/task['id']/'comparison.json').read_text())
        sessions.append(report['opened']['session'])
        assert report['independent_initial_state']['x'] == [0., 0.]
        assert report['reference']['initial_merit'] == report['initial_mf']
        assert report['options']['seconds'] == 1.
        np.testing.assert_allclose(report['independent']['x'], [2., -1.], atol=1e-6)
        assert report['timing']['task_wall_seconds'] >= report['independent']['elapsed_seconds']
    assert len(set(sessions)) == 2


@pytest.mark.parametrize('subproblem', ['original','inactive_ls','whiten_active'])
def test_collected_preparation_reaches_the_optimizer_with_its_center_model(tmp_path, subproblem):
    root = Path(__file__).parents[1]
    prepared = tmp_path/'prepared'
    folder = prepared/'first'
    folder.mkdir(parents=True)
    source = folder/'source.txt'
    source.write_text('unchanged analytic fixture source')
    (folder/'physical-scales.json').write_text('[1,1]')
    definition = {'variable_ids': ['0', '1'], 'groups': [
        {'residual_index': 0, 'coefficient': 1., 'residual_sign': -1.,
         'matrix': [[-1., 0.]], 'offset': [2.]}]}
    (folder/'center-penalties.json').write_text(json.dumps(definition))
    task = {'stage': 'finished', 'id': 'first', 'profile': 'existing', 'source': str(source),
            'physical_scales': 'C:/native/first/physical-scales.json',
            'center_penalties': 'C:/native/first/center-penalties.json'}
    (folder/'task.json').write_text(json.dumps(task))
    (prepared/'result.json').write_text(json.dumps({'stage': 'finished', 'tasks': [task]}))
    command = tmp_path/'command.json'
    command.write_text(json.dumps([sys.executable, str(root/'tests/fixtures/optical_worker.py'),
                                  str(tmp_path/'worker')]))
    output = tmp_path/'campaign'
    optional = {'original':[], 'inactive_ls':['--inactive-ls'], 'whiten_active':['--whiten-active']}[subproblem]
    process = subprocess.run([sys.executable, str(root/'experiments/run_native_campaign.py'),
        '--prepared-directory', str(prepared), '--command-file', str(command), '--output', str(output),
        '--reference-time-multiplier', '1000', '--iterations', '10', '--fd-method', 'forward-first',*optional],
        env={**os.environ, 'PYTHONPATH': str(root/'src')}, capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stderr
    report = json.loads((output/'first/comparison.json').read_text())
    assert report['composite_penalties'] == definition
    assert report['subproblem_solver'] == subproblem
    assert report['composite_penalty_groups'] == 1
    assert report['independent_initial_state']['x'] == [0., 0.]
    np.testing.assert_allclose(report['independent']['x'], [2., -1.], atol=1e-6)
    assert source.read_text() == 'unchanged analytic fixture source'
    compact = json.loads((output/'result.json').read_text())['tasks'][0]
    assert compact['subproblem_solver'] == subproblem
    assert compact['independent_work'] == report['independent']['work']
    if subproblem == 'whiten_active':
        rows = [json.loads(line) for line in (output/'first/iterations.jsonl').read_text().splitlines()]
        assert any(row.get('whitening_status') == 'active_qp' for row in rows)
    assert compact['accepted_prefixes'] == report['accepted_prefixes']
    for row in report['independent']['history']:
        assert row['native_accepted_mf'] == pytest.approx(row['accepted_mf'],abs=1e-15)


def test_native_prefix_uses_completed_native_merit_at_the_strict_time_boundary():
    from experiments.paired_retracted import accepted_prefixes
    history = [{'elapsed_seconds':1.,'native_accepted_mf':3.,'accepted_mf':3.0001,
                'x':[1.],'residual_evaluations':7},
               {'elapsed_seconds':2.0001,'native_accepted_mf':2.,'accepted_mf':2.0001,
                'x':[2.],'residual_evaluations':11}]
    result = accepted_prefixes(5.,[0.],history,1.)
    assert [row['native_mf'] for row in result] == [3.,3.,2.,2.]
    assert [row['residual_evaluations'] for row in result] == [7,7,11,11]
    assert accepted_prefixes(5.,[0.],history,.05)[0]['native_mf'] == 5.


@pytest.mark.parametrize('source', ['original_operand_values_in_augmented_system',
                                  'original_operand_values_in_augmented_system_bulk_export'])
def test_original_operand_prefix_does_not_claim_a_native_scalar(source):
    from experiments.paired_retracted import accepted_prefixes
    history = [{'elapsed_seconds':1.,'original_operand_accepted_mf':3.,
                'x':[1.],'residual_evaluations':7}]
    result = accepted_prefixes(5.,[0.],history,1.,source)
    assert [row['original_operand_mf'] for row in result] == [3.]*4
    assert all(row['merit_source'] == source and 'native_mf' not in row for row in result)
