"""Export scalar native comparisons for installed samples, without lens data."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path, PureWindowsPath


def relation(ours, native, tolerance):
    ratio = ours / native
    return 'tie' if abs(ratio - 1.) <= tolerance else 'win' if ratio < 1. else 'loss'


def sample_identifier(path):
    parts = PureWindowsPath(path).parts
    index = next(i for i, part in enumerate(parts) if part.lower() == 'samples')
    return '/'.join(parts[index + 1:])


def solver_arguments(arguments):
    """A pair's CPU allocation is reported separately from its numerical method."""
    result = list(arguments)
    if '--cores' in result:
        index = result.index('--cores')
        del result[index:index + 2]
    return result


def completed_values(comparison, tolerance):
    reference = comparison['reference']
    independent = comparison['independent']
    native = reference['final_merit']
    prefixes = []
    for prefix in comparison['accepted_prefixes']:
        prefixes.append({
            'time_multiple': prefix['reference_time_multiplier'],
            'budget_seconds': prefix['seconds'],
            'native_mf': prefix['native_mf'],
            'ratio_to_native': prefix['native_mf'] / native,
            'relation': relation(prefix['native_mf'], native, tolerance),
            'checkpoint_seconds': prefix['recorded_at_seconds'],
            'checkpoint_residual_calls': prefix['residual_evaluations'],
        })
    final = next(p for p in prefixes if p['time_multiple'] == 10.)
    first_better = next((row for row in independent['history']
                         if row['native_accepted_mf'] < native * (1. - tolerance)), None)
    methods = Counter(row.get('subproblem_method', 'ordinary_least_squares')
                      for row in independent['history'])
    return {
        'status': 'completed', 'engine': comparison['opened']['engine'],
        'engine_version': comparison['opened']['version'],
        'initial_mf': comparison['initial_mf'],
        'native_mf': native, 'native_seconds': reference['elapsed_seconds'],
        'native_settings': {key: reference['settings'][key]
                            for key in ('algorithm', 'cycles', 'cores')},
        'our_returned_mf': comparison['full_precision_final_mf'],
        'our_10x_mf': final['native_mf'], 'ratio_at_10x': final['ratio_to_native'],
        'relation_at_10x': final['relation'],
        'our_seconds': independent['elapsed_seconds'],
        'termination': independent['status'],
        'work': {key: independent['work'][key] for key in (
            'residual_evaluations', 'jacobian_requests', 'jacobian_evaluations',
            'residual_seconds', 'jacobian_seconds')},
        'composite_groups': comparison['composite_penalty_groups'],
        'subproblem_methods': dict(methods),
        'proposals': len(independent['history']),
        'accepted_proposals': sum(bool(r['accepted']) for r in independent['history']),
        'first_below_native': ({
            'seconds': first_better['elapsed_seconds'],
            'time_multiple': first_better['elapsed_seconds'] / reference['elapsed_seconds'],
            'native_mf': first_better['native_accepted_mf'],
            'checkpoint_residual_calls': first_better['residual_evaluations'],
        } if first_better is not None else None),
        'prefixes': prefixes,
        'timing': {key: comparison['timing'][key] for key in (
            'lens_open_seconds', 'lens_close_seconds', 'task_wall_seconds')},
    }


def summarize(manifests, continuation, public_source, tolerance):
    rows, revisions, arguments = [], set(), []
    for path in manifests:
        manifest = json.loads(path.read_text())
        revisions.add(manifest['source_revision'])
        if not arguments:
            arguments = solver_arguments(manifest['arguments'])
        elif arguments != solver_arguments(manifest['arguments']):
            raise ValueError('The report requires one fixed candidate argument list')
        for task in manifest['tasks']:
            row = {'id': task['id'], 'sample': sample_identifier(task['installed_source']),
                   'profile': task['profile'],
                   'variables': task['expected_variable_count'],
                   'residuals': task['expected_residual_count'],
                   'configurations': task['configurations'],
                   'cores': manifest['cores'],
                   'surface_types': sorted(task['surface_types']), 'status': 'pending'}
            result = (Path(task['comparison']) if 'comparison' in task else
                      path.parent/'runs'/task['id']/'comparison.json')
            if result.exists():
                comparison = json.loads(result.read_text())
                if comparison['status'] == 'finished':
                    row.update(completed_values(comparison, tolerance))
                    row['variables'] = comparison['opened']['n_variables']
                    row['residuals'] = comparison['opened']['n_residuals']
                    row['cores'] = row['native_settings']['cores']
                elif comparison['status'] == 'failed':
                    row['status'] = 'failed'
            rows.append(row)
    if len(revisions) != 1:
        raise ValueError('The report requires one executed source revision')
    report = {
        'executed_source': revisions.pop(), 'public_source_reference': public_source,
        'public_source_relation': 'Identical src/ and experiments/ directories; the complete Git trees differ.',
        'relative_tie_tolerance': tolerance, 'fixed_arguments': arguments,
        'scope': 'Original installed samples; unchanged variables and native merit definitions.',
        'prefix_work': 'Calls belong to the recorded checkpoint; later work before the cutoff is not included.',
        'rows': rows,
        'counts': dict(Counter(row['status'] for row in rows)),
        'outcomes_at_10x': dict(Counter(row['relation_at_10x'] for row in rows
                                       if row['status'] == 'completed')),
        'continuations': [],
    }
    completed = [row for row in rows if row['status'] == 'completed']
    report['optimization_work'] = {
        'residual_evaluations': sum(row['work']['residual_evaluations'] for row in completed),
        'jacobian_requests': sum(row['work']['jacobian_requests'] for row in completed),
        'separate_final_api_checks': len(completed),
    }
    report['outcomes_by_time_multiple'] = {
        str(int(multiple)): dict(Counter(prefix['relation'] for row in completed
                                        for prefix in row['prefixes']
                                        if prefix['time_multiple'] == multiple))
        for multiple in (1., 2., 5., 10.)}
    if continuation:
        data = json.loads(continuation.read_text())
        if data['status'] == 'finished':
            report['continuations'].append({
                'id': 'mirror_zoom_same_endpoint',
                'origin': 'Saved independent endpoint of the original mirror_zoom comparison.',
                'solver_state': 'Both solvers initialize anew from the same saved physical lens.',
                'included_in_original_start_count': False,
                **completed_values(data, tolerance),
            })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, action='append', required=True)
    parser.add_argument('--mirror-continuation', type=Path)
    parser.add_argument('--public-source')
    parser.add_argument('--tolerance', type=float, default=1e-6)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.manifest, args.mirror_continuation, args.public_source, args.tolerance)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    columns = ['id', 'sample', 'status', 'variables', 'residuals', 'configurations', 'cores',
               'native_mf', 'native_seconds', 'our_10x_mf', 'our_seconds',
               'ratio_at_10x', 'relation_at_10x', 'termination']
    with (args.output/'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns, extrasaction='ignore', lineterminator='\n')
        writer.writeheader(); writer.writerows(report['rows'])
    with (args.output/'prefixes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['id', 'time_multiple', 'budget_seconds',
            'native_mf', 'ratio_to_native', 'relation', 'checkpoint_seconds', 'checkpoint_residual_calls'],
            lineterminator='\n')
        writer.writeheader()
        for row in report['rows']:
            for prefix in row.get('prefixes', []):
                writer.writerow({'id': row['id'], **prefix})
    print(json.dumps({'counts': report['counts'], 'outcomes_at_10x': report['outcomes_at_10x']}))


if __name__ == '__main__':
    main()
