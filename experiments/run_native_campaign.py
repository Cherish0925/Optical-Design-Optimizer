"""Run serial paired optical tasks through one retained worker application."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath
from time import perf_counter

from optical_design_optimizer.zemax.client import WorkerClient
from paired_retracted import argument_parser, run


def prepared_manifest(directory):
    """Load collected native definitions with their matching local model inputs."""
    preparation = json.loads((directory/'result.json').read_text())
    if preparation['stage'] != 'finished':
        raise ValueError('Native problem preparation has not finished')
    tasks, excluded = [], []
    for record in preparation['tasks']:
        if record['stage'] != 'finished':
            excluded.append({'id': record['id'], 'preparation': record})
            continue
        folder = directory/record['id']
        arguments = []
        scale = folder/PureWindowsPath(record['physical_scales']).name
        arguments += ['--step-scale-file', str(scale)]
        if record.get('center_penalties'):
            path = folder/PureWindowsPath(record['center_penalties']).name
            definition = json.loads(path.read_text())
            if definition['groups']:
                arguments += ['--penalties', str(path)]
        lens = record['source'] if record.get('profile', 'existing') == 'existing' else record['lens']
        tasks.append({'id': record['id'], 'lens': lens, 'arguments': arguments,
                      'prepared_task': str(folder/'task.json'),
                      'boundary_model': 'available affine center aggregates; remaining native residuals'})
    return {'tasks': tasks, 'excluded_preparations': excluded}


def campaign(manifest, command_file, output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    names = [task['id'] for task in manifest['tasks']]
    if (len(set(names)) != len(names) or
            any(Path(name).name != name or name in {'', '.', '..'} for name in names)):
        raise ValueError('Each task needs a distinct directory name')
    result = {'status': 'running', 'tasks': []}

    def save():
        temporary = output/'result.tmp'
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        temporary.replace(output/'result.json')

    started = perf_counter()
    client = WorkerClient(json.loads(command_file.read_text()))
    try:
        result['engine'] = client.request('probe')
        result['worker_process_id'] = client.process.pid
        result['worker_and_application_startup_seconds'] = perf_counter()-started
        save()
        for task in manifest['tasks']:
            name = task['id']
            arguments = argument_parser().parse_args([
                '--command-file', str(command_file), '--lens', task['lens'],
                '--output', str(output/name), *manifest.get('arguments', []),
                *task.get('arguments', []),
            ])
            record = {'id': name, 'output': str(output/name)}
            try:
                comparison = run(arguments, client, keep_application=True)
                record.update(status='finished', initial_mf=comparison['initial_mf'],
                              native_mf=comparison['reference']['final_merit'],
                              independent_mf=comparison['full_precision_final_mf'],
                              native_seconds=comparison['reference']['elapsed_seconds'],
                              independent_seconds=comparison['independent']['elapsed_seconds'],
                              independent_work=comparison['independent']['work'],
                              subproblem_solver=comparison['subproblem_solver'],
                              composite_penalty_groups=comparison['composite_penalty_groups'],
                              accepted_prefixes=comparison['accepted_prefixes'],
                              timing=comparison['timing'])
            except Exception as error:
                record.update(status='failed', error=f'{type(error).__name__}: {error}')
            result['tasks'].append(record)
            save()
        result['status'] = 'finished'
    finally:
        closing = perf_counter()
        client.close()
        result['worker_and_application_shutdown_seconds'] = perf_counter()-closing
        result['campaign_wall_seconds'] = perf_counter()-started
        save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest', type=Path)
    source.add_argument('--prepared-directory', type=Path,
                        help='Use collected task definitions, physical scales and available center models')
    parser.add_argument('--command-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args, solver_arguments = parser.parse_known_args()
    if args.prepared_directory:
        manifest = prepared_manifest(args.prepared_directory)
        manifest['arguments'] = solver_arguments
    else:
        if solver_arguments:
            parser.error('Solver options are supplied in the manifest or with --prepared-directory')
        manifest = json.loads(args.manifest.read_text())
    result = campaign(manifest, args.command_file, args.output)
    print(json.dumps(result))
    return 0 if all(t['status']=='finished' for t in result['tasks']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
