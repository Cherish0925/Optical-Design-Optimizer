"""Run serial paired optical tasks through one retained worker application."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from optical_design_optimizer.zemax.client import WorkerClient
from paired_retracted import argument_parser, run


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
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--command-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = campaign(json.loads(args.manifest.read_text()), args.command_file, args.output)
    print(json.dumps(result))
    return 0 if all(t['status']=='finished' for t in result['tasks']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
