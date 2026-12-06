"""Measure the same optical points serially and on independent native workers.

The worker manifest supplies a command_file and original lens path per worker.
The NPZ supplies center and points, optionally FD steps for one point per column.
This experiment changes execution placement, never the point set or objective.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from optical_design_optimizer.zemax.client import WorkerClient, WorkerError


def residual_value(result):
    return np.asarray(result['residual'] + result.get('observations', []), dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=Path, required=True)
    parser.add_argument('--points', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluation-options', type=Path,
                        help='Shared native value source and optional observation definitions')
    args = parser.parse_args()
    specs = json.loads(args.workers.read_text())
    evaluation_options = {'value_source': 'merit_file'}
    if args.evaluation_options:
        evaluation_options.update(json.loads(args.evaluation_options.read_text()))
    data = np.load(args.points)
    center, points = data['center'], data['points']
    if not specs or points.ndim != 2 or center.shape != points.shape[1:]:
        raise ValueError('Supply workers and a rectangular point array with matching center')
    args.output.mkdir(parents=True, exist_ok=False)
    owned = [None]*len(specs)
    setup_started = perf_counter()

    def open_worker(index):
        spec = specs[index]
        command_path = Path(spec['command_file'])
        if not command_path.is_absolute():
            command_path = args.workers.parent/command_path
        client = WorkerClient(json.loads(command_path.read_text()))
        owned[index] = {'client': client, 'session': None, 'name': spec['name']}
        started = perf_counter()
        opened = client.request('open', lens_path=spec['lens'])
        owned[index]['session'] = opened['session']
        description = opened.get('description')
        if description is None:
            description = client.request('describe', session=opened['session'])
        result = client.request('evaluate', session=opened['session'], x=center.tolist(),
                                **evaluation_options)
        owned[index].update(description=description, center=result,
                            setup_seconds=perf_counter()-started)
        return {'worker': spec['name'], 'setup_seconds': owned[index]['setup_seconds']}

    def evaluate_indices(stage, index, indices):
        owner = owned[index]
        client = owner['client']
        started = perf_counter()
        before_native, before_transport = client.worker_seconds, client.wall_seconds
        results, errors = {}, {}
        with (args.output/f'{stage}-worker-{index}.jsonl').open('w') as trace:
            for point_index in indices:
                try:
                    result = client.request(
                        'evaluate', session=owner['session'], x=points[point_index].tolist(),
                        **evaluation_options)
                    results[point_index] = result
                    row = {'point': point_index, 'result': result}
                except WorkerError as error:
                    errors[point_index] = error.error
                    row = {'point': point_index, 'error': error.error}
                trace.write(json.dumps(row)+'\n')
                trace.flush()
        return {'worker': index, 'results': results, 'errors': errors,
                'elapsed_seconds': perf_counter()-started,
                'worker_seconds': client.worker_seconds-before_native,
                'transport_seconds': client.wall_seconds-before_transport}

    def save_stage(name, lanes, wall_seconds):
        merged = {i: result for lane in lanes for i, result in lane['results'].items()}
        errors = {i: error for lane in lanes for i, error in lane['errors'].items()}
        values = np.full((len(points), len(center_values[0])), np.nan)
        for i, result in merged.items():
            values[i] = residual_value(result)
        np.save(args.output/f'{name}-residuals.npy', values)
        record = {'points': len(points), 'successful_points': len(merged),
                  'errors': errors, 'wall_seconds': wall_seconds,
                  'worker_seconds': sum(lane['worker_seconds'] for lane in lanes),
                  'residual_seconds': sum(result['timing']['residual_seconds'] for result in merged.values()),
                  'successful_forward_calls': sum(result['work']['residual_evaluations'] for result in merged.values()),
                  'lanes': [{k: v for k, v in lane.items() if k not in {'results', 'errors'}} for lane in lanes]}
        (args.output/f'{name}.json').write_text(json.dumps(record, indent=2)+'\n')
        return record, values

    try:
        with ThreadPoolExecutor(max_workers=len(specs)) as executor:
            # Collect every open result before propagating an error so cleanup
            # also owns clients that finish after the first failed connection.
            futures = [executor.submit(open_worker, i) for i in range(len(specs))]
            setup_errors = []
            for future in as_completed(futures):
                try:
                    print(json.dumps(future.result()), flush=True)
                except Exception as error:
                    setup_errors.append(str(error))
            if setup_errors:
                raise RuntimeError('; '.join(setup_errors))
            setup_wall = perf_counter()-setup_started
            variables = [owner['description']['variables'] for owner in owned]
            identities = [[(v['id'], v['lower'], v['upper']) for v in group] for group in variables]
            if any(ids != identities[0] for ids in identities[1:]):
                raise ValueError('Workers expose different original variables or bounds')
            center_values = [residual_value(owner['center']) for owner in owned]
            np.savez(args.output/'inputs-and-centers.npz', center=center, points=points,
                     centers=np.asarray(center_values))
            if any(value.shape != center_values[0].shape for value in center_values):
                raise ValueError('Workers expose different residual/observation dimensions')
            np.testing.assert_allclose(center_values, np.broadcast_to(center_values[0], np.shape(center_values)),
                                       rtol=1e-10, atol=1e-13)
            started = perf_counter()
            serial_lanes = [evaluate_indices('serial', 0, range(len(points)))]
            serial, serial_values = save_stage('serial', serial_lanes, perf_counter()-started)
            started = perf_counter()
            futures = [executor.submit(evaluate_indices, 'parallel', i, range(i, len(points), len(specs)))
                       for i in range(len(specs))]
            parallel_lanes = [future.result() for future in futures]
            parallel, parallel_values = save_stage('parallel', parallel_lanes, perf_counter()-started)
            common = np.all(np.isfinite(serial_values), axis=1) & np.all(np.isfinite(parallel_values), axis=1)
            report = {'workers': len(specs), 'setup_wall_seconds': setup_wall,
                      'worker_setup_seconds': [owner['setup_seconds'] for owner in owned],
                      'center_evaluations': len(specs), 'points': len(points),
                      'serial': serial, 'parallel': parallel,
                      'speedup': serial['wall_seconds']/parallel['wall_seconds'],
                      'compared_points': int(common.sum()),
                      'max_residual_difference': float(np.max(np.abs(serial_values[common]-parallel_values[common]))) if common.any() else None}
            if 'steps' in data and common.all():
                steps = data['steps']
                if steps.shape != (len(points),) or np.any(steps == 0):
                    raise ValueError('FD steps must match the one-sided point count and be nonzero')
                a = (serial_values-center_values[0])/steps[:, None]
                # Each point and its center use the same evaluator instance.
                centers = np.asarray([center_values[i % len(specs)] for i in range(len(points))])
                b = (parallel_values-centers)/steps[:, None]
                np.savez(args.output/'jacobians.npz', serial=a.T, parallel=b.T)
                report['relative_jacobian_difference'] = float(np.linalg.norm(a-b)/max(np.linalg.norm(a), np.finfo(float).tiny))
            (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report), flush=True)
    finally:
        def close_worker(owner):
            if owner is None:
                return
            try:
                if owner['session'] is not None:
                    owner['client'].request('close', session=owner['session'])
            finally:
                owner['client'].close()
        with ThreadPoolExecutor(max_workers=len(specs)) as executor:
            futures = [executor.submit(close_worker, owner) for owner in owned]
            errors = []
            for future in futures:
                try:
                    future.result()
                except Exception as error:
                    errors.append(str(error))
            if errors:
                (args.output/'close-errors.json').write_text(json.dumps(errors, indent=2)+'\n')


if __name__ == '__main__':
    main()
