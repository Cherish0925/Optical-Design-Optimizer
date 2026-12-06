"""Run independent optical experiments through persistent local or SSH lanes.

The coordinator owns one finite queue. Each lane runs one child at a time;
the child owns the optical trajectory. Completed results survive reconnects.
Install the same source and environment on each host before running a manifest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
from threading import Lock
import time


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def validate_job(job):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', job['id']):
        raise ValueError('Job id must be a single filename component')
    if not job.get('argv') or not all(isinstance(x, str) for x in job['argv']):
        raise ValueError('argv must be a nonempty list of strings')


def execute(job, workspace, output_root):
    validate_job(job)
    output = output_root/job['id']
    output.mkdir(parents=True, exist_ok=True)
    with (output/'owner.lock').open('a') as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'id':job['id'], 'status':'running_elsewhere', 'output':str(output)}
        specification = output/'job.json'
        if specification.exists():
            if json.loads(specification.read_text()) != job:
                raise ValueError(f"Job {job['id']} already names a different experiment")
            state = output/'run.json'
            if state.exists():
                previous = json.loads(state.read_text())
                if previous['status'] in {'finished', 'failed', 'cancelled'}:
                    return previous
                # A lost worker may have left a child in flight. Do not repeat
                # an optical trajectory merely because its reply was lost.
                return {'id':job['id'], 'status':'interrupted', 'output':str(output),
                        'previous':previous}
        else:
            save(specification, job)
        replacements = {'{workspace}':str(workspace), '{output}':str(output),
                        '{python}':sys.executable}
        def expand(value):
            for key, replacement in replacements.items():
                value = value.replace(key, replacement)
            return value
        argv = [expand(value) for value in job['argv']]
        cwd = expand(job.get('cwd', '{workspace}'))
        environment = dict(os.environ)
        # Outer experiment concurrency must not multiply BLAS/OpenMP threads.
        environment.update({name:'1' for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
        environment.update({key:expand(str(value)) for key,value in job.get('env',{}).items()})
        started = time.monotonic()
        record = {'id':job['id'], 'status':'running', 'output':str(output),
                  'started_at':time.time(), 'argv':argv, 'cwd':cwd}
        save(output/'run.json', record)
        child = None
        cancelled = False
        def stop(signum, frame):
            nonlocal cancelled
            cancelled = True
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        old_handler = signal.signal(signal.SIGTERM, stop)
        try:
            with (output/'stdout.log').open('wb') as stdout, (output/'stderr.log').open('wb') as stderr:
                child = subprocess.Popen(argv, cwd=cwd, env=environment, stdout=stdout,
                                         stderr=stderr, start_new_session=True)
                record['pid'] = child.pid
                save(output/'run.json', record)
                returncode = child.wait()
            record.update(status='cancelled' if cancelled else 'finished' if returncode==0 else 'failed',
                          returncode=returncode)
            if returncode==0 and job.get('result_file'):
                record['result'] = json.loads((output/job['result_file']).read_text())
        except Exception as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}')
        finally:
            signal.signal(signal.SIGTERM, old_handler)
        record.update(finished_at=time.time(), elapsed_seconds=time.monotonic()-started)
        save(output/'run.json', record)
        return record


def worker(workspace, output_root):
    workspace, output_root = Path(workspace).resolve(), Path(output_root).resolve()
    for line in sys.stdin:
        job = json.loads(line)
        try:
            result = execute(job, workspace, output_root)
        except Exception as error:
            result = {'id':job.get('id'), 'status':'failed',
                      'error':f'{type(error).__name__}: {error}'}
        print(json.dumps(result, allow_nan=False), flush=True)


def coordinate(manifest, output):
    jobs = manifest['jobs']
    if len({job['id'] for job in jobs}) != len(jobs):
        raise ValueError('Each queued experiment needs a distinct id')
    for job in jobs:
        validate_job(job)
    output.mkdir(parents=True, exist_ok=True)
    spec = output/'manifest.json'
    if spec.exists() and json.loads(spec.read_text()) != manifest:
        raise ValueError('Use a new output directory for a changed experiment manifest')
    save(spec, manifest)
    pending = []
    queue_lock = Lock()
    for job in jobs:
        saved = output/(job['id']+'.json')
        if saved.exists() and json.loads(saved.read_text()).get('status') in {'finished','failed','cancelled'}:
            continue
        pending.append(job)
    lanes = []
    for node in manifest['nodes']:
        if int(node.get('slots',1)) < 1:
            raise ValueError('Node slots must be positive')
        for slot in range(int(node.get('slots',1))):
            lanes.append((node,slot))
    if not lanes:
        raise ValueError('At least one execution lane is required')
    node_names = [node['name'] for node in manifest['nodes']]
    if len(set(node_names)) != len(node_names):
        raise ValueError('Node names must be distinct')
    if any(job.get('node') is not None and job['node'] not in node_names for job in jobs):
        raise ValueError('A job selects a node absent from this manifest')

    def claim(node, slot):
        with queue_lock:
            for index, job in enumerate(pending):
                if job.get('node') is not None and job['node'] != node['name']:
                    continue
                assignment = output/(job['id']+'.assignment.json')
                if assignment.exists():
                    prior = json.loads(assignment.read_text())
                    if prior['node'] != node['name']:
                        continue
                else:
                    save(assignment, {'node':node['name'],'slot':slot})
                return pending.pop(index)
        return None

    def consume(node, slot):
        job = claim(node,slot)
        if job is None:
            return
        argv = [node['python'], node['workspace']+'/experiments/run_jobs.py', 'worker',
                '--workspace',node['workspace'],'--output-root',node['output_root']]
        if node.get('ssh'):
            argv = [*node['ssh'], shlex.join(argv)]
        log_name = f"lane-{manifest['nodes'].index(node)}-{slot}.stderr.log"
        with (output/log_name).open('ab') as stderr:
            with subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  stderr=stderr,text=True,bufsize=1) as process:
                while job is not None:
                    try:
                        process.stdin.write(json.dumps(job)+'\n')
                        process.stdin.flush()
                        line = process.stdout.readline()
                        if not line:
                            raise RuntimeError('Worker disconnected before returning its result')
                        result = json.loads(line)
                        if result.get('id') != job['id']:
                            raise RuntimeError('Worker returned a different experiment id')
                        result['node'] = node['name']
                        save(output/(job['id']+'.json'), result)
                        print(json.dumps({key:result.get(key) for key in ['id','node','status','elapsed_seconds']}),flush=True)
                    except Exception as error:
                        save(output/(job['id']+'.json'), {'id':job['id'],'node':node['name'],
                             'status':'transport_error','error':str(error)})
                        raise
                    job = claim(node,slot)
                process.stdin.close()
                process.wait()

    errors = []
    with ThreadPoolExecutor(max_workers=len(lanes)) as executor:
        futures = [executor.submit(consume,*lane) for lane in lanes]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(str(error))
    results = []
    for job in jobs:
        path = output/(job['id']+'.json')
        results.append(json.loads(path.read_text()) if path.exists() else {'id':job['id'],'status':'pending'})
    summary = {'jobs':len(jobs),'finished':sum(r['status']=='finished' for r in results),
               'results':results,'errors':errors}
    save(output/'summary.json',summary)
    return 0 if summary['finished']==len(jobs) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation',required=True)
    run = commands.add_parser('run')
    run.add_argument('--manifest',type=Path,required=True)
    run.add_argument('--output',type=Path,required=True)
    lane = commands.add_parser('worker')
    lane.add_argument('--workspace',required=True)
    lane.add_argument('--output-root',required=True)
    args = parser.parse_args()
    if args.operation=='worker':
        worker(args.workspace,args.output_root)
        return 0
    return coordinate(json.loads(args.manifest.read_text()),args.output.resolve())


if __name__=='__main__':
    raise SystemExit(main())
