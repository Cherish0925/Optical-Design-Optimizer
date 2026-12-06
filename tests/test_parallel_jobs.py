"""Exercise process concurrency and durable results through the public CLI."""
import json
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO/'experiments/run_jobs.py'


def run(manifest, output):
    return subprocess.run([sys.executable,str(RUNNER),'run','--manifest',str(manifest),
                           '--output',str(output)],capture_output=True,text=True,timeout=30)


def test_parallel_execution_and_lost_reply_resume(tmp_path):
    child = tmp_path/'optical process.py'
    child.write_text('''from pathlib import Path
import json, os, sys, time
out=Path(sys.argv[1])
with (out/'executions.txt').open('a') as f: f.write('called\\n')
time.sleep(.2)
(out/'result.json').write_text(json.dumps({'value':sum(i*i for i in range(1000)),
 'threads':os.environ['OPENBLAS_NUM_THREADS']}))
''')
    nodes = [{'name':f'node{i}','slots':1,'python':sys.executable,'workspace':str(REPO),
              'output_root':str(tmp_path/f'worker {i}')} for i in range(2)]
    jobs = [{'id':f'lens-{i}','node':f'node{i%2}','argv':['{python}',str(child),'{output}'],
             'result_file':'result.json'} for i in range(6)]
    # An unused host need not be reachable, including while collecting replies
    # for completed jobs on the other hosts.
    nodes.append({'name':'unused','slots':8,'python':str(tmp_path/'absent-python'),
                  'workspace':str(REPO),'output_root':str(tmp_path/'unused')})
    manifest = tmp_path/'jobs.json'
    manifest.write_text(json.dumps({'nodes':nodes,'jobs':jobs}))
    output = tmp_path/'coordinator'
    result=run(manifest,output)
    assert result.returncode==0, result.stderr
    records=json.loads((output/'summary.json').read_text())['results']
    assert {r['node'] for r in records}=={'node0','node1'}
    assert all(r['node']==f"node{int(r['id'].split('-')[1])%2}" for r in records)
    assert all(r['result']['value']==332833500 and r['result']['threads']=='1' for r in records)
    assert any(a['node']!=b['node'] and a['started_at']<b['finished_at']
               and b['started_at']<a['finished_at'] for a in records for b in records)
    # The coordinator loses replies from both hosts, but assignments and each
    # worker's completed optical effects remain. Resuming must not execute twice.
    for record in records[:4]:
        (output/(record['id']+'.json')).unlink()
    result=run(manifest,output)
    assert result.returncode==0, result.stderr
    resumed=json.loads((output/'summary.json').read_text())['results']
    assert records==resumed
    assert all((Path(r['output'])/'executions.txt').read_text()=='called\n' for r in records)


def test_failed_experiment_is_preserved_while_other_jobs_finish(tmp_path):
    node={'name':'local','slots':2,'python':sys.executable,'workspace':str(REPO),
          'output_root':str(tmp_path/'worker')}
    jobs=[{'id':'bad-lens','argv':['{python}','-c','raise SystemExit(7)']},
          {'id':'good-lens','argv':['{python}','-c','print("complete")']}]
    manifest=tmp_path/'jobs.json'
    manifest.write_text(json.dumps({'nodes':[node],'jobs':jobs}))
    output=tmp_path/'coordinator'
    result=run(manifest,output)
    assert result.returncode==1
    bad=json.loads((output/'bad-lens.json').read_text())
    good=json.loads((output/'good-lens.json').read_text())
    assert bad['status']=='failed' and bad['returncode']==7
    assert good['status']=='finished'
    result=run(manifest,output)
    assert result.returncode==1
    assert json.loads((output/'bad-lens.json').read_text())==bad
