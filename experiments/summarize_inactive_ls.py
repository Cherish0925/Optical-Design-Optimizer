"""Publish the fixed inactive-LS comparison from collected public run records."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def trajectory(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {'iterations':len(rows), 'accepted':sum(row['accepted'] for row in rows),
            'rejected':sum(not row['accepted'] for row in rows),
            'certified':sum(row.get('inactive_ls_used',False) for row in rows),
            'certified_rejected':sum(row.get('inactive_ls_used',False) and not row['accepted'] for row in rows),
            'qp_steps':sum(row.get('qp_iterations',0)>0 for row in rows),
            'qp_seconds':sum(row.get('qp_seconds',0.) for row in rows),
            'certificate_seconds':sum(row.get('inactive_ls_seconds',0.) for row in rows),
            'floor_damping_steps':sum(row['damping']==1e-15 for row in rows),
            'half_trial_calls':sum('half_step_trial' in row for row in rows)}


def compact(result):
    keys = ('status','initial_mf','final_mf','x','work','elapsed_seconds','cpu_seconds',
            'initial_components','final_components','evaluator_failures','failure',
            'quadrature_verification','verification','engine_version')
    value = {key:result.get(key) for key in keys}
    value['initial_setup_calls'] = 1
    return value


def comparison(values, tolerance=1e-6):
    values = np.asarray(values)
    return {'count':len(values), 'wins':int(np.count_nonzero(values<1-tolerance)),
            'ties':int(np.count_nonzero(np.abs(values-1)<=tolerance)),
            'losses':int(np.count_nonzero(values>1+tolerance)),
            'geometric_mean_ratio':float(np.exp(np.mean(np.log(values)))),
            'minimum_ratio':float(values.min()), 'maximum_ratio':float(values.max())}


def summarize(campaign):
    jobs = json.loads((campaign/'jobs.json').read_text())['jobs']
    controls = {row['task']:row for row in json.loads((campaign/'controls.json').read_text())}
    records = []
    for job in jobs:
        name = job['metadata']['task']; old = controls[name]
        run = json.loads((campaign/'coordinator'/(job['id']+'.json')).read_text())
        if run['status'] != 'finished':
            raise ValueError(f"Unfinished process {job['id']}: {run['status']}")
        result = run['result']; control = old['result']
        assert result['initial_mf'] == control['initial_mf']
        assert result['task'] == control['task']
        assert result['work']['residual_evaluations'] <= 1500
        local = 'runs' if job['node']=='local' else job['node']
        new_trace = campaign/local/job['id']/'experiment/trajectory.jsonl'
        old_root = campaign.parent/old['campaign']
        old_trace = old_root/local/old['id']/'experiment/trajectory.jsonl'
        reference_id = old['id'].replace('-structured','-trf')
        trf = json.loads((old_root/'coordinator'/(reference_id+'.json')).read_text())['result']
        record = {'task':name, 'definition':result['task'],
                  'candidate_source':job['metadata']['source_revision'],
                  'control_source':job['metadata']['control_source'],
                  'control_cohort':old['campaign'], 'same_host':True,
                  'candidate':{**compact(result),'trajectory':trajectory(new_trace)},
                  'control':{**compact(control),'trajectory':trajectory(old_trace)},
                  'trf':compact(trf)}
        fine = result.get('quadrature_verification')
        if fine is not None:
            assert fine['valid'] and control['quadrature_verification']['valid']
            assert fine['initial_mf'] == control['quadrature_verification']['initial_mf']
        record['ratio'] = result['final_mf']/control['final_mf']
        record['fine_ratio'] = (fine['final_mf']/control['quadrature_verification']['final_mf']
                                if fine is not None else None)
        record['trf_ratio'] = result['final_mf']/trf['final_mf']
        record['fine_trf_ratio'] = (fine['final_mf']/trf['quadrature_verification']['final_mf']
                                    if fine is not None else None)
        records.append(record)
    successful = [record for record in records if record['candidate']['failure'] is None]
    totals = {'optimization_calls':sum(row['candidate']['work']['residual_evaluations'] for row in records),
              'initial_setup_calls':len(records),
              'verification_calls':sum(row['candidate']['verification']['calls']+
                    (row['candidate']['quadrature_verification'] or {}).get('calls',0) for row in records)}
    return {'candidate_source':records[0]['candidate_source'],'relative_tolerance':1e-6,
            'scope':'Fixed 1500-forward public optical problems; same-host historical controls; no Zemax comparison.',
            'processes_completed':len(records),'runs_without_algorithm_exception':len(successful),
            'coarse':comparison([row['ratio'] for row in successful]),
            'fine':comparison([row['fine_ratio'] for row in successful if row['fine_ratio'] is not None]),
            'candidate_calls':totals,'records':records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = summarize(args.campaign)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with args.output.with_suffix('.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task','control_mf','candidate_mf','coarse_ratio','fine_ratio',
                         'control_calls','candidate_calls','certified_steps','rejected_steps'])
        for row in result['records']:
            writer.writerow([row['task'],row['control']['final_mf'],row['candidate']['final_mf'],
                row['ratio'],row['fine_ratio'],row['control']['work']['residual_evaluations'],
                row['candidate']['work']['residual_evaluations'],row['candidate']['trajectory']['certified'],
                row['candidate']['trajectory']['rejected']])
    print(json.dumps({key:value for key,value in result.items() if key!='records'},indent=2))


if __name__=='__main__':
    main()
