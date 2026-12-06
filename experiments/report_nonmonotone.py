"""Export complete paired reference-merit outcomes and actual trajectory motion."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

from report_optiland import RELATIVE_TIE


def outcome(candidate, reference):
    if candidate < reference*(1-RELATIVE_TIE):
        return 'win'
    if candidate > reference*(1+RELATIVE_TIE):
        return 'loss'
    return 'tie'


def ratio(candidate, reference):
    return candidate/reference if reference else None


def trajectory_motion(path, result):
    rows=[json.loads(line) for line in path.read_text().splitlines() if line]
    rises=[row for row in rows if row['accepted'] and row['accepted_mf'] > row['mf']]
    changes=[(row['accepted_mf']**2-row['mf']**2) / max(row['accepted_mf']**2,row['mf']**2)
             for row in rises]
    # Arithmetic-resolution count, not an estimate of optical-model uncertainty.
    resolved=sum(change > 64*math.ulp(1.) for change in changes)
    one_ppm=sum(change > 1e-6 for change in changes)
    best=min([result['initial_mf']]+[row['accepted_mf'] for row in rows])
    if not math.isclose(best,result['final_mf'],rel_tol=1e-10,abs_tol=1e-20):
        raise ValueError('Returned value differs from the best accepted optical state')
    if result.get('nonmonotone_memory',0.):
        for row in rows:
            if row['accepted'] and not (row['predicted_reduction'] > 0 and row['reference_ratio'] > 1e-4):
                raise ValueError('Nonmonotone motion lacks positive predicted reduction')
            if row['reference_cost_next'] > row['reference_cost']*(1+1e-14):
                raise ValueError('The averaged reference increased')
            if .5*row['accepted_mf']**2 > row['reference_cost_next']*(1+1e-13):
                raise ValueError('The current optical state exceeds the reference')
    return {'iterations':len(rows),'accepted_steps':sum(row['accepted'] for row in rows),
            'uphill_steps':len(rises),'uphill_above_roundoff_steps':resolved,
            'uphill_above_one_ppm_steps':one_ppm,
            'largest_uphill_relative_cost_increase':max(changes,default=0.),
            'terminal_mf':rows[-1]['accepted_mf'] if rows else result['initial_mf'],
            'reference_cost':rows[-1].get('reference_cost_next') if rows else None,
            'best_mf':best}, [(row['x'],row['accepted'],row['accepted_mf'],row['damping'])
                             for row in rows]


def build(campaign):
    manifest=json.loads((campaign/'jobs.json').read_text())
    returned=json.loads((campaign/'queue/summary.json').read_text())
    jobs={job['id']:job for job in manifest['jobs']}
    hosts={name:index for index,name in enumerate(sorted({row['node'] for row in returned['results']}))}
    if len(returned['results']) != len(jobs):
        raise ValueError('Campaign is incomplete')
    results=[row['result'] for row in returned['results'] if row.get('result') is not None]
    for key in ['engine','engine_version','budget','method','coordinates']:
        if any(result[key] != results[0][key] for result in results):
            raise ValueError(f'Campaign has differing {key}')
    grouped=defaultdict(dict)
    failed_jobs=[]
    for row in returned['results']:
        job=jobs[row['id']]; meta=job['metadata']; result=row.get('result')
        if result is None:
            failed_jobs.append({'id':row['id'],'status':row['status'],
                                'paired_compute_group':hosts[row['node']],
                                'returncode':row.get('returncode')})
            continue
        path=campaign/row['node']/'runs'/row['id']/'experiment'
        motion,states=trajectory_motion(path/'trajectory.jsonl',result)
        problem=json.loads((path/'problem.json').read_text())
        grouped[(meta['collection'],meta['task'])][meta['nonmonotone_memory']]={
            'result':result,'motion':motion,'metadata':meta,'node':row['node'],
            'initial_x':problem['initial_x'],'states':states}
    pairs=[]
    for (collection,task),arms in sorted(grouped.items()):
        if set(arms) != {0.,.85}:
            raise ValueError(f'Incomplete pair: {collection}/{task}')
        control,candidate=arms[0.],arms[.85]
        a,b=control['result'],candidate['result']
        for key in ['task','initial_mf','budget','variables','residuals','engine_version']:
            if a[key] != b[key]:
                raise ValueError(f'Paired runs differ in {key}: {task}')
        if control['initial_x'] != candidate['initial_x'] or control['node'] != candidate['node']:
            raise ValueError('Paired initial state or compute host differs')
        qa,qb=a['quadrature_verification'],b['quadrature_verification']
        fine=qa['valid'] and qb['valid']
        failed=a.get('failure') or b.get('failure') or a['status']=='failed' or b['status']=='failed'
        pair={'collection':collection,'task':task,'family':a['task']['family'],
              'source_revision':candidate['metadata']['source_revision'],
              'paired_compute_group':hosts[candidate['node']],
              'task_definition':a['task'],'variables':a['variables'],'residuals':a['residuals'],
              'same_numerical_trajectory':control['states']==candidate['states'],
              'initial_mf':a['initial_mf'],'monotone_mf':a['final_mf'],
              'nonmonotone_mf':b['final_mf'],'mf_ratio':ratio(b['final_mf'],a['final_mf']),
              'outcome':'failed' if failed else outcome(b['final_mf'],a['final_mf']),
              'fine_monotone_mf':qa.get('final_mf'),'fine_nonmonotone_mf':qb.get('final_mf'),
              'fine_mf_ratio':ratio(qb['final_mf'],qa['final_mf']) if fine else None,
              'fine_outcome':('failed' if failed else outcome(qb['final_mf'],qa['final_mf'])) if fine else 'invalid',
              'monotone_calls':a['work']['residual_evaluations'],
              'nonmonotone_calls':b['work']['residual_evaluations'],
              'monotone_jacobians':a['work']['jacobian_requests'],
              'nonmonotone_jacobians':b['work']['jacobian_requests'],
              'monotone_seconds':a['elapsed_seconds'],'nonmonotone_seconds':b['elapsed_seconds'],
              'monotone_status':a['status'],'nonmonotone_status':b['status'],
              'monotone_failure':a.get('failure'),'nonmonotone_failure':b.get('failure'),
              'fine_monotone_spot_mm':qa.get('final_components',{}).get('polychromatic_spot_rms_mm'),
              'fine_nonmonotone_spot_mm':qb.get('final_components',{}).get('polychromatic_spot_rms_mm'),
              **candidate['motion']}
        pairs.append(pair)
    families=[]
    by_family=defaultdict(list)
    for pair in pairs:
        by_family[(pair['collection'],pair['family'])].append(pair)
    for (collection,family),rows in sorted(by_family.items()):
        ratios=[row['mf_ratio'] for row in rows]
        fine_ratios=[row['fine_mf_ratio'] for row in rows]
        families.append({'collection':collection,'family':family,'pairs':len(rows),
            'outcomes':dict(Counter(row['outcome'] for row in rows)),
            'fine_outcomes':dict(Counter(row['fine_outcome'] for row in rows)),
            'median_mf_ratio':median(ratios) if None not in ratios else None,
            'median_fine_mf_ratio':median(fine_ratios) if None not in fine_ratios else None,
            'monotone_calls':sum(row['monotone_calls'] for row in rows),
            'nonmonotone_calls':sum(row['nonmonotone_calls'] for row in rows),
            'uphill_steps':sum(row['uphill_steps'] for row in rows),
            'uphill_above_roundoff_steps':sum(row['uphill_above_roundoff_steps'] for row in rows),
            'uphill_above_one_ppm_steps':sum(row['uphill_above_one_ppm_steps'] for row in rows)})
    return {'source_revisions':sorted({row['source_revision'] for row in pairs}),
            'engine':results[0]['engine'],'engine_version':results[0]['engine_version'],
            'method':results[0]['method'],'coordinates':results[0]['coordinates'],
            'memory':{'monotone':0.,'averaged_reference':.85},
            'forward_allowance_per_run':results[0]['budget']['residual_evaluations'],
            'timing':'Single-thread CPU; paired methods on the same host; setup and endpoint verification excluded from optimization time. One run per method and start.',
            'jobs':len(jobs),'pairs':len(pairs),'failed_jobs':failed_jobs,
            'outcomes':dict(Counter(row['outcome'] for row in pairs)),
            'fine_outcomes':dict(Counter(row['fine_outcome'] for row in pairs)),
            'calls_by_arm':{arm:sum(row[arm+'_calls'] for row in pairs)
                            for arm in ['monotone','nonmonotone']},
            'optimization_seconds_by_arm':{arm:sum(row[arm+'_seconds'] for row in pairs)
                                           for arm in ['monotone','nonmonotone']},
            'termination_by_arm':{arm:dict(Counter(row[arm+'_status'] for row in pairs))
                                  for arm in ['monotone','nonmonotone']},
            'total_optimization_forwards':sum(row['monotone_calls']+row['nonmonotone_calls'] for row in pairs),
            'uphill_steps':sum(row['uphill_steps'] for row in pairs),
            'uphill_above_roundoff_steps':sum(row['uphill_above_roundoff_steps'] for row in pairs),
            'tasks_with_uphill_above_roundoff':sum(row['uphill_above_roundoff_steps']>0 for row in pairs),
            'uphill_above_one_ppm_steps':sum(row['uphill_above_one_ppm_steps'] for row in pairs),
            'tasks_with_uphill_above_one_ppm':sum(row['uphill_above_one_ppm_steps']>0 for row in pairs),
            'same_numerical_trajectories':sum(row['same_numerical_trajectory'] for row in pairs),
            'tie_relative_tolerance':RELATIVE_TIE,
            'uphill_roundoff_relative_cost_threshold':64*math.ulp(1.),
            'uphill_relative_cost_denominator':'max(previous_cost, new_cost)',
            'families':families,'comparisons':pairs}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=build(args.campaign)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (args.output/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(report['comparisons'][0]))
        writer.writeheader()
        writer.writerows({key:json.dumps(value,sort_keys=True) if isinstance(value,dict) else value
                          for key,value in row.items()} for row in report['comparisons'])
    print(json.dumps({key:value for key,value in report.items()
                      if key not in {'families','comparisons','failed_jobs'}}))


if __name__=='__main__':
    main()
