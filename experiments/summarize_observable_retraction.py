"""Summarize a frozen three-arm optical experiment without more ray tracing."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from observable_retraction import optiland_focal_geometry
from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def model_errors(directory, result, geometry):
    """Use accepted-owner records, including the chosen full/half trial.

    Original residual calls contain their native point and total merit. The
    analytic observable supplies Phi only, so this analysis performs no new
    ray tracing. Subtract its cost error from the recorded whole-model error.
    """
    problem = json.loads((directory/'problem.json').read_text())
    base = np.array(problem['initial_x'])
    evaluations = {row['calls']:row for row in read_lines(directory/'evaluations.jsonl')}
    records = []
    for row in read_lines(directory/'trajectory.jsonl'):
        if 'actual_reduction' in row:
            half = row.get('half_step_trial')
            call = row['residual_evaluations']
            if half is not None and not half['accepted']:
                call -= (half.get('soft_observable', {}).get('residual_evaluations', 0)
                         if result['observable_motion'].startswith('retract') else 1)
            evaluated = evaluations[call]
            assert evaluated['valid']
            point = np.array(evaluated['x'])
            actual = .5*(row['mf']**2-evaluated['mf']**2)
            np.testing.assert_allclose(actual, row['actual_reduction'], rtol=1e-7, atol=1e-18)
            if row['accepted']:
                np.testing.assert_array_equal(point, row['x'])
            value, derivative = geometry.at(base)
            observed, _ = geometry.at(point)
            step = (np.array(row['tangent_step']) if result['observable_motion'].startswith('retract')
                    else point-base)
            predicted = value+derivative@step
            total_cost_error = row['predicted_reduction']-row['actual_reduction']
            phi_cost_error = .5*float(observed@observed-predicted@predicted)
            cost = .5*row['mf']**2
            records.append({'iteration':row['iteration'], 'accepted':row['accepted'],
                            'phi_error':float(np.linalg.norm(observed-predicted)),
                            'phi_cost_error':phi_cost_error, 'total_cost_error':total_cost_error,
                            'other_cost_error':total_cost_error-phi_cost_error,
                            'relative_absolute_total_cost_error':abs(total_cost_error)/cost,
                            'relative_absolute_phi_cost_error':abs(phi_cost_error)/cost,
                            'relative_absolute_other_cost_error':abs(total_cost_error-phi_cost_error)/cost})
        base = np.array(row['x'])
    fields = ['phi_error', 'relative_absolute_total_cost_error',
              'relative_absolute_phi_cost_error', 'relative_absolute_other_cost_error']
    return {'trials':len(records), 'first_trial':records[0] if records else None,
            **{field:{'median':float(np.median([row[field] for row in records])),
                      'p90':float(np.quantile([row[field] for row in records], .9)),
                      'max':float(max(row[field] for row in records))}
               for field in fields if records}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True, action='append')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, tasks, oracles = [], {}, {}
    paths = [path for root in args.campaign for path in root.glob('runs/*/experiment/result.json')]
    for path in sorted(paths):
        result = json.loads(path.read_text())
        task = result['task']
        task_id = f"{task['family']}-{task['perturbation']['seed']:03d}"
        problem = json.loads((path.parent/'problem.json').read_text())
        current = {'task':task, 'initial_x':problem['initial_x'],
                   'initial_mf':result['initial_mf'], 'initial_scale':result['initial_scale']}
        if task_id in tasks:
            assert tasks[task_id] == current
        else:
            tasks[task_id] = current
        history = read_lines(path.parent/'trajectory.jsonl')
        motion = result['observable_motion']
        focal_index = 2*problem['n_rays']
        spacing_start = focal_index+1+int(problem['finite_conjugate_image_scale_constrained'])
        def block(index):
            return ('spot' if index < focal_index else 'focal' if index == focal_index
                    else 'spacing' if index >= spacing_start else 'image_scale')
        largest_errors, top_five_errors = Counter(), Counter()
        for item in history:
            errors = item.get('largest_model_cost_errors', [])
            if errors:
                largest_errors[block(errors[0]['residual_index'])] += 1
            for error in errors:
                top_five_errors[block(error['residual_index'])] += abs(error['cost_error'])
        row = {key:result[key] for key in ['observable_motion','status','initial_mf','final_mf',
               'elapsed_seconds','cpu_seconds','work','observable_work','initial_components',
               'final_components','failure','source_revision']}
        row.update(task_id=task_id, family=task['family'], seed=task['perturbation']['seed'],
                   iterations=len(history), accepted=sum(item['accepted'] for item in history),
                   fresh_jacobian_iterations=sum(item['jacobian_fresh'] for item in history),
                   half_trials=sum('half_step_trial' in item for item in history),
                   half_accepted=sum(item.get('half_step_trial',{}).get('accepted',False) for item in history),
                   trial_failures=dict(Counter(item.get('evaluation_failure_stage')
                                               for item in history if 'evaluation_failure' in item)),
                   largest_rejected_error_blocks=dict(largest_errors),
                   recorded_top5_absolute_cost_error=dict(top_five_errors))
        if motion != 'none':
            if task_id not in oracles:
                oracles[task_id] = optiland_focal_geometry(OptilandResidualEvaluator(task))
            row['model_error_summary'] = model_errors(path.parent, result, oracles[task_id])
        rows.append(row)
    paired = []
    for task_id in sorted(tasks):
        results = {row['observable_motion']:row for row in rows if row['task_id'] == task_id}
        if not {'none','derivative','retract'} <= results.keys():
            continue
        row = {'task_id':task_id}
        comparisons = [('derivative','none'), ('retract','derivative'), ('retract','none')]
        if 'retract-affine' in results:
            comparisons += [('retract-affine','none'),('retract-affine','derivative'),('retract-affine','retract')]
        for candidate, reference in comparisons:
            relative = results[candidate]['final_mf']/results[reference]['final_mf']-1
            row[candidate+'_vs_'+reference] = {
                'relative_mf_change':relative,
                'outcome':'failed' if results[candidate]['failure'] or results[reference]['failure']
                          else 'win' if relative < -1e-6 else 'loss' if relative > 1e-6 else 'tie'}
        paired.append(row)
    summary = {'forward_allowance':1500, 'tie_relative_tolerance':1e-6,
               'scope':'Centered fixed-index public Optiland tasks; original merit and variables.',
               'model_error_scope':'Chosen full/half trials with recorded finite merit; Phi and non-Phi cost errors are reconstructed from the analytic oracle, with no extra ray tracing.',
               'tasks':tasks, 'runs':rows, 'comparisons':paired}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2)+'\n')
    comparison_keys=sorted({key for row in paired for key in row if key != 'task_id'})
    print(json.dumps({'runs':len(rows), 'paired':len(paired),
                     'outcomes':{key:dict(Counter(row[key]['outcome'] for row in paired if key in row))
                                 for key in comparison_keys}}, indent=2))


if __name__ == '__main__':
    main()
