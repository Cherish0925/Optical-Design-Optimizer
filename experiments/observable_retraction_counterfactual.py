"""Replay one saved proposal and compare its three normal-correction choices."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from composite_step import HingePenalties
from observable_retraction import (RetractionFailure, SoftObservableGeometry,
                                  affine_primitive_matrix, optiland_focal_geometry)
from optical_design_optimizer.evaluators.finite_difference import (
    FiniteDifferenceLeastSquares, FiniteDifferenceOptions)
from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
from retracted_lm import Options, solve


class ProposalCaptured(Exception):
    pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--iteration',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    original=json.loads((args.run/'result.json').read_text())
    assert original['observable_motion']=='retract'
    history=[json.loads(line) for line in (args.run/'trajectory.jsonl').read_text().splitlines()]
    row=history[args.iteration]
    assert row['iteration']==args.iteration and not row['accepted']
    target_request=sum(1+('half_step_trial' in old) for old in history[:args.iteration])
    evaluator=OptilandResidualEvaluator(original['task'])
    evaluator.residual(evaluator.x0)
    geometry=optiland_focal_geometry(evaluator)
    evaluator._work=type(evaluator.work)()
    difference=FiniteDifferenceLeastSquares(evaluator,
        options=FiniteDifferenceOptions(method='forward-first',relative_step=6.055454452393343e-6,
                                        response_scaled=True,domain_contraction=True),
        step_scale=evaluator.step_scale)
    penalties=HingePenalties(evaluator.penalty_groups())
    trial=geometry.trial
    requests=0
    captured={}
    def capture(evaluator,x,residual,step,scale,can_evaluate):
        nonlocal requests
        if requests==target_request:
            captured.update(x=x.copy(),residual=residual.copy(),step=step.copy(),scale=scale.copy())
            raise ProposalCaptured()
        requests+=1
        return trial(evaluator,x,residual,step,scale,can_evaluate)
    geometry.trial=capture
    begun=perf_counter()
    try:
        solve(difference,evaluator.x0,[],Options(iterations=100000,evaluations=1500,damping=.001,
              jacobian_policy='secant',half_step_trial=True),penalties=penalties,
              observables=geometry,retract_observables=True)
    except ProposalCaptured:
        pass
    if not captured:
        raise RuntimeError('The saved proposal was not reached')
    replay_seconds=perf_counter()-begun
    replay_work=asdict(evaluator.work)
    x,r,p,scale=(captured[key] for key in ['x','residual','step','scale'])
    prior=(history[args.iteration-1]['x'] if args.iteration else evaluator.x0)
    np.testing.assert_array_equal(x,prior)
    np.testing.assert_array_equal(p,row['tangent_step'])
    np.savez(args.output/'proposal.npz',**captured)
    matrix=affine_primitive_matrix(penalties.groups,len(x))
    candidates=[]
    for mode in ['original','free_normal','affine_preserving_normal']:
        begun=perf_counter();calls=evaluator.work.residual_evaluations
        correction=None
        if mode!='original':
            correction=SoftObservableGeometry(geometry.indices,geometry.oracle,
                affine_primitives=matrix if mode=='affine_preserving_normal' else None)
        try:
            if correction is None:
                y=x+p;value=evaluator.residual(y);information=None
            else:
                y,value,information=correction.trial(evaluator,x,r,p,scale,lambda:True)
            actual=.5*float(r@r-value@value)
            ratio=actual/row['predicted_reduction']
            entry={'mode':mode,'status':'evaluated','x':y.tolist(),'mf':float(np.linalg.norm(value)),
                   'actual_reduction':actual,'predicted_reduction':row['predicted_reduction'],
                   'ratio':ratio,'would_accept':actual>0 and ratio>1e-4,
                   'normal_correction':(y-x-p).tolist(),
                   'primitive_error_inf':float(np.linalg.norm(matrix@(y-x-p),np.inf)),
                   'components':evaluator.components(y,value),'correction':information}
        except RetractionFailure as error:
            entry={'mode':mode,'status':'correction_failed','error':str(error),'correction':error.information}
        entry.update(elapsed_seconds=perf_counter()-begun,
                     residual_evaluations=evaluator.work.residual_evaluations-calls,
                     oracle_calls=0 if correction is None else correction.calls,
                     oracle_seconds=0 if correction is None else correction.seconds)
        candidates.append(entry)
    summary={'task':original['task'],'iteration':args.iteration,
             'original_source':original['source_revision'],'x':x.tolist(),'tangent_step':p.tolist(),
             'scale':scale.tolist(),'initial_mf':float(np.linalg.norm(r)),
             'replay_seconds':replay_seconds,'replay_work':replay_work,
             'replay_oracle_calls':geometry.calls,'replay_oracle_seconds':geometry.seconds,
             'candidates':candidates}
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'replay_work':replay_work,'replay_seconds':replay_seconds,
                      'candidates':[{k:v for k,v in c.items() if k not in {'x','normal_correction','correction'}}
                                     for c in candidates]},indent=2))


if __name__=='__main__':
    main()
