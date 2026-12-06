"""Compare soft-observable motion on a coupled, nonzero-residual problem."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from optical_design_optimizer.evaluators import AnalyticLeastSquares
from observable_retraction import SoftObservableGeometry
from retracted_lm import Options, solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    value = lambda x: np.array([x[0]+x[1]**2, x[1]+x[2]**2, x[0]-.3, x[2]-.8])
    jacobian = lambda x: np.array([[1.,2*x[1],0.],[0.,1.,2*x[2]],[1.,0.,0.],[0.,0.,1.]])
    x0 = np.array([.2,.4,.3])
    options = Options(iterations=1000, evaluations=150, jacobian_policy='secant', half_step_trial=True)
    results = []
    for motion in ['none', 'derivative', 'retract']:
        evaluator = AnalyticLeastSquares(value, jacobian, 3)
        geometry = (None if motion == 'none' else SoftObservableGeometry(
            [0,1], lambda x: (value(x)[:2], jacobian(x)[:2])))
        result = solve(evaluator, x0, [], options, observables=geometry,
                       retract_observables=motion == 'retract')
        history = result.pop('history')
        (args.output/(motion+'-trajectory.jsonl')).write_text(
            ''.join(json.dumps(row)+'\n' for row in history))
        result.update(observable_motion=motion, residual=value(np.array(result['x'])).tolist(),
                      accepted=sum(row['accepted'] for row in history), iterations=len(history),
                      observable_work=None if geometry is None else {
                          'paraxial_calls':geometry.calls, 'paraxial_seconds':geometry.seconds,
                          'trial_requests':geometry.trial_requests,
                          'residual_requests':geometry.residual_requests,
                          'inner_oracle_requests':geometry.inner_oracle_requests,
                          'trial_outcomes':dict(geometry.outcomes)})
        results.append(result)
    for result in results[1:]:
        np.testing.assert_array_equal(result['initial_scale'], results[0]['initial_scale'])
    summary = {'problem':'[x0+x1**2, x1+x2**2, x0-0.3, x2-0.8]',
               'initial_x':x0.tolist(), 'initial_residual':value(x0).tolist(),
               'observables':[0,1], 'options':asdict(options), 'results':results}
    (args.output/'result.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps([{key:row[key] for key in ['observable_motion','mf','status','iterations','accepted','work']}
                      for row in results], indent=2))


if __name__ == '__main__':
    main()
