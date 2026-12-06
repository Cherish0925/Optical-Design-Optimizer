"""Run one fixed public optical problem with the structured method or SciPy TRF."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from time import perf_counter, process_time
import traceback

import numpy as np

from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceLeastSquares, FiniteDifferenceOptions
from optical_design_optimizer.evaluators.optiland import (
    OptilandResidualEvaluator, HybridOptilandResidualEvaluator,
)
from optical_design_optimizer.problem import EvaluationFailure


class BudgetReached(Exception):
    pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--method',choices=['structured','trf'],default='structured')
    parser.add_argument('--coordinates',choices=['physical','focal','sag-slope'],default='physical')
    parser.add_argument('--observable-motion',choices=['none','derivative','retract','retract-affine'],default='none',
                        help='Compare actual focal derivatives with optional local soft-observable motion')
    parser.add_argument('--derivative',choices=['fd','forward-ad','reverse-ad'],default='fd')
    parser.add_argument('--backend',choices=['numpy','torch','hybrid'])
    parser.add_argument('--device',choices=['cpu','cuda'])
    parser.add_argument('--evaluations',type=int,default=1500)
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--nonmonotone-memory',type=float,default=0.,
                        help='Reference-merit averaging weight in [0,1); zero retains the monotone control')
    parser.add_argument('--inactive-ls',action='store_true',
                        help='Use the smooth least-squares minimizer when all modeled hinge penalties vanish')
    parser.add_argument('--whiten-active',action='store_true',
                        help='Keep the inactive LS certificate and solve remaining full-rank composite models in whitened coordinates')
    args=parser.parse_args()
    if args.evaluations < 1:
        parser.error('--evaluations must be positive')
    if not 0 <= args.nonmonotone_memory < 1:
        parser.error('--nonmonotone-memory must lie in [0,1)')
    if args.nonmonotone_memory and args.method != 'structured':
        parser.error('Reference-merit motion currently applies to the structured method')
    if args.observable_motion != 'none' and (args.coordinates != 'physical' or args.method != 'structured'):
        parser.error('Soft-observable motion currently compares physical structured methods')
    if (args.inactive_ls or args.whiten_active) and (args.coordinates != 'physical' or args.method != 'structured'):
        parser.error('The composite subproblem experiments currently compare physical structured methods')
    args.output.mkdir(parents=True,exist_ok=False)
    task=json.loads(args.task.read_text())
    if args.backend is not None:
        task['backend']=args.backend
    if args.device is not None:
        task['device']=args.device
    if args.derivative != 'fd':
        if args.backend == 'numpy':
            parser.error('Automatic derivatives require the torch backend')
        if task.get('backend') != 'hybrid':
            task['backend']='torch'
    setup=perf_counter()
    evaluator_type=(HybridOptilandResidualEvaluator if task.get('backend')=='hybrid'
                    else OptilandResidualEvaluator)
    evaluator=evaluator_type(task)
    initial=evaluator.residual(evaluator.x0)
    observables=None
    if args.observable_motion != 'none':
        from observable_retraction import optiland_focal_geometry
        observables=optiland_focal_geometry(evaluator)
    (args.output/'problem.json').write_text(json.dumps(evaluator.describe(),indent=2)+'\n')
    setup_seconds=perf_counter()-setup
    evaluator._work=type(evaluator.work)()
    original_residual=evaluator.residual
    started=perf_counter();cpu_started=process_time()
    accepted={'x':evaluator.x0.copy(),'mf':float(np.linalg.norm(initial))}
    trajectory=[]
    trace=(args.output/'trajectory.jsonl').open('w')
    evaluations=(args.output/'evaluations.jsonl').open('w')

    def check_budget():
        if evaluator.work.residual_evaluations >= args.evaluations:
            raise BudgetReached('evaluation_limit')
        if args.seconds is not None and perf_counter()-started >= args.seconds:
            raise BudgetReached('time_limit')

    def residual(x):
        check_budget()
        row={'kind':'residual','x':np.asarray(x).tolist()}
        try:
            value=original_residual(x)
            row.update(mf=float(np.linalg.norm(value)),valid=True)
            return value
        except EvaluationFailure as error:
            row.update(valid=False,error=str(error))
            raise
        finally:
            row.update(calls=evaluator.work.residual_evaluations,seconds=perf_counter()-started)
            evaluations.write(json.dumps(row)+'\n');evaluations.flush()

    evaluator.residual=residual
    geometry=None
    numerical=evaluator
    numerical_x0=evaluator.x0
    difference_scales=evaluator.step_scale
    if args.coordinates=='focal':
        from optiland_focal import TangentFocalGeometry,FocalResidual
        geometry=TangentFocalGeometry(evaluator)
        numerical=FocalResidual(evaluator,geometry)
    elif args.coordinates=='sag-slope':
        from optiland_shape_coordinates import shape_coordinates
        geometry=shape_coordinates(evaluator)
        numerical=geometry
        numerical_x0=geometry.from_native(evaluator.x0)
        difference_scales=np.ones(evaluator.n_variables)

    def native_point(point):
        return geometry.to_native(point) if geometry is not None else np.asarray(point)

    def native_record(record):
        if geometry is None:
            return record
        mapped={**record,'coordinate_x':record['x'],'x':native_point(record['x']).tolist()}
        if 'best_x' in record:
            mapped.update(best_coordinate_x=record['best_x'],
                          best_x=native_point(record['best_x']).tolist())
        return mapped

    if args.derivative=='fd':
        difference=FiniteDifferenceLeastSquares(numerical,
            options=FiniteDifferenceOptions(method='forward-first',relative_step=6.055454452393343e-6,
                                            response_scaled=args.method=='structured',domain_contraction=True),
            step_scale=difference_scales)
    else:
        original_jacobian=evaluator.jacobian
        strategy={'forward-ad':'forward-mode','reverse-ad':'reverse-mode'}[args.derivative]
        def jacobian(point):
            check_budget()
            x=native_point(point)
            row={'kind':'jacobian','strategy':strategy,'x':x.tolist()}
            begun=perf_counter()
            try:
                value=original_jacobian(x,strategy=strategy)
                if geometry is not None:
                    value=value@geometry.to_native_jacobian(point)
                row.update(valid=True,shape=list(value.shape))
                return value
            except EvaluationFailure as error:
                row.update(valid=False,error=str(error))
                raise
            finally:
                row.update(calls=evaluator.work.residual_evaluations,
                           jacobian_requests=evaluator.work.jacobian_requests,
                           derivative_seconds=perf_counter()-begun,seconds=perf_counter()-started)
                evaluations.write(json.dumps(row)+'\n');evaluations.flush()
        numerical.jacobian=jacobian
        difference=numerical

    def save_record(record):
        trajectory.append(record)
        trace.write(json.dumps(record)+'\n');trace.flush()

    status='failed';failure=None
    try:
        if args.method=='structured':
            from composite_step import HingePenalties
            from retracted_lm import Options,solve
            penalties=HingePenalties(evaluator.penalty_groups(),inactive_least_squares=args.inactive_ls,
                                    whiten_active=args.whiten_active)
            if args.observable_motion=='retract-affine':
                from observable_retraction import affine_primitive_matrix
                observables.affine_primitives=affine_primitive_matrix(penalties.groups,evaluator.n_variables)
            if geometry is not None:
                from mapped_composite import MappedHingePenalties
                penalties=MappedHingePenalties(penalties.groups,geometry)
            np.testing.assert_allclose(penalties.residual(numerical_x0,initial),
                                       initial[penalties.indices],rtol=1e-13,atol=1e-15)
            def callback(record):
                accepted.update(x=native_point(record.get('best_x',record['x'])),
                                mf=record.get('best_mf',record['accepted_mf']))
                save_record(native_record(record))
            solution=solve(difference,numerical_x0,[],Options(
                iterations=100000,evaluations=args.evaluations,damping=.001,
                jacobian_policy='secant',half_step_trial=True,seconds=args.seconds,
                nonmonotone_memory=args.nonmonotone_memory),
                callback=callback,penalties=penalties,observables=observables,
                retract_observables=args.observable_motion in {'retract','retract-affine'})
            accepted.update(x=native_point(solution['x']),mf=solution['mf'])
            status=solution['status']
        else:
            from scipy.optimize import least_squares
            def trf_residual(point):
                try:
                    return difference.residual(point)
                except EvaluationFailure:
                    # SciPy TRF rejects nonfinite trial residuals and contracts
                    # its trust region. A failed optical trial has no finite
                    # merit; derivative stencils retain their own valid-side
                    # search and BudgetReached keeps its original meaning.
                    return np.full_like(initial,np.nan)
            def callback(intermediate_result):
                accepted.update(x=native_point(intermediate_result.x),mf=float(np.linalg.norm(intermediate_result.fun)))
                save_record({'iteration':len(trajectory),'x':accepted['x'].tolist(),'accepted_mf':accepted['mf'],
                             'elapsed_seconds':perf_counter()-started,
                             'residual_evaluations':evaluator.work.residual_evaluations,
                             'jacobian_requests':difference.work.jacobian_requests})
            solution=least_squares(trf_residual,numerical_x0,jac=difference.jacobian,
                method='trf',x_scale='jac',ftol=1e-10,xtol=1e-10,gtol=1e-10,
                max_nfev=args.evaluations,callback=callback)
            accepted.update(x=native_point(solution.x),mf=float(np.linalg.norm(solution.fun)))
            status=f'scipy_{solution.status}'
    except BudgetReached as error:
        status=str(error)
    except Exception:
        failure=traceback.format_exc()
    elapsed=perf_counter()-started;cpu_seconds=process_time()-cpu_started
    work=asdict(difference.work)
    # A wrapper request can be rejected before it reaches the optical engine.
    # Count actual traced calls, retaining attempted requests separately.
    work['residual_requests']=work['residual_evaluations']
    work['residual_evaluations']=evaluator.work.residual_evaluations
    work['residual_seconds']=evaluator.work.residual_seconds
    work['automatic_jacobian_forward_evaluations']=evaluator.work.jacobian_evaluations
    work['residual_only_evaluations']=evaluator.work.residual_evaluations-evaluator.work.jacobian_evaluations
    failures=evaluator.failures
    trace.close();evaluations.close()
    # Verification is explicit and outside the frozen optimization allowance.
    verification_started=perf_counter()
    verified=original_residual(accepted['x'])
    verification_seconds=perf_counter()-verification_started
    reference=float(np.linalg.norm(initial));final=float(np.linalg.norm(verified))
    dense_verification=None
    if task.get('verification_pupil_rings'):
        begun=perf_counter()
        finer=OptilandResidualEvaluator({**task,'backend':'numpy',
            'pupil_rings':int(task['verification_pupil_rings'])})
        dense_verification={'pupil_rings':int(task['verification_pupil_rings']),
            'scope':'Finer pupil integration after optimization; no feedback to the solver'}
        try:
            fine_initial=finer.residual(finer.x0)
            fine_final=finer.residual(accepted['x'])
            dense_verification.update(valid=True,
                initial_mf=float(np.linalg.norm(fine_initial)),final_mf=float(np.linalg.norm(fine_final)),
                initial_components=finer.components(finer.x0,fine_initial),
                final_components=finer.components(accepted['x'],fine_final))
        except EvaluationFailure as error:
            dense_verification.update(valid=False,error=str(error))
        dense_verification.update(calls=finer.work.residual_evaluations,seconds=perf_counter()-begun)
    repository=Path(__file__).resolve().parents[1]
    source=subprocess.run(['git','rev-parse','HEAD'],cwd=repository,text=True,capture_output=True)
    result={'status':status,'method':args.method,'engine':'Optiland','engine_version':evaluator.engine_version,
            'nonmonotone_memory':args.nonmonotone_memory,
            'returned_state':'best_accepted_incumbent' if args.nonmonotone_memory else 'last_accepted_state',
            'terminal_state':({'x':trajectory[-1]['x'],'mf':trajectory[-1]['accepted_mf']}
                              if args.nonmonotone_memory and trajectory else None),
            'inactive_least_squares':args.inactive_ls or args.whiten_active,
            'active_qp_whitening':args.whiten_active,
            'observable_motion':args.observable_motion,
            'observable_work':({'paraxial_calls':observables.calls,'paraxial_seconds':observables.seconds,
                                'trial_requests':observables.trial_requests,
                                'residual_requests':observables.residual_requests,
                                'inner_oracle_requests':observables.inner_oracle_requests,
                                'trial_outcomes':dict(observables.outcomes)}
                               if observables is not None else None),
            'initial_scale':trajectory[0].get('initial_scale') if trajectory else None,
            'coordinates':args.coordinates,
            'focal_chart':geometry.description if args.coordinates=='focal' else None,
            'surface_basis':geometry.description if args.coordinates=='sag-slope' else None,
            'derivative_method':args.derivative,
            'source_revision':source.stdout.strip() if source.returncode==0 else None,
            'task':task,'initial_mf':reference,'final_mf':final,'relative_improvement':1-final/reference,
            'x':accepted['x'].tolist(),'variables':evaluator.n_variables,'residuals':len(initial),
            'setup_seconds':setup_seconds,'elapsed_seconds':elapsed,'cpu_seconds':cpu_seconds,
            'work':work,'evaluator_failures':failures,'failure':failure,
            'initial_components':evaluator.components(evaluator.x0,initial),
            'final_components':evaluator.components(accepted['x'],verified),
            'verification':{'calls':1,'seconds':verification_seconds,'mf':final},
            'quadrature_verification':dense_verification,
            'budget':{'residual_evaluations':args.evaluations,'seconds':args.seconds},
            'trajectory':'trajectory.jsonl','evaluations':'evaluations.jsonl',
            'scope':'This is an open-engine comparison on the stated residual, not a Zemax benchmark.'}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','method','initial_mf','final_mf','elapsed_seconds','work']}))


if __name__=='__main__':
    main()
