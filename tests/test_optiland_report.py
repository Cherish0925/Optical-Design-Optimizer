"""The time cutoff must preserve accepted ownership and failed outcomes."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from report_optiland import select_state, comparison


def test_cutoff_excludes_unaccepted_probe_and_cli_clock_overrun():
    result={'initial_mf':10.}
    evaluations=[
        {'valid':True,'x':[1.],'mf':1e-9,'calls':1,'seconds':1.},  # FD probe only
        {'valid':True,'x':[2.],'mf':3.,'calls':2,'seconds':59.97},
        {'valid':True,'x':[3.],'mf':2.,'calls':3,'seconds':60.02},
    ]
    trajectory=[
        {'x':[2.],'accepted_mf':3.,'residual_evaluations':2,'elapsed_seconds':59.96},
        {'x':[3.],'accepted_mf':2.,'residual_evaluations':3,'elapsed_seconds':59.99},
    ]
    selected=select_state(result,trajectory,evaluations,60.)
    assert selected['x']==[2.]
    assert selected['mf']==3.
    assert selected['evaluation_seconds']==59.97


def test_lower_partial_merit_after_solver_exception_is_not_a_win():
    base={'task_id':'sample-000','task':{'family':'sample','perturbation':{'seed':0}}}
    candidate={**base,'method':'candidate','selected':{'mf':.1},'failed':True}
    reference={**base,'method':'reference','selected':{'mf':1.},'failed':False}
    result=comparison({'runs':[candidate,reference]},'candidate','reference')[0]
    assert result['ratio']==.1
    assert result['outcome']=='candidate_failed'


def test_nonmonotone_prefix_retains_incumbent_not_later_uphill_or_probe():
    result={'initial_mf':10.}
    evaluations=[
        {'valid':True,'x':[1.],'mf':3.,'calls':1,'seconds':1.},
        {'valid':True,'x':[2.],'mf':4.,'calls':2,'seconds':2.},
        {'valid':True,'x':[3.],'mf':1e-9,'calls':3,'seconds':2.5},
        {'valid':True,'x':[4.],'mf':2.,'calls':4,'seconds':3.02},
    ]
    trajectory=[
        {'x':[1.],'accepted_mf':3.,'best_x':[1.],'best_mf':3.,
         'residual_evaluations':1,'elapsed_seconds':1.1},
        {'x':[2.],'accepted_mf':4.,'best_x':[1.],'best_mf':3.,
         'residual_evaluations':2,'elapsed_seconds':2.1},
        {'x':[4.],'accepted_mf':2.,'best_x':[4.],'best_mf':2.,
         'residual_evaluations':4,'elapsed_seconds':2.99},
    ]
    selected=select_state(result,trajectory,evaluations,3.)
    assert selected['x']==[1.]
    assert selected['mf']==3.
