"""Resume the actual secant model and finite-difference history at a boundary."""
import numpy as np
import pytest

from experiments.composite_step import HingePenalties
from experiments.jacobian_refresh_choice import TrackedDifference, environment
from experiments.retracted_lm import Options, solve
from optical_design_optimizer.evaluators import AnalyticLeastSquares


def analytic():
    evaluator = AnalyticLeastSquares(
        lambda x: np.array([10 * (x[1]-x[0]**2), 1-x[0], max(x[0]-1.3, 0.)]),
        lambda x: None, 2)
    evaluator.step_scale = np.array([.7, 1.2])
    penalties = HingePenalties([{"residual_index": 2, "coefficient": 1.,
        "residual_sign": 1., "matrix": [[1., 0.]], "offset": [-1.3]}])
    return evaluator, TrackedDifference(evaluator), penalties


def check_replay(factory, initial, steps=20, split=5, memory=0., after_uphill=False):
    evaluator, difference, penalties = factory()
    saved = {}
    def checkpoint(state, iteration):
        capture = (not saved and state.best_cost < .5*float(state.residual@state.residual)
                   if after_uphill else iteration == split)
        if capture:
            saved.update(state=state, fd=difference.snapshot(),
                         calls=evaluator.work.residual_evaluations, work=difference.work)
    options = Options(iterations=steps, evaluations=100000, damping=.001,
                      jacobian_policy="secant", half_step_trial=True,
                      nonmonotone_memory=memory)
    complete = solve(difference, initial, [], options, penalties=penalties, state_callback=checkpoint)
    assert saved
    if after_uphill:
        assert any(row.get('uphill_accepted') for row in complete['history']
                   if row['iteration'] < saved['state'].iteration)
        assert not np.array_equal(saved['state'].x, saved['state'].best_x)
    resumed_evaluator, resumed_difference, resumed_penalties = factory()
    resumed_difference.restore(saved["fd"])
    tail = solve(resumed_difference, saved["state"].x, [],
        Options(iterations=steps-saved['state'].iteration, evaluations=100000, damping=.001,
                jacobian_policy="secant", half_step_trial=True, nonmonotone_memory=memory),
        penalties=resumed_penalties, continuation=saved["state"])
    for key in ('x','residual','mf','initial_scale','terminal_x','terminal_mf',
                'best_iteration','reference_cost'):
        assert tail.get(key) == complete.get(key)
    assert saved["calls"] + resumed_evaluator.work.residual_evaluations == evaluator.work.residual_evaluations
    for field in ('residual_evaluations','jacobian_evaluations','jacobian_requests'):
        assert getattr(saved['work'],field)+tail['work'][field] == complete['work'][field]
    expected_tail=[row for row in complete['history'] if row['iteration']>=saved['state'].iteration]
    for observed, expected in zip(tail["history"], expected_tail, strict=True):
        for field in ("iteration", "x", "mf", "accepted_mf", "accepted", "jacobian_fresh", "damping",
                      "predicted_reduction", "actual_reduction", "ratio", "reference_cost",
                      "reference_weight", "reference_cost_next", "reference_ratio", "best_x",
                      "best_mf", "best_iteration", "uphill_accepted", "poor_model_motion"):
            assert observed.get(field) == expected.get(field)
        assert observed['residual_evaluations']+saved['work'].residual_evaluations == expected['residual_evaluations']
    return saved


def test_secant_scale_and_response_fd_state_resume_exactly():
    check_replay(analytic, [-1.2, 1.])


def test_forced_refresh_spends_the_continuation_budget():
    saved = check_replay(analytic, [-1.2, 1.])
    evaluator, difference, penalties = analytic()
    difference.restore(saved["fd"])
    state = saved["state"]
    result = solve(difference, state.x, [], Options(iterations=10, evaluations=2,
        jacobian_policy="secant", half_step_trial=True), penalties=penalties,
        continuation=state, refresh_initial_jacobian=True)
    assert result["status"] == "evaluation_limit"
    assert result["x"] == state.x.tolist()
    assert result["work"]["jacobian_requests"] == 1
    assert result["work"]["residual_evaluations"] >= 2


def test_actual_optical_prefix_has_identical_resumed_tail():
    pytest.importorskip("optiland")
    task = {"sample": "CookeTriplet", "family": "triplet", "pupil_rings": 3,
            "variables": "curvature_and_spacing",
            "perturbation": {"seed": 19, "bending": .02, "spacing": .02}}
    factory = lambda: environment(task, 100000)
    initial = factory()[0].x0
    check_replay(factory, initial, steps=16, split=5)


def test_nonmonotone_uphill_state_resumes_reference_incumbent_and_work():
    check_replay(analytic, [-1.2,1.], memory=.85, after_uphill=True)


def test_nonmonotone_actual_optical_uphill_prefix_resumes_exactly():
    pytest.importorskip('optiland')
    task={'sample':'CookeTriplet','family':'triplet','pupil_rings':3,
          'variables':'curvature_and_spacing',
          'perturbation':{'seed':0,'bending':0.,'spacing':0.}}
    factory=lambda:environment(task,100000)
    check_replay(factory,factory()[0].x0,steps=32,memory=.85,after_uphill=True)


def test_continuation_does_not_silently_reset_nonmonotone_memory():
    saved=check_replay(analytic,[-1.2,1.],memory=.85,after_uphill=True)
    evaluator,difference,penalties=analytic()
    difference.restore(saved['fd'])
    with pytest.raises(ValueError,match='same nonmonotone memory'):
        solve(difference,saved['state'].x,[],Options(nonmonotone_memory=0.),
              penalties=penalties,continuation=saved['state'])
    assert evaluator.work.residual_evaluations == 0
