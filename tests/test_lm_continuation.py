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


def check_replay(factory, initial, steps=20, split=5):
    evaluator, difference, penalties = factory()
    saved = {}
    def checkpoint(state, iteration):
        if iteration == split:
            saved.update(state=state, fd=difference.snapshot(),
                         calls=evaluator.work.residual_evaluations)
    options = Options(iterations=steps, evaluations=100000, damping=.001,
                      jacobian_policy="secant", half_step_trial=True)
    complete = solve(difference, initial, [], options, penalties=penalties, state_callback=checkpoint)
    resumed_evaluator, resumed_difference, resumed_penalties = factory()
    resumed_difference.restore(saved["fd"])
    tail = solve(resumed_difference, saved["state"].x, [],
        Options(iterations=steps-split, evaluations=100000, damping=.001,
                jacobian_policy="secant", half_step_trial=True),
        penalties=resumed_penalties, continuation=saved["state"])
    assert tail["x"] == complete["x"]
    assert tail["mf"] == complete["mf"]
    assert saved["calls"] + resumed_evaluator.work.residual_evaluations == evaluator.work.residual_evaluations
    for observed, expected in zip(tail["history"], complete["history"][split:]):
        for field in ("x", "mf", "accepted_mf", "accepted", "jacobian_fresh", "damping",
                      "predicted_reduction", "actual_reduction", "ratio"):
            assert observed.get(field) == expected.get(field)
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
