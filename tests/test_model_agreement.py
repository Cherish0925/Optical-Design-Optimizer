"""A stricter classical acceptance control changes only trial admission."""
import numpy as np
import pytest

from experiments.retracted_lm import Options, solve
from optical_design_optimizer.evaluators import AnalyticLeastSquares


@pytest.mark.parametrize("half", [False, True])
def test_positive_but_poorly_predicted_decrease_does_not_commit_a_new_point(half):
    def problem():
        if half:
            # The full trial increases cost; its half has a small real decrease.
            value = lambda x: np.array([-1+x[0]-5.02*x[0]**2+6.12*x[0]**3])
            derivative = lambda x: np.array([[1-10.04*x[0]+18.36*x[0]**2]])
        else:
            value = lambda x: np.array([-1+.01*np.tanh(100*x[0])])
            derivative = lambda x: np.array([[1/np.cosh(100*x[0])**2]])
        return AnalyticLeastSquares(value, derivative, 1)

    common = dict(iterations=1, damping=0., half_step_trial=half)
    baseline = solve(problem(), [0.], [], Options(**common))
    strict = solve(problem(), [0.], [], Options(**common, minimum_model_agreement=.1))
    row = baseline["history"][0]
    assert row["accepted"] and 1e-4 < row["ratio"] < .1
    assert baseline["mf"] < 1.
    assert strict["x"] == [0.]
    assert not strict["history"][0]["accepted"]
    assert strict["work"]["residual_evaluations"] == baseline["work"]["residual_evaluations"]
    assert strict["work"]["jacobian_requests"] == baseline["work"]["jacobian_requests"] == 1
    if half:
        assert row["half_step_trial"]["accepted"]
        assert not strict["history"][0]["half_step_trial"]["accepted"]


def test_exact_linear_prediction_retains_the_same_step_and_work():
    def problem():
        return AnalyticLeastSquares(lambda x: np.array([x[0]-1.]),
                                    lambda x: np.ones((1, 1)), 1)
    a = solve(problem(), [0.], [], Options(iterations=2, damping=0.))
    b = solve(problem(), [0.], [], Options(iterations=2, damping=0., minimum_model_agreement=.1))
    for field in ("x", "mf"):
        assert a[field] == b[field]
    for field in ("residual_evaluations", "jacobian_evaluations", "jacobian_requests"):
        assert a["work"][field] == b["work"][field]


def test_continuation_preserves_the_trial_admission_policy():
    problem = AnalyticLeastSquares(lambda x: np.array([x[0]-1.]),
                                  lambda x: np.ones((1, 1)), 1)
    saved = []
    solve(problem, [0.], [], Options(iterations=1, minimum_model_agreement=.1),
          state_callback=lambda state, iteration: saved.append(state.copy()))
    assert saved[0].minimum_model_agreement == .1
    with pytest.raises(ValueError, match="same minimum model agreement"):
        solve(problem, saved[0].x, [], Options(iterations=1), continuation=saved[0])
