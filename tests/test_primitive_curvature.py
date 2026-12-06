"""Directional curvature, unchanged objectives and actual evaluation costs."""
from dataclasses import replace

import numpy as np
import pytest

from experiments.retracted_lm import Options, solve
from optical_design_optimizer.problem import Bounds, EvaluationFailure, EvaluationWork


class AnalyticProblem:
    def __init__(self, residual, jacobian, n):
        self.function = residual
        self.derivative = jacobian
        self.n_variables = n
        self.bounds = Bounds.unbounded(n)
        self.work = EvaluationWork()

    def residual(self, x):
        self.work = replace(self.work, residual_evaluations=self.work.residual_evaluations+1)
        return self.function(x)

    def jacobian(self, x):
        self.work = replace(self.work, jacobian_requests=self.work.jacobian_requests+1,
                            jacobian_evaluations=self.work.jacobian_evaluations+1)
        return self.derivative(x)


def curved_problem(units=(1., 1.)):
    units = np.asarray(units)
    def residual(x):
        u, v = units*x
        return np.array([u-1., v-u*u])
    def jacobian(x):
        u, _ = units*x
        return np.array([[1., 0.], [-2*u, 1.]])*units
    return AnalyticProblem(residual, jacobian, 2)


@pytest.mark.parametrize("units", [(1., 1.), (1e3, 1e-3)])
def test_curved_residual_uses_geodesic_step_in_physical_coordinates(units):
    problem = curved_problem(units)
    result = solve(problem, np.zeros(2), [],
                   Options(iterations=1, damping=0., primitive_curvature=True),
                   smooth_rows=[True, True])
    # The first linear step is (1,0). Along it r''=(0,-2), so the
    # correction is (0,1); the actual nonlinear residual vanishes at (1,1).
    np.testing.assert_allclose(np.array(result["x"])*units, [1., 1.], atol=1e-13)
    assert result["mf"] < 1e-13
    row = result["history"][0]
    assert row["primitive_curvature"]["selected"] == "corrected"
    assert row["ratio"] == pytest.approx(1.)
    assert result["work"]["residual_evaluations"] == 5
    assert result["work"]["jacobian_requests"] == 1
    assert row["primitive_curvature"]["calls"] == {"quarter": 1, "half": 1, "corrected": 1}


@pytest.mark.parametrize("units", [1e-8, 1., 1e8])
def test_offset_composite_qp_handles_new_active_branch_without_weighting_observations(units):
    from experiments.composite_step import HingePenalties
    def residual(x):
        u, v = x
        feature = v+u*u-.5
        return np.array([u-1., v, max(feature, 0.), units*feature])
    def jacobian(x):
        u, v = x
        active = v+u*u > .5
        return np.array([[1., 0.], [0., 1.],
                         [2*u if active else 0., 1. if active else 0.], [2*u*units, units]])
    problem = AnalyticProblem(residual, jacobian, 2)
    penalties = HingePenalties([{"residual_index": 2, "residual_sign": 1.,
                                "coefficient": 1./units, "threshold": 0.,
                                "feature_indices": [3]}], auxiliary_indices=[3])
    result = solve(problem, np.zeros(2), [],
                   Options(iterations=1, damping=0., primitive_curvature=True),
                   penalties=penalties, smooth_rows=[True, True, False, True])
    # Initial g=-1/2 has zero clipped derivative. q_g=2 shifts its primitive
    # offset to +1/2. The unchanged QP minimizes v^2+max(v+1/2,0)^2,
    # giving v=-1/4 on the now-active branch. Raw g is not another cost row.
    np.testing.assert_allclose(result["x"], [1., -.25], atol=1e-8)
    assert result["mf"] == pytest.approx(np.sqrt(1/8), abs=1e-8)
    assert result["history"][0]["ratio"] == pytest.approx(1., abs=1e-8)
    assert result["history"][0]["primitive_curvature"]["selected"] == "corrected"


def test_affine_residual_quadratic_objective_keeps_the_step_and_counts_two_probes():
    def problem():
        return AnalyticProblem(lambda x: np.array([x[0]-2., x[0]+2.]),
                               lambda x: np.ones((2, 1)), 1)
    baseline = solve(problem(), np.ones(1), [], Options(iterations=1, damping=0.))
    candidate = solve(problem(), np.ones(1), [],
                      Options(iterations=1, damping=0., primitive_curvature=True),
                      smooth_rows=[True, True])
    np.testing.assert_allclose(candidate["x"], baseline["x"], atol=1e-14)
    assert candidate["mf"] == pytest.approx(baseline["mf"])
    assert baseline["work"]["residual_evaluations"] == 2
    assert candidate["work"]["residual_evaluations"] == 4
    info = candidate["history"][0]["primitive_curvature"]
    assert info["status"] == "zero_curvature"
    assert info["calls"] == {"quarter": 1, "half": 1, "corrected": 0}
    assert info["selected"] == "full"


def test_secant_reuse_does_not_feed_first_derivative_error_into_new_curvature():
    result = solve(curved_problem(), np.zeros(2), [],
                   Options(iterations=2, damping=.1, jacobian_policy="secant",
                           primitive_curvature=True), smooth_rows=[True, True])
    assert len(result["history"]) == 2
    assert result["history"][0]["primitive_curvature"]["calls"]["corrected"] == 1
    assert result["history"][1]["primitive_curvature"]["status"] == "skipped_secant_jacobian"
    assert result["work"]["residual_evaluations"] == 6


@pytest.mark.parametrize("budget,chosen", [(3, "quarter"), (4, "half")])
def test_budget_keeps_a_measured_descending_probe_without_extra_evaluations(budget, chosen):
    result = solve(curved_problem(), np.zeros(2), [],
                   Options(iterations=10, evaluations=budget, damping=0., primitive_curvature=True),
                   smooth_rows=[True, True])
    assert result["status"] == "evaluation_limit"
    assert result["work"]["residual_evaluations"] == budget
    assert result["work"]["jacobian_requests"] == 1
    assert result["mf"] < 1.
    assert result["history"][0]["primitive_curvature"]["selected"] == chosen


def test_failed_probe_is_counted_and_does_not_turn_an_uphill_trial_into_acceptance():
    problem = curved_problem()
    original = problem.function
    def residual(x):
        if .2 < x[0] < .3:
            raise EvaluationFailure("invalid forward point")
        return original(x)
    problem.function = residual
    result = solve(problem, np.zeros(2), [],
                   Options(iterations=1, damping=0., primitive_curvature=True),
                   smooth_rows=[True, True])
    assert result["work"]["residual_evaluations"] == 3
    assert not result["history"][0]["accepted"]
    np.testing.assert_array_equal(result["x"], np.zeros(2))
    info = result["history"][0]["primitive_curvature"]
    assert info["status"] == "probe_failure"
    assert info["failures"][0]["name"] == "quarter"


def test_unsupported_equalities_fail_before_evaluation():
    problem = curved_problem()
    with pytest.raises(NotImplementedError, match="equality"):
        solve(problem, np.zeros(2), [1], Options(primitive_curvature=True),
              smooth_rows=[True, True])
    assert problem.work.residual_evaluations == 0


def test_composed_penalty_cannot_be_declared_a_smooth_primitive():
    from experiments.composite_step import HingePenalties
    problem = AnalyticProblem(lambda x: np.array([x[0]-1., max(x[0], 0.), x[0]]),
                              lambda x: np.array([[1.], [0.], [1.]]), 1)
    penalties = HingePenalties([{"residual_index": 1, "residual_sign": 1.,
                                "coefficient": 1., "threshold": 0., "feature_indices": [2]}])
    with pytest.raises(ValueError, match="primitive observations"):
        solve(problem, np.zeros(1), [], Options(primitive_curvature=True),
              penalties=penalties, smooth_rows=[True, True, True])
    assert problem.work.jacobian_requests == 0
