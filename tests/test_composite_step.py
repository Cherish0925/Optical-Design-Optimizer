import numpy as np
import pytest

pytest.importorskip("osqp")
from experiments.composite_step import HingePenalties


@pytest.mark.parametrize("target,expected", [([1., -1.], [1., -.5]), ([-1., -1.], [-1/3, -1/3])])
def test_grouped_violation_matches_the_closed_form_optimum(target, expected):
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": -1, "coefficient": 1.,
        "matrix": -np.eye(2), "offset": [0., 0.],
    }])
    r = np.r_[-np.array(target), 0.]
    J = np.array([[1., 0.], [0., 1.], [.5, .5]])
    p, _ = penalties.step(np.zeros(2), r, J, np.array([], dtype=int), np.ones(2), 0.)
    np.testing.assert_allclose(p, expected, atol=1e-8)


def test_hinge_step_preserves_the_linear_equality():
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": -1, "coefficient": 1.,
        "matrix": -np.eye(2), "offset": [0., 0.],
    }])
    r = np.array([-1., 1., 0., 0.])
    J = np.array([[1., 0.], [0., 1.], [.5, .5], [1., 1.]])
    p, _ = penalties.step(np.zeros(2), r, J, np.array([3]), np.ones(2), 0.)
    np.testing.assert_allclose(p, [2/3, -2/3], atol=1e-8)
    assert abs(p.sum()) < 1e-10


def test_observed_features_are_not_additional_objective_terms():
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": -1, "coefficient": 1.,
        "feature_indices": [3, 4], "threshold": 0.,
    }], auxiliary_indices=[3, 4, 5])
    r = np.array([-1., 1., 0., 0., 0., 100.])
    J = np.array([[1., 0.], [0., 1.], [.5, .5], [1., 0.], [0., 1.], [1., 1.]])
    p, _ = penalties.step(np.zeros(2), r, J, np.array([], dtype=int), np.ones(2), 0.)
    np.testing.assert_allclose(p, [1., -.5], atol=1e-8)


def test_curvature_factor_changes_hessian_without_changing_gradient():
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": -1, "coefficient": 1.,
        "matrix": -np.eye(2), "offset": [0., 0.],
    }])
    r = np.array([-1., 1., 0.])
    J = np.array([[1., 0.], [0., 1.], [.5, .5]])
    # The minimizer of .5*((p0-1)^2+(p1+1)^2) +
    # .5*([−p0]+ + [−p1]+)^2 + .5*3*p0^2 is (1/4, −1/2).
    # Nonunit scales also verify that the supplied factor is physical.
    p, _ = penalties.step(np.zeros(2), r, J, np.array([], dtype=int),
                          np.array([2., .2]), 0.,
                          curvature_factor=np.array([[np.sqrt(3.), 0.]]))
    np.testing.assert_allclose(p, [.25, -.5], atol=1e-8)


@pytest.mark.parametrize("empty", [None, "matrix", "features"])
def test_empty_geometry_preserves_the_native_least_squares_objective(empty):
    groups = []
    if empty is not None:
        group = {"residual_index": 1, "residual_sign": -1., "coefficient": 1.}
        group.update({"matrix": [], "offset": []} if empty == "matrix" else
                     {"feature_indices": [], "threshold": 0.})
        groups.append(group)
    penalties = HingePenalties(groups, auxiliary_indices=[2])
    r = np.array([-3., 2., 100.])
    J = np.array([[1., 0.], [0., 1.], [1., 1.]])
    scale = np.array([2., .5])
    p, _ = penalties.step(np.zeros(2), r, J, np.array([], dtype=int), scale, .4)
    # Both native rows remain in .5*||p+r||^2 + .2*||D*p||^2;
    # the observation must remain outside that objective.
    np.testing.assert_allclose(p, -r[:2]/(1.+.4*scale**2), atol=1e-8)


@pytest.mark.parametrize("target,expected", [
    ([2., 0.], [1., 0.]),
    ([1., 1.], [2/3, 2/3]),
    ([-1., -2.], [-1., -2.]),
])
def test_max_hinge_matches_closed_form_with_a_unique_winner_tie_or_inactive_bound(target, expected):
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": 1., "coefficient": 1.,
        "aggregation": "max", "matrix": np.eye(2), "offset": [0., 0.],
    }])
    r = np.r_[-np.asarray(target), 0.]
    J = np.array([[1., 0.], [0., 1.], [0., 0.]])
    p, _ = penalties.step(np.zeros(2), r, J, np.array([], dtype=int), np.ones(2), 0.)
    # min .5*||p-target||^2 + .5*max(0,p0,p1)^2.
    # At the symmetric positive optimum: 2*(p-1)+p=0.
    np.testing.assert_allclose(p, expected, atol=1e-8)


def test_observed_lower_max_hinge_preserves_threshold_sign_and_weight():
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": -1., "coefficient": 2.,
        "aggregation": "max", "feature_indices": [3, 4], "threshold": .5,
    }])
    x = np.array([.2, .2])
    r = np.r_[x+1., -.6, x]
    J = np.array([[1., 0.], [0., 1.], [0., 0.], [1., 0.], [0., 1.]])
    np.testing.assert_allclose(penalties.residual(x, r), [-.6])
    p, _ = penalties.step(x, r, J, np.array([], dtype=int), np.ones(2), 0.)
    # min .5*||q+1||^2 + 2*max(0,.5-q0,.5-q1)^2 has q=(0,0).
    np.testing.assert_allclose(x+p, [0., 0.], atol=1e-8)
    np.testing.assert_allclose(penalties.model(x, r, J, p)[2], -1., atol=1e-8)


@pytest.mark.parametrize("units", [1e-8, 1., 1e8])
@pytest.mark.parametrize("aggregation,expected", [("sum", 1/3), ("max", 0.)])
def test_observation_units_preserve_the_same_physical_minimizer(units, aggregation, expected):
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": -1., "coefficient": 2./units,
        "aggregation": aggregation, "feature_indices": [3, 4], "threshold": .5*units,
    }])
    x = np.array([.2, .2])
    r = np.r_[x+1., -1.2 if aggregation == "sum" else -.6, units*x]
    J = np.vstack([np.eye(2), np.zeros((1, 2)), units*np.eye(2)])
    step, _ = penalties.step(x, r, J, [], np.ones(2), 0.)
    # Symmetry reduces either objective to a one-dimensional quadratic:
    # (q+1)^2 + c*(.5-q)^2, with c=8 (sum) or c=2 (maximum).
    np.testing.assert_allclose(x+step, [expected, expected], atol=1e-8)


def test_sum_and_max_groups_retain_their_distinct_joint_objective():
    penalties = HingePenalties([
        {"residual_index": 2, "residual_sign": -1., "coefficient": 1.,
         "matrix": -np.eye(2), "offset": [.5, .5]},
        {"residual_index": 3, "residual_sign": 1., "coefficient": 1.,
         "aggregation": "max", "matrix": np.eye(2), "offset": [.5, .5]},
    ])
    r = np.array([0., 0., -1., .5])
    J = np.vstack([np.eye(2), np.zeros((2, 2))])
    p, _ = penalties.step(np.zeros(2), r, J, np.array([], dtype=int), np.ones(2), 0.)
    # Symmetry reduces the convex objective to
    # q^2 + .5*(1-2*q)^2 + .5*(q+.5)^2, whose minimizer is 3/14.
    np.testing.assert_allclose(p, [3/14, 3/14], atol=1e-8)
    np.testing.assert_allclose(penalties.model(np.zeros(2), r, J, p)[2:],
                               [-4/7, 5/7], atol=1e-8)


def test_max_hinge_step_preserves_the_linear_equality():
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": 1., "coefficient": 1.,
        "aggregation": "max", "matrix": np.eye(2), "offset": [0., 0.],
    }])
    r = np.array([-1., 1., 0., 0.])
    J = np.array([[1., 0.], [0., 1.], [0., 0.], [1., 1.]])
    p, _ = penalties.step(np.zeros(2), r, J, np.array([3]), np.array([2., .5]), 0.)
    np.testing.assert_allclose(p, [2/3, -2/3], atol=1e-8)
    assert abs(p.sum()) < 1e-10


@pytest.mark.parametrize("features,expected", [([3., 1.], [12., 0.]), ([1., 1.], [2., 2.])])
def test_max_curvature_weights_use_the_winner_or_barycentric_tie(features, expected):
    from experiments.retracted_lm import curvature_weights
    penalties = HingePenalties([{
        "residual_index": 2, "residual_sign": 1., "coefficient": 2.,
        "aggregation": "max", "feature_indices": [3, 4], "threshold": 0.,
    }])
    r = np.r_[0., 0., 2*max(features), features]
    weights = curvature_weights(np.zeros(2), r, np.array([True, True, True, False, False]),
                                np.array([], dtype=int), np.empty(0), penalties)
    # The feature objective is 2*max(f0,f1)^2. At a positive tie,
    # use the midpoint of its two extreme subgradients.
    np.testing.assert_allclose(weights, [0., 0., 0., *expected])


def test_empty_composite_model_retains_ordinary_stationarity():
    from experiments.retracted_lm import Options, solve
    from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceLeastSquares
    from optical_design_optimizer.problem import Bounds
    class Problem:
        n_variables = 1
        bounds = Bounds.unbounded(1)
        def residual(self, x):
            return np.array([x[0]-2., x[0]+2.])
    result = solve(FiniteDifferenceLeastSquares(Problem()), np.array([1.]), [],
                   Options(gradient_tolerance=1e-8), penalties=HingePenalties([]))
    assert result["status"] == "stationary"
    np.testing.assert_allclose(result["x"], [0.], atol=1e-8)
