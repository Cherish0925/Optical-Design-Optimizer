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
