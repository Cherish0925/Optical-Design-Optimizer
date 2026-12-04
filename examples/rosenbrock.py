import numpy as np

from optical_design_optimizer import DampedLeastSquares
from optical_design_optimizer.evaluators import AnalyticLeastSquares


def residual(x: np.ndarray) -> np.ndarray:
    return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])


def jacobian(x: np.ndarray) -> np.ndarray:
    return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])


problem = AnalyticLeastSquares(residual, jacobian, n_variables=2)
result = DampedLeastSquares().solve(problem, np.array([-1.2, 1.0]))

print("status:", result.status)
print("x:", result.x)
print("merit:", result.merit)
print("residual evaluations:", result.residual_evaluations)
print("native Jacobian evaluations:", result.jacobian_evaluations)
print("Jacobian requests:", result.jacobian_requests)
