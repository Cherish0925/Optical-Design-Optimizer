import numpy as np

from optical_design_optimizer import DLSOptions, DampedLeastSquares
from optical_design_optimizer.evaluators import (
    AnalyticLeastSquares,
    FiniteDifferenceLeastSquares,
)


def residual(x: np.ndarray) -> np.ndarray:
    return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])


def unused_jacobian(x: np.ndarray) -> np.ndarray:
    raise RuntimeError("the finite-difference wrapper should not call this")


residual_source = AnalyticLeastSquares(residual, unused_jacobian, n_variables=2)
problem = FiniteDifferenceLeastSquares(residual_source)
result = DampedLeastSquares(
    DLSOptions(max_residual_evaluations=5000)
).solve(problem, np.array([-1.2, 1.0]))

print("status:", result.status)
print("x:", result.x)
print("merit:", result.merit)
print("residual evaluations:", result.residual_evaluations)
print("native Jacobian evaluations:", result.jacobian_evaluations)
print("Jacobian requests:", result.jacobian_requests)
