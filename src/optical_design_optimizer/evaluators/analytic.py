from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np

from ..problem import Array, Bounds, EvaluationWork


class AnalyticLeastSquares:
    def __init__(
        self,
        residual: Callable[[Array], Array],
        jacobian: Callable[[Array], Array],
        n_variables: int,
        bounds: Bounds | None = None,
    ) -> None:
        self._residual = residual
        self._jacobian = jacobian
        self._n_variables = int(n_variables)
        self._bounds = bounds or Bounds.unbounded(self._n_variables)
        self._bounds.validate(self._n_variables)
        self._work = EvaluationWork()

    @property
    def n_variables(self) -> int:
        return self._n_variables

    @property
    def bounds(self) -> Bounds:
        return self._bounds

    @property
    def work(self) -> EvaluationWork:
        return self._work

    def residual(self, x: Array) -> Array:
        started = perf_counter()
        value = np.asarray(self._residual(np.asarray(x, dtype=float)), dtype=float)
        elapsed = perf_counter() - started
        self._work = EvaluationWork(
            residual_evaluations=self._work.residual_evaluations + 1,
            jacobian_evaluations=self._work.jacobian_evaluations,
            jacobian_requests=self._work.jacobian_requests,
            residual_seconds=self._work.residual_seconds + elapsed,
            jacobian_seconds=self._work.jacobian_seconds,
        )
        if value.ndim != 1:
            raise ValueError("residual must be a one-dimensional vector")
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("residual contains non-finite values")
        return value

    def jacobian(self, x: Array) -> Array:
        started = perf_counter()
        value = np.asarray(self._jacobian(np.asarray(x, dtype=float)), dtype=float)
        elapsed = perf_counter() - started
        self._work = EvaluationWork(
            residual_evaluations=self._work.residual_evaluations,
            jacobian_evaluations=self._work.jacobian_evaluations + 1,
            jacobian_requests=self._work.jacobian_requests + 1,
            residual_seconds=self._work.residual_seconds,
            jacobian_seconds=self._work.jacobian_seconds + elapsed,
        )
        if value.ndim != 2 or value.shape[1] != self._n_variables:
            raise ValueError("jacobian must have shape (m, n)")
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("jacobian contains non-finite values")
        return value
