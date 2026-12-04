from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..problem import Array, Bounds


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

    @property
    def n_variables(self) -> int:
        return self._n_variables

    @property
    def bounds(self) -> Bounds:
        return self._bounds

    def residual(self, x: Array) -> Array:
        value = np.asarray(self._residual(np.asarray(x, dtype=float)), dtype=float)
        if value.ndim != 1:
            raise ValueError("residual must be a one-dimensional vector")
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("residual contains non-finite values")
        return value

    def jacobian(self, x: Array) -> Array:
        value = np.asarray(self._jacobian(np.asarray(x, dtype=float)), dtype=float)
        if value.ndim != 2 or value.shape[1] != self._n_variables:
            raise ValueError("jacobian must have shape (m, n)")
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("jacobian contains non-finite values")
        return value
