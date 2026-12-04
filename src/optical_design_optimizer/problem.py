from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Bounds:
    lower: Array
    upper: Array

    @classmethod
    def unbounded(cls, n: int) -> "Bounds":
        return cls(
            lower=np.full(n, -np.inf, dtype=float),
            upper=np.full(n, np.inf, dtype=float),
        )

    def validate(self, n: int) -> None:
        if self.lower.shape != (n,) or self.upper.shape != (n,):
            raise ValueError("bounds must have shape (n,)")
        if np.any(self.lower > self.upper):
            raise ValueError("lower bound exceeds upper bound")

    def project(self, x: Array) -> Array:
        return np.minimum(np.maximum(x, self.lower), self.upper)

    def feasible_step_fraction(self, x: Array, step: Array) -> float:
        alpha = 1.0
        positive = step > 0.0
        negative = step < 0.0

        if np.any(positive):
            room = (self.upper[positive] - x[positive]) / step[positive]
            finite = room[np.isfinite(room)]
            if finite.size:
                alpha = min(alpha, float(np.min(finite)))

        if np.any(negative):
            room = (self.lower[negative] - x[negative]) / step[negative]
            finite = room[np.isfinite(room)]
            if finite.size:
                alpha = min(alpha, float(np.min(finite)))

        return max(0.0, min(1.0, alpha))


class LeastSquaresEvaluator(Protocol):
    @property
    def n_variables(self) -> int: ...

    @property
    def bounds(self) -> Bounds: ...

    def residual(self, x: Array) -> Array: ...

    def jacobian(self, x: Array) -> Array: ...


@dataclass(frozen=True)
class Evaluation:
    x: Array
    residual: Array
    jacobian: Array
    merit: float


@dataclass(frozen=True)
class IterationRecord:
    iteration: int
    merit: float
    projected_gradient_inf: float
    step_scaled_norm: float
    damping: float
    ratio: float
    accepted: bool


@dataclass(frozen=True)
class SolveResult:
    x: Array
    merit: float
    residual: Array
    status: str
    iterations: int
    residual_evaluations: int
    jacobian_evaluations: int
    history: tuple[IterationRecord, ...]
