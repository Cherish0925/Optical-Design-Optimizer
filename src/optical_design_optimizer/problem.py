from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class EvaluationFailure(FloatingPointError):
    """The forward model is not evaluable at the requested trial point."""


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
        if np.any(~np.isfinite(self.lower) & (self.lower != -np.inf)):
            raise ValueError("lower bounds contain invalid values")
        if np.any(~np.isfinite(self.upper) & (self.upper != np.inf)):
            raise ValueError("upper bounds contain invalid values")
        if np.any(self.lower > self.upper):
            raise ValueError("lower bound exceeds upper bound")

    def project(self, x: Array) -> Array:
        return np.minimum(np.maximum(x, self.lower), self.upper)


@dataclass(frozen=True)
class EvaluationWork:
    """Primitive work performed by an evaluator.

    ``residual_evaluations`` counts every optical residual-vector evaluation,
    including calls used to form a finite-difference Jacobian.
    ``jacobian_evaluations`` counts native/direct Jacobian evaluations.
    ``jacobian_requests`` counts how often an optimizer requested a Jacobian.
    """

    residual_evaluations: int = 0
    jacobian_evaluations: int = 0
    jacobian_requests: int = 0
    residual_seconds: float = 0.0
    jacobian_seconds: float = 0.0

    def __sub__(self, other: "EvaluationWork") -> "EvaluationWork":
        return EvaluationWork(
            residual_evaluations=self.residual_evaluations
            - other.residual_evaluations,
            jacobian_evaluations=self.jacobian_evaluations
            - other.jacobian_evaluations,
            jacobian_requests=self.jacobian_requests - other.jacobian_requests,
            residual_seconds=self.residual_seconds - other.residual_seconds,
            jacobian_seconds=self.jacobian_seconds - other.jacobian_seconds,
        )


class ResidualEvaluator(Protocol):
    @property
    def n_variables(self) -> int: ...

    @property
    def bounds(self) -> Bounds: ...

    @property
    def work(self) -> EvaluationWork: ...

    def residual(self, x: Array) -> Array: ...


class LeastSquaresEvaluator(ResidualEvaluator, Protocol):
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
    jacobian_requests: int
    residual_seconds: float
    jacobian_seconds: float
    elapsed_seconds: float
    history: tuple[IterationRecord, ...]
