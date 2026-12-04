from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..problem import Array, EvaluationWork, IterationRecord, LeastSquaresEvaluator, SolveResult


@dataclass(frozen=True)
class DLSOptions:
    max_iterations: int = 200
    max_residual_evaluations: int = 2000
    max_jacobian_requests: int = 1000
    initial_damping: float = 1.0e-3
    minimum_damping: float = 1.0e-15
    maximum_damping: float = 1.0e15
    acceptance_ratio: float = 1.0e-4
    gradient_tolerance: float = 1.0e-10
    step_tolerance: float = 1.0e-12
    merit_tolerance: float = 1.0e-14
    scale_floor: float = 1.0e-14


class DampedLeastSquares:
    """Scaled LM/DLS reference solver.

    The step solves

        min_p ||J p + r||^2 + lambda ||D p||^2,

    using an augmented least-squares system rather than explicitly forming
    J.T @ J. D is a Marquardt column scaling. Variables whose active bounds
    block the descent direction are held fixed while the remaining variables
    solve the reduced DLS system. Damping follows the agreement between
    predicted and actual reduction.
    """

    def __init__(self, options: DLSOptions | None = None) -> None:
        self.options = options or DLSOptions()

    def solve(self, evaluator: LeastSquaresEvaluator, x0: Array) -> SolveResult:
        o = self.options
        n = evaluator.n_variables
        bounds = evaluator.bounds
        bounds.validate(n)

        x = np.asarray(x0, dtype=float).copy()
        if x.shape != (n,):
            raise ValueError("x0 must have shape (n,)")
        x = bounds.project(x)

        work_start = evaluator.work
        time_start = perf_counter()

        r = evaluator.residual(x)
        J = evaluator.jacobian(x)
        self._validate_shapes(r, J, n)

        merit = 0.5 * float(r @ r)
        column_norms = np.linalg.norm(J, axis=0)
        scale = np.where(column_norms > o.scale_floor, column_norms, 1.0)

        damping = float(o.initial_damping)
        growth = 2.0
        history: list[IterationRecord] = []

        for iteration in range(o.max_iterations):
            if self._budget_exhausted(evaluator.work - work_start, o):
                return self._result(
                    evaluator,
                    work_start,
                    time_start,
                    x,
                    r,
                    merit,
                    self._budget_status(evaluator.work - work_start, o),
                    iteration,
                    history,
                )

            gradient = J.T @ r
            pg = self._projected_gradient(x, gradient, bounds.lower, bounds.upper)
            pg_inf = float(np.linalg.norm(pg / scale, ord=np.inf))

            if pg_inf <= o.gradient_tolerance:
                return self._result(
                    evaluator,
                    work_start,
                    time_start,
                    x,
                    r,
                    merit,
                    "projected_gradient",
                    iteration,
                    history,
                )

            accepted = False
            previous_merit = merit
            last_scaled_norm = 0.0
            last_ratio = float("-inf")

            while not self._budget_exhausted(evaluator.work - work_start, o):
                active = self._active_outward_mask(
                    x, gradient, bounds.lower, bounds.upper
                )
                free = ~active
                if not np.any(free):
                    return self._result(
                        evaluator,
                        work_start,
                        time_start,
                        x,
                        r,
                        merit,
                        "projected_gradient",
                        iteration,
                        history,
                    )

                step = np.zeros(n, dtype=float)
                step[free] = self._step(J[:, free], r, scale[free], damping)
                trial_x = bounds.project(x + step)
                step = trial_x - x

                scaled_norm = float(np.linalg.norm(scale * step))
                last_scaled_norm = scaled_norm

                if scaled_norm <= o.step_tolerance * (
                    1.0 + float(np.linalg.norm(scale * x))
                ):
                    return self._result(
                        evaluator,
                        work_start,
                        time_start,
                        x,
                        r,
                        merit,
                        "step",
                        iteration,
                        history,
                    )

                linear_residual = r + J @ step
                predicted = 0.5 * float(r @ r - linear_residual @ linear_residual)

                if not np.isfinite(predicted) or predicted <= 0.0:
                    damping = min(o.maximum_damping, damping * growth)
                    growth = min(growth * 2.0, 2.0**20)
                    if damping >= o.maximum_damping:
                        break
                    continue

                trial_r = evaluator.residual(trial_x)
                trial_merit = 0.5 * float(trial_r @ trial_r)
                actual = merit - trial_merit
                ratio = actual / predicted
                last_ratio = float(ratio)

                if actual > 0.0 and ratio > o.acceptance_ratio:
                    x = trial_x
                    r = trial_r
                    merit = trial_merit
                    J = evaluator.jacobian(x)
                    self._validate_shapes(r, J, n)

                    norms = np.linalg.norm(J, axis=0)
                    informative = norms > o.scale_floor
                    scale[informative] = np.maximum(
                        scale[informative], norms[informative]
                    )

                    damping *= max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
                    damping = max(o.minimum_damping, damping)
                    growth = 2.0
                    accepted = True
                    break

                damping = min(o.maximum_damping, damping * growth)
                growth = min(growth * 2.0, 2.0**20)
                if damping >= o.maximum_damping:
                    break

            history.append(
                IterationRecord(
                    iteration=iteration,
                    merit=merit,
                    projected_gradient_inf=pg_inf,
                    step_scaled_norm=last_scaled_norm,
                    damping=damping,
                    ratio=last_ratio,
                    accepted=accepted,
                )
            )

            if not accepted:
                work = evaluator.work - work_start
                status = (
                    self._budget_status(work, o)
                    if self._budget_exhausted(work, o)
                    else "damping_limit"
                )
                return self._result(
                    evaluator,
                    work_start,
                    time_start,
                    x,
                    r,
                    merit,
                    status,
                    iteration + 1,
                    history,
                )

            if previous_merit - merit <= o.merit_tolerance * max(
                1.0, previous_merit
            ):
                new_pg = self._projected_gradient(
                    x, J.T @ r, bounds.lower, bounds.upper
                )
                if (
                    float(np.linalg.norm(new_pg / scale, ord=np.inf))
                    <= o.gradient_tolerance
                ):
                    return self._result(
                        evaluator,
                        work_start,
                        time_start,
                        x,
                        r,
                        merit,
                        "merit",
                        iteration + 1,
                        history,
                    )

        return self._result(
            evaluator,
            work_start,
            time_start,
            x,
            r,
            merit,
            "iteration_limit",
            o.max_iterations,
            history,
        )

    @staticmethod
    def _step(J: Array, r: Array, scale: Array, damping: float) -> Array:
        n = J.shape[1]
        augmented = np.vstack((J, np.sqrt(damping) * np.diag(scale)))
        rhs = np.concatenate((-r, np.zeros(n, dtype=float)))
        step, *_ = np.linalg.lstsq(augmented, rhs, rcond=None)
        return np.asarray(step, dtype=float)

    @staticmethod
    def _active_outward_mask(
        x: Array, gradient: Array, lower: Array, upper: Array
    ) -> Array:
        tol = 32.0 * np.finfo(float).eps * (1.0 + np.abs(x))
        at_lower = x <= lower + tol
        at_upper = x >= upper - tol
        return (at_lower & (gradient > 0.0)) | (at_upper & (gradient < 0.0))

    @staticmethod
    def _projected_gradient(
        x: Array, gradient: Array, lower: Array, upper: Array
    ) -> Array:
        pg = gradient.copy()
        tol = 32.0 * np.finfo(float).eps * (1.0 + np.abs(x))
        at_lower = x <= lower + tol
        at_upper = x >= upper - tol
        pg[at_lower & (gradient > 0.0)] = 0.0
        pg[at_upper & (gradient < 0.0)] = 0.0
        return pg

    @staticmethod
    def _budget_exhausted(work: EvaluationWork, options: DLSOptions) -> bool:
        return (
            work.residual_evaluations >= options.max_residual_evaluations
            or work.jacobian_requests >= options.max_jacobian_requests
        )

    @staticmethod
    def _budget_status(work: EvaluationWork, options: DLSOptions) -> str:
        if work.residual_evaluations >= options.max_residual_evaluations:
            return "residual_budget"
        return "jacobian_budget"

    @staticmethod
    def _validate_shapes(r: Array, J: Array, n: int) -> None:
        if r.ndim != 1:
            raise ValueError("residual must be one-dimensional")
        if J.shape != (r.size, n):
            raise ValueError("jacobian must have shape (m, n)")

    @staticmethod
    def _result(
        evaluator: LeastSquaresEvaluator,
        work_start: EvaluationWork,
        time_start: float,
        x: Array,
        r: Array,
        merit: float,
        status: str,
        iterations: int,
        history: list[IterationRecord],
    ) -> SolveResult:
        work = evaluator.work - work_start
        return SolveResult(
            x=x.copy(),
            merit=float(merit),
            residual=r.copy(),
            status=status,
            iterations=int(iterations),
            residual_evaluations=work.residual_evaluations,
            jacobian_evaluations=work.jacobian_evaluations,
            jacobian_requests=work.jacobian_requests,
            residual_seconds=work.residual_seconds,
            jacobian_seconds=work.jacobian_seconds,
            elapsed_seconds=perf_counter() - time_start,
            history=tuple(history),
        )
