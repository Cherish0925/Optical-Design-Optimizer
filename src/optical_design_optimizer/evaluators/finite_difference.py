from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..problem import Array, Bounds, EvaluationFailure, EvaluationWork, ResidualEvaluator


@dataclass(frozen=True)
class FiniteDifferenceOptions:
    """Perturbation sizes, measured in the caller's chosen coordinates.

    With ``step_scale=s``, ``minimum_step`` is in coordinates ``x / s``;
    otherwise it is an absolute step in ``x``. Bounds can shorten a requested
    step, and floating-point spacing can enlarge it to the nearest neighbour.
    ``forward-first`` uses one extra point per free column. The existing
    ``forward`` method retains its two-point, second-order one-sided stencil
    where room permits; ``central`` uses that stencil at a one-sided bound.
    Optional response-scaled intervals can override the geometric minimum
    after the first measured Jacobian; see ``FiniteDifferenceLeastSquares``.
    """

    method: str = "central"
    relative_step: float | None = None
    minimum_step: float = 1.0e-12
    response_scaled: bool = False
    domain_contraction: bool = False

    def validate(self) -> None:
        if self.method not in {"central", "forward", "forward-first"}:
            raise ValueError("method must be 'central', 'forward', or 'forward-first'")
        if self.relative_step is not None and self.relative_step <= 0.0:
            raise ValueError("relative_step must be positive")
        if self.minimum_step <= 0.0:
            raise ValueError("minimum_step must be positive")


class FiniteDifferenceLeastSquares:
    """Add a bounds-aware numerical Jacobian to a residual evaluator.

    The wrapped residual must already contain all intended weights. The wrapper
    caches the most recent residual, so a solver can request ``residual(x)`` and
    then ``jacobian(x)`` without paying for the centre point twice.

    ``step_scale[i]`` has the units of ``x[i]``. Supplying it requests steps
    ``s[i] * max(minimum_step, relative_step * max(1, abs(x[i] / s[i])))``.
    The returned Jacobian is always with respect to the original ``x``.

    Experimental ``response_scaled`` intervals use the current primary
    residual norm and column norms from the previous completed numerical
    Jacobian. ``primary_residual_count`` selects a leading block, excluding
    appended auxiliary observations; by default all rows are primary.
    The first Jacobian uses the ordinary geometric intervals. No additional
    residual evaluations are needed, and solver-side Jacobian updates cannot
    change the retained column norms.

    An explicit ``EvaluationFailure`` at a stencil point can use the other
    valid side. Optional domain contraction halves an unavailable interval
    until a valid side or the last distinct floating-point neighbour is reached.
    Failed calls are counted and recorded. Other exceptions retain
    their meaning; an unavailable derivative is never replaced by zero.
    """

    def __init__(
        self,
        evaluator: ResidualEvaluator,
        options: FiniteDifferenceOptions | None = None,
        step_scale: Array | None = None,
        *,
        primary_residual_count: int | None = None,
    ) -> None:
        self._evaluator = evaluator
        self._options = options or FiniteDifferenceOptions()
        self._options.validate()
        self._n_variables = evaluator.n_variables
        self._bounds = evaluator.bounds
        self._bounds.validate(self._n_variables)
        self._step_scale = None
        if step_scale is not None:
            scale = np.asarray(step_scale, dtype=float)
            if scale.shape != (self._n_variables,):
                raise ValueError("step_scale must have shape (n,)")
            if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
                raise ValueError("step_scale must be finite and positive")
            self._step_scale = scale.copy()
        if primary_residual_count is not None and (
            isinstance(primary_residual_count, bool)
            or not isinstance(primary_residual_count, (int, np.integer))
            or primary_residual_count <= 0
        ):
            raise ValueError("primary_residual_count must be a positive integer")
        self._primary_residual_count = primary_residual_count
        self._response_column_norms: Array | None = None
        self._last_requested_steps: Array | None = None
        self._last_domain_failures: list[dict] = []
        self._work = EvaluationWork()
        self._cached_x: Array | None = None
        self._cached_residual: Array | None = None

    @property
    def n_variables(self) -> int:
        return self._n_variables

    @property
    def bounds(self) -> Bounds:
        return self._bounds

    @property
    def work(self) -> EvaluationWork:
        return self._work

    @property
    def last_requested_steps(self) -> Array | None:
        """Last requested intervals, after domain contraction but before rounding."""
        return None if self._last_requested_steps is None else self._last_requested_steps.copy()

    @property
    def last_domain_failures(self) -> list[dict]:
        """Failed stencil coordinates from the latest Jacobian request."""
        return [dict(record) for record in self._last_domain_failures]

    def residual(self, x: Array) -> Array:
        value = self._call_residual(np.asarray(x, dtype=float))
        self._cached_x = np.asarray(x, dtype=float).copy()
        self._cached_residual = value.copy()
        return value

    def jacobian(self, x: Array, *, absolute_steps: Array | None = None) -> Array:
        """Differentiate with optional explicit absolute intervals in ``x``.

        Explicit intervals override the geometric and response rules, including
        ``minimum_step``. They must be finite and nonnegative; zero (including
        an underflowed request) uses the nearest representable bounded points.
        The stencil always divides by its actual point separations.
        """
        x = np.asarray(x, dtype=float)
        if x.shape != (self._n_variables,):
            raise ValueError("x must have shape (n,)")
        if absolute_steps is not None:
            absolute_steps = np.asarray(absolute_steps, dtype=float)
            if absolute_steps.shape != (self._n_variables,):
                raise ValueError("absolute_steps must have shape (n,)")
            if np.any(~np.isfinite(absolute_steps)) or np.any(absolute_steps < 0.0):
                raise ValueError("absolute_steps must be finite and nonnegative")

        self._work = EvaluationWork(
            residual_evaluations=self._work.residual_evaluations,
            jacobian_evaluations=self._work.jacobian_evaluations,
            jacobian_requests=self._work.jacobian_requests + 1,
            residual_seconds=self._work.residual_seconds,
            jacobian_seconds=self._work.jacobian_seconds,
        )

        if self._cached_x is not None and np.array_equal(x, self._cached_x):
            centre = self._cached_residual.copy()  # type: ignore[union-attr]
        else:
            centre = self._call_residual(x)
            self._cached_x = x.copy()
            self._cached_residual = centre.copy()

        if self._primary_residual_count is not None and self._primary_residual_count > centre.size:
            raise ValueError("primary_residual_count exceeds the residual size")
        primary = slice(None, self._primary_residual_count)
        jacobian = np.zeros((centre.size, self._n_variables), dtype=float)
        eps = np.finfo(float).eps
        default_relative = (
            eps ** (1.0 / 3.0)
            if self._options.method == "central"
            else np.sqrt(eps)
        )
        relative = self._options.relative_step or default_relative
        scale = np.ones(self._n_variables) if self._step_scale is None else self._step_scale
        natural = np.maximum(np.abs(x), scale)
        requested_steps = np.maximum(self._options.minimum_step * scale, relative * natural)
        if absolute_steps is not None:
            requested_steps = absolute_steps.copy()
        elif self._options.response_scaled and self._response_column_norms is not None:
            # hypot avoids squaring overflow/underflow under a uniform change
            # of residual units. Zero residuals or columns retain geometric h.
            residual_norm = float(np.hypot.reduce(centre[primary], initial=0.0))
            nonzero = self._response_column_norms > 0.0
            if residual_norm > 0.0:
                with np.errstate(over="ignore", under="ignore"):
                    response_length = residual_norm / self._response_column_norms[nonzero]
                    requested_steps[nonzero] = relative * np.minimum(natural[nonzero], response_length)
        self._last_requested_steps = requested_steps.copy()
        self._last_domain_failures = []

        for index in range(self._n_variables):
            if self._bounds.lower[index] == self._bounds.upper[index]:
                continue

            requested = float(requested_steps[index])
            forward_room = float(self._bounds.upper[index] - x[index])
            backward_room = float(x[index] - self._bounds.lower[index])
            samples = {}
            failures = []
            side_points = None

            def sample(point):
                value = float(point[index])
                if value not in samples:
                    try:
                        samples[value] = self._call_residual(point)
                    except EvaluationFailure as error:
                        samples[value] = None
                        failures.append(error)
                        self._last_domain_failures.append({
                            "column": index, "offset": value-float(x[index]),
                            "error": str(error)})
                return samples[value]

            while True:
                if self._options.method == "central":
                    symmetric = min(requested, forward_room, backward_room)
                    if forward_room > 0.0 and backward_room > 0.0:
                        plus = x.copy()
                        minus = x.copy()
                        plus[index] = self._point(x[index], symmetric, self._bounds.upper[index])
                        minus[index] = self._point(x[index], -symmetric, self._bounds.lower[index])
                        forward = float(plus[index] - x[index])
                        backward = float(x[index] - minus[index])
                        if forward > 0.0 and backward > 0.0:
                            r_plus = sample(plus)
                            r_minus = sample(minus)
                            # Rounded coordinates need not be equidistant, notably
                            # where the floating-point exponent changes.
                            if r_plus is not None and r_minus is not None:
                                weight = backward / (forward + backward)
                                jacobian[:, index] = (
                                    weight * ((r_plus - centre) / forward)
                                    + (1.0 - weight) * ((centre - r_minus) / backward)
                                )
                                break
                            side_points = (float(plus[index]), float(minus[index]))

                if side_points is None:
                    plus_value = self._point(x[index], requested, self._bounds.upper[index])
                    minus_value = self._point(x[index], -requested, self._bounds.lower[index])
                else:
                    plus_value, minus_value = side_points
                forward = float(plus_value - x[index])
                backward = float(x[index] - minus_value)
                direction = 1.0 if forward >= backward and forward > 0.0 else -1.0
                bound = self._bounds.upper[index] if direction > 0.0 else self._bounds.lower[index]
                first = x.copy()
                first[index] = plus_value if direction > 0.0 else minus_value
                first_step = float(direction * (first[index] - x[index]))
                if first_step <= 0.0:
                    break
                r_first = sample(first)
                if r_first is None:
                    direction = -direction
                    bound = self._bounds.upper[index] if direction > 0.0 else self._bounds.lower[index]
                    first[index] = plus_value if direction > 0.0 else minus_value
                    first_step = float(direction * (first[index] - x[index]))
                    r_first = sample(first) if first_step > 0.0 else None
                    if r_first is None:
                        # Contract the actual bounded span, not a possibly much
                        # larger nominal request. Cached failures are never rerun.
                        contracted = 0.5 * max(forward, backward)
                        neighbours = (
                            self._point(x[index], contracted, self._bounds.upper[index]),
                            self._point(x[index], -contracted, self._bounds.lower[index]),
                        )
                        has_new_point = any(value != x[index] and value not in samples
                                            for value in neighbours)
                        if not self._options.domain_contraction or not has_new_point:
                            raise EvaluationFailure(
                                f"No valid finite-difference side for column {index} at requested interval {requested}"
                            ) from failures[-1]
                        requested = contracted
                        self._last_requested_steps[index] = requested
                        side_points = None
                        continue
                slope = (r_first - centre) / first_step
                room = forward_room if direction > 0.0 else backward_room
                if self._options.method != "forward-first" and room >= 2.0 * first_step:
                    second = x.copy()
                    second[index] = self._point(x[index], direction * 2.0 * first_step, bound)
                    second_step = float(direction * (second[index] - x[index]))
                    if second_step > first_step:
                        r_second = sample(second)
                        if r_second is not None:
                            next_slope = (r_second - r_first) / (second_step - first_step)
                            slope = slope - (first_step / second_step) * (next_slope - slope)
                jacobian[:, index] = direction * slope
                break

        if not np.all(np.isfinite(jacobian)):
            raise FloatingPointError("finite-difference jacobian is non-finite")
        if self._options.response_scaled:
            # Save measured response before returning J: a solver may modify
            # its matrix in place (for example with a secant update).
            self._response_column_norms = np.hypot.reduce(jacobian[primary], axis=0, initial=0.0)
        return jacobian

    @staticmethod
    def _point(value: float, offset: float, bound: float) -> float:
        """Return a finite, representable neighbour towards ``bound`` if any."""
        if value == bound:
            return value
        target = float(value) + float(offset)
        target = min(target, bound) if bound > value else max(target, bound)
        if not np.isfinite(target):
            target = np.copysign(np.finfo(float).max, bound)
        if target == value:
            with np.errstate(over="ignore"):
                target = float(np.nextafter(value, bound))
        return target if np.isfinite(target) else value

    def _call_residual(self, x: Array) -> Array:
        started = perf_counter()
        try:
            value = np.asarray(self._evaluator.residual(x), dtype=float)
        finally:
            # An invalid optical trial still consumes a forward evaluation.
            elapsed = perf_counter() - started
            self._work = EvaluationWork(
                residual_evaluations=self._work.residual_evaluations + 1,
                jacobian_evaluations=self._work.jacobian_evaluations,
                jacobian_requests=self._work.jacobian_requests,
                residual_seconds=self._work.residual_seconds + elapsed,
                jacobian_seconds=self._work.jacobian_seconds,
            )
        if value.ndim != 1:
            raise ValueError("residual must be one-dimensional")
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("residual contains non-finite values")
        return value
