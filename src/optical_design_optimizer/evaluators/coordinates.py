"""Full-dimensional linear coordinates for residual-based experiments."""
from __future__ import annotations

import numpy as np

from ..problem import Array, Bounds, EvaluationWork, ResidualEvaluator


def sag_slope_factor(powers: Array, slope_weight: float = 1.0) -> Array:
    """Return R with ||R b||^2 equal to circular-area sag/slope energy.

    For f(rho) = sum(b[j] * rho**powers[j]), the energy is
    integral_0^1 (f**2 + slope_weight * f'**2) * 2*rho drho.
    Only the supplied powers participate. QR retains every coefficient;
    there is no singular-value cutoff or addition of lower-order terms.
    """
    powers = np.asarray(powers, dtype=float)
    if (powers.ndim != 1 or powers.size == 0
            or np.any(~np.isfinite(powers)) or np.any(powers < 1)
            or np.any(powers != np.floor(powers))
            or np.unique(powers).size != powers.size):
        raise ValueError("powers must be distinct positive integers")
    if not np.isfinite(slope_weight) or slope_weight < 0:
        raise ValueError("slope_weight must be finite and nonnegative")

    # max(p)+1 Gauss points integrate every polynomial product exactly in
    # real arithmetic, including the circular-area factor 2*rho.
    nodes, weights = np.polynomial.legendre.leggauss(int(np.max(powers)) + 1)
    rho = (nodes + 1.0) / 2.0
    root_weight = np.sqrt(weights * rho)
    sag = root_weight[:, None] * rho[:, None] ** powers
    slope = root_weight[:, None] * powers * rho[:, None] ** (powers - 1)
    samples = np.vstack([sag, np.sqrt(slope_weight) * slope])
    _, factor = np.linalg.qr(samples, mode="reduced")
    if np.any(np.diag(factor) == 0.0):
        raise np.linalg.LinAlgError("polynomial basis is numerically singular")
    # A deterministic positive diagonal removes arbitrary QR sign choices.
    factor *= np.where(np.diag(factor) < 0.0, -1.0, 1.0)[:, None]
    return factor


class LinearCoordinateResidual:
    """Evaluate the original residual at x = offset + scale * solve(factor, y).

    ``factor`` is a square, nonsingular dimensionless matrix. A sag/slope QR
    factor may occupy an existing coefficient block while other coordinates
    retain identity blocks. ``scale`` has the original variable units.
    The initial state is y=0; all physical variables and residual weights are
    preserved. Numerical derivatives should wrap this evaluator, so the
    external engine sees coordinated physical perturbations directly.

    Dense transforms of finite box bounds produce coupled inequalities. This
    residual/box interface cannot express them, so such combinations are
    rejected; diagonal factors transform boxes exactly. Constraints already
    encoded in the original residual remain there without modification.
    """

    def __init__(
        self,
        evaluator: ResidualEvaluator,
        offset: Array,
        scale: Array,
        factor: Array | None = None,
    ) -> None:
        self._evaluator = evaluator
        self._n_variables = evaluator.n_variables
        n = self._n_variables
        self.offset = np.array(offset, dtype=float, copy=True)
        self.scale = np.array(scale, dtype=float, copy=True)
        self.factor = np.eye(n) if factor is None else np.array(factor, dtype=float, copy=True)
        if self.offset.shape != (n,) or np.any(~np.isfinite(self.offset)):
            raise ValueError("offset must be a finite vector with shape (n,)")
        if (self.scale.shape != (n,) or np.any(~np.isfinite(self.scale))
                or np.any(self.scale <= 0)):
            raise ValueError("scale must be a finite positive vector with shape (n,)")
        if self.factor.shape != (n, n) or np.any(~np.isfinite(self.factor)):
            raise ValueError("factor must be a finite square matrix with shape (n, n)")
        sign, logdet = np.linalg.slogdet(self.factor)
        if sign == 0 or not np.isfinite(logdet):
            raise ValueError("factor must be nonsingular; dimension reduction is unsupported")

        native_bounds = evaluator.bounds
        native_bounds.validate(n)
        if np.any(np.isfinite(native_bounds.lower) | np.isfinite(native_bounds.upper)):
            diagonal = np.diag(self.factor)
            if np.any(self.factor != np.diag(diagonal)):
                raise ValueError("a coupled coordinate map cannot expose native boxes as independent bounds")
            first = diagonal * ((native_bounds.lower - self.offset) / self.scale)
            second = diagonal * ((native_bounds.upper - self.offset) / self.scale)
            self._bounds = Bounds(np.minimum(first, second), np.maximum(first, second))
        else:
            self._bounds = Bounds.unbounded(n)
        for array in (self.offset, self.scale, self.factor):
            array.setflags(write=False)

    @property
    def n_variables(self) -> int:
        return self._n_variables

    @property
    def bounds(self) -> Bounds:
        return self._bounds

    @property
    def work(self) -> EvaluationWork:
        return self._evaluator.work

    def to_native(self, coordinates: Array) -> Array:
        coordinates = self._vector(coordinates)
        return self.offset + self.scale * np.linalg.solve(self.factor, coordinates)

    def from_native(self, native: Array) -> Array:
        native = self._vector(native)
        return self.factor @ ((native - self.offset) / self.scale)

    def to_native_jacobian(self, coordinates: Array) -> Array:
        self._vector(coordinates)
        return self.scale[:, None] * np.linalg.solve(self.factor, np.eye(self.n_variables))

    def residual(self, coordinates: Array) -> Array:
        return self._evaluator.residual(self.to_native(coordinates))

    def _vector(self, value: Array) -> Array:
        value = np.asarray(value, dtype=float)
        if value.shape != (self.n_variables,) or np.any(~np.isfinite(value)):
            raise ValueError("coordinates must be a finite vector with shape (n,)")
        return value
