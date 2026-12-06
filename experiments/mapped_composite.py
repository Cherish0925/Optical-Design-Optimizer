"""Keep native affine hinges when the solver uses nonlinear coordinates."""
import numpy as np

if __package__:
    from .composite_step import HingePenalties
else:
    from composite_step import HingePenalties


class MappedHingePenalties(HingePenalties):
    """Compose original primitives A*x+b with x=phi(q), then linearize phi.

    The original native residual is A*phi(q)+b followed by its sum/max positive
    parts. The local primitive model is A*phi(q)+b + A*phi'(q)*p. A thickness
    replaced by focal length therefore remains a nonlinear physical bound;
    its native affine matrix is never applied directly to focal coordinates.
    Observation-based groups already use the solver-coordinate residual/J.
    """

    def __init__(self, groups, coordinate_map, auxiliary_indices=(), *,
                 inactive_least_squares=False, whiten_active=False):
        super().__init__(groups, auxiliary_indices,
                         inactive_least_squares=inactive_least_squares,
                         whiten_active=whiten_active)
        self.coordinate_map = coordinate_map
        self._coordinates = None
        self._native = None
        self._derivative = None

    def _geometry(self, coordinates):
        if self._coordinates is None or not np.array_equal(coordinates, self._coordinates):
            self._native = self.coordinate_map.to_native(coordinates)
            self._derivative = self.coordinate_map.to_native_jacobian(coordinates)
            self._coordinates = np.array(coordinates, copy=True)
        return self._native, self._derivative

    def violations(self, group, x, r):
        if 'matrix' in group:
            native, _ = self._geometry(x)
            return group['matrix'] @ native + group['offset']
        return super().violations(group, x, r)

    def linearized_violations(self, group, x, r, J):
        if 'matrix' in group:
            native, derivative = self._geometry(x)
            return group['matrix'] @ derivative, group['matrix'] @ native + group['offset']
        return super().linearized_violations(group, x, r, J)
