"""An equal-dimensional focal-length chart for a centered paraxial system.

Refraction and translation act on (height, refractive_index * angle). An
existing curvature is replaced by effective focal length as a coordinate;
focal length remains free. The original optical evaluator owns the objective.
"""
from __future__ import annotations

import numpy as np

from optical_design_optimizer.problem import Bounds, EvaluationFailure


class ParaxialFocalMap:
    """Coordinate map for fixed indices and curvature-linear refracting powers.

    ``indices`` includes the incident medium followed by each surface's outgoing
    medium. The two slot maps associate native variable indices with zero-based
    surface indices. Unlisted native variables pass through unchanged and must
    not change first-order power (for example, conics and r^4-or-higher terms).
    All lengths and curvatures must use consistent physical units.
    """

    def __init__(self, curvatures, thicknesses, indices, curvature_slots,
                 thickness_slots, pivot):
        self.curvatures = np.asarray(curvatures, dtype=float)
        self.thicknesses = np.asarray(thicknesses, dtype=float)
        self.indices = np.asarray(indices, dtype=float)
        self.curvature_slots = dict(curvature_slots)
        self.thickness_slots = dict(thickness_slots)
        self.pivot = int(pivot)
        count = len(self.curvatures)
        if (self.curvatures.ndim != 1 or self.thicknesses.shape != (count,)
                or self.indices.shape != (count+1,) or not count
                or not np.all(np.isfinite(np.r_[self.curvatures, self.thicknesses, self.indices]))
                or np.any(self.indices <= 0)):
            raise ValueError('Finite surfaces and positive refractive indices are required')
        if self.pivot not in self.curvature_slots:
            raise ValueError('The focal coordinate must replace an existing curvature variable')
        if set(self.curvature_slots) & set(self.thickness_slots):
            raise ValueError('A native variable cannot independently set two surface properties')
        for slots in (self.curvature_slots, self.thickness_slots):
            if len(set(slots.values())) != len(slots):
                raise ValueError('A surface property has more than one independent variable')
            if any(i < 0 or not 0 <= s < count for i, s in slots.items()):
                raise ValueError('Invalid native variable or surface index')

    def matrix_and_derivatives(self, native):
        native = np.asarray(native, dtype=float)
        curvature, thickness = self.curvatures.copy(), self.thicknesses.copy()
        for index, surface in self.curvature_slots.items():
            curvature[surface] = native[index]
        for index, surface in self.thickness_slots.items():
            thickness[surface] = native[index]
        matrix = np.eye(2)
        derivatives = np.zeros((len(native), 2, 2))
        curvature_variables = {s: i for i, s in self.curvature_slots.items()}
        thickness_variables = {s: i for i, s in self.thickness_slots.items()}
        for surface, (c, t) in enumerate(zip(curvature, thickness)):
            delta_index = self.indices[surface+1] - self.indices[surface]
            refraction = np.array([[1., 0.], [-delta_index*c, 1.]])
            translation = np.array([[1., t/self.indices[surface+1]], [0., 1.]])
            refracted = refraction @ matrix
            derivatives = refraction @ derivatives
            if surface in curvature_variables:
                derivatives[curvature_variables[surface]] += np.array(
                    [[0., 0.], [-delta_index, 0.]]) @ matrix
            derivatives = translation @ derivatives
            if surface in thickness_variables:
                derivatives[thickness_variables[surface]] += np.array(
                    [[0., 1./self.indices[surface+1]], [0., 0.]]) @ refracted
            matrix = translation @ refracted
        return matrix, derivatives

    def focal_length(self, native):
        matrix, _ = self.matrix_and_derivatives(native)
        if matrix[1, 0] == 0:
            raise EvaluationFailure('The focal-length chart excludes an afocal system')
        return -self.indices[-1] / matrix[1, 0]

    def from_native(self, native):
        result = np.array(native, dtype=float, copy=True)
        result[self.pivot] = self.focal_length(native)
        return result

    def to_native(self, coordinates):
        result = np.array(coordinates, dtype=float, copy=True)
        focal = result[self.pivot]
        if not np.isfinite(focal) or focal == 0:
            raise EvaluationFailure('The focal-length coordinate must be finite and nonzero')
        result[self.pivot] = 0.
        matrix, derivatives = self.matrix_and_derivatives(result)
        slope = derivatives[self.pivot, 1, 0]
        if not np.isfinite(slope) or slope == 0:
            raise EvaluationFailure('The selected curvature cannot set focal length at this state')
        result[self.pivot] = (-self.indices[-1]/focal - matrix[1, 0])/slope
        if not np.all(np.isfinite(result)):
            raise EvaluationFailure('The focal-length chart produced a nonfinite native point')
        return result

    def to_native_jacobian(self, coordinates):
        native = self.to_native(coordinates)
        matrix, derivatives = self.matrix_and_derivatives(native)
        focal_gradient = self.indices[-1] * derivatives[:, 1, 0] / matrix[1, 0]**2
        pivot_derivative = focal_gradient[self.pivot]
        jacobian = np.eye(len(native))
        jacobian[self.pivot] = -focal_gradient / pivot_derivative
        jacobian[self.pivot, self.pivot] = 1. / pivot_derivative
        return jacobian


class FocalCoordinateResidual:
    def __init__(self, evaluator, coordinate_map):
        if (np.any(np.isfinite(evaluator.bounds.lower))
                or np.any(np.isfinite(evaluator.bounds.upper))):
            raise NotImplementedError('Native box bounds become nonlinear in this chart')
        self.evaluator = evaluator
        self.coordinate_map = coordinate_map
        self.bounds = Bounds(evaluator.bounds.lower.copy(), evaluator.bounds.upper.copy())

    @property
    def n_variables(self):
        return self.evaluator.n_variables

    @property
    def work(self):
        return self.evaluator.work

    def residual(self, coordinates):
        return self.evaluator.residual(self.coordinate_map.to_native(coordinates))
