"""An equal-dimensional focal-length chart for a centered paraxial system.

Refraction and translation act on (height, refractive_index * angle). An
existing curvature or thickness is replaced by effective focal length as a
coordinate; focal length remains free. Independent configuration charts can
share other variables. The original optical evaluator owns the objective.
"""
from __future__ import annotations

import numpy as np

from optical_design_optimizer.problem import Bounds, EvaluationFailure


class ParaxialFocalMap:
    """Coordinate map using one independent curvature or thickness pivot.

    ``indices`` includes the incident medium followed by each surface's outgoing
    medium. The two slot maps associate native variable indices with zero-based
    surface indices. Unlisted native variables pass through unchanged and must
    not change first-order power (for example, conics and r^4-or-higher terms).
    The pivot must occur in exactly one slot map. With all other native
    variables fixed, the system's matrix C is affine in either kind of pivot.
    All lengths and curvatures must use consistent physical units.
    Optional fixed ``curvature_offsets`` are added after native slot writes;
    a fixed a2*r^2 sag term contributes the offset 2*a2.
    """

    def __init__(self, curvatures, thicknesses, indices, curvature_slots,
                 thickness_slots, pivot, *, curvature_offsets=None):
        self.curvatures = np.asarray(curvatures, dtype=float)
        self.thicknesses = np.asarray(thicknesses, dtype=float)
        self.indices = np.asarray(indices, dtype=float)
        self.curvature_slots = dict(curvature_slots)
        self.thickness_slots = dict(thickness_slots)
        self.pivot = int(pivot)
        count = len(self.curvatures)
        self.curvature_offsets = (None if curvature_offsets is None else
                                  np.asarray(curvature_offsets, dtype=float))
        if (self.curvatures.ndim != 1 or self.thicknesses.shape != (count,)
                or self.indices.shape != (count+1,) or not count
                or not np.all(np.isfinite(np.r_[self.curvatures, self.thicknesses, self.indices]))
                or np.any(self.indices <= 0)):
            raise ValueError('Finite surfaces and positive refractive indices are required')
        if self.curvature_offsets is not None and (
                self.curvature_offsets.shape != (count,) or
                not np.all(np.isfinite(self.curvature_offsets))):
            raise ValueError('Fixed curvature offsets must be finite, one per surface')
        if set(self.curvature_slots) & set(self.thickness_slots):
            raise ValueError('A native variable cannot independently set two surface properties')
        if self.pivot not in self.curvature_slots and self.pivot not in self.thickness_slots:
            raise ValueError('The focal coordinate must replace an existing curvature or thickness variable')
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
        if self.curvature_offsets is not None:
            curvature += self.curvature_offsets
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
            raise EvaluationFailure('The selected pivot cannot set focal length at this state')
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


class IndependentFocalMaps:
    """Replace one independent native pivot per configuration by its free F.

    Maps may share nonpivot variables. No map may depend on another map's
    pivot: otherwise its inverse would be a coupled nonlinear problem rather
    than the independent affine solves implemented here. Slot maps must list
    every variable affecting that configuration's paraxial system.
    """

    def __init__(self, maps):
        self.maps = tuple(maps)
        self.pivots = tuple(model.pivot for model in self.maps)
        if not self.maps or len(set(self.pivots)) != len(self.pivots):
            raise ValueError('Independent focal maps require distinct native pivots')
        for model in self.maps:
            dependencies = set(model.curvature_slots) | set(model.thickness_slots)
            if dependencies & (set(self.pivots) - {model.pivot}):
                raise ValueError('A focal map depends on another configuration pivot')

    def from_native(self, native):
        result = np.array(native, dtype=float, copy=True)
        for model in self.maps:
            result[model.pivot] = model.focal_length(native)
        return result

    def to_native(self, coordinates):
        result = np.array(coordinates, dtype=float, copy=True)
        for model in self.maps:
            result[model.pivot] = model.to_native(coordinates)[model.pivot]
        return result

    def to_native_jacobian(self, coordinates):
        jacobian = np.eye(len(coordinates))
        for model in self.maps:
            jacobian[model.pivot] = model.to_native_jacobian(coordinates)[model.pivot]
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
