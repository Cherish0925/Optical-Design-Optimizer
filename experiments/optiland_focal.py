"""A full-dimensional focal chart inferred from a centered public prescription.

The chart is tangent to the original physical coordinates at the task start.
It changes finite motion without changing the initial damping or FD metric.
The native evaluator retains every ray, target and soft constraint.
"""
import numpy as np

from focal_coordinates import ParaxialFocalMap


class TangentFocalGeometry:
    def __init__(self, evaluator):
        lens = evaluator.lens
        if getattr(evaluator, 'reflective_surfaces', []):
            raise ValueError('The focal coordinate chart currently models refractive surfaces; use physical coordinates for reflected paths')
        scalar = evaluator._scalar
        focal_definition = getattr(evaluator, 'focal_definition', 'engine')
        if focal_definition not in {'engine', 'vertex_curvature'}:
            raise ValueError('Unknown focal definition for the coordinate chart')
        wave = lens.wavelengths.primary_wavelength.value
        curvatures, thicknesses = [], []
        offsets = [] if focal_definition == 'vertex_curvature' else None
        indices = [scalar(lens.surfaces[1].material_pre.n(wave))]
        for i in range(1,len(lens.surfaces)-1):
            radius = scalar(lens.surfaces.radii[i])
            curvatures.append(0. if np.isinf(radius) else 1/radius)
            thicknesses.append(scalar(lens.surfaces.get_thickness(i)))
            indices.append(scalar(lens.surfaces[i].material_post.n(wave)))
            if offsets is not None:
                geometry = lens.surfaces[i].geometry
                # OddAsphere derives from EvenAsphere but has different powers.
                # Only the explicitly supported even representation has a2
                # at index zero.
                coefficients = (geometry.coefficients if type(geometry).__name__ == 'EvenAsphere' else [])
                offsets.append(2*scalar(coefficients[0]) if coefficients else 0.)
        curvature_slots = {i:v['surface']-1 for i,v in enumerate(evaluator.variables)
                           if v['kind']=='curvature'}
        thickness_slots = {i:v['surface']-1 for i,v in enumerate(evaluator.variables)
                           if v['kind']=='thickness'}
        eligible = sorted(set(curvature_slots)|set(thickness_slots))
        model = ParaxialFocalMap(curvatures,thicknesses,indices,curvature_slots,
                                thickness_slots,eligible[0],curvature_offsets=offsets)
        self.origin = evaluator.x0.copy()
        matrix, derivative = model.matrix_and_derivatives(self.origin)
        gradient = indices[-1]*derivative[:,1,0]/matrix[1,0]**2
        sensitivity = np.abs(gradient)*evaluator.step_scale
        self.pivot = int(np.argmax(sensitivity))
        model.pivot = self.pivot
        self.model = model
        self.chart_origin = model.from_native(self.origin)
        inverse = model.to_native_jacobian(self.chart_origin)
        self.forward = np.linalg.solve(inverse,np.eye(evaluator.n_variables))
        # The base model was read at the prescription's nominal state; variable
        # slots replace its values at the perturbed start before this check.
        evaluator._apply(evaluator.be.array(self.origin))
        actual = scalar(evaluator._focal_length() if focal_definition == 'vertex_curvature'
                        else lens.paraxial.f2())
        predicted = model.focal_length(self.origin)
        if not np.isclose(actual,predicted,rtol=1e-10,atol=1e-12):
            raise ValueError('The analytic focal chart differs from the selected focal definition')
        self.description = {'pivot':self.pivot,'pivot_variable':evaluator.variables[self.pivot],
                            'pivot_rule':'largest initial |df/dx| times physical variable scale',
                            'focal_initial':actual,'focal_model_initial':predicted,
                            'initial_scaled_focal_gradient':(gradient*evaluator.step_scale).tolist(),
                            'initial_tangent_error':float(np.max(np.abs(inverse@self.forward-np.eye(len(self.origin)))))}
        if offsets is not None:
            self.description.update(focal_definition=focal_definition,curvature_offsets=offsets)

    def to_native(self, q):
        return self.model.to_native(self.chart_origin+self.forward@(np.asarray(q)-self.origin))

    def from_native(self, x):
        return self.origin+np.linalg.solve(self.forward,self.model.from_native(x)-self.chart_origin)

    def to_native_jacobian(self, q):
        return self.model.to_native_jacobian(self.chart_origin+self.forward@(np.asarray(q)-self.origin))@self.forward


class FocalResidual:
    def __init__(self, evaluator, geometry):
        self.evaluator,self.geometry=evaluator,geometry
        self.bounds=evaluator.bounds
        self.n_variables=evaluator.n_variables

    @property
    def work(self):
        return self.evaluator.work

    def residual(self,q):
        return self.evaluator.residual(self.geometry.to_native(q))
