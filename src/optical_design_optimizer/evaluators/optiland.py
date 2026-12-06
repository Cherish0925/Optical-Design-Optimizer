"""Open optical residuals using Optiland's existing lens prescriptions.

This optional adapter defines an explicit optical problem, not Zemax merit
equivalence. All methods receive the same rays, glass, focal target and bounds.
"""
from __future__ import annotations

from dataclasses import replace
from importlib.metadata import version
from time import perf_counter

import numpy as np

from ..problem import Bounds, EvaluationFailure, EvaluationWork


class OptilandResidualEvaluator:
    """Polychromatic spot residuals with focal and thickness soft constraints.

    Coordinates are curvature, axial spacings and explicitly declared surface
    parameters. Signed spacing is selected explicitly for reflected paths.
    Refractive indices, apertures, fields and wavelengths remain fixed. The
    centroid for a field includes all wavelengths, retaining lateral colour.
    No failed ray is silently discarded. One instance belongs to one process;
    Optiland's backend selection is process-global.
    """

    def __init__(self, task: dict):
        import optiland.backend as be
        from optiland import samples

        self.be = be
        self.task = dict(task)
        self.backend = task.get("backend", "numpy")
        be.set_backend(self.backend)
        if self.backend == "torch":
            be.set_device(task.get("device", "cpu"))
            be.set_precision("float64")
            be.grad_mode.disable()
        name = task["sample"]
        if name not in samples.__all__:
            raise ValueError(f"Unknown public Optiland sample {name!r}")
        self.lens = getattr(samples, name)()
        self.axial_path = task.get('axial_path', 'forward')
        if self.axial_path not in {'forward', 'signed'}:
            raise ValueError('axial_path must be forward or signed')
        self.reflective_surfaces = [i for i, surface in enumerate(self.lens.surfaces)
                                    if surface.interaction_model.is_reflective]
        if self.reflective_surfaces and self.axial_path != 'signed':
            raise ValueError('Reflected-path spacings require axial_path="signed"')
        # This declares a different public design problem when a spherical
        # surface receives new aspheric degrees of freedom. Existing tasks
        # retain their original surface types and variable sets.
        shape_parameters = self._prepare_shape_parameters(task.get("surface_parameters", []))
        self.engine_version = version("optiland")
        self._work = EvaluationWork()
        self.failures = 0
        self.last_x = self.last_residual = None
        self.focal_definition = task.get('focal_definition', 'engine')
        if self.focal_definition not in {'engine', 'vertex_curvature'}:
            raise ValueError('focal_definition must be engine or vertex_curvature')
        primary_wave = self.lens.wavelengths.primary_wavelength.value
        self._paraxial_indices = [self._scalar(self.lens.surfaces[1].material_pre.n(primary_wave))]
        self._paraxial_indices += [self._scalar(s.material_post.n(primary_wave))
                                  for s in list(self.lens.surfaces)[1:]]
        self._focal_reference = self._scalar(self._focal_length())
        self.length = abs(self._focal_reference)
        if not np.isfinite(self.length) or self.length == 0:
            raise ValueError("The current problem requires finite nonzero focal length")
        if self.lens.pickups.pickups or self.lens.solves.solves:
            raise ValueError("Dependent variables require an explicit dependency map")
        self.object_distance = self._scalar(self.lens.surfaces.get_thickness(0))
        self.nominal_magnification = (self._scalar(self.lens.paraxial.magnification())
                                      if np.isfinite(self.object_distance) else None)
        self.magnification_target = None
        self.magnification_scale = self.magnification_weight = None
        image_scale = task.get("image_scale")
        if image_scale is not None:
            if image_scale.get("type") != "transverse_magnification":
                raise ValueError("image_scale.type must be transverse_magnification")
            if self.nominal_magnification is None:
                raise ValueError("Transverse magnification requires a finite object conjugate")
            target = image_scale.get("target", "nominal")
            self.magnification_target = (self.nominal_magnification if target == "nominal"
                                         else float(target))
            self.magnification_scale = float(image_scale.get("scale", abs(self.magnification_target)))
            self.magnification_weight = float(image_scale.get("weight", 1.))
            if (not np.isfinite(self.magnification_target)
                or not np.isfinite(self.magnification_scale) or self.magnification_scale <= 0
                or not np.isfinite(self.magnification_weight) or self.magnification_weight <= 0):
                raise ValueError("Magnification target must be finite, with positive finite scale and weight")
        self.n_target_residuals = 1+int(self.magnification_target is not None)

        self.variables = []
        nominal, scales, power = [], [], []
        primary_wave = self.lens.wavelengths.primary_wavelength.value
        requested = task.get("variables", "curvature_and_spacing")
        if requested not in {"curvature", "curvature_and_spacing"}:
            raise ValueError("variables must be curvature or curvature_and_spacing")
        curvature_surfaces = task.get('curvature_surfaces')
        spacing_surfaces = task.get('spacing_surfaces')
        for selected in (curvature_surfaces, spacing_surfaces):
            if selected is not None and (len(set(selected)) != len(selected) or
                    any(not isinstance(i, int) or not 0 < i < len(self.lens.surfaces)-1
                        for i in selected)):
                raise ValueError('Variable surfaces must be distinct internal surface indices')
        for i in range(1, len(self.lens.surfaces)-1):
            surface = self.lens.surfaces[i]
            cs = surface.geometry.cs.to_dict()
            if any(self._scalar(cs[k]) != 0 for k in ("x", "y", "rx", "ry", "rz")):
                raise ValueError("This first adapter requires centered axial geometry")
            radius = self._scalar(self.lens.surfaces.radii[i])
            if (np.isfinite(radius) and radius != 0 and
                    (curvature_surfaces is None or i in curvature_surfaces)):
                self.variables.append({"kind": "curvature", "surface": i})
                nominal.append(1/radius)
                scales.append(max(abs(1/radius), 1/self.length))
                power.append(2*self._scalar(surface.material_pre.n(primary_wave))
                             if surface.interaction_model.is_reflective else
                             self._scalar(surface.material_post.n(primary_wave))-
                             self._scalar(surface.material_pre.n(primary_wave)))
            thickness = self._scalar(self.lens.surfaces.get_thickness(i))
            nonzero_spacing = thickness != 0 if self.axial_path == 'signed' else thickness > 0
            if (requested == "curvature_and_spacing" and nonzero_spacing and np.isfinite(thickness)
                    and (spacing_surfaces is None or i in spacing_surfaces)):
                self.variables.append({"kind": "thickness", "surface": i})
                nominal.append(thickness)
                scales.append(max(abs(thickness), self.length*.01))
                power.append(0.)
        for parameter, value, scale in shape_parameters:
            self.variables.append(parameter)
            nominal.append(value)
            scales.append(scale)
            power.append(0.)
        self.nominal = np.array(nominal)
        self.step_scale = np.array(scales)
        self._power = np.array(power)
        self.bounds = Bounds.unbounded(len(nominal))
        self._thickness_indices = np.array([i for i,v in enumerate(self.variables)
                                           if v["kind"] == "thickness"],dtype=int)
        self.thickness_lower = self.nominal[self._thickness_indices]*task.get("spacing_lower_fraction", .2)
        self.thickness_upper = self.nominal[self._thickness_indices]*task.get("spacing_upper_fraction", 3.)
        if self.axial_path == 'signed':
            self.thickness_lower, self.thickness_upper = (
                np.minimum(self.thickness_lower, self.thickness_upper),
                np.maximum(self.thickness_lower, self.thickness_upper))
        self.focal_weight = float(task.get("focal_weight", 1.))
        self.spacing_weight = float(task.get("spacing_weight", 1.))

        # Fixed ring sampling with a central ray and equal ray weights. The
        # same pupil points are reused at every candidate point.
        rings = int(task.get("pupil_rings", 3))
        if rings < 1:
            raise ValueError("pupil_rings must be positive")
        self.pupil_inner_radius = float(task.get('pupil_inner_radius', 0.))
        if not 0 <= self.pupil_inner_radius < 1:
            raise ValueError('pupil_inner_radius must lie in [0, 1)')
        pupil = [(0.,0.)] if self.pupil_inner_radius == 0 else []
        for ring in range(1,rings+1):
            area = (ring-.5)/rings
            radius = (np.sqrt(area) if self.pupil_inner_radius == 0 else
                      np.sqrt(self.pupil_inner_radius**2 + (1-self.pupil_inner_radius**2)*area))
            count = 6*rings
            for angle in np.arange(count)*2*np.pi/count:
                pupil.append((radius*np.cos(angle),radius*np.sin(angle)))
        self._pupil = np.array(pupil)
        self._fields = np.array(self.lens.fields.get_field_coords(),dtype=float)
        self._waves = self.lens.wavelengths.get_wavelengths()
        self._field_weights = np.array(self.lens.fields.weights,dtype=float)
        self._wave_weights = np.array(self.lens.wavelengths.weights,dtype=float)
        self._field_weights /= self._field_weights.sum()
        self._wave_weights /= self._wave_weights.sum()
        self._rays_per_field = len(pupil)
        self._hx = be.array(np.repeat(self._fields[:,0],len(pupil)))
        self._hy = be.array(np.repeat(self._fields[:,1],len(pupil)))
        self._px = be.array(np.tile(self._pupil[:,0],len(self._fields)))
        self._py = be.array(np.tile(self._pupil[:,1],len(self._fields)))
        self._image_weights = be.array(np.sqrt(self._wave_weights[:,None,None]*
                                                self._field_weights[None,:,None]/len(pupil)))
        self.x0 = self._perturbed_start(task.get("perturbation", {}))
        self.n_image_residuals = 2*len(self._waves)*len(self._fields)*len(pupil)

    def _scalar(self, value):
        return float(np.asarray(self.be.to_numpy(value)).reshape(-1)[0])

    def _focal_length(self):
        if self.focal_definition == 'engine':
            return self.lens.paraxial.f2()
        # Propagate the first ABCD column for state (height, n*angle).
        # An even sag a2*r**2 contributes 2*a2 to vertex curvature.
        height, reduced_angle = 1., 0.
        surfaces = list(self.lens.surfaces)
        for i, surface in enumerate(surfaces[1:], start=1):
            geometry = surface.geometry
            curvature = 1./geometry.radius
            if type(geometry).__name__ == 'EvenAsphere' and geometry.coefficients:
                curvature = curvature + 2.*geometry.coefficients[0]
            before, after = self._paraxial_indices[i-1:i+1]
            if surface.interaction_model.is_reflective:
                reduced_angle = -reduced_angle - 2*before*curvature*height
            else:
                reduced_angle = reduced_angle - (after-before)*curvature*height
            # The image surface can itself be a material interface. Include
            # its refraction, but there is no propagation beyond that plane.
            if i < len(surfaces)-1:
                height = height + self.lens.surfaces.get_thickness(i)/after*reduced_angle
        return -self._paraxial_indices[-1]/reduced_angle

    def _prepare_shape_parameters(self, definitions):
        """Add only explicitly selected conics and even sag coefficients.

        Optiland's coefficient index j multiplies r**(2*j+2). The r**2
        coefficient remains fixed, so the declared new polynomial variables
        do not silently change the paraxial curvature definition.
        """
        from optiland.geometries.even_asphere import EvenAsphere

        parameters, seen = [], set()
        for definition in definitions:
            number = int(definition["surface"])
            if number in seen or not 0 < number < len(self.lens.surfaces)-1:
                raise ValueError("Shape variables require distinct internal surfaces")
            seen.add(number)
            surface = self.lens.surfaces[number]
            geometry = surface.geometry
            if type(geometry).__name__ not in {"StandardGeometry", "EvenAsphere"}:
                raise ValueError("Shape parameters currently support standard and even-aspheric surfaces")
            if definition.get("conic", False):
                parameters.append(({"kind": "conic", "surface": number},
                                   self._scalar(geometry.k), 1.))
            powers = definition.get("asphere_powers", [])
            if len(set(powers)) != len(powers) or any(
                    not isinstance(p, int) or p < 4 or p % 2 for p in powers):
                raise ValueError("Asphere powers must be distinct even integers of at least four")
            if not powers:
                continue
            radius = float(definition["reference_radius"])
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Asphere coordinates need a positive fixed reference radius")
            coefficients = list(getattr(geometry, "coefficients", []))
            coefficients += [0.] * max(0, max(powers)//2-len(coefficients))
            if isinstance(geometry, EvenAsphere):
                geometry.coefficients = coefficients
            else:
                surface.geometry = EvenAsphere(geometry.cs, geometry.radius, geometry.k,
                                               coefficients=coefficients)
            for exponent in powers:
                index = exponent//2-1
                parameters.append(({"kind": "even_asphere", "surface": number,
                                    "power": exponent, "coefficient_index": index,
                                    "reference_radius": radius},
                                   self._scalar(coefficients[index]), radius**(1-exponent)))
        return parameters

    @property
    def n_variables(self):
        return len(self.variables)

    @property
    def work(self):
        return self._work

    def _perturbed_start(self, perturbation):
        """Power-balanced bending and track-preserving spacing changes."""
        rng = np.random.default_rng(int(perturbation.get("seed", 0)))
        x = self.nominal.copy()
        bend = float(perturbation.get("bending", 0.))
        if bend:
            indices = np.array([i for i,v in enumerate(self.variables) if v["kind"] == "curvature"])
            direction = rng.normal(size=len(indices))*self.step_scale[indices]
            a = self._power[indices]
            if np.dot(a,a):
                direction -= a*np.dot(a,direction)/np.dot(a,a)
            direction /= max(1., np.linalg.norm(direction/self.step_scale[indices]))
            x[indices] += bend*direction
        spacing = float(perturbation.get("spacing", 0.))
        if spacing and len(self._thickness_indices)>1:
            indices = self._thickness_indices
            direction = rng.normal(size=len(indices))*self.nominal[indices]
            if self.axial_path == 'signed':
                # Preserve total path length to first order, including return legs.
                signs = np.sign(self.nominal[indices])
                direction -= self.nominal[indices]*(signs@direction)/np.abs(self.nominal[indices]).sum()
            else:
                direction -= self.nominal[indices]*direction.sum()/self.nominal[indices].sum()
            direction /= max(1., np.linalg.norm(direction/self.step_scale[indices]))
            x[indices] += spacing*direction
        return x

    def _apply(self, x):
        for value,variable in zip(x,self.variables):
            if variable["kind"] == "curvature":
                radius = self.be.inf if value == 0 else 1/value
                self.lens.updater.set_radius(radius,variable["surface"])
            elif variable["kind"] == "thickness":
                self.lens.updater.set_thickness(value,variable["surface"])
            elif variable["kind"] == "conic":
                self.lens.updater.set_conic(value,variable["surface"])
            elif variable["kind"] == "even_asphere":
                self.lens.updater.set_asphere_coeff(value,variable["surface"],
                                                  variable["coefficient_index"])
        self.lens.updater.update()

    def _backend_residual(self, x):
        be = self.be
        self._apply(x)
        xs,ys = [],[]
        for wave in self._waves:
            rays = self.lens.trace_generic(self._hx,self._hy,self._px,self._py,wave)
            if not bool(be.all(be.isfinite(rays.x))) or not bool(be.all(be.isfinite(rays.y))):
                raise EvaluationFailure("Optiland returned an invalid ray intersection")
            if not bool(be.all(rays.i > 0)):
                raise EvaluationFailure("A sampled ray was lost; the residual set is unchanged")
            xs.append(be.reshape(rays.x,(len(self._fields),self._rays_per_field)))
            ys.append(be.reshape(rays.y,(len(self._fields),self._rays_per_field)))
        xs,ys=be.stack(xs),be.stack(ys)
        weights=be.array(self._wave_weights[:,None,None])/self._rays_per_field
        cx=be.reshape(be.sum(be.sum(xs*weights,axis=0),axis=1),(1,len(self._fields),1))
        cy=be.reshape(be.sum(be.sum(ys*weights,axis=0),axis=1),(1,len(self._fields),1))
        rx=be.ravel((xs-cx)*self._image_weights/self.length)
        ry=be.ravel((ys-cy)*self._image_weights/self.length)
        focal=be.reshape((self._focal_length()-self._focal_reference)*self.focal_weight/self.length,(1,))
        targets=[focal]
        if self.magnification_target is not None:
            magnification=(self.lens.paraxial.magnification()-self.magnification_target)
            targets.append(be.reshape(magnification*self.magnification_weight/self.magnification_scale,(1,)))
        gaps=be.stack([x[int(i)] for i in self._thickness_indices]) if len(self._thickness_indices) else be.array([])
        lower=be.maximum(be.array(self.thickness_lower)-gaps,0.)*self.spacing_weight/self.length
        upper=be.maximum(gaps-be.array(self.thickness_upper),0.)*self.spacing_weight/self.length
        return be.concatenate((rx,ry,*targets,lower,upper))

    def residual(self, x):
        x=np.asarray(x,dtype=float)
        if x.shape != (self.n_variables,) or not np.all(np.isfinite(x)):
            raise ValueError("Expected one finite value per physical variable")
        started=perf_counter()
        try:
            value=np.asarray(self.be.to_numpy(self._backend_residual(self.be.array(x))),dtype=float)
            if not np.all(np.isfinite(value)):
                raise EvaluationFailure("Optiland merit contains a nonfinite value")
            self.last_x,self.last_residual=x.copy(),value.copy()
            return value
        except (EvaluationFailure,FloatingPointError,ZeroDivisionError) as error:
            self.failures += 1
            raise EvaluationFailure(str(error)) from error
        finally:
            self._work=replace(self._work,residual_evaluations=self._work.residual_evaluations+1,
                               residual_seconds=self._work.residual_seconds+perf_counter()-started)

    def jacobian(self, x, *, strategy="forward-mode"):
        """Differentiate the unchanged optical residual with PyTorch float64.

        A vectorized Jacobian call includes one ray-trace forward invocation
        and the stated derivative sweep. Both the forward-call count and
        native-Jacobian count increase; ``jacobian_seconds`` includes that
        forward pass. It must not be added to a separate estimate of its cost.
        """
        if self.backend != "torch":
            raise ValueError("Automatic differentiation requires backend='torch'")
        if strategy not in {"forward-mode", "reverse-mode"}:
            raise ValueError("Unknown automatic-differentiation strategy")
        import torch

        x = np.asarray(x, dtype=float)
        if x.shape != (self.n_variables,) or not np.all(np.isfinite(x)):
            raise ValueError("Expected one finite value per physical variable")
        point = torch.tensor(x, dtype=torch.float64, device=self.be.get_device(),
                             requires_grad=True)
        started = perf_counter()
        try:
            with self.be.grad_mode.temporary_enable():
                derivative = torch.autograd.functional.jacobian(
                    self._backend_residual, point, vectorize=True, strategy=strategy)
            value = derivative.detach().cpu().numpy()
            if not np.all(np.isfinite(value)):
                raise EvaluationFailure("Optiland derivative contains a nonfinite value")
            return value
        except (EvaluationFailure, FloatingPointError, ZeroDivisionError) as error:
            self.failures += 1
            raise EvaluationFailure(str(error)) from error
        finally:
            self._work = replace(self._work,
                residual_evaluations=self._work.residual_evaluations+1,
                jacobian_requests=self._work.jacobian_requests+1,
                jacobian_evaluations=self._work.jacobian_evaluations+1,
                jacobian_seconds=self._work.jacobian_seconds+perf_counter()-started)

    def penalty_groups(self):
        """The same positive-part spacing residuals for the composite solver."""
        groups=[]
        count=len(self._thickness_indices)
        for offset,sign,thresholds in [(0,-1.,self.thickness_lower),(count,1.,self.thickness_upper)]:
            for j,(index,threshold) in enumerate(zip(self._thickness_indices,thresholds)):
                row=np.zeros(self.n_variables);row[index]=sign
                groups.append({"matrix":[row.tolist()],"offset":[-sign*float(threshold)],
                               "coefficient":self.spacing_weight/self.length,
                               "residual_sign":1.,"aggregation":"sum",
                               "residual_index":self.n_image_residuals+self.n_target_residuals+offset+j})
        return groups

    def components(self, x, residual):
        """Physical components of the already evaluated, unchanged objective."""
        residual = np.asarray(residual)
        gap = np.asarray(x)[self._thickness_indices]
        lower = np.maximum(self.thickness_lower-gap, 0.)
        upper = np.maximum(gap-self.thickness_upper, 0.)
        focal = float(residual[self.n_image_residuals])
        spot = float(np.linalg.norm(residual[:self.n_image_residuals]))
        spacing = residual[self.n_image_residuals+self.n_target_residuals:]
        result = {
            "polychromatic_spot_rms_mm": spot*self.length,
            "relative_focal_error": focal/self.focal_weight if self.focal_weight else None,
            "maximum_lower_spacing_violation_mm": float(lower.max(initial=0.)),
            "maximum_upper_spacing_violation_mm": float(upper.max(initial=0.)),
            "squared_objective": {
                "spot": spot**2,
                "focal": focal**2,
                "spacing": float(np.dot(spacing,spacing)),
            },
        }
        if self.magnification_target is not None:
            value = float(residual[self.n_image_residuals+1])
            error = value/self.magnification_weight*self.magnification_scale
            result.update(transverse_magnification=self.magnification_target+error,
                          magnification_error=error,
                          normalized_magnification_error=error/self.magnification_scale)
            result['squared_objective']['magnification'] = value**2
        return result

    def describe(self):
        return {"engine":"Optiland","version":self.engine_version,"task":self.task,
                "variables":self.variables,"nominal":self.nominal.tolist(),"initial_x":self.x0.tolist(),
                "physical_scales":self.step_scale.tolist(),"focal_target":self._focal_reference,
                "focal_definition":self.focal_definition,
                "axial_path":self.axial_path,"reflective_surfaces":self.reflective_surfaces,
                "pupil_inner_radius":self.pupil_inner_radius,
                "length_unit":"mm","field_coordinates":self._fields.tolist(),"wavelengths_um":self._waves,
                "pupil_coordinates":self._pupil.tolist(),"field_weights":self._field_weights.tolist(),
                "wavelength_weights":self._wave_weights.tolist(),
                "spacing_lower":self.thickness_lower.tolist(),"spacing_upper":self.thickness_upper.tolist(),
                "object_conjugate":"finite" if np.isfinite(self.object_distance) else "infinite",
                "object_distance_mm":self.object_distance if np.isfinite(self.object_distance) else None,
                "original_fields":self.lens.fields.to_dict(),
                "nominal_magnification":self.nominal_magnification,
                "image_scale_target":self.magnification_target,
                "image_scale_normalization":self.magnification_scale,
                "image_scale_weight":self.magnification_weight,
                "finite_conjugate_image_scale_constrained":self.magnification_target is not None,
                "residual_definition":"Polychromatic spot RMS / nominal |f|, focal error / nominal |f|, optional declared transverse magnification error / its fixed scale, individual positive-part spacing penalties / nominal |f|",
                "focal_weight":self.focal_weight,"spacing_weight":self.spacing_weight,
                "n_rays":len(self._waves)*len(self._fields)*self._rays_per_field,
                "original_aperture":self.lens.aperture.to_dict(),
                "source":"https://github.com/optiland/optiland; bundled MIT-licensed samples"}


class HybridOptilandResidualEvaluator(OptilandResidualEvaluator):
    """NumPy ray tracing with a separate Torch optical state for derivatives.

    The two prescriptions receive the same physical variables and define the
    same residual. Backend changes happen sequentially inside this process.
    This is not thread-safe because Optiland selects its backend globally.
    """

    def __init__(self, task):
        super().__init__({**task, "backend": "numpy", "device": "cpu"})
        self._automatic = OptilandResidualEvaluator({**task, "backend": "torch"})
        self.be.set_backend("numpy")
        self.task = {**task, "backend": "hybrid"}
        if self.variables != self._automatic.variables:
            raise ValueError("Optical backends returned different physical variables")
        np.testing.assert_allclose(self.x0, self._automatic.x0, rtol=1e-14, atol=0.)

    def residual(self, x):
        self.be.set_backend("numpy")
        return super().residual(x)

    def jacobian(self, x, *, strategy="reverse-mode"):
        before = self._automatic.work
        failures = self._automatic.failures
        self.be.set_backend("torch")
        try:
            return self._automatic.jacobian(x, strategy=strategy)
        finally:
            work = self._automatic.work-before
            self._work = replace(self._work,
                residual_evaluations=self._work.residual_evaluations+work.residual_evaluations,
                jacobian_evaluations=self._work.jacobian_evaluations+work.jacobian_evaluations,
                jacobian_requests=self._work.jacobian_requests+work.jacobian_requests,
                jacobian_seconds=self._work.jacobian_seconds+work.jacobian_seconds)
            self.failures += self._automatic.failures-failures
            self.be.set_backend("numpy")

    def describe(self):
        return {**super().describe(), "forward_backend": "numpy",
                "automatic_derivative_backend": "torch",
                "automatic_derivative_device": self._automatic.task.get("device", "cpu")}
