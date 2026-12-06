# Public optical problems with Optiland

The optional adapter runs real ray tracing in Optiland 0.6.3 on Linux. It uses
the library's bundled prescriptions at runtime. Optiland is MIT-licensed,
copyright 2024 Kramer Harrison; prescriptions and attribution remain in the
[upstream package](https://github.com/optiland/optiland). No third-party lens
source files are copied here.

Use Python 3.11 or later and install `pip install -e '.[optiland]'`. The current
runner uses NumPy on CPU. PyTorch and GPU behavior require separate measurements.

The optional `backend: "torch"` task field uses PyTorch float64; install PyTorch
separately for the available CPU/CUDA environment. `evaluator.jacobian(x)`
supports vectorized forward and reverse automatic differentiation of the same
residual. Actual CPU tests on triplet, achromat and aspheric singlet agree with
independent central differences at relative scaled-Jacobian errors below
`2e-10` for the nominal small-pupil states. This check does not guarantee
derivatives remain regular at ray-branch changes or clipped apertures.

`experiments/benchmark_optiland.py` measures warmed forward calls and an optional
finite-difference or automatic Jacobian. CUDA measurements explicitly
synchronize the device and report peak allocated GPU memory. The output records
the requested shared-load note; a shared machine timing is not an exclusive
hardware benchmark. For example:

```bash
PYTHONPATH=src python experiments/benchmark_optiland.py \
  --task benchmarks/optical/optiland/triplet-000.json --backend torch \
  --device cuda --pupil-rings 12 --jacobian forward-mode \
  --output /tmp/triplet-cuda --load-note 'Shared GPU with other research'
```

The optimization runner accepts `--derivative reverse-ad` or `forward-ad`,
which selects the Torch backend, and `--backend torch --derivative fd` to
isolate the derivative method on that backend. The default remains NumPy FD.
Automatic differentiation also works with `--coordinates focal` by applying
the analytic chart Jacobian. An AD request records one optical forward trace
and one native derivative evaluation; its total forward-plus-derivative time
is `jacobian_seconds`. The separate `residual_seconds` covers ordinary forward
requests, so these two times can be added without counting the same work twice.
Compare full optimization at a common `--seconds` allowance: fewer forward
calls alone do not make an expensive derivative sweep free.

`--backend hybrid --derivative reverse-ad` retains NumPy forward calls and
uses a separate Torch optical state for the Jacobian. Both states receive the
same physical vector. This mode switches Optiland's global backend sequentially;
each process owns both states, so concurrent experiments must use processes.
The default remains NumPy with finite differences. Hybrid costs include the
native derivative's optical trace and device-to-CPU transfer.

```bash
PYTHONPATH=src python experiments/run_optiland.py \
  --task benchmarks/optical/optiland/triplet-000.json \
  --method structured --evaluations 1500 --output /tmp/triplet-structured
PYTHONPATH=src python experiments/run_optiland.py \
  --task benchmarks/optical/optiland/triplet-000.json \
  --method trf --evaluations 1500 --output /tmp/triplet-trf
```

Each process has its own optical state. `result.json` contains the final result,
physical components, actual forward-call cost and timing. `trajectory.jsonl`
contains accepted solver states; `evaluations.jsonl` includes derivative probes
and invalid trials. The one final verification call is outside the optimization
allowance and recorded separately. A budget interruption returns the last
accepted point. The runner does not substitute the best finite-difference probe.

## Fixed optical meaning

The initial set has eight structures: achromat, Cooke triplet, double Gauss,
Tessar, Petzval, telephoto, reverse telephoto and aspheric singlet. Each has its
nominal start and two deterministic physical perturbations. Curvature changes
preserve the sum of thin-surface powers at the primary wavelength; they do not
preserve the exact thick-system focal length. Spacing changes preserve the sum
of axial thicknesses, not refractive-index-weighted optical path length.

Glass, original fields, wavelengths, aperture and surface geometry type remain
fixed. Finite nonzero curvatures and positive axial gaps are variable; planar
curvatures, zero cement gaps and aspheric coefficients stay fixed in this first
set. Only centered refractive systems without dependent solves are supported.
The aspheric family therefore tests optimization around a fixed asphere, not
aspheric-coefficient optimization. Reflective paths, freeforms, zoom and
multiple configurations are not represented by these eight families.

Every candidate uses the same deterministic pupil points. A common centroid
across wavelengths retains lateral color. The residual is the concatenation of
weighted image-plane displacements, focal error, and individual positive-part
spacing penalties, all divided by the nominal absolute focal length. Its norm
is dimensionless. It is not a reproduction of Zemax's merit function. Dropped
or invalid rays produce an explicit evaluation failure; their residuals are not
discarded. Component results expose spot RMS, focal error and spacing violations.

The structured method reuses `retracted_lm.py` with secant updates, half-step
trials and the exact spacing hinges. The reference is SciPy TRF with Jacobian
column scaling. Both use forward finite differences and count their actual
optical evaluations, including failed calls. The structured method retains its
response-scaled difference policy; TRF uses fixed geometric intervals. Both
settings are fixed across the task set. More evaluations and lower merit on
this set alone do not establish superiority over Zemax.

## Finite conjugates and the extended set

An object at a finite distance needs an image-scale target in addition to spot
size and effective focal length. The explicit task contract is:

```json
"image_scale": {
  "type": "transverse_magnification",
  "target": "nominal",
  "weight": 1.0
}
```

`target` can instead be a stated numeric design requirement. `"nominal"` reads
the bundled prescription before perturbing its start, so all starts share the
same target. The residual is `weight * (M - target) / scale`, where `scale`
defaults to `abs(target)` and can be provided explicitly. Optiland's
`lens.paraxial.magnification()` computes the transverse paraxial magnification
from the marginal-ray angular ratio with refractive indices. It is checked
against an independent surface-by-surface paraxial calculation and a directional
derivative. The result exposes magnification and its remaining error separately.
This is a soft target with a stated weight, not an assertion of exact equality.

The UV projection prescription has a finite object distance and nominal
magnification approximately -0.249982. The earlier spot/focal/spacing-only UV
runs are computational probes on that stated objective: they allowed image
scale to drift and cannot establish a complete projection-design improvement.
The Optiland samples named Microscope20x and Objective60x use an infinite object
and angular fields in their actual forward prescription; their names do not
justify inserting literal 20x or 60x magnification targets.

`benchmarks/optical/optiland-extended/` adds microscope, UV projection, infrared,
wide-angle eye and telescope-doublet tasks. Its finite-conjugate tasks explicitly
declare image scale. Generate additional deterministic starts with:

```bash
python experiments/make_optiland_tasks.py --collection extended --starts 3 \
  --output /tmp/optiland-extended
```

The original 24 classical task files and their residual meanings are unchanged.
These task definitions retain the stated fields, apertures and wavelengths;
manufacturing specifications, distortion, telecentricity tolerances and other
requirements beyond their explicit residuals remain outside this experiment.

`--coordinates focal` uses the same paraxial focal map on every supported
centered prescription. Its pivot is chosen from the largest initial
`abs(df/dx) * physical_scale`, before optimization. If `z = f_chart(x)` and
`x = phi(z)`, the solver uses

\[
x(q)=\phi(z_0+D f_{\rm chart}(x_0)(q-x_0)).
\]

Thus `x(x0)=x0` and `Dx(x0)=I`: the initial physical tangent and finite-
difference scales are retained. Finite steps follow a different curve.
Spacing penalties compose with this full map, and native residuals still
decide acceptance. The focal variable remains free. The optical engine's
actual paraxial focal length must agree with the inferred model; the existing
chart restrictions in [focal coordinates](focal-coordinates.md) still apply.
Comparing this option across public families tests the finite-step hypothesis,
not a change of optical targets or a per-family algorithm choice.

## Explicit aspheric design freedoms

The original classical and extended task files retain their variable sets.
New tasks can declare a conic and selected even polynomial coefficients:

```json
"surface_parameters": [
  {"surface": 1, "conic": true, "asphere_powers": [4, 6, 8, 10, 12],
   "reference_radius": 10.0}
]
```

Optiland's coefficient index `j` multiplies `r**(2*j+2)`. Only listed powers
become variables; unlisted existing coefficients remain fixed. The quadratic
coefficient stays fixed. A spherical surface becomes an even asphere with
zero new coefficients, preserving the nominal sag and rays while declaring
a larger design space. A conic has scale one, and a coefficient of power `p`
has physical scale `reference_radius**(1-p)`. The radius is a fixed coordinate
normalization, not a newly imposed aperture or manufacturing constraint.

`benchmarks/optical/optiland-shape/` contains three starts each for the aspheric
singlet and generated aspheric Double-Gauss and Tessar variants. The singlet
uses its existing asphere; the latter variants allow shape changes on their
first and last curved surfaces. All three retain the original glass, fields,
wavelengths and spacing penalties, with their nominal physical focal target.
These are extensions of known
prescriptions, not three previously unseen lens topologies. Reference radii are
the largest nominal sampled ray heights over all fields and wavelengths.

These new tasks explicitly select `focal_definition: "vertex_curvature"`.
The bundled singlet has a fixed nonzero quadratic sag coefficient `a2`.
Its actual vertex curvature is `1/R + 2*a2`; Optiland's built-in paraxial
calculation uses `1/R`. The new model propagates `(height, n*angle)` through
each actual vertex curvature and computes image-space focal length as
`-n_out / ABCD[1,0]`. Small actual rays independently verify this value.
Conic and powers four and above do not alter the vertex curvature. The older
published tasks retain their explicitly identified engine focal convention;
their numerical results are not retroactively reinterpreted.

The new tasks use twelve pupil rings. A denser twenty-four-ring integration
evaluates the final lens afterward, with its own calls and time recorded in
`quadrature_verification`. It supplies no optimization feedback. This matters:
an exploratory three-ring singlet run reached merit `5.70e-17` on its training
rays, yet the same lens gave `7.69e-4` at twelve rings and `8.30e-4` at twenty.
The optimizer had fit too few radial samples. This probe is not a solver win;
the denser optical problem is fixed before the new matched comparisons.
The [probe task, physical endpoint and integration values](data/optiland-shape-20261206/quadrature-probe.json)
are available for reproduction.

`--coordinates sag-slope` uses the existing full-dimensional QR map for each
declared coefficient block. It integrates normalized sag squared plus slope
squared over a circular pupil, retains conic and other variables, differences
the mapped optical residual directly, and transforms every original spacing
penalty with the same map. This deliberately changes the step geometry; it
does not claim damping invariance or guaranteed improvement. The physical and
sag/slope methods must be compared on the same expanded task and budget.

```bash
PYTHONPATH=src python experiments/make_optiland_shape_tasks.py --output /tmp/shape-tasks
PYTHONPATH=src python experiments/run_optiland.py \
  --task benchmarks/optical/optiland-shape/aspheric_double_gauss-000.json \
  --method structured --coordinates sag-slope --evaluations 1500 --output /tmp/shape-result
```

Native sag differences verify the polynomial power and normalization. Actual
NumPy ray calculations preserve the nominal prescriptions; reverse AD agrees
with independent scaled finite differences for the declared shape variables.
These checks establish the evaluator and coordinate path, not optimizer
superiority on this expanded design space.

## Centered reflected paths

Tasks can select `axial_path: "signed"` for centered axial reflections. The
physical spacing coordinate remains the signed distance between successive
vertices: after a reflection, a return leg has negative spacing. Scale uses
its absolute length; multiplying the nominal spacing by the lower/upper
fractions and sorting the endpoints gives the two original soft bounds.
The same affine positive-part model is passed to the optimizer. No absolute
value is applied to a moving coordinate, and no negative spacing is dropped.
Seeded spacing perturbations preserve the first-order total path length.

For the vertex-curvature focal model, reflection changes the first-column
propagation rule to `nu_after = -nu_before - 2*n*c_vertex*y`. Translation still
uses the signed spacing. This agrees with the engine paraxial result and
independent small real rays on the bundled two-mirror telescope. The reference
for the engine convention is its [signed axial path documentation](https://optiland.readthedocs.io/en/stable/developers_guide/folded_systems.html).
This adapter currently handles centered axes; tilted powered surfaces and
off-axis folds need their actual coordinate and image-plane model. The
experimental focal-coordinate chart is refractive-only; physical coordinates
and ordinary/composite updates are available for reflected tasks.

`pupil_inner_radius` declares a fixed normalized annular entrance pupil. Its
ring radii are `sqrt(a^2 + (1-a^2)*(j-0.5)/rings)`, with equal-area ring weights
and no center point when `a > 0`. All sampled rays must survive the original
physical apertures. The objective never discards a newly clipped ray or changes
the pupil with the optimized design. Existing circular-pupil tasks keep their
original samples exactly.

The three tasks in `benchmarks/optical/optiland-reflected/` use the bundled
HubbleTelescope prescription, with two curvatures, two signed spacings and
two conics. `curvature_surfaces` and `spacing_surfaces` select the independent
internal surfaces explicitly; their omission keeps the previous selection.
The dummy entrance-plane spacing is fixed. The annulus inner radius is the
original obscuration radius divided by the entrance-pupil radius. Twelve
rings define optimization, and a separate 24-ring check evaluates the original
and final states. Nominal and two 2% perturbations are three starts of one
optical family, not three independent telescope designs.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:experiments python experiments/run_optiland.py \
  --task benchmarks/optical/optiland-reflected/hubble_two_mirror-000.json \
  --method structured --coordinates physical --evaluations 1500 --output result-mirror
```
