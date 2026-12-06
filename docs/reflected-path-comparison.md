# Centered reflected-path comparison

The fixed structured optimizer loses all three starts against SciPy TRF on
this newly added two-mirror topology, using the same 1,500-forward-call cap.
Every numerical run and finer-grid evaluation completes. The relative tie
tolerance is `1e-6`; the nominal-start loss is only 0.00223%, while the other
two starts lose about 29.8% and 1.93%. All three rankings survive finer pupil
integration. This is a new transfer failure, not a new optimizer improvement.

| Start | Structured MF, 24 rings | TRF MF, 24 rings | RMS spot, micrometres, structured / TRF | Solver seconds, structured / TRF | Jacobian requests, structured / TRF |
| --- | ---: | ---: | ---: | ---: | ---: |
| 000 | 3.10079944e-07 | 3.10073029e-07 | 17.86063 / 17.86023 | 15.622 / 12.910 | 1 / 212 |
| 001 | 4.8902433e-07 | 3.76797471e-07 | 28.16784 / 21.70356 | 15.744 / 12.724 | 2 / 211 |
| 002 | 3.11472754e-07 | 3.05561608e-07 | 17.94086 / 17.60037 | 15.834 / 12.781 | 2 / 211 |

The geometric mean finer-grid MF ratio is 1.0977863.
All six methods exhaust their 1,500-call allowance: 9,000 optimization forwards
plus 18 separate verification forwards. Paired methods run on the same CPU
host with one BLAS thread each. Timing covers optimization, with setup and
verification separate in the data. Every invalid evaluation, if present,
remains charged. No residual component or pupil is changed between methods.

## Optical problem

The bundled Optiland 0.6.3 HubbleTelescope prescription supplies one centered
reflective family, with the nominal state and two seeded 2% bending/spacing
perturbations. Its two curvatures, two signed mirror/image spacings and two
conics are variable. The dummy entrance-plane spacing, image-surface curvature,
apertures, fields and wavelength are fixed. The entrance annulus starts at
177.80035 / 1200 of pupil radius, retaining the original physical obscuration.
Every sampled ray must survive that aperture. Twelve equal-area rings define
the optimization objective; 24 rings independently evaluate initial and final
states. This check verifies one finer integration, not the full continuous
optical design problem.

The residual has the same spot/focal/soft-spacing definition as the existing
open adapter. Reflection reverses ray direction and therefore retains signed
spacings. The original return leg is negative and remains an independent
variable; its soft interval is obtained by sorting the two nominal fractional
endpoints. Independent small real rays, engine paraxial calculations, signed
spacing penalties, directional finite differences and reverse automatic
Jacobian checks establish the new evaluator path. See [the model and task
format](optiland.md#centered-reflected-paths).

## What this changes

The previous open distributions were refractive. This experiment supplies a
reflective transfer result where the same structured method loses. Its very
small normalized MF reflects the telescope's long focal length: seed001 has
28.17 versus 21.70 micrometres RMS spot, so the difference cannot be dismissed
as the near-zero singlet floor in the earlier asphere experiment.

Structured LM requests only one or two fresh Jacobians and then makes many
accepted secant steps, yet is slower and has a worse endpoint than TRF. The
last seed001 step has damping1e-15, scaled gradient6.29e-14 and actual/predicted
reduction ratio0.9997. Agreement on a tiny accepted step does not establish
that the entire derivative model or the accumulated metric supports useful
motion in other directions. This comparison does not isolate derivative age,
metric history and step acceptance; the separately planned same-state refresh
experiment can distinguish the value of fresh derivative information.

## Reproduction

The [complete compact data](data/reflected-paths-20261206.json) contains all
six input definitions, final states, component errors, costs and paired ratios.
Executed source is `25403ccb32c9538d49b9842431cbca20e93f4328`; the
[public implementation](https://github.com/Cherish0925/Optical-Design-Optimizer/tree/d11bee97c0a0258e0c9df5694fd40f29f4570bf9)
contains the same evaluator and numerical solver. Run each task from
`benchmarks/optical/optiland-reflected/` twice:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:experiments \
python experiments/run_optiland.py \
  --task benchmarks/optical/optiland-reflected/hubble_two_mirror-000.json \
  --method structured --coordinates physical --evaluations 1500 --output result-structured
```

Use `--method trf` with a different output directory for its paired reference.
This is an Optiland comparison; it makes no Zemax superiority claim.
