# Aspheric variables: complete comparison and model analysis

At a cap of 1,500 actual optical forwards, physical-coordinate structured LM
achieved lower merit than SciPy TRF on six of nine starts and higher merit on
three. The all-start geometric mean MF ratio was **21.0119** on the optimization
grid and **16.9697** on finer verification: the three singlet losses dominate
that aggregate. Sag/slope coordinates had **four wins and five losses** against
physical structured LM, with finer-grid geometric mean ratio **1.13756**.
This experiment does not establish an overall improvement from the basis change.

All 27 runs completed numerically; all 24-ring endpoint checks were valid.
They used 36,711 optimization forwards and 81 separate verification forwards.
The additional same-state analysis below used 206 forwards and never continued
an optimizer. Ratios are candidate/reference; lower is better. Win/tie/loss
uses relative tolerance `1e-6`, without an absolute floor.

![All nine starts, 24-ring verification](figures/asphere-comparison-20261206.png)

## Problem and methods

These are three existing Optiland 0.6.3 prescriptions (sample attribution and
MIT license are recorded in the [adapter documentation](optiland.md)) with explicitly declared
shape degrees of freedom, each with a nominal start and two seeded 2% bending
and spacing perturbations. They are generated variants of known structures,
not unseen topologies. The AsphericSinglet has nine variables; DoubleGauss and
Tessar have 31 and 27. The latter two receive conic and even coefficients on
their first and last curved surfaces. Variable polynomial powers are exactly
`4, 6, 8, 10, 12`; fixed quadratic sag remains fixed.

Each matched triplet used the same host, prescription, variable span, optical
residual and call cap. The residual combines polychromatic spot coordinates
divided by nominal focal length, relative physical focal error, and individual
positive-part spacing penalties. Focal length uses vertex curvature
`1/R + 2*a2`. Glass, wavelengths, fields and aperture remain fixed. The 12-ring
optimization pupil has 865 points; 24-ring verification has 3,457 and never
feeds the optimizer. This verifies integration at one finer discretization,
not convergence of the continuous-pupil objective or manufacturing quality.

The structured arms share the existing composite spacing model, secant
Jacobian updates and half-step trial. TRF uses a fresh numerical Jacobian at
its accepted iterates. All numerical differentiation work and invalid forwards
count toward the cap. Some TRF runs terminate earlier under its fixed
tolerances; budgets are caps, not forced work counts. These open-engine merits
are independent public objectives, not Zemax comparisons.

## Complete numerical outcome

| Start | Physical MF, 24 rings | Sag/slope MF, 24 rings | TRF MF, 24 rings |
| --- | ---: | ---: | ---: |
| Double Gauss 000 | 2.568341e-5 | 2.564104e-5 | 5.472142e-5 |
| Double Gauss 001 | 2.569213e-5 | 2.593288e-5 | 5.991253e-5 |
| Double Gauss 002 | 2.568637e-5 | 2.502859e-5 | 5.956978e-5 |
| Singlet 000 | 4.755719e-9 | 7.303229e-9 | 1.617473e-12 |
| Singlet 001 | 4.762168e-9 | 7.315073e-9 | 1.696995e-13 |
| Singlet 002 | 4.754279e-9 | 7.300585e-9 | 1.755823e-13 |
| Tessar 000 | 8.854029e-5 | 7.943961e-5 | 9.552199e-5 |
| Tessar 001 | 7.945228e-5 | 7.946153e-5 | 9.649361e-5 |
| Tessar 002 | 7.947120e-5 | 7.943013e-5 | 1.007717e-4 |

| Candidate/reference | Wins/ties/losses, either grid | Geometric mean ratio, 12 rings | Geometric mean ratio, 24 rings |
| --- | ---: | ---: | ---: |
| Physical structured / TRF | 6 / 0 / 3 | 21.0119 | 16.9697 |
| Sag/slope structured / physical structured | 4 / 0 / 5 | 1.13668 | 1.13756 |
| Sag/slope structured / TRF | 6 / 0 / 3 | 23.8838 | 19.3041 |

On the singlet, the finer-grid RMS spots are **0.1223–0.1225 nm** for physical
structured LM, **0.1877–0.1881 nm** for sag/slope, and
**0.00000436–0.0000416 nm** for TRF. These are geometric model outputs at an
extremely small numerical floor, not a prediction of such physical resolution.
The large ratios remain genuine numerical losses, but do not indicate a large
absolute optical error. On singlet 002 both structured arms accept 1,490 steps
with one initial Jacobian; TRF reaches its lower endpoint in 217 forwards and
20 Jacobian requests. Tiny accepted decreases and agreement along those steps
do not prove stationarity or accuracy of the entire reused Jacobian.

The improvements with non-negligible remaining error also survive finer
integration. Double Gauss 002 improves by **2.56%** with sag/slope; its RMS spot
changes from 2.56871 to 2.50284 micrometres. Tessar 000 improves by **10.28%**;
its spot changes from 0.353458 to 0.317582 micrometres. Sag/slope loses 0.94%
on Double Gauss 001, and the other Tessar differences are below 0.052%.

## What the coordinate change actually changes

Let `S` contain the declared physical scales, `T` the square sag/slope QR
factor, and `B = S T^-1`. The map `x = x0 + B y` preserves every original
variable and soft penalty. The original polynomial span is retained, including
its weak directions; conic, curvature and spacing variables are not removed.

At initialization, the two column-scaled damping metrics in physical space are

\[
M_x=\operatorname{diag}(\|J_{:j}\|^2),\qquad
M_{y\to x}=B^{-T}\operatorname{diag}(\|(JB)_{:j}\|^2)B^{-1}.
\]

They differ for the dense polynomial blocks. Thus this experiment changes the
physical damping geometry as well as finite-difference directions and linear
algebra conditioning. Later the solver retains maximum column scales and
applies metric-dependent secant updates, so the trajectories can diverge
further. It is not an isolated test of linear-solve conditioning.

Three recomputed initial physical Jacobians reproduce the saved initial column
scales. Applying each coordinate map to that **same** Jacobian gives:

| Start | Column-normalized physical J condition | Column-normalized mapped J condition |
| --- | ---: | ---: |
| Singlet 002 | 1.083e10 | 8.280e9 |
| Double Gauss 002 | 4.239e7 | 4.362e7 |
| Tessar 000 | 1.736e7 | 1.860e7 |

These are finite-difference spectra, not exact rank claims. Orthogonalizing
the polynomial sag/slope block does not orthogonalize the full optical response
with its conic, curvature and spacing couplings. The measured joint conditions
do not explain the Double Gauss/Tessar gains as improved conditioning.

## Trajectories and same-state model errors

| Double Gauss 002 | Physical | Sag/slope |
| --- | ---: | ---: |
| Accepted / recorded trials | 200 / 263 | 1,114 / 1,123 |
| Jacobian requests | 38 | 12 |
| Derivative forwards, including partial final sweep | 1,188 | 358 |
| Invalid full trials | 22 | 0 |
| Optimizer wall seconds | 139.791 | 166.964 |
| Optical residual seconds | 122.538 | 125.973 |

Sag/slope spends fewer calls on rebuilding derivatives and makes many more
accepted moves, yet takes **19.44% longer**. Time outside residual evaluation
grows from 17.253 to 40.991 seconds. Lower Jacobian count therefore does not
establish end-to-end speedup. The trajectory change also cannot be reduced to
avoiding domain failures: on Tessar 000 sag/slope improves the endpoint while
producing ten invalid trials versus zero in physical coordinates.

The focal row has the largest componentwise model-cost error in 37/41 finite
Double Gauss 002 rejections for physical coordinates and 9/9 for sag/slope.
Tessar 000 has the same pattern in 48/48 physical and 30/38 sag/slope finite
rejections. This locates a model discrepancy; it does not establish that
correcting only that row will improve the coupled optical step.

For the first finite rejected step in each Double Gauss 002 trajectory, keep
the exact saved base and proposed physical point. Recompute a physical central
Jacobian and the original composite model without taking another step:

| Recorded trial | Secant predicted reduction | Fresh predicted reduction | Actual reduction |
| --- | ---: | ---: | ---: |
| Physical, iteration 2 | 3.573e-10 | 1.176e-11 | -4.192e-10 |
| Sag/slope, iteration 9 | 4.736e-10 | -1.000e-10 | -2.653e-9 |

Both independently sampled directional derivatives agree with the fresh
`J p` within `3.1e-7` relative error on smooth rows. The refreshed focal
predictions change from `2.17e-8` to `2.60e-5` and from `2.92e-8` to `3.41e-5`;
actual focal residuals are `3.90e-5` and `7.92e-5`. Reused-derivative error is
substantial, while finite-step curvature remains substantial after refreshing.
Neither fixed trial becomes a useful descent. These two selected states
identify coexisting mechanisms; they do not prove that a refresh policy would
improve complete trajectories. No such policy or additional optimization was
tested in this batch.

## Reproduction

Executed source: `0a8bfd6529bfa358d8c5b82ae51aa0bb40743343`.
The [public reproduction source](https://github.com/Cherish0925/Optical-Design-Optimizer/tree/9ce3169ccbcb66cfebffdc7d739ade63be1a03fa)
has identical `src/`, `experiments/` and `benchmarks/` trees. The
[portable JSON](data/asphere-comparison-20261206/results.json) contains all nine
task definitions, 27 final physical states, component errors, work and timing;
the [CSV](data/asphere-comparison-20261206/results.csv) gives the compact table.
The [same-state measurements](data/asphere-comparison-20261206/same-state-models.json)
retain inspected states and separate diagnostic costs.

Write a selected `tasks` entry from the JSON to `task.json`, and run the frozen
source with Optiland 0.6.3, NumPy 2.5.5, SciPy 1.18.1 and OSQP 1.1.3:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:experiments \
python experiments/run_optiland.py --task task.json --output result-physical \
  --method structured --coordinates physical --evaluations 1500
```

Use `--coordinates sag-slope` for its paired structured run and
`--method trf --coordinates physical` for TRF. The task itself fixes both pupil
grids and physical focal definition. Redraw the published figure without any
optical evaluations using:

```sh
python experiments/report_asphere_comparison.py \
  --data docs/data/asphere-comparison-20261206/results.json \
  --figure docs/figures/asphere-comparison-20261206.png
```

`inspect_asphere_comparison.py --data PATH/TO/results.json --output analysis.json`
repeats the bounded 206-call inspection using the published tasks and states;
run it with `PYTHONPATH=src:experiments`. A complete local archive can instead
be supplied with `--campaign ARCHIVE`. The original 27 outputs remain unchanged.
The measured mixed transfer leaves the physical structured method unchanged.
The useful next question is how a joint residual model and trajectory rule use
finite optical observations when local predictions fail. These measurements
do not establish that relaxing monotone acceptance improves any complete run.
They give no reason for another focal-only correction or a campaign targeting
the singlet's near-zero floor.
