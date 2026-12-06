# Optical Design Optimizer

Local optimization algorithms for optical design.

This repository studies the update

$$
(x_k,r_k,J_k,L,U,h_k)\mapsto \Delta x_k
$$

for optical merit-function minimization. An optical engine owns lens loading, ray tracing, merit evaluation, derivatives, variables and constraints. This repository owns the numerical decision that moves the design.

## Research target

The practical target is a local optimizer that reaches lower merit values on real lens-design problems at competitive computational cost. The mathematical form is

$$
\min_{L\le x\le U} F(x),
\qquad
F(x)=\frac12\|r(x)\|_2^2,
$$

The evaluator returns an already weighted residual vector. Its adapter preserves
the engine's physical merit when that scalar uses a different normalization.

The primary comparison runs native OpticStudio DLS and our optimizer through
the same OpticStudio evaluator, from the same lens state and with the same
variables, merit weights and constraints. Native comparisons guide each research
round. Open-engine and SciPy comparisons explain numerical mechanisms and remain
separate from claims about Zemax.

The latest [native sample comparison](docs/native-samples-20261206.md) completes
14 unchanged original problems: two zoom merits improve by about 3%, one
already near-zero value is numerically lower, eight cases tie and three lose.
The report retains computation through ten times native DLS duration and all
earlier accepted prefixes; it does not establish general superiority.

The [native curvature study](docs/aggregate-residual-curvature.md) identifies
geometry lost by RMS aggregation. Preserving the same merit while exposing
signed wavefront components reduces a measured local-model error from 69.6%
to 0.425%. Complete original-start component runs improve on aggregate runs
under both derivative policies, but a measured retained-row precision difference
also affects these trajectories. The best component variants still lose to
native DLS at ten times its duration; the implementation remains experimental.
A cheaper derivative-secant approximation improves Mirror but regresses on
zoom transfer, so it remains optional.

A [fixed model-agreement control](docs/native-model-agreement.md) improves
three native-sample controls by 0.20–4.11% while retaining the zoom2 native win.
Grid GRIN and Mirror still lose to native DLS. This tests a standard acceptance
rule and its interaction with the existing solver, without a threshold sweep
or a claim of a new algorithm.

Damped least squares / Levenberg–Marquardt is the reference family, not a predetermined final answer. The short equation

$$
\min_p\|Jp+r\|_2^2+\lambda\|Dp\|_2^2
$$

leaves the important questions open: the metric $D$, damping, admissible step geometry, bounds, weak and coupled directions, derivative cost, model fidelity and the trajectory through local basins.

## Architecture

```text
                       optimizer research
                              |
                              v
+-----------------------------------------------------------+
| Optical-Design-Optimizer                                  |
| (x, residual, Jacobian, bounds, history) -> next design   |
+-----------------------------------------------------------+
             ^                              ^
             |                              |
   analytic/public problems        external optical evaluator
                                            |
                               +------------+------------+
                               |                         |
                         Zemax / ZOS-API          other optical SDK
```

The optimizer never imports proprietary optical software. External engines implement the evaluator contract and remain in the environment in which they are licensed.

## What success means

A meaningful comparison uses the same initial lens, variables, bounds, merit definition and optical evaluator. The primary quantities are:

- final merit value and achieved lens state;
- success across real lens families, not one hand-picked case;
- wall time;
- residual-vector evaluations;
- native Jacobian evaluations and Jacobian requests;
- behavior under unit changes, active bounds, near-rank structure and coupled variables.

A public nonlinear least-squares result is useful when it isolates a mathematical cause. It is not evidence of optical superiority by itself.

## Current state

Completed public open-engine comparisons contain **279 algorithm runs and 332,222
optimization forward evaluations**. Repeated methods and starts are distinct
from independent optical designs. The experiments retain failures, regressions,
actual computation and separate denser-pupil checks where specified.

| Comparison | Runs | Main result |
| --- | ---: | --- |
| [Classical and extended optics](docs/optiland-results-20261206.md) | 126 | Structured LM beats SciPy TRF on 18 of the first 24 starts, with six practical ties; extended tasks expose regressions and numerical failures. |
| [Soft-observable motion](docs/observable-retraction.md) | 36 | Preserving affine primitives repairs a measured model error; the final candidate still gives four wins and five losses. |
| [Aspheric variables](docs/asphere-comparison-20261206.md) | 27 | Physical structured LM beats TRF on six starts and loses three; sag/slope coordinates give four wins and five losses against physical coordinates. |
| [Reflected paths](docs/reflected-path-comparison.md) | 6 | Structured LM loses all three two-mirror starts to TRF; the largest RMS spot gap is 28.17 versus 21.70 micrometres. |
| [Nonmonotone motion](docs/nonmonotone-motion.md) | 66 | Nine wins, six losses and 18 ties over 33 matched starts, with 11.6% more forward work. The default remains monotone. |
| [Accurate inactive subproblems](docs/inactive-composite-solve.md) | 18 | Seven wins, eight losses and three ties against the original solver; one difficult reflected spot improves from 28.17 to 25.11 micrometres. Transfer remains mixed. |

Two learned decisions have also been tested. The [initial coordinate choice](docs/coordinate-policy.md)
does not improve on a fixed choice after charging feature acquisition. The
[Jacobian refresh choice](docs/jacobian-refresh-choice.md) retains 56 paired
labels from 60 requested state slots and charges 25,018 optical forwards;
family-excluded learning and frozen reflected-family transfer both fail to
improve on reuse. Exact solver continuation is verified. These one-action
supervised experiments do not establish a learned multi-step optimizer.

The tabulated open-engine results compare with numerical references. Direct
native sample results are linked above; customer lenses and their outcomes
remain outside the repository. General superiority over Zemax is not established.

Implemented:

- a compact scaled DLS/LM reference solver;
- augmented least-squares steps without explicitly forming $J^\top J$;
- Marquardt-style column scaling;
- active/free treatment of box bounds;
- damping updates from actual versus predicted reduction;
- projected-gradient stopping in scaled coordinates;
- bounds-aware finite-difference Jacobians when only residuals are available;
- explicit accounting of primitive residual work, native Jacobian work and Jacobian requests;
- analytic examples and numerical cases on Python 3.10, 3.12 and 3.13;
- a persistent Windows ZOS-API worker and Linux client;
- native campaigns that retain one application across independent lens tasks;
- open optical tasks, finite-difference/automatic derivatives and a shared
  local/SSH experiment queue;
- actual OpticStudio 2026 R1 sample-lens evaluation, residual/MF agreement,
  reference DLS execution and final-lens saving;
- two simultaneous Linux clients with independent optical states, checked by
  perturbing one lens while the other retained its initial merit value;
- equality-constrained paired optical comparisons, including the native
  negative-weight focal-length constraint;
- a composite center/edge-thickness model that preserves grouped penalties,
  with one course-sample result below default DLS within the tenfold time allowance;
- full-dimensional asphere coordinates and sum/maximum boundary models;
- ongoing original-start comparisons across privately supplied optical
  structures, with inputs, settings and numerical outcomes kept outside this
  repository.

Not yet established:

- an advantage across the customer lens set;
- equivalence between GUI and API merit evaluation;
- general superiority over a commercial optical optimizer.

See [direct worker usage and validation limits](docs/zemax-worker.md).
Current work compares constraint models and coordinates on the supplied lenses
with their actual variables, merit settings and constraints preserved. Mathematical
mechanisms and current limits are recorded in [research state](docs/research-state.md).
The first completed [coordinate-policy experiment](docs/coordinate-policy.md)
charges feature acquisition and excludes whole families from their own fit.
It does not improve on a fixed coordinate choice and is not a default optimizer.

## Start here

For a coding or research agent:

1. [`AGENTS.md`](AGENTS.md)
2. [`docs/research-state.md`](docs/research-state.md)
3. [`docs/research.md`](docs/research.md)
4. [`docs/worker-contract.md`](docs/worker-contract.md)
5. [`docs/experiment-design.md`](docs/experiment-design.md)

Background and external-engine notes:

- [`docs/background.md`](docs/background.md)
- [`docs/external-evaluators.md`](docs/external-evaluators.md)
- [`docs/zemax-characterization.md`](docs/zemax-characterization.md)
- [`docs/references.md`](docs/references.md)

## Quick start

```bash
python -m pip install -e ".[test]"
python -m pytest
python examples/rosenbrock.py
python examples/finite_difference.py
```

## Public and private material

The repository is public. Proprietary lens files, optical-engine binaries, licenses, credentials, private merit-function settings and private benchmark results do not belong here. Keep them in a controlled workspace and connect them through an evaluator adapter.
