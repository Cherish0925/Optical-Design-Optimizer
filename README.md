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

where the evaluator returns an already weighted residual vector. If an optical engine uses a different scalar normalization, its adapter must preserve the engine's physical merit while exposing a consistent residual representation.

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

The [public optical report](docs/optiland-results-20261206.md) records 126
comparisons across 42 fixed starts in 14 Optiland prescriptions. At 1,500
forward calls, the structured method obtains 18 lower merits and six practical
ties against SciPy TRF on the first 24 starts. The additional time-limited
comparisons expose regressions and numerical failures. Focal coordinates,
hybrid derivatives and a learned initial choice have mixed or negative transfer;
the report retains those outcomes and their costs.

Two later experiments add 36 [soft-observable runs](docs/observable-retraction.md)
and 27 [aspheric-variable runs](docs/asphere-comparison-20261206.md). The latter
uses 12 pupil rings and separate 24-ring verification: physical structured LM
wins six starts and loses three against TRF, while sag/slope coordinates win
four and lose five against physical coordinates. The three losses have very
small absolute singlet errors but materially higher computation cost. The
first 189 processes use 226,594 optimization forward evaluations. A further
[six reflected-path runs](docs/reflected-path-comparison.md) add one two-mirror
family: structured LM loses all three starts to TRF, including a 29.8% merit
regression with 28.17 versus 21.70 micrometres RMS spot. The 195 completed
processes use 235,594 optimization forwards. Repeated methods and starts are
distinct from independent designs; general superiority over Zemax remains
unestablished.

A further 66 [averaged-reference runs](docs/nonmonotone-motion.md) permit
bounded temporary merit increases while retaining the best lens. Across 33
matched starts they give nine wins, six losses and 18 ties against the original
method, with 11.6% more forward work. The best variable-Tessar gain is 10.24%;
all three retrofocus starts regress. The default remains monotone. These
completed comparison campaigns total 261 processes and 312,107 optimization
forwards; the separate learning and same-state probes are counted in their
own reports.

A second [learned decision experiment](docs/jacobian-refresh-choice.md) forks
the exact solver state to compare Jacobian refresh with reuse. It acquires 56
paired labels from 60 requested state slots, charging 25,018 optical forwards.
The family-excluded predictor and its frozen reflected-family transfer do not
improve on reuse. Exact continuation is verified; this one-action supervised
experiment does not establish a learned multi-step optimizer.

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
