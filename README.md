# Optical Design Optimizer

High-performance local optimization for optical design.

This project studies the update law

$$
(x_k,r_k,J_k,L,U,h_k) \mapsto \Delta x_k
$$

for optical merit-function minimization. A lens engine supplies residuals, merit values, Jacobians, variables, and bounds; this repository decides how the variables should move.

## Problem

We consider weighted nonlinear least squares

$$
\min_{L\le x\le U} F(x),
\qquad
F(x)=\frac12 r(x)^\top W r(x).
$$

Classical optical local optimization is built around damped least squares / Levenberg–Marquardt. The short formula is not the difficult part. Performance is determined by the geometry around it: variable scaling, damping, rank deficiency, bounds, step length, model trust, Jacobian cost, and strongly coupled optical variables.

The research target is a stronger **optical local optimizer**, not a larger collection of heuristics and not a generic benchmark score.

## Design

```text
lens / optical state
        |
        v
+-------------------+
| OpticalEvaluator  |  x -> residual, merit, Jacobian, bounds
+-------------------+
        |
        v
+-------------------+
| LocalOptimizer    |  (x,r,J,bounds,history) -> step
+-------------------+
        |
        v
    new design
```

Evaluators and optimizers are independent. The same optimizer can run against an analytic problem, a public nonlinear least-squares problem, a Zemax worker, or another optical engine without changing its mathematics.

## Research direction

The first baseline is a numerically stable scaled DLS/LM implementation. Research concentrates on variables that can materially change optical-design performance:

- the metric in which a step should be small;
- when the local linear model is trustworthy;
- how damping and step length should respond to actual reduction;
- how bounds change the admissible geometry;
- how to treat weak, redundant, or strongly coupled directions;
- when a new Jacobian is worth its cost;
- whether a low-dimensional subspace contains most useful optical motion;
- how real lens trajectories differ from textbook least-squares problems.

Public nonlinear least-squares problems are auxiliary instruments. Claims about optical design must ultimately come from real optical merit functions and real lens trajectories.

## Current baseline

The reference solver computes

$$
\min_p \|Jp+r\|^2 + \lambda\|Dp\|^2
$$

through an augmented least-squares system rather than explicitly forming $J^\top J$. It uses Marquardt-style column scaling, a scaled projected-gradient stopping quantity, an active/free split at box bounds, and damping updates from actual versus predicted reduction.

The baseline is deliberately small. It exists to make stronger update representations measurable; it is not presented as a new optical-design result.

## Repository layout

```text
src/optical_design_optimizer/
    problem.py
    optimizers/
        dls.py
    evaluators/
        analytic.py

examples/
    rosenbrock.py

tests/
    test_dls.py

docs/
    research.md
    external-evaluators.md
    background.md
```

External optical engines belong behind the evaluator interface. Proprietary binaries, lens files, licenses, and private benchmark data are not stored in this public repository.

## Quick start

```bash
python -m pip install -e .
python examples/rosenbrock.py
```

The Rosenbrock example converges from $(-1.2,1)$ to $(1,1)$. Numerical cases in `tests/test_dls.py` cover unbounded nonlinear convergence, an active bound, variable rescaling across eight orders of magnitude, and simultaneous active/free variables.
