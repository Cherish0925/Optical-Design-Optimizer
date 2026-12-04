# Optical Design Optimizer

High-performance local optimization for optical design.

The project studies the update law

[
(x_k, r_k, J_k, L, U, h_k) mapsto Delta x_k
]

for optical merit-function minimization, with the evaluator kept separate from the optimizer. A lens engine supplies residuals, the merit function, Jacobians, variables, and bounds; this repository decides how the variables should move.

## Problem

We consider weighted nonlinear least squares

[
min_{L le x le U} F(x), qquad
F(x)=rac12 r(x)^	op W r(x).
]

Classical optical local optimization is built around damped least squares / Levenberg–Marquardt. The short formula is not the difficult part. Performance is determined by the geometry around it: variable scaling, damping, rank deficiency, bounds, step length, model trust, Jacobian cost, and the interaction among strongly coupled optical variables.

The research target is therefore a stronger **optical local optimizer**, not a larger collection of heuristics and not a generic benchmark score.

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

Evaluators and optimizers are independent. The same optimizer can be driven by an analytic problem, a public nonlinear least-squares problem, a Zemax worker, or a proprietary optical SDK without changing its mathematics.

## Research direction

The first baseline is a numerically stable scaled DLS/LM implementation. Research then concentrates on the variables that can materially change optical-design performance:

- the metric in which a step should be small;
- when the local linear model is trustworthy;
- how damping and step length should respond to actual reduction;
- how bounds alter the admissible geometry;
- how to treat weak, redundant, or strongly coupled directions;
- when a new Jacobian is worth its cost;
- whether a low-dimensional subspace contains most useful optical motion;
- how real lens trajectories differ from textbook least-squares problems.

Public nonlinear least-squares problems are auxiliary instruments. Claims about optical design must ultimately come from real optical merit functions and real lens trajectories.

## Repository layout

```text
src/optical_design_optimizer/
    problem.py              evaluator and result types
    optimizers/
        dls.py              scaled damped least squares baseline
    evaluators/
        analytic.py         analytic residual/Jacobian adapter

examples/
    rosenbrock.py           minimal executable example

docs/
    research.md             scientific target and current hypotheses
```

Adapters for external optical engines belong under `evaluators/`; proprietary binaries, lens files, licenses, and confidential benchmark data stay outside the public repository.

## Status

The repository begins with a clean DLS/LM baseline and a deliberately small evaluator interface. No superiority claim is made from the baseline. Its purpose is to provide a correct reference implementation on which genuinely different update laws can be compared.

## Quick start

```bash
python -m pip install -e .
python examples/rosenbrock.py
```

## License

Apache-2.0.
