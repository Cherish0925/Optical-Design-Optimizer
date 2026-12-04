# Research program

## Objective

Develop a local optimizer for optical design that reaches lower merit values at competitive computational cost on real lens-design problems.

The mathematical interface is

$$
(x,r,J,L,U,h)\mapsto\Delta x,
$$

with

$$
F(x)=\tfrac12\|r(x)\|^2,
\qquad
L\le x\le U.
$$

The evaluator owns optics: lens loading, ray tracing, merit operands, derivatives, variables and constraints. The optimizer owns the update. This division lets one mathematical method run against analytic problems, public nonlinear least-squares problems, Zemax or another optical engine.

## Why DLS is the reference

Damped least squares / Levenberg–Marquardt uses the least-squares structure directly:

$$
\min_p\|Jp+r\|^2+\lambda\|Dp\|^2.
$$

Imaging merit functions often contain many weighted error terms and fewer design variables, so this is a strong starting point. The formula alone does not explain industrial performance. The open variables are the metric $D$, damping, step length, bounds, weak and redundant directions, derivative cost, model fidelity and basin selection.

DLS defines a reference family, not a limit on the research.

## Questions with high leverage

### What is the natural geometry of optical design space?

Radius, thickness, glass, conic terms and high-order asphere coefficients can occupy very different scales. A useful optimizer should respond to physical changes rather than arbitrary units. Column norms of $J$ provide one local geometry; they are not assumed to be sufficient.

### When is the local model trustworthy?

The linear residual model is

$$
r(x+p)\approx r(x)+Jp.
$$

The difference between predicted and actual reduction contains information about curvature, model validity and useful step scale. A stronger method should use that information without turning every failure type into a new special case.

### Which subspace contains useful optical motion?

Strong coupling can make coordinate-wise changes misleading. Singular directions, structured variable groups, low-rank trajectory history or a learned local subspace may expose movement that scalar damping cannot represent.

### What information is worth its cost?

A Jacobian can be much more expensive than a residual vector. Recompute, reuse, low-rank update and numerical differentiation should be chosen according to measured optical cost and the rate at which the local map changes.

### What determines the basin reached?

Two methods with similar local convergence can finish in different lens forms. Initial scale, accepted path, temporary merit increase and coordinated movement may matter more than asymptotic order. Real lens trajectories must answer this question.

### Is one fixed update law the correct object?

Commercial methods exhibit complementary strengths across problem structures. A single immutable formula may be less natural than a compact optimizer whose geometry changes according to observable local structure. This is a hypothesis to investigate, not a license to concatenate many solvers.

## Zemax as an observable reference

With a licensed Windows worker, OpticStudio can be treated as an observable map

$$
\mathcal Z:(x,\text{lens state},\text{merit settings})\mapsto x_{\mathrm{final}}.
$$

Controlled changes of variable units, bounds, weighting, starting point and conditioning can reveal the effective invariances and failure regions of the commercial optimizer. The aim is an independently derived update law with better optical outcomes, not reproduction of private implementation details.

## What counts as progress

A result matters when it:

- improves final merit or cost on real optical problems;
- reveals a relation that predicts optimizer behavior;
- removes a necessary assumption;
- explains several failures with one mathematical structure;
- eliminates a broad class of methods;
- opens a qualitatively stronger route.

Parameter sweeps, renamed modules, benchmark-specific exceptions and additional code do not count by themselves.

## Current foundation

The reference solver uses an augmented least-squares solve, Marquardt-style column scaling, an active/free split at box bounds, scaled projected-gradient stopping and damping updates from actual versus predicted reduction.

The finite-difference evaluator is bounds-aware and records every underlying residual evaluation. This matters when the external engine does not expose a native Jacobian.

The reference implementation is intentionally replaceable. A better representation should replace it rather than accumulate around it.
