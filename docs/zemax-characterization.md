# Zemax behavior characterization

Zemax is an observable reference optimizer. The useful scientific question is which mathematical behavior makes its optical trajectories strong and where that behavior is systematically limited.

Treat the commercial optimizer as

$$
\mathcal Z:(x,\text{lens},\text{merit settings})\mapsto x_{\mathrm{final}}.
$$

Use only information exposed by ordinary software operation and ZOS-API. The purpose is independent mathematical understanding and a stronger optimizer, not binary-level reproduction.

## Variable reparameterization

Represent the same physical degree of freedom in different units,

$$
x=Sy,
$$

with diagonal $S$ spanning several orders of magnitude. Transform trajectories back to physical coordinates. This constrains the effective scaling metric and reveals whether unit changes alter basin selection.

## Merit weighting

Scale residual groups or operand weights while preserving the intended physical optimum. The response distinguishes raw-gradient behavior from a least-squares geometry tied to $J^\top J$ and shows whether weighting changes only the objective or also the effective step metric.

## Weak and redundant directions

Use lens states in which variables have nearly dependent sensitivities. Follow behavior as the smallest singular value of $J$ changes. This separates damping, truncation, scaling and other treatments of near-rank structure.

## Active bounds

Move a solution toward a thickness, curvature or other admissible bound. Compare trajectories before and after the bound becomes active. This reveals the effective feasible-set geometry.

## Starting state and basin

Run controlled perturbations of one lens form. Record final merit, variables and time. Local convergence speed and basin quality are different properties.

## Derivative economics

Measure progress per residual evaluation, native Jacobian evaluation and wall time. A method that uses fewer outer iterations can still be more expensive if each derivative is costly.

## Candidate explanations

Keep candidate models small, for example

$$
(J^\top J+\lambda D^\top D)p=-J^\top r
$$

or

$$
\min_p\|Jp+r\|^2
\quad\text{s.t.}\quad
\|Dp\|\le\Delta.
$$

A candidate is useful when one set of state variables predicts behavior across several structurally different experiments. A separate rule for every lens teaches little.

## Research output

The characterization should identify:

1. which public mathematical ingredients explain the observed commercial behavior;
2. which optical structures remain poorly handled;
3. what independent update representation could improve those structures.
