# Zemax behavior characterization

Zemax is useful here as an observable reference optimizer. The most valuable question is not which private implementation detail it contains, but which mathematical behavior makes its optical trajectories strong.

With ZOS-API available on a licensed Windows worker, characterize the effective map

$$
\mathcal Z:(x,\text{lens},\text{merit settings})\mapsto x_{\mathrm{final}}
$$

and, where the API exposes enough intermediate state, the local update behavior.

## Experiments with high information value

### Variable reparameterization

Represent the same physical degree of freedom in different units,

$$
x = S y,
$$

with diagonal $S$ spanning several orders of magnitude. Compare the physical trajectories after transforming back. This directly probes whether the optimizer is close to unit-invariant and constrains the effective scaling metric.

### Merit scaling and weighting

Scale residual groups or merit-function weights while preserving the location of the physical optimum. The response distinguishes a raw-gradient policy from a Gauss–Newton/DLS policy whose damping is tied to $J^\top J$, and reveals how strongly weighting influences step geometry rather than only the objective.

### Weak and redundant directions

Construct or select lens states in which two variables have nearly dependent sensitivities. Follow how the optimizer moves as the smallest singular value of $J$ changes. This exposes whether useful behavior comes from truncation, damping, variable scaling, or another treatment of near-rank structure.

### Active bounds

Move a solution toward a thickness, curvature, or other admissible bound and compare trajectories before and after the bound becomes active. This separates penalty-like behavior from projection, active-set, reflective, or other feasible-set geometry.

### Starting scale and basin selection

Run identical lens forms from controlled perturbations of the same starting design. Record final merit, final variables, runtime, and the basin reached. Local convergence speed and basin quality are different properties; a method can be faster locally yet consistently land in a worse lens form.

### Jacobian economics

When comparable information is available, measure how much progress is obtained per expensive derivative evaluation rather than per outer iteration. This is especially important when an external optical engine makes Jacobian calls much more expensive than residual evaluations.

## Model fitting

Candidate explanations should remain small. Examples are

$$
(J^\top J + \lambda D^\top D)p=-J^\top r,
$$

a trust-region form

$$
\min_p \|Jp+r\|^2
\quad\text{s.t.}\quad
\|Dp\|\le \Delta,
$$

or a low-dimensional/subspace variant.

A candidate is useful when one set of state variables predicts behavior across several structurally different experiments. Adding a separate rule for every lens teaches little.

## Research use

The characterization has two outputs:

1. identify which parts of commercial behavior already explain the performance gap;
2. expose regimes where the commercial update is systematically weak.

The second output is the more valuable one. It turns the commercial optimizer from a score to beat into a source of precise research questions for an independently designed optical optimizer.
