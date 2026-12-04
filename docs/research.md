# Research program

## Objective

Develop a local optimizer for optical design that reaches lower optical merit values at competitive computational cost on real lens-design problems.

The mathematical interface is

$$
(x,r,J,L,U,h) \mapsto \Delta x,
$$

with

$$
F(x)=\tfrac12\|r(x)\|^2,
\qquad
L\le x\le U.
$$

The evaluator owns optics. It loads the lens, traces rays, evaluates the merit function and residuals, returns derivatives, and writes variables. The optimizer owns the update. Keeping these roles separate lets the same algorithm run against analytic problems, public nonlinear least-squares problems, Zemax, or another optical engine.

## Why DLS is the starting point

Damped least squares / Levenberg–Marquardt exploits the least-squares structure directly:

$$
\min_p \; \|Jp+r\|^2 + \lambda\|Dp\|^2.
$$

This is a strong starting point for imaging optics because optical merit functions contain many weighted error terms and relatively fewer design variables. The formula alone is not the research contribution. Industrial performance depends on the geometry surrounding it: the metric $D$, damping, step length, bounds, weak or redundant directions, Jacobian cost, model fidelity, and the path through multiple local basins.

DLS defines the reference family, not the boundary of the search space.

## Questions that can change the result

### What is the natural metric of optical design space?

Radius, thickness, conic terms and high-order asphere coefficients can live on very different scales. A good optimizer should behave similarly under physically equivalent reparameterizations. Column norms of $J$ are one local metric; they are not assumed to be the final answer.

### When is the local model trustworthy?

The linear model predicts

$$
r(x+p)\approx r(x)+Jp.
$$

The discrepancy between predicted and actual reduction contains information about local curvature and the useful step scale. Additional information is useful only when it changes the reachable design.

### Which subspace contains useful optical motion?

Strong optical coupling can make coordinate-wise reasoning misleading. Singular vectors, low-rank history, active optical groups, or other local subspaces may expose directions that a scalar damping law cannot represent.

### What should be recomputed, and when?

A Jacobian can be far more expensive than a residual evaluation. Derivative freshness is therefore an economic variable. The useful policy may depend on how rapidly the local optical map changes.

### What determines the basin reached by a local optimizer?

Two methods with similar local convergence can end in different lens forms. Initial scale, accepted path, temporary merit increase, and coupled moves may matter more than asymptotic convergence order. Real lens trajectories should decide this question.

## Zemax as a scientific reference

Zemax OpticStudio exposes local DLS through ZOS-API. With a licensed Windows worker it can be treated as an observable optimizer:

$$
\mathcal Z:(x,\text{lens state})\mapsto x'.
$$

Controlled runs can measure final merit, runtime, exposed trajectories, response to variable rescaling, bounds, starting points, and conditioning. The purpose is to understand effective behavior and find stronger update laws.

## What counts as progress

A change matters when it lowers final merit or cost on real optical problems, reveals a relation that predicts optimizer behavior, removes a necessary assumption, explains several failures with one mathematical structure, eliminates a broad class of methods, or opens a qualitatively stronger route.

Parameter sweeps, renamed components, benchmark-specific exceptions, and larger amounts of code do not count by themselves.

## Current foundation

The repository begins with a scaled DLS/LM reference implementation using an augmented least-squares solve. It avoids explicit formation of $J^\top J$, uses Marquardt-style column scaling, separates active and free variables at box bounds, and adapts damping from actual versus predicted reduction.

The stopping quantity is the projected gradient in the same scaled coordinates used by the step. This matters: changing variable units should not change the physical solution merely because a raw-coordinate stopping threshold was crossed earlier.

This implementation is a reference point. New research is expected to replace parts of it when a better representation is found.

## External optical engines

External engines implement the same evaluator contract:

```text
x -> residual(x)
x -> jacobian(x)
bounds -> (L, U)
```

A Windows Zemax worker and proprietary optical SDKs remain separate from this public repository. Their adapters should contain no optimizer logic.
