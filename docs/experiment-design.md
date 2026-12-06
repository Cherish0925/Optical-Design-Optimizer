# Experiments

## Comparison unit

The irreducible comparison is one initial lens state optimized by two methods under the same optical definition:

$$
(x_0,\text{variables},L,U,\text{merit})
\xrightarrow{\text{method}}
(x_{\mathrm{final}},F_{\mathrm{final}}).
$$

Keep fixed:

- the initial lens file and configuration;
- variable identities and bounds;
- merit operands, targets and weights;
- optical-engine version;
- stopping interpretation;
- available CPU resources where time is compared.

## Quantities to report

For every run record:

- initial and final merit;
- final variable vector or final lens artifact in the controlled workspace;
- termination reason;
- wall time;
- optimizer CPU time;
- residual-vector evaluations;
- native Jacobian evaluations;
- Jacobian requests;
- ray-trace or operand failures;
- the exact method settings.

Aggregates across lenses should show the distribution, not only the average. Report how often each method wins, the size of the merit difference, and whether any method reaches a different lens basin.

## Finite-difference coordinates

Pass physical coordinate scales through `step_scale` when variable units differ.
For a positive scale `s[i]`, the requested perturbation is

```
h[i] = s[i] * max(minimum_step, relative_step * max(1, abs(x[i] / s[i])))
```

Thus `minimum_step` is measured in `x / s` when scales are supplied. Without
`step_scale`, it retains its absolute meaning in the original coordinates
(equivalently, every `s[i]` is one). The returned Jacobian always differentiates
with respect to the original `x`. Transforming `x`, `s` and bounds by the same
positive unit conversion preserves the physical perturbations, subject to
floating-point precision.

The minimum describes the requested step: a bound can shorten it, and a request
below floating-point spacing uses the nearest representable point inside the
bound. Difference formulas use the actual point separations, including unequal
spacing after rounding. Fixed variables retain zero Jacobian columns.

The caller must select physically meaningful scales, including for initially
zero coefficients. This mechanism neither infers an aperture nor selects an
asphere representation. In particular, `paired_retracted.py`'s fallback
`max(abs(x0), 1e-3)` is not a physical scale for arbitrary optical variables;
provide `--step-scale-file` for such cases. Customer-specific scales still need
to be derived from readable lens definitions and verified against the evaluator.

### Experimental local-response intervals

`FiniteDifferenceOptions(response_scaled=True)` optionally shortens intervals
after the first ordinary numerical Jacobian. In the current coordinates `q`,
with physical scales `s` and the method's relative step `eta`, it requests

```
h[j] = eta * min(max(abs(q[j]), s[j]),
                 norm(r_primary(q)) / norm(J_previous_fresh_primary[:, j]))
```

`J_previous_fresh` is the previous completed measured Jacobian, which can be
from a different point. Its column norms are retained before returning the
matrix to the solver, so secant updates cannot enter this rule. The numerator
uses the current centre residual through the existing cache. A zero primary
residual norm or zero measured column retains the ordinary geometric interval.
This adds no centre or side evaluations to the chosen difference stencil.

`primary_residual_count=m` selects the leading `m` residual rows for **both**
norms; omitted means every row. Callers appending auxiliary observations must
exclude them explicitly. In `paired_retracted.py`, `--fd-response-scaled` does
this using the original native residual count, including weighted constraint
rows, before any observations are appended. With `--coordinates`, the rule
and recorded intervals are in the supplied solver coordinates. It does not
change native variables, weights, constraints or trial acceptance.

The response interval overrides `minimum_step`; that geometric minimum could
otherwise erase the intended shortening. The generic `jacobian(x,
absolute_steps=h)` API similarly accepts finite nonnegative absolute intervals
and overrides both automatic rules. Bounds may shorten them and floating-point
spacing may enlarge them. A zero/underflowed request uses the nearest bounded
representable neighbours, and every stencil uses the actual separations.
`last_requested_steps` exposes a copy of the pre-bound, pre-rounding intervals.
The experiment saves this vector as `finite_difference_steps` in its initial
and last model NPZ files, together with `finite_difference_primary_residual_count`.

Under positive diagonal variable-unit changes, scaling `q`, `s` and bounds
together scales these intervals by the same factors. Uniform nonzero residual
scaling cancels between numerator and denominator. General rotations, changing
relative weights and adding residual rows need not preserve the rule. Physical
scales are still caller inputs; the first Jacobian is not corrected in place.

This is an experimental local-response scaling heuristic, not a noise-optimal
difference formula or new optimization theory. A stale or aliased previous
Jacobian can misestimate the interval; near a zero residual, small differences
can be dominated by evaluation noise or export precision. No error estimator,
step search, extra probes or convergence guarantee is implied. Defaults remain
unchanged, and optical improvement requires a separate native comparison.

## Three stages

### 1. Evaluator fidelity

The worker must reproduce the GUI's initial merit and default local-optimization result from the same file. Until this is true, algorithm comparisons are ambiguous.

### 2. Reference solver

Run the repository DLS/LM baseline through the same evaluator. This establishes how much of the gap is explained by a clean public implementation and where it fails.

### 3. Research methods

Change one mathematical representation at a time: metric, damping, feasible geometry, subspace, derivative policy or trajectory policy. Each change should answer a specific question and be compared against both the repository reference and the commercial reference.

## A short trial before a derivative refresh

The optional `paired_retracted.py --half-step-trial` tests one contracted point
after a finite full-step rejection. It is intended for expensive derivatives:
a failed long step can have a descending half step even when the current
direction remains useful. Levenberg–Marquardt with line search is an established
approach; see [Yuan's survey, Algorithm 3.1](https://lsec.cc.ac.cn/pub/home/yyx/papers/2011NACO.pdf).
This option is a bounded experiment, not a new convergence theorem.

The existing acceptance test is applied at `x+p/2`, using the original native
residual and the composite model at `p/2`. Hinge activity is recomputed at that
point. Only an actual decrease with positive predicted decrease and their
existing minimum ratio is accepted. Acceptance of a contracted point retains
the full-step rejection's damping contraction, rather than enlarging the next
step from the short-point ratio. If the rejected full step used a reused
Jacobian, the ordinary derivative refresh is retained at the accepted shorter
point. A fresh-Jacobian rejection does not itself demand another derivative
sweep. A failed half trial leaves the ordinary refresh/damping path intact.
A successful full trial adds no calls. The trace records whether each step's
Jacobian was freshly evaluated, so accepted short steps cannot hide long reuse.

The experiment is off by default, uses at most one additional forward call per
finite rejected trial, and respects the existing evaluation/time allowance.
Failed forward calls count. It currently applies to ordinary/composite least
squares without equality retraction or the separate curvature experiments.
If insufficient time remains for the refresh, the accepted shorter point is
retained as the result. Complete original-start optical comparisons must
determine whether this use of already evaluated descent improves final MF at
matched cost.

## Public problems

`paired_retracted.py --minimum-model-agreement` exposes the standard trial
admission threshold on actual/predicted reduction. The default remains
`1e-4`. The same threshold applies to full and half trials, and continuation
retains it. A fixed `0.1` control tests whether committing a poorly predicted
decrease changes the basin reached; it changes no lens, derivative, initial
radius or damping update. This is a classical acceptance control, not a new
method or a demonstrated improvement. Compare original-start outcomes and
all work across optical families before changing a default.

Use analytic and public nonlinear least-squares problems to isolate mathematics, especially invariance, rank deficiency, bounds and derivative cost. Do not optimize the public suite at the expense of real optical behavior.

## Claims

A claim about optical improvement requires real optical evaluations. A claim about a general mathematical property requires problems outside one private lens family. State the domain supported by the result.
