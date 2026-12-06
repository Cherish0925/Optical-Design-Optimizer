# Residual units and weak composite directions

The existing composite model is mathematically covariant under a common
change of objective-residual units. Its QP stopping test need not be. Moreover,
normalizing the common residual scale leaves weak response directions in the
constraint matrix. An exact inactive-penalty least-squares certificate addresses
one case. A separate optional representation below also covers active hinges
when the reduced augmented smooth operator has full numerical column rank.
The original optical residual, constraints and nonlinear acceptance rule stay
unchanged. No full-trajectory optical improvement is established by these
subproblem calculations.

## The existing representation

For physical step `p`, positive diagonal column metric `D`, and `y=D p`, write

```
L(y) = 1/2 ||J_s D^-1 y + r_s||² + lambda/2 ||y||²
       + 1/2 ||K D^-1 y||²
Phi(y) = L(y) + 1/2 sum_b a_b² H_b(v_b + G_b D^-1 y)²
C D^-1 y = -c
```

`H_b` is the original sum of positive parts or maximum with zero. `K` is an
optional existing curvature factor; it is omitted when absent. Raw primitive
observations supply `v_b,G_b` and do not become objective residuals. Hinge signs
remain in the original residual; their squares permit nonnegative QP slacks.

The current QP uses smooth auxiliary residuals and weighted primitive/group
slacks, avoiding explicit normal equations. Under a common multiplier `alpha>0`,
the same physical problem has

```
r_s' = alpha r_s,       J_s' = alpha J_s,
a_b' = alpha a_b,       K' = alpha K,
D' = alpha D,          lambda' = lambda.
```

Physical primitives and their thresholds stay fixed. The exact physical step
is unchanged and the model cost is multiplied by `alpha²`. If `D` is instead
held fixed, the corresponding damping is `lambda'=alpha² lambda`; retaining
both the old metric and old damping would change the mathematical step.
Historical column scales must transform together with current scales.

When equality rows use the same multiplier, all current QP variables and finite
right-hand sides multiply by `alpha`, while `P` and `A` remain unchanged.
Equality units can also be changed independently: multiplying both `C` and `c`
by a nonsingular positive diagonal row scaling preserves the same feasible set.
Raw zero-weight observation rows need their own physical-unit transformation,
not an indiscriminate multiplication with the objective residuals.

The [OSQP stopping test](https://osqp.org/docs/solver/index.html) adds a fixed
absolute tolerance to relative primal and dual tolerances. Both KKT residuals
scale with the transformed variables, while that absolute term does not. A
small dual residual in a weak direction also gives no small-step-error bound:
for a quadratic Hessian `H`, the error is `H^-1 g`, not the unscaled gradient
`g`. The internal proximal parameter is distinct from the optical LM damping;
see the [solver settings](https://osqp.org/docs/interfaces/solver_settings.html).

Dividing every residual-unit variable and finite right-hand side by a common
homogeneous scale makes the QP invariant to that common unit multiplier. It
does not remove a weak column or near-null direction. In the saved reflected
model, this normalization alone reaches 100,000 iterations without solving,
whereas the unnormalized representation stops early with a tiny physical step.
The two observations are compatible.

## Exact lower bound and shifted whitening

Use QR compression of the smooth block, then form its augmented least-squares
operator, without a normal matrix:

```
M = [J_s D^-1; sqrt(lambda) I; K D^-1]
b = [r_s; 0; 0]
E = C D^-1.
```

Let `y_s` minimize `||M y+b||²/2` subject to `E y=-c`. Every hinge square is
nonnegative, so `L(y_s)` is a lower bound on the composite optimum. If every
nonzero-weight hinge is zero at `p_s=D^-1 y_s`, this feasible point attains
the lower bound and is an exact composite minimizer. This certificate does
not predict acceptance by the nonlinear optical evaluator.

For the active case, let `Z` have orthonormal columns spanning `ker(E)` and
take a thin SVD

```
M Z = U Sigma V^T,       T = V Sigma^-1.
```

This inversion requires full column rank. At the constrained smooth minimum,
`(M Z)^T (M y_s+b)=0`. Therefore, for every tangent vector `t`,

```
y = y_s + Z T t
L(y) = L(y_s) + 1/2 ||t||².
```

Let `h_b=a_b H_b(v_b+G_b p_s)` and `mu=||h||`. The inactive case `mu=0` was
already resolved. Otherwise put `t=mu w`, and divide all weighted slacks by
`mu`. Define

```
d_b = a_b (v_b+G_b p_s) / mu
B_b = a_b G_b D^-1 Z T.
```

The same composite minimizer is obtained from

```
minimize    1/2 ||w||² + 1/2 sum_b nu_b²
subject to  zeta_b >= d_b+B_b w,       zeta_b >= 0,
            nu_b = sum(zeta_b)         for a sum group,
            nu_b >= every zeta_bj      for a maximum group.

p = p_s + mu D^-1 Z T w.
```

The omitted objective is exactly the constant `L(y_s)`, and the QP objective
is multiplied by `mu²` in original units. The Hessian is `diag(I,0,I)` and the
linear objective is zero. All equality constraints hold through the nullspace;
all soft hinges retain their original coefficients, primitives and aggregation.
No positive-part terms are replaced by separate squares or hard bounds.

Under the common objective-unit transformation, `M,Z,T,p_s,B_b` remain the same,
`y_s,mu` multiply by `alpha`, and `d_b` remains the same. Thus the final QP is
unchanged and maps to the same physical step. Equality rows are normalized
before rank determination, so their arbitrary units do not control this map.

## Numerical scope

`experiments/whitened_composite.py` implements this as an independent optional
prototype. It is not wired into the solver default. The original `eps_abs` and
`eps_rel`, both `1e-9`, remain unchanged. A unique equality-determined point is
returned directly. Inconsistent equalities or a numerically rank-deficient
reduced augmented operator return no transformed proposal; the caller retains
the original constrained QP. No singular value is floored and no unresolved
null direction is removed from the original model. This includes `lambda=0`:
full-rank reduced models are supported; rank-deficient ones retain the old path.

Whitening does not guarantee that a large nonlinear trial is valid or useful.
Large active-constraint coefficients and cancellation when returning from
`p_s+mu D^-1 Z T w` can still matter. Saved multi-variable active models and full
optical trajectories are separate tests of those questions. The outer optimizer
also has stopping thresholds and a small-column fallback that are separate
from this QP representation; this note does not establish invariance of the
entire optimizer under arbitrary unit changes.

The explicit `run_optiland.py --whiten-active` experiment preserves the exact
`7554bd1` inactive-certificate calculation first. Only the remaining active
branch calls the transformed solver. If that map is unavailable, the complete
original QP remains. The initial implementation repeats the small smooth QR/SVD
preparation inside the independent module; that work is included in optimizer
wall time, with certificate and whitening time recorded separately. It is not
an uncounted oracle or a change to the optical evaluation budget.

The native entry points `paired_retracted.py` and `run_native_campaign.py`
accept the same explicit `--inactive-ls` and `--whiten-active` options. Existing
validated primitive definitions and coordinate maps remain problem inputs.
Without a supplied composite model, ordinary least squares remains the
existing path. Defaults do not enable either change.

Native reports retain the full-precision scalar merit returned with each
accepted forward evaluation, without making additional optical calls. They
record accepted states at 1, 2, 5 and 10 times the freshly measured native DLS
duration; an evaluation completed after a boundary cannot enter that prefix.
Final scalar verification and total elapsed work remain separate. A native
comparison can use the unchanged common settings:

```sh
python experiments/paired_retracted.py \
  --command-file worker-command.json --lens 'C:/research/source.zmx' \
  --output results/whitened --penalties penalties.json \
  --step-scale-file physical-scales.json --cores 16 \
  --reference-time-multiplier 10 --iterations 100000 --evaluations 1000000 \
  --damping .001 --jacobian-policy secant --half-step-trial \
  --fd-method forward-first --fd-relative-step 6.055454452393343e-6 \
  --fd-response-scaled --fd-domain-contraction --whiten-active
```

For an ablation after this same reference, pass its completed native reference
record through `--reference-result`; do not substitute a different machine's
native duration or modify the original merit to accommodate the candidate.

## Discriminating calculations

Take `delta=1e-7`, `lambda=1e-15`, historical `D=1`, and smooth residual
`delta*(p-1)`. Three original soft residuals give independent closed forms:

| Soft residual | Exact physical step |
| --- | --- |
| `delta*[p-.2]_+` | `1.2*delta²/(2*delta²+lambda)` = 0.5714285714 |
| `delta*([p-.05]_+ + [2p-.1]_+)` | `1.45*delta²/(10*delta²+lambda)` = 0.1435643564 |
| `delta*max(0,p-.05,2p-.1)` | `1.2*delta²/(5*delta²+lambda)` = 0.2352941176 |

The existing QP returns approximately `4e-8` at the original units while
reporting solved. Multiplying all objective units and `D` by `1e6` instead
reaches its iteration limit. Common residual normalization also reaches that
limit on these weak-response examples. The shifted formulation reproduces
the closed forms in 75--100 iterations across multipliers `1e-6,1,1e6`, with
maximum absolute step error `2.3e-12` in the initial calculation.

A two-variable example adds the unchanged hard equation `p1+p2=.3`, the first
hinge above, and damping on both coordinates. Its exact solution is

```
p1 = (1.2*delta²+.3*lambda)/(2*delta²+2*lambda),
p2 = .3-p1.
```

The tests vary objective units and equality units independently, preserve a
zero-damping full-rank case, exercise raw observation rows and a curvature
factor, and retain a rank-deficient direction resolved only by a soft hinge.
These checks establish the stated local algebra, not better optical endpoints.

Three saved 12-ring, variable-asphere models provide a larger active-constraint
check. They use the same original `D`, `lambda`, variables and spacing penalties
for each method. All hinge residuals are reconstructed against the saved vector
before solving. The entire comparison uses zero additional optical forwards.

| Saved model, state 3 | Original QP damped cost | Shifted QP damped cost | Original / shifted iterations | Total subproblem seconds, original / shifted |
| --- | ---: | ---: | ---: | ---: |
| Tessar 003 | 4.05290012355e-9 | 4.05288563709e-9 | 50 / 225 | 0.0228 / 0.0226 |
| Tessar 004 | 4.00755312167e-9 | 3.93839058186e-9 | 3050 / 200 | 0.0185 / 0.0158 |
| Double Gauss 003 | 3.78550572555e-10 | 3.78003321139e-10 | 275 / 200 | 0.0222 / 0.0219 |

For Tessar 004, the original-coordinate scaled gradient infinity norm falls
from `2.44e-10` to `8.65e-15`; its norm in the smooth-whitened coordinates falls
from `1.30e-5` to `7.72e-12`. All three models use single-primitive spacing hinges,
so these are gradients of the actual damped composite model at the returned
step. Raw OSQP residuals from differently transformed QPs are not comparable
without their coordinate maps.

Common residual normalization alone reaches the iteration limit on Tessar 004,
returns solved-inaccurate after 100,000 iterations on Tessar 003, and leaves the
Double Gauss model cost unchanged. This separates a change of units from a change
of directional conditioning. Timings are single local CPU observations and are
not a throughput benchmark. None of these lower local model costs establishes
a better nonlinear lens.
