# Controlled nonmonotone optical motion

The question is whether a bounded temporary increase of the original optical
objective can lead to a better accepted lens at the same forward-evaluation
cost. Finite-step rejection and a high-merit straight segment to another
endpoint motivate the question; neither establishes that nonmonotonicity helps.

## Reference value and original objective

Write the original objective as `F(x) = ||r_primary(x)||^2 / 2`. Auxiliary
observations do not enter it. Let `P_k > 0` be the existing composite model's
predicted reduction, including the actual trial's half-step contraction when
used. The optional acceptance rule is

```
F(x_trial) < C_k - sigma * P_k,       sigma = 1e-4
Q_0 = 1,                            C_0 = F(x_0)
Q_next = eta * Q_k + 1
C_next = C_k + (F(x_trial) - C_k) / Q_next
```

Only accepted steps update `C` and `Q`. Failed optical calls are rejected and
charged as before. `eta=0` retains the exact existing monotone path. The fixed
candidate uses `eta=.85`, the constant used in the numerical experiments of
[Zhang and Hager (2004)](https://www.math.lsu.edu/~hozhang/papers/nonmonotone.pdf).
Their method uses a weighted reference in line search; this experiment applies
that known reference to the current LM model-decrease acceptance test.
Nonmonotone trust-region methods also predate this work; see
[Toint (1997)](https://doi.org/10.1007/BF02614518). No novelty is claimed for
nonmonotone reference values.

For an accepted step, the update is a convex combination of `C_k` and the new
objective. Consequently,

```
F(x_next) <= C_next < C_k
C_k - C_next > sigma * P_k / Q_next
1 <= Q_next <= 1 / (1-eta)            for 0 <= eta < 1.
```

Thus the reference decreases even when the current optical cost rises. If the
objective is bounded below, the sum of accepted predicted reductions is finite.
This elementary relation does not prove stationarity for the present inexact,
piecewise-smooth optical models or evaluator-domain failures. It also does not
create a direction across a barrier: the proposal mechanism remains unchanged.

## Model quality and the returned lens

The existing ratio `(F_current-F_trial)/P_k` still measures local model quality.
The reference acceptance ratio `(C_k-F_trial)/P_k` is recorded separately.
Historical slack cannot cause the solver to expand a step on the claim that an
uphill trial accurately followed a descending model. Motion admitted only by
the reference retains the ordinary rejection response: multiply damping by
four and, for a reused Jacobian, refresh at the new point. The normal response
to an accurate descending full step and the existing contracted-step response
remain unchanged.

The current trajectory and best accepted incumbent are separate. Each callback
records `x/accepted_mf` for the current point and `best_x/best_mf` for the best
accepted point. The solver returns the incumbent, retaining `terminal_x` and
`terminal_mf`. Budget interruption and strict-time reporting use the same
incumbent ownership; an unaccepted finite-difference probe cannot become a
result. Coordinate adapters transform both current and best vectors.

The candidate supports ordinary/composite least squares. Nonlinear equality
retraction uses an iteration-dependent Lagrangian correction and is outside
this experiment, as are the separate curvature corrections. The default memory
is zero; installed optical workers are unaffected.

## Matched public comparison

Use `run_optiland.py --nonmonotone-memory 0` and `.85` from identical tasks,
with physical coordinates, the same secant/half-step method and a 1500-forward
allowance. All forwards used for differences, failed trials and motion count.
The proposed comparison includes all 24 existing classical starts and nine
variable-asphere starts. Classical objectives retain their original sampling
and focal convention; variable-asphere tasks retain 12-ring optimization and
the corrected vertex-curvature focal definition. Both receive a separate
24-ring endpoint evaluation without solver feedback. These are 33 starts from
reused prescriptions, not 33 independent lens designs.

Keep all outcomes, numerical failures, absolute imaging errors, finer-grid
results and cost. Near-zero singlet merits require their physical scale; a
large ratio between tiny values does not alone establish useful optical gain.
The settings are fixed before these runs and are not selected per lens.
