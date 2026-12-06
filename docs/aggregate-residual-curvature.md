# Curvature hidden by aggregate optical residuals

A zero-target RMS operand can be written as `r(x)=||q(x)||`, absorbing its
fixed weights and normalization into `q`. This representation preserves the
objective `F=r²/2=qᵀq/2` and gradient. With `u=q/||q||`, however,

\[
J_r^T J_r=J_q^Tuu^TJ_q,
\qquad
J_q^TJ_q-J_r^TJ_r=J_q^T(I-uu^T)J_q\succeq0.
\]

Even if `q` is affine, the scalar residual discards positive curvature from
the Gauss–Newton model. A full-rank collection of aggregate rows need not
recover that curvature. This provides a precise hypothesis for small steps
and poor trial predictions without claiming access to a vendor's internal
wavefront samples or changing its merit definition.

## Measured derivative secants

The optional `paired_retracted.py --derivative-curvature` experiment retains
the exact original residuals and learns the omitted Hessian term from successive
independently measured Jacobians. This is an established structured secant
idea, used by the NL2SOL family, rather than a newly invented optimization
principle. See the structured-secant equations in
[this Rice University treatment](https://repository.rice.edu/bitstreams/06c950b4-2d19-4636-a39f-33a27c8d8e02/download).

For measured states `a,b`, the interpolation condition is

\[
S(x_b-x_a)=(J_b-J_a)^Tw_b.
\]

For ordinary least squares `w_b=r_b`. In the existing constrained composite
model, weights retain the equality multipliers and smooth primitive contributions;
composed hinge rows and auxiliary observations are not additional objective rows.
This is distinct from the older scalar-memory experiment, which fitted only
one quadratic-form value from a trial's residual error.

In the current column metric `D`, set `s=D(x_b-x_a)` and
`y=D^{-1}(J_b-J_a)^Tw_b`. The symmetric minimum-Frobenius-change (PSB) update is

\[
e=y-Ss,\qquad
S_+=S+\frac{es^T+se^T}{s^Ts}
       -\frac{e^Ts}{(s^Ts)^2}ss^T.
\]

The implementation normalizes `s` before evaluating this formula. A change
of physical units also transforms `D`, preserving the interpolation. A change
of the column metric transforms the stored matrix by congruence. Derivative
arrays are copied before the ordinary residual secant update can mutate them.
Only fresh finite-difference or native derivatives supply an observation;
reusing a residual secant Jacobian does not create curvature evidence.

The convex subproblem uses the positive spectral part as an added quadratic
factor; the stored symmetric interpolant retains both signs. Full and contracted
trial predictions include this factor, and native evaluation still decides
acceptance. This clipping need not retain the secant equation in the step model.
The experiment requests no derivative solely for curvature: the chosen existing
Jacobian policy determines all measured derivatives and their actual costs.

This first experiment does not combine with scalar curvature interpolation,
primitive probes, nonmonotone motion or soft-observable retraction. Its extra
matrix and derivative snapshots are not yet part of continuation snapshots.
The unchanged ordinary/composite path remains the default.

## Interpretation

An analytic nonzero aggregate problem, `r=sqrt(1+25x²+y²)`, tests the mechanism:
its objective is a positive quadratic but its scalar Gauss–Newton matrix has
rank one. Unit and work tests establish the interpolation and unchanged
objective. Native comparisons determine whether this approximation transfers
to optical problems. Long intervals between measured Jacobians, derivative
noise, changing residual weights and negative curvature can make it inaccurate;
the analytic example alone establishes no native performance advantage.
