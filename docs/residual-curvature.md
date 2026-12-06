# Residual curvature after preserving boundary geometry

The smooth least-squares objective has Hessian

\[
\nabla^2 F=J^\top J+\sum_i r_i\nabla^2r_i.
\]

The second term need not become small at a nonzero-residual optical optimum.
With equality constraints, the tangent model also contains
`sum_j multiplier_j * Hessian(c_j)`. The composite model already retains the
positive-part geometry of grouped boundary penalties; its remaining curvature
comes from the smooth optical residuals and nonlinear geometric observations.

`profile_feasible_curve.py` measures actual native MF along a trial direction,
including nonlinear equality correction. `profile_reduced_hessian.py` measures
the omitted Lagrangian curvature in weak singular directions of the scaled
tangent Jacobian. The latter differences a weighted scalar combination of
forward outputs and requires `2*k*k+1` evaluations for a `k`-dimensional model.
The boundary active set is held fixed only for this smooth curvature measurement;
the optimization step still keeps each positive-part operation.

On the current course-lens state, a six-dimensional measurement changes a
previously uphill full step into a descending one. A one-direction correction
and a residual-offset/geodesic-style candidate did not accomplish this. These
are local measurements, not a completed solver improvement or an inexpensive
way to reconstruct a full optical Hessian. The measured correction is mildly
indefinite; the tested convex step uses only its positive eigenvalues.

## Reuse existing evaluations

The experimental `--residual-curvature` option in `paired_retracted.py` learns
directional curvature from trial steps without new forward calls. For actual
displacement `p`, define

\[
y=Dp,\qquad b=2w^\top[r(x+p)-r(x)-Jp].
\]

The weights `w` are the current smooth residuals and equality multipliers.
For an active nonlinear edge feature, its weight is the group residual times
the group's normalization coefficient. Affine center thickness contributes no
smooth curvature. Auxiliary observations remain outside the objective.

The minimum Frobenius-norm change imposing one directional observation is

\[
S_{new}=S+\frac{b-y^\top S y}{(y^\top y)^2}yy^\top.
\]

The subproblem uses the positive spectral part of this interpolant as an
additional squared linear factor, preserving the existing gradient and avoiding
normal equations. Predicted reduction includes this quadratic term. The
interpolant changes coordinates with `D`; it does not gain information merely
because the variable scale changes.

This update fits one new scalar observation and can alter earlier fits. Large
steps, changing residuals and a secant Jacobian can confound curvature with
higher-order or derivative error. Its value must therefore be established by
actual merit and work comparisons. It is optional and does not replace the
current default.

The measured five-second run with this scalar-memory update was slightly worse
than the existing composite method. Its 80-iteration run also returned a higher
MF; the existing trajectory was already better at the same elapsed time.
Thus the directly measured multi-direction correction is useful evidence about
the local model, while this particular inexpensive approximation has not improved
the solver. Neither result establishes transfer to the supplied customer lenses.

This direction is related to established augmented Gauss–Newton methods such as
[NL2SOL](https://ecommons.cornell.edu/entities/publication/77c9010f-00e4-443c-a33c-2ae60f13e653).
Geodesic acceleration extends the residual model and should not be confused
with reconstructing the omitted Hessian term; see
[Transtrum and Sethna](https://arxiv.org/abs/1207.4999).

## Optional primitive curvature correction

`paired_retracted.py --primitive-curvature MASK_JSON` enables a separate
experiment. The JSON file is a boolean mask with one entry per returned row,
including appended auxiliary observations. Mark only explicitly smooth
residuals or smooth raw observations. Composed hinge/max residuals cannot be
marked; unknown manual boundary rows remain in their original linear model.
No operand names, lens identifiers or surface assumptions enter the solver.
The option is off by default.

After a valid ordinary full trial `p`, evaluate the quarter and half points
along that same direction. For every marked component, define

\[
q_h=\frac{2[f(x+hp)-f(x)-hJp]}{h^2},\qquad
q=2q_{1/4}-q_{1/2}.
\]

The combination cancels the leading cubic truncation term. A componentwise
roundoff bound only suppresses arithmetic cancellation at machine precision;
it does not estimate native evaluator noise. Probes use the current coordinates
and the existing optical metric; there are no additional physical step scales.

Let `f` contain native residuals and smooth auxiliary primitives, and let `H`
recompose the original penalty groups while dropping auxiliary rows from the
objective. Solve the same subproblem again with shifted primitive offsets:

\[
\min_s \frac12\|H(f+Js+q/2)\|^2
       +\frac{\lambda}{2}\|Ds\|^2.
\]

Only marked entries of `q` are nonzero. Affine geometric groups retain their
exact original offsets. The composite QP keeps the positive-part and maximum
operations outside the primitive model, so a newly active bound or a change of
the maximum's winning primitive does not require freezing an active set.

For ordinary smooth least squares, the base and shifted minimizers satisfy

\[
(J^TJ+\lambda D^TD)p=-J^Tr,\qquad
(J^TJ+\lambda D^TD)(s-p)=-J^Tq/2.
\]

Thus `s=p+a` is the usual geodesic acceleration correction under the same
metric and damping. These equations explain the equivalence; implementation
uses augmented least squares, not normal equations. The composite extension
is an experimental application of this known correction, not a novelty claim.

The full, quarter, half and corrected trials retain their actual native
residuals. For a sampled fraction `t`, prediction uses
`H(f+t*Jp+t*t*q/2)`; the corrected point uses the same shifted model solved by
the QP. Each predicted reduction is measured from the original current cost,
excludes auxiliary observations, and excludes damping from the native merit.
The lowest-cost evaluated trial passing the existing actual-descent and
positive-prediction ratio test is selected. If the probes cannot both complete,
available trials retain the original linear primitive model. A successful
probe can therefore be retained when the remaining budget prevents correction.

Every extra forward attempt, including failures, stays in the evaluator work
count. Iteration records separately show quarter/half/correction calls, trial
merits and predicted/actual reductions, the selected trial, and correction
subproblem work. A roundoff-zero curvature estimate uses two probes and skips
the redundant corrected evaluation. This overhead is real even on a quadratic
objective. Extra probes respect the remaining evaluation and wall-time
allowance; as before, an already-started evaluation or Jacobian completes.

This first implementation has deliberate limits:

- Curvature probes run only with a freshly measured Jacobian. If `Jp` has error
  `e`, this fixed stencil adds `-12e` to the curvature estimate. Reused secant
  Jacobians therefore use the baseline trial without new curvature probes.
- Equality residuals are unsupported with this option: fractional straight
  probes and nonlinear retraction do not describe the same feasible curve.
  The existing baseline equality/retraction method is unchanged. Explicit box
  constraints remain unsupported by this experiment, as before.
- The scalar Hessian-memory option and primitive correction are separate
  experiments and cannot be enabled together.
- The correction reuses curvature along the original step. It does not measure
  mixed curvature involving `a`, and its offset model need not extrapolate
  accurately. The shifted model describes a finite candidate and does not
  interpolate the cost at zero step; predicted reduction uses the actual
  current cost, not the shifted model's value at zero. Standard LM convergence
  guarantees are not claimed for this experiment. Actual native evaluation
  decides acceptance. A failed original full trial follows the existing
  rejection path without starting these probes.

Analytic tests cover a curved residual with an exact geodesic correction,
physical unit changes, activation of a previously invisible hinge through a
smooth primitive, unchanged affine-residual quadratic steps, retained
descending probes under a budget, and failed-call accounting. They establish
the mechanism and work contract, not an optical optimizer performance result.
