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
