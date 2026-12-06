# An inactive-penalty least-squares solution

For fixed current residuals, derivatives, metric and damping, the composite
subproblem is

\[
\min_p \frac12\|r_s+J_s p\|^2+
\frac12\|Kp\|^2+\frac\lambda2\|Dp\|^2+
\frac12\sum_g c_g^2\operatorname{agg}_g([v_g+A_gp]_+)^2,
\qquad J_e p=-r_e.
\]

The optional `--inactive-ls` path first minimizes the smooth, curvature and
damping terms with the same linear equalities. It uses an augmented least
squares system and an equality null space, without forming normal equations.
If every nonzero-weight hinge vanishes at this minimizer, the value attains
a lower bound for the complete composite objective. The candidate is therefore
also a global minimizer of that subproblem. Sum and maximum aggregation have
the same zero condition. Observation rows remain outside the objective.

If any weighted hinge is positive, or the linear equalities are inconsistent
at numerical precision, the original QP solves the unchanged problem. The
additional least-squares time and each use of the certificate are recorded.
The default QP path is unchanged.

This argument concerns a fixed local model. A subsequent actual optical
evaluation can reject the step. At one saved Hubble two-mirror state, the
least-squares candidate predicted a reduction of `7.22345e-14` and satisfied
all spacing penalties, yet increased actual MF from `4.89076e-7` to `0.132246`.
The original QP returned a much smaller step, predicting only `3.38265e-20`.
Both numerical subproblem accuracy and finite-step optical curvature matter.
The five actual calls in that probe, including zero-damping and half-step
negative outcomes, are retained separately from optimization runs.

Uniform residual-unit scaling preserves this fixed mathematical minimizer:
for `a>0`, transform `r_s,J_s,K,c_g,D` by `a`, retain physical primitives
`v_g,A_g` and retain `lambda`. The entire objective is multiplied by `a²`.
If `D` is instead held fixed, `lambda` must become `a² lambda`. Scaling both
sides of the equality does not change its solution set. Raw feature
observations are physical primitives, so they must not be rescaled without
also transforming their thresholds and coefficient units. These are
subproblem relations; the outer solver's existing absolute column and
termination thresholds do not establish whole-trajectory unit invariance.

The experiment compares one optional numerical solve across frozen public
optical problems. It changes neither their objective nor the accepted-step,
damping, finite-difference or secant rules. A lower model value alone is not
evidence of a better optimized lens.
