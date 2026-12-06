# Local motion for soft optical observables

The question is whether a local curved path can realize the predicted change
of a sensitive optical observable while improving the complete merit at a fixed
evaluation cost. The selected observables remain free and retain their original
residual weights. This experiment does not turn a soft focal target into a hard
constraint.

At the current point let `Phi` collect selected residual rows, let `D` be the
positive diagonal step metric, and suppose `Phi` is twice continuously
differentiable with full-row-rank derivative `A = Phi'(x) D^-1`. For a tangent
proposal `p`, define a local map by

\[
\Phi(R_x(p))=\Phi(x)+\Phi'(x)p,\qquad
R_x(p)-(x+p)\in\mathop{range}(D^{-1}A^\top).
\]

The implicit function theorem gives a unique nearby correction, since
`A A^T` is nonsingular. The correction is second order in `p`, so
`R_x(0)=x` and `dR_x(0)=I`. Its leading term is

\[
R_x(p)=x+p-\tfrac12D^{-1}A^+\Phi''(x)[p,p]+o(\|p\|^2).
\]

The prototype starts at `y=x+p` and repeatedly applies the minimum-`D`-norm
correction solving the **base-point linearization**:

\[
y\leftarrow y-D^{-1}A^+
 [\Phi(y)-\Phi(x)-\Phi'(x)p].
\]

Every correction stays in the fixed normal space at `x`. Rank loss, an invalid
forward calculation, or failure to meet the stated correction tolerance yields
an unsuccessful trial. There is no projection onto a smaller observable space
and no substitute finite penalty. The available analytic oracle computes inner
corrections without ray tracing. At a converged candidate, one complete optical
residual calculation checks the oracle agreement and supplies actual merit for
acceptance. That call counts against the common forward allowance; all oracle
requests and time are recorded separately. The fixed limits are six corrections, relative
tolerance `1e-8` and absolute tolerance `1e-12` in the weighted observable units.

The optimizer predicts reduction with its original tangent `p`, including its
composite hinge model. Actual reduction uses the complete native
`r(R_x(p))`. A half trial computes `R_x(p/2)` from the same base point. Physical
secant updates use `R_x(p)-x`. The initial physical metric is taken from the
same numerical Jacobian in every comparison arm.

An old secant row is not generally the current derivative of `Phi`; using it
in the map would lose the identity-tangent property. On centered fixed-index
Optiland problems, the existing verified paraxial prescription supplies the
actual focal value and derivative without ray tracing. The selection comes
from the adapter's focal-row metadata. Its evaluations and elapsed time are
recorded separately. Three arms separate the resulting changes:

1. The frozen physical structured method.
2. The same method, replacing only the focal Jacobian row with its current
   analytic derivative.
3. The same derivative control with local observable motion.

The existing focal chart instead fixes one global pivot at the initial state
and uses an explicit inverse coordinate map. Its initial physical tangent is
identity, but its later tangent can differ. The local map distributes its
correction in the current metric's normal space, updates at every accepted
point and pays iterative correction costs. Neither construction implies better
optical outcomes. The analytic model here excludes reflective signed paths;
no Mirrorzoom claim follows from this public prototype.

Run the three arms with `experiments/run_optiland.py --observable-motion`
`none`, `derivative` and `retract`, using the same task and `--evaluations 1500`.
The initial study uses the three existing starts for Double Gauss, telephoto
and retrofocus, retaining all successes, failures and regressions.
