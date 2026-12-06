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

The correction also changes every other residual. Write
`B = D^-1 A^+`, so `Phi'(x) B = I`. On a smooth residual branch the pullback
Hessian is

\[
\nabla^2(r_i\circ R_x)[p,p]
=\nabla^2r_i(x)[p,p]-J_i(x)B\,\Phi''(x)[p,p].
\]

Thus removing selected-observable curvature can amplify another component's
curvature. At a positive-part spacing boundary, a smooth Hessian does not
describe the change: the tangent composite model is evaluated at `x+p`, while
the actual hinge is evaluated at `R_x(p)`. A finite normal correction can cross
that boundary. Complete-merit acceptance remains necessary in either case.

Run the three arms with `experiments/run_optiland.py --observable-motion`
`none`, `derivative` and `retract`, using the same task and `--evaluations 1500`.
The initial study uses the three existing starts for Double Gauss, telephoto
and retrofocus, retaining all successes, failures and regressions.

## Frozen three-arm result

All 27 runs completed at 1,500 actual residual evaluations, with identical
initial variables, merit and numerical column scale within each triplet. They
used Optiland 0.6.3 / NumPy on one shared CPU host with six single-threaded
processes. Source `92fc898` contains the numerical implementation. Setup and
one final verification call are outside the optimization allowance.

The analytic-derivative control beats the original method on five of nine
starts. Adding the minimum-`D`-norm retraction beats that control on two starts
and loses on seven; against the original method it wins three and loses six.
A tie means relative MF difference at most `1e-6`; no ties or algorithm
exceptions occurred. These results do not support making this retraction the
default method.

| Task | Original | Current Phi derivative | Derivative + retraction | Retraction vs original |
| --- | ---: | ---: | ---: | ---: |
| Double Gauss 000 | 2.40000315e-5 | 2.35588179e-5 | 2.36193440e-5 | -1.586% |
| Double Gauss 001 | 2.38902764e-5 | 2.40097997e-5 | 2.35540677e-5 | -1.407% |
| Double Gauss 002 | 2.39384735e-5 | 2.38868183e-5 | 2.38256258e-5 | -0.471% |
| Retrofocus 000 | 4.63919202e-5 | 4.56700869e-5 | 4.77980599e-5 | +3.031% |
| Retrofocus 001 | 4.63353038e-5 | 4.62437831e-5 | 4.79781732e-5 | +3.546% |
| Retrofocus 002 | 4.70552947e-5 | 4.56402658e-5 | 4.79081271e-5 | +1.812% |
| Telephoto 000 | 5.24820763e-5 | 5.27519960e-5 | 5.33619649e-5 | +1.677% |
| Telephoto 001 | 5.20849848e-5 | 5.30038422e-5 | 5.30934422e-5 | +1.936% |
| Telephoto 002 | 5.18620287e-5 | 5.28789047e-5 | 5.33644156e-5 | +2.897% |

The nine retraction runs made 4,391 converged endpoint requests and recorded
201 correction-limit failures. The inner paraxial work cost 0.28–0.49 seconds
per run; total optimization wall times were 70.6–87.9 seconds. The negative
results persist despite inexpensive corrections.

The telephoto traces expose a concrete mismatch. With the derivative control,
the largest recorded cost error in rejected trials was focal on all 91, 99 and
99 such trials. With retraction, spacing penalties were largest on 93, 93 and
93 trials (the last start also had two spot-dominated trials). These counts
exclude failed corrections without a full residual and describe the recorded
trajectories, not matched states.

For example, telephoto 000 iteration 67 had a surface-3 spacing lower target
0.244348 mm. The composite tangent proposal placed it at 0.244347238 mm. The
normal correction moved the actual spacing to 0.210603056 mm. Its normalized
penalty was 2.65673e-4 instead of the predicted 5.99776e-9. Predicted cost
reduction was 2.74418e-10 and actual reduction was -7.36911e-8. The full-merit
rule correctly rejected the candidate. The local retraction preserved the
focal prediction while changing the affine primitives used by the hinge model.

On the coupled analytic problem
`r=[x0+x1^2, x1+x2^2, x0-0.3, x2-0.8]` from `[0.2,0.4,0.3]`, selecting the
first two residuals as free observables gives the same final merit
0.336934799693606 in all arms. Residual calls were 98, 94 and 24; exact
Jacobian calls were 10, 2 and 6. The first two arms ended at the damping limit,
the retraction arm at the gradient condition. Wall times were 10.3, 13.6 and
11.2 ms, so fewer residual calls alone do not establish a speedup on a cheap
analytic problem.

[Optical data](data/observable-retraction-20261206/public27.json) retain every
endpoint, cost, failure and selected-trial model-error summary;
[analytic data](data/observable-retraction-20261206/analytic.json) retain the
complete final states and work. `experiments/summarize_observable_retraction.py`
reconstructs the selected full/half trial errors from saved native points and
the analytic Phi oracle without more ray tracing.
`experiments/analytic_observable_retraction.py --output DIR` reproduces the
coupled example. All public results use the stated Optiland objective, with no
claim of equivalence to Zemax merit.

## Preserve affine primitives during normal correction

Let `v(x)=P x+b` collect every constant-matrix primitive already supplied to
the composite merit model, irrespective of current activity. Require

\[
P(R_x(p)-x-p)=0.
\]

Only the normal correction is restricted. The optimizer's original proposal
`p` retains all variables and all soft penalties. If `Z` spans
`null(P D^-1)` and `K=Phi'(x) D^-1 Z` has full row rank, use

\[
B=D^{-1}ZK^+,\qquad \Phi'(x)B=I,\qquad PB=0.
\]

Each correction `-B[Phi(y)-Phi(x)-Phi'(x)p]` preserves every affine primitive
at `x+p`, and therefore its positive-part sum or maximum. The identity tangent
and local implicit-function argument still apply. Reduced rank loss means this
restricted chart is unavailable and produces a failed trial. Nonlinear observed
primitives are outside this affine preservation statement.

A same-state counterfactual replayed the saved telephoto 000 iteration 67
proposal with exactly equal state, tangent proposal and current physical scale.
Replay used 301 forward calls and 14.38 seconds. Each candidate below then used
one complete forward call. All three remain rejected against the original
merit 5.83702131e-5.

| Motion | Actual MF | Spacing squared contribution | Spot squared contribution |
| --- | ---: | ---: | ---: |
| Original tangent proposal | 7.92175814e-3 | 6.47810e-17 | 4.92184e-8 |
| Free normal correction | 3.88315840e-4 | 7.05824e-8 | 8.02068e-8 |
| Affine-preserving normal correction | 1.88083343e-4 | 6.47810e-17 | 3.53753e-8 |

The affine-preserving correction has `max(abs(P q))=1.78e-15`; it keeps the
same focal linear prediction within the stated tolerance. It removes the
measured hinge mismatch and reduces this trial's total error, while the
remaining spot error still prevents acceptance. This separates a confirmed
consistency repair from an unproved optimizer benefit.

The original three modes were compared against source `92fc898` on the coupled
problem: all 63/76/33 numerical iteration records, endpoints and call counts
remain exactly equal. The optical counterfactual also reproduces the archived
proposal exactly. A new `retract-affine` arm uses the same nine public tasks and
1,500-forward allowance; the frozen 27 controls remain unchanged.

[Counterfactual data](data/observable-retraction-20261206/affine-counterfactual.json)
include all candidates and replay costs. Reproduce with
`experiments/observable_retraction_counterfactual.py --run RUN_DIR --iteration 67 --output DIR`.

## Affine-preserving follow-up result

All nine added runs completed at 1,500 forward calls with source `910a624`;
initial tasks, variables, merit and numerical scale match all frozen controls
exactly. The new arm wins six and loses three against free normal correction,
wins five and loses four against the analytic-derivative control, and wins four
and loses five against the original physical method. The same `1e-6` relative
tie tolerance applies; there were no ties or algorithm exceptions.

| Task | Affine-preserving MF | Change vs original | Change vs free normal |
| --- | ---: | ---: | ---: |
| double_gauss-000 | 2.35538348e-05 | -1.859% | -0.277% |
| double_gauss-001 | 2.35789829e-05 | -1.303% | +0.106% |
| double_gauss-002 | 2.35942437e-05 | -1.438% | -0.971% |
| retrofocus-000 | 4.83616387e-05 | +4.246% | +1.179% |
| retrofocus-001 | 4.84379206e-05 | +4.538% | +0.958% |
| retrofocus-002 | 4.60475146e-05 | -2.142% | -3.884% |
| telephoto-000 | 5.32788245e-05 | +1.518% | -0.156% |
| telephoto-001 | 5.28922558e-05 | +1.550% | -0.379% |
| telephoto-002 | 5.28421491e-05 | +1.890% | -0.979% |

Every one of the 589 recorded rejected trials with a finite model error is now
spot-dominated. The maximum `abs(P q)` over all recorded full and half
corrections is 7.11e-15; no reduced-rank failure occurred. There were
4,574 converged endpoint requests and 193 correction-limit failures. All three
telephoto endpoints improve over free normal correction but remain 1.52–1.89%
worse than the original physical optimizer. Two retrofocus starts regress
further; the third improves. Wall times were 70.9–86.2 seconds, with
0.279–0.481 seconds spent in the analytic oracle.

The fixed-state experiment establishes the affine-hinge consistency repair.
The complete trajectories show that it does not provide a general optimizer
improvement: coupled smooth image residuals and their physical secant models
still control the outcome. Both variants remain experimental, with the default
optimizer unchanged. This batch stops here without another normal metric,
parameter sweep or case-specific correction.

[Follow-up data](data/observable-retraction-20261206/affine9.json) retain the nine
new runs and paired comparisons; the original 27 are preserved in their own
file. Use `--observable-motion retract-affine` for the new arm. The summary
script accepts repeated `--campaign` arguments to compare the original and
follow-up result directories while verifying matching initial states and scale.
