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

## Native outcomes

The fixed derivative-secant prototype `78f8aa1` completes comparisons on three
original OpticStudio 26.1.0 samples. Each pair retains its native problem and
reference. Values below are the accepted incumbents within ten times native
Automatic DLS time; end-of-call returns outside that allowance are separate.
`J` counts measured finite-difference sweeps, whose forwards are included in
the evaluation count. The data are in
[derivative-secant.json](data/native-curvature-20261206/derivative-secant.json).

| Problem and derivative policy | Original model MF | Derivative-secant MF | Native DLS MF | Original / candidate forwards | Original / candidate J |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mirror, reused derivatives | 0.583864542256 | 0.542548822356 | 0.365555800531 | 736 / 585 | 39 / 27 |
| Mirror, measured each accepted step | 0.875586511533 | 0.754825495223 | 0.365555800531 | 601 / 568 | 54 / 50 |
| sc_zoom2, original composite geometry | 0.030951444497 | 0.034708394725 | 0.032147795166 | 2926 / 2897 | 82 / 64 |
| Grid GRIN, reused derivatives | 0.996455653978 | 0.996455653931 | 0.980699029370 | 108 / 100 | 11 / 9 |

Mirror's shared allowance is 20.2497 seconds; sc_zoom2's is 198.0776 seconds.
Grid uses 10.2665 and 9.5252 seconds before both stop at `damping_limit`, well
inside its 429.6265-second allowance. The candidate improves Mirror by 7.08%
under reused derivatives and 13.79% with measured derivatives, while both
still lose to native DLS. It regresses by 12.14% on the complete sc_zoom2
optimizer and removes its native advantage. Grid's `4.63e-11` MF difference
is immaterial. The default therefore remains unchanged.

An earlier sc_zoom2 pair omitted the prepared composite groups and used
ordinary linearizations of the original clipped residuals. Its control and
candidate reach 0.041419017755 and 0.039671914848 within the same allowance,
both worse than native. These are valid ungrouped comparisons, not the
complete-candidate transfer test. All four zoom trajectories are retained;
the original merit, weights and variable set remain identical.

Grid supplies a separate derivative lesson. At the original solver's stalled
endpoint, a forward interval of `8.136e-6` gives derivative `-1.039e-4`, while
two central intervals give about `+1.223e-4`. Native symmetric probes show
curvature large enough to explain this truncation bias. Correcting the
terminal point improves MF by only `1.33e-10`, against a native gap of about
0.01576. An original-start central-difference control reaches a worse narrow
well, MF 0.997924333456. Terminal derivative accuracy does not explain the
major basin difference. The derivative-secant experiment also leaves that
difference unresolved.

Four further native runs reset to the same original Grid GRIN snapshot and
change only the native cycle setting. Each uses 16 cores; these are independent
runs, not observations of one Automatic trajectory. Their
[scalar record](data/native-curvature-20261206/grid-native-cycles.json)
retains all 59.005 seconds of native solver time; internal native forward counts
are unavailable.

| Native cycle setting | Final MF | Native seconds |
| --- | ---: | ---: |
| One | 0.995919634472 | 1.544 |
| Five | 0.995626438608 | 4.065 |
| Ten | 0.992878540544 | 8.144 |
| Automatic | 0.980699029370 | 45.252 |

Even the one-cycle result beats the independent solver's full endpoint
0.996455653978. Its variable displacement is +0.008396; the independent
solver first accepts +0.419634, with actual/predicted reduction only 0.00204,
after rejecting larger proposals. The ten-cycle and Automatic endpoints move
to the opposite side of the initial point. This locates a useful question in
early step geometry and basin selection. It does not identify the native
derivative, damping or acceptance implementation.

## Recovering native wavefront components

The original Mirror problem has five EFFL rows and ten zero-target RWCE
rows across five configurations. The native Gaussian quadrature and centroid
wavefront convention provide signed OPDX components. Keeping the five EFFL
rows and expanding these ten norms gives 65 residual components instead of
15 aggregate residuals.

The independent native experiment uses a second optical system, retaining the
original system and merit editor. Complete component groups are constructed
from the native quadrature templates with the original configuration, field,
wavelength and ring count. OPDX values depend on the whole same-field and
same-wavelength group; isolated operand calls do not preserve its centering.
The observed wizard output omitted one final quadrature ray, so blindly using
its row list was not equivalent. Complete groups use the same native template,
with no weight fitting to the desired MF.

Across 49 native states, the reconstructed MF differs from the original by
at most `1.54e-11`; the largest relative squared-group discrepancy is
`7.45e-10`. The states include five optimization endpoints, four weak-direction
points and forty difference points at two intervals. This verifies the tested
positive-weight, zero-target, monochromatic Gaussian/centroid case; it does
not establish arbitrary polychromatic, vignetted or nonzero-target expansion.

At the previously studied Mirror endpoint, the forty difference points also
give the component Jacobian without another optical call. Compare its model
with the independently measured original cost Hessian in the five-dimensional
first-order EFFL nullspace:

| Local model | Largest curvature eigenvalue | Relative Frobenius error against measured Hessian |
| --- | ---: | ---: |
| Aggregate-residual Gauss–Newton | 0.0216892 | 0.696394 |
| Native-component Gauss–Newton | 0.0713079 | 0.004247 |
| Measured original cost Hessian | 0.0714291 | — |

Halving the difference interval gives component-model error 0.004245 and
relative Jacobian change `2.37e-6`. The added weak-space curvature is positive.
The two native Hessian measurements agree on the dominant modes, while their
smallest eigenvalues remain interval-sensitive; no full-space definiteness
claim follows. The earlier measured-curvature trial at unchanged damping
improves actual cost reduction from `1.73076e-4` to `3.28081e-4`, and the
actual/predicted ratio from 0.4293 to 0.9966, at a high 146-call measurement cost.

These results explain why keeping the original MF does not make two residual
representations equivalent for Gauss–Newton optimization. Exact component
expansion recovers the dominant missing local geometry here. Compact numerical
measurements are in
[native-component-curvature.json](data/native-curvature-20261206/native-component-curvature.json).

## Complete original-start representation comparison

Four completed trajectories cross aggregate/component representation with
reused/fresh finite-difference Jacobians. They keep the original Mirror state,
variables, targets, weights, numerical solver `051e119` and a fixed
20.2616546-second optimization allowance. No derivative-curvature correction
is added to either representation. The reference reaches MF 0.365555800531
in 2.02617 seconds; a post-update repeat returns the same MF in 2.02563 seconds.
The original allowance is retained. Full scalar results and 1/2/5/10-time
prefixes are in [the four-arm record](data/native-rms-components-20261206.json).

| Representation | Jacobian policy | MF inside allowance | Full-run native evaluations | Measured Jacobians | Accepted / attempted steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Aggregate | Reused | 0.699062078163 | 591 | 31 | 170 / 203 |
| Components | Reused | 0.474157699727 | 368 | 10 | 225 / 239 |
| Aggregate | Fresh after each accepted step | 0.843186692929 | 592 | 53 | 53 / 53 |
| Components | Fresh after each accepted step | 0.722109712497 | 375 | 34 | 34 / 34 |

Components lower MF by 32.17% with reuse and 14.36% with fresh derivatives.
The improvement occurs under both derivative policies. Subsequent saved-state
analysis also finds a precision factor: aggregate arms read the original five
EFFL residuals from the 13-digit bulk export, whereas component arms originally
read them through the full-precision API. Their maximum initial residual
difference is `6.56e-12`, and maximum Jacobian-entry difference is `1.87e-5`.
All four reuse their native reference without resetting; this difference is
in readout precision. The reported full-trajectory gains therefore cannot be
assigned solely to component representation. Reuse remains better at this time
allowance and affords many more accepted moves. The arms follow different paths,
so they also do not isolate a single refresh at a shared later state. All four still lose to native DLS;
the best component result is 29.71% above native, despite ten times the time.

Each component request now uses one augmented native merit calculation.
The copied editor retains all original rows and appends complete positive-weight
OPDX groups. Original-row values reconstruct the original MF; the augmented
editor's differently normalized scalar is not the comparison value. A separate
check of the strict best component state through the untouched original editor
returns 0.47415769972706473, differing by `5.55e-17`. Final verification work
is recorded outside optimization. The component full return at 20.2853 seconds
lies beyond the allowance and is not substituted for the strict prefix.

The first two-system experiment required two native calculations per request
and reached 0.537056 versus aggregate 0.699062, with ten false rejections from
a near-zero-group relative check. The replacement compares summed absolute
group squared-cost discrepancies on the original objective scale, preserving
the existing precision requirement without cancellation or fitted weights.
All four new runs have zero failed native attempts. A separate 61-state probe
rejects zero appended OPDX weights: they preserve the original scalar but
change the native component centering, giving component norm 2.42941 for initial
MF 1.00779. Positive native group weights are necessary in the tested path.

Cold application/component preparation takes 43–113 seconds across these runs
and remains separately reported. The timed table assumes an opened evaluator;
it does not claim a faster complete cold task. The supported component definition
and work accounting are documented in [the adapter description](native-rms-components.md).

## Readout precision and component transfer

The optional all-bulk component path gives the same initial retained EFFL
residuals and Jacobian rows as the aggregate path. A separate matched API/bulk
component pair reaches strict in-budget MF 0.472768681508 / 0.463701188748 with
373 / 568 full-run native evaluations. Mean worker evaluation time falls from
53.22 to 34.30 milliseconds. The bulk endpoint remains 26.85% above native DLS.
Its shared early points begin to diverge at call 12; the 1.918% final improvement
combines precision and timing effects. The all-bulk path is explicitly optional.

The retained-row variant removes only the ten unused RWCE API reads and keeps
the five EFFL reads unchanged. Two fixed 200-forward runs have bitwise identical
initial models, accepted trajectories and non-time solver histories, ending at
native MF 0.609430549366. Runtime falls from 11.603 to 9.536 seconds (17.81%).
At the original time allowance, this variant reaches native-verified
0.469260569033, 0.742% below the API control and 28.37% above native DLS.
All 373 common requested points match the earlier API timed arm. This supplies
an observed identical-prefix acceleration, with setup and final checks separate.
The full return at 20.2985 seconds exceeds the allowance and is not used.

Four original installed problems already expose OPDX components. Their native
component representation and a deliberately group-norm-compressed control use
the same original native merit, variables and initial bulk precision. All four
finish within a relative `1e-6` of native DLS. Doubly telecentric, Maksutov and
Schmidt start almost at those endpoints and offer little evidence about useful
optimization. Binocular starts at 0.000230383059423 and reaches
0.000213172568565 with 25 optimization forwards in 0.805 seconds. Compression
requires 82 forwards and 2.477 seconds for a practical tie; native DLS reaches
0.000213172567840 in 0.507 seconds. Final native checks are additional, one per
arm. The component representation avoids work relative to this compressed
control but does not beat native DLS.

The finite-difference derivative of a group norm need not equal the chain rule
applied to finite-difference component derivatives. This distinction matters
when a nearly zero group changes substantially over the interval. Claims about
positive-semidefinite missing Gauss–Newton curvature apply to exact derivatives;
finite-interval comparisons also need to measure derivative error. Full scalar
records, initial precision comparisons and failed earlier adapter attempts are
retained in [the component data](data/native-rms-components-20261206.json).
Polychromatic RWCE expansion and broad performance gains remain unestablished.
