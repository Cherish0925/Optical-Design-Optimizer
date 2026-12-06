# Research state

The primary research comparison uses native OpticStudio DLS and the independent
optimizer on the same native problem. Both preserve the original lens state,
variables, merit weights and constraints. The native runner records actual
accepted native merits within one, two, five and ten times the measured DLS
time, with no extra forward calls for those prefixes. The optional accurate
inactive and whitened active subproblem solvers now enter these direct
comparisons. Public open-engine outcomes below remain separate from native
claims; they explain mechanisms and do not replace Zemax evaluation.

## Latest public results

The [native original-sample comparison](native-samples-20261206.md) completes
14 problems under one frozen numerical candidate. At ten times fresh native DLS
duration, two zooms have about 3% lower MF, one near-zero result is numerically
lower, eight cases tie and three lose. Earlier time prefixes are retained.
These original optical problems are the primary comparison; the open-engine
campaigns below are earlier supporting experiments.

The [native curvature study](aggregate-residual-curvature.md) recovers signed
wavefront components while preserving Mirror's original MF. Four original-start
trajectories cross representation and derivative policy: component runs improve
by 32.17% with reuse and 14.36% with fresh Jacobians, but retained-row precision
also differs between representations. The full gains cannot be attributed to
representation alone, and every arm remains worse than native DLS. One augmented calculation
per request removes the earlier duplicate native evaluation; setup and final
original-editor verification remain separately counted. The cheaper structured
derivative-secant route improves Mirror but regresses on the complete zoom2
problem. None of these experimental changes is a default general improvement.

The [fixed model-agreement control](native-model-agreement.md) completes three
matched original-start pairs with identical initial x, residual, Jacobian and
finite-difference intervals. Raising the existing acceptance ratio to 0.1
improves Grid GRIN, Mirror and zoom2 controls; only zoom2 beats native DLS.
The option remains experimental. Four additional original OPDX-component
problems give practical native ties. Three start almost at their endpoints;
Binocular supplies useful descent and takes fewer calls with its native
components than with a deliberately norm-compressed control.

## Earlier open-engine comparisons

Two fixed Optiland campaigns complete 126 processes across 42 starts and 14
prescriptions on five CPU hosts. The 24-start, 1,500-forward-call comparison
gives the structured method 18 lower merits and six practical ties against
SciPy TRF. The 18-start, 60-second comparison gives 11 wins, three ties, one
loss and three quadratic-subproblem exceptions. A separate correction allows
OSQP's approximate solved state to pass through the existing optical acceptance
rule; all three affected starts then complete their time allowances. The
[public report](optiland-results-20261206.md) retains the original failures,
strict-time accepted endpoints, work counts, source versions and cost regressions.

Focal coordinates improve three classical starts, worsen six and tie on fifteen.
Hybrid derivatives also have mixed transfer. The first learned initial-coordinate
choice uses three physical features and whole-family exclusion. After paying
for its features, its geometric mean merit is 0.0813% worse than fixed physical
coordinates. This [negative learning result](coordinate-policy.md) is retained;
the selector is not installed into the optimizer. These are open-engine results,
while original-objective native optical comparisons continue separately.

The later [soft-observable experiment](observable-retraction.md) adds 36 runs.
Preserving the affine spacing primitives repairs a measured error introduced
by nonlinear focal correction, but the resulting method still wins four and
loses five starts against the original. It is not a default improvement.

The [aspheric-variable comparison](asphere-comparison-20261206.md) adds 27 runs
on nine starts with 9–31 variables. At 1,500 forwards, physical structured LM
wins six and loses three against TRF; sag/slope coordinates win four and lose
five against physical coordinates. All rankings survive separate 24-ring
evaluation. The three TRF wins have near-zero singlet errors, yet also require
substantially fewer calls. Same-state measurements identify both secant error
and finite-step curvature; improved polynomial coordinates do not improve the
joint optical Jacobian condition number on the inspected Double Gauss/Tessar
states. The complete public set now contains 189 algorithm processes and
226,594 optimization forwards, with repeated methods and starts distinguished
from independent optical designs. None of these counts establishes a commercial
optimizer win.

Six [centered reflected-path runs](reflected-path-comparison.md) extend the
open problems beyond refraction. At the same 1,500-forward cap, structured LM
loses three telescope starts to TRF, with a finer-grid geometric MF ratio of
1.09779. The largest gap is 28.17 versus 21.70 micrometres RMS spot. One or two
fresh Jacobians and many accepted secant moves do not deliver a better lens
or lower elapsed cost here. The cumulative 195 processes use 235,594 optimization
forwards; these counts include repeated methods and starts. The new adapter
retains signed return-leg spacings and fixed annular pupil samples, verified
against real rays, affine penalties and automatic derivatives.

The optional [averaged-reference motion](nonmonotone-motion.md) completes
another 66 runs. Original-objective outcomes are nine wins, six losses and
18 ties across 33 matched starts, with 11.6% more forward work. Actual upward
motion occurs, and variable Tessar000 improves 10.24%; all three retrofocus
starts regress. Returning and reporting the best incumbent is explicit. The
reference cost remains below the original initial cost; it offers no arbitrary
barrier-crossing guarantee or general advantage. The default remains monotone.
All completed comparison campaigns now total 261 processes and 312,107
optimization forwards, separate from learning-label acquisition and probes.

The [Jacobian refresh-choice study](jacobian-refresh-choice.md) adds 56 paired
state labels from 60 requested slots and 25,018 fully counted optical forwards.
The predictor gives three wins, 37 ties and seven losses on whole-family-excluded
refractive states; its frozen reflected-family transfer also fails to improve
the optical result. The feature representation extrapolates across optical
scales and depends on residual units. No selector is enabled by default.
Continuation preserves the solver and evaluator state: 2,208 overlapping
optical iterations match the uninterrupted prefixes exactly. This establishes
a usable experimental mechanism, while the learned decision remains negative.

The [inactive least-squares experiment](inactive-composite-solve.md) adds 18
completed runs and 20,115 optimization forwards. A mathematical lower-bound
argument permits an accurate smooth solve when all modeled hinge penalties
vanish. Complete trajectories yield seven wins, eight losses and three ties
against the original solver; Hubble001 improves to 25.11 micrometres RMS but
still trails its 21.70-micrometre numerical reference. The public comparison
total is 279 runs and 332,222 optimization forwards. The related active
whitening formulation preserves the same composite objective and is now being
tested directly through the native Zemax entry point.

## Established

- The target is optical local optimization, expressed as weighted nonlinear least squares with bounds.
- DLS/LM is an important commercial reference family, but it does not define the complete search space.
- The optimizer and the optical evaluator are separable. This separation is required for clean comparison and long-term maintainability.
- The repository contains a functioning scaled DLS/LM reference solver on analytic problems.
- The solver uses an augmented least-squares system, an active/free split at box bounds and scaled projected-gradient stopping.
- A bounds-aware finite-difference evaluator can provide a Jacobian when an external engine exposes residuals but no native derivative matrix.
- A persistent worker, subprocess/SSH client and paired comparison command are implemented. Analytic transport tests cover session isolation, state restoration and cost recording. See [worker usage](zemax-worker.md).
- OpticStudio 2026 R1 evaluates a copied course lens through the persistent worker. Bulk merit export reduces evaluation overhead while preserving the native scalar MF; its 13-digit value precision has been measured against API values and finite differences.
- An experimental tangent-space LM with nonlinear equality correction has been compared with automatic native DLS from the same lens state. It retains the negative-weight EFFL constraint. The nine-variable case differed in final MF by about 7e-10; this is a small numerical refinement, not a substantive optical improvement.
- A twenty-variable curvature/thickness case exposes large inadmissible Gauss–Newton steps and repeated model rejection. A secant variant produced lower MF but did not converge within 80 iterations and exceeded the requested time ratio. Its trajectory also contains lower-MF states inside the time allowance; these are intermediate candidates, not converged benchmark results.
- Native measurements identify lost boundary curvature when an aggregate thickness residual is centrally differenced at simultaneous active bounds. A composite step preserving the original sum of violations improves the measured trajectory. Individual edge-thickness observations address a second, dominant source of rejected steps.
- On this one twenty-variable sample, a completed five-second-budget run returned lower native MF than one Automatic DLS run within the tenfold time allowance. It stopped on its time budget, not a stationarity claim. Repeated and continuous native runs are recorded as separate comparisons.
- Later native evaluations identify non-negligible smooth residual curvature in weak tangent directions. A directly measured six-dimensional correction makes an uphill full step descend. A cheaper scalar-memory approximation did not improve the five-second or longer comparison; it remains an optional experiment. See [residual curvature](residual-curvature.md).
- Supplied customer lenses are available privately, and original-start comparisons are ongoing across different optical structures. Each comparison preserves the original variable set and merit function. Customer files, settings and numerical outcomes remain outside this public repository; the public methods and tests do not establish the formal customer benchmark.
- Inactive one-sided operands can have a zero residual Jacobian while a trial crosses their threshold. The composite interface can instead linearize the underlying smooth observation and retain the positive-part operation. Sum, maximum and single-primitive penalties have distinct models with the original native merit deciding acceptance.
- A full-dimensional sag/slope coordinate wrapper preserves every allowed coefficient direction. Direct finite differences in the new coordinates are implemented; changing the damping metric is an explicit algorithm choice, not a coordinate-invariance claim. See [asphere coordinates](asphere-coordinates.md).
- A full-dimensional focal-length coordinate is implemented for centered systems with fixed refractive indices. It substitutes one free curvature or thickness with a free focal length and retains all variable directions. Independent configuration charts can share nonpivot variables; coupled pivots require a different inverse model. Analytic tests establish this algebra, with scope and constraint transformations described in [focal coordinates](focal-coordinates.md).
- Exact Qcon coefficient algebra preserves the complete polynomial departure and separates the base curvature/conic. Independent sag, slope and orthogonality checks cover the transformation through radial order30. Algebraic equivalence alone does not establish native floating-point or ray equivalence; see [Qcon algebra](qcon-algebra.md).
- The optional conic-bound exporter retains COGT/COLT as affine soft penalties, including activation from a previously satisfied bound. Native edge observations retain the configured aperture mode; a matching initial value alone cannot validate their derivatives. See [the native observation model](native-observation-models.md).
- An optional primitive-curvature experiment uses two directional probes and a shifted composite subproblem, retaining the original native objective for acceptance. Analytic tests establish geodesic equivalence for ordinary least squares, changing hinge activity and exact evaluation accounting. The option is off by default, and complete optical optimizer performance remains unestablished; see [residual curvature](residual-curvature.md).
- No general superiority over Zemax, CODE V or another commercial system has been established.

The experimental solver and reproduction entry are in `experiments/`. The
[composite model](composite-model.md) explains the mathematical mechanism and
its present scope. These experiments investigate optical geometry and derivative
cost; they do not claim a new general optimization theory. Transfer experiments
on the supplied customer lenses are ongoing.

## External target

The current comparison reference is OpticStudio 2026 R1 through ZOS-API on
Windows. Linux callers use the persistent worker. Every comparison retains
the actual engine release and native settings. OptiX or another vendor SDK
may be added behind the same evaluator contract; it is not a dependency of
the ongoing Zemax-based research.

## Unknown

Current comparisons are extending from favorable individual candidates to one
frozen solver across optical structures. The research loop uses independent
code changes, native evaluations, mechanism-specific comparisons and the
completed one-decision learning experiment above. A useful multistep learned
optimizer has not been established. Shared successful mechanisms
must retain their effect on different lenses and at matched computation cost.

Derivative availability and accuracy are separate questions. Optional interval
contraction can find a valid one-sided stencil after both original sides fail.
A distinct solver coordinate can still map to an unchanged or misaligned native
vector. Agreement of two central differences can also hide a common offset of
both side samples from the centre. Current work separates coordinate realization,
native primitive behavior and output rounding before revising interval selection.
Composite rows and their underlying observations must be examined separately.

Broader direct API use must still determine:

- which merit-operand families can be read reliably enough to define a residual vector beyond the tested structures;
- whether the verified residual/native-MF normalization also matches the GUI under the intended customer settings;
- whether a useful native Jacobian is exposed for this task;
- how variables and their admissible ranges are represented;
- whether one automatic local-optimization run through ZOS-API reproduces the GUI result from the same initial file;
- how assignment, readback, optical calculation, serialization and derivative construction contribute to cost on each installed worker;
- which intermediate trajectory information is exposed without changing the commercial run.

## Current hypotheses

These are research directions, not conclusions:

- optical variable scaling may account for a large part of the gap between textbook DLS and commercial performance;
- the useful step geometry may need more than a single scalar damping parameter;
- active bounds and optical coupling may require a subspace adapted to the current lens state;
- derivative freshness should depend on its measured cost and on local model error;
- the accepted trajectory may influence final lens quality more strongly than asymptotic convergence speed;
- controlled black-box experiments may reveal enough of Zemax's effective behavior to identify where an independent optimizer can improve it.

## Paired comparison

Use one lens copy and one fixed initial state.

1. Read the initial variables, bounds and merit through ZOS-API.
2. Reproduce the displayed initial merit through the worker.
3. Run Zemax default local DLS once and record final variables, merit and time.
4. Reset the exact initial state.
5. Run the repository DLS baseline through the same evaluator.
6. Compare final merit, wall time, residual evaluations, native Jacobian evaluations and Jacobian requests.

This result determines whether the next work belongs in evaluator fidelity, numerical scaling, bound geometry, derivative construction or a more radical update representation.
