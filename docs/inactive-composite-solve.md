# An inactive-penalty least-squares solution

The optional numerical correction produced **7 wins, 3 ties and 8 losses**
against the original structured method on 18 fixed public starts at 1500
actual forward calls per run. The geometric mean final-MF ratio was
**0.988233**. On the twelve problems with separate 24-ring integration,
there were **6 wins and 6 losses**, with geometric ratio **0.984334**.
The relative tie tolerance is `1e-6`. All eighteen processes completed without
algorithm exceptions; early `damping_limit` endpoints remain in the comparison.

The largest improvements survived finer integration: Hubble seed 1 improved
by 10.857%, and variable-asphere Tessar seed 0 by 10.274%. Eight optimization
pupils still regressed. This is a limited numerical improvement with mixed
transfer, not evidence of a generally superior optimizer.

![All fixed-budget outcomes](figures/inactive-ls-20261206.png)

## Mathematical change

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

## Why the damping-floor hypothesis was insufficient

The saved Hubble state had minimum squared singular value `5.50888e-14` for
the smooth column-scaled Jacobian, above damping `1e-15`. Removing damping
changed the spectral step norm from `1.59074` to `1.61961`, while the original
QP returned only `3.79192e-7` at both damping settings. Its recorded dual
residual was `7.36222e-14`, below its configured absolute tolerance `1e-9`.
The original QP therefore terminated despite a large difference from the
same convex model's least-squares minimizer. Decreasing the damping floor
would not repair that discrepancy.

Two saved variable-asphere Tessar states similarly had `lambda/sigma_min²`
of `0.03531` and `0.03267`. Their unconstrained smooth minimizers activated
large spacing penalties, so the inactive certificate did not apply. A saved
Double-Gauss state had much stronger damping, `2.29054e-7`, and was not at
the hard floor. These observations concern the stored numerical Jacobians;
they do not establish physical rank or the accuracy of every secant direction.

The five-call Hubble probe retained the current point and four actual trials:

| Proposed step | Predicted reduction | Actual MF |
| --- | ---: | ---: |
| Saved point | 0 | `4.89075742e-7` |
| Original QP | `3.38265e-20` | `4.89075673e-7` |
| Same-damping least squares | `7.22345e-14` | `0.132246` |
| Zero-damping least squares | `7.22575e-14` | `0.136420` |
| Half same-damping least squares | `5.35433e-14` | `0.0367538` |

The saved residual reproduced exactly. The large candidates stayed within the
spacing penalties but induced large focal error. Full optimization retains
these rejections and adapts its existing damping; it never accepts a step
because its linear prediction alone is favorable.

## Complete fixed-budget comparison

All ratios below are candidate MF / original structured MF. The classical
problems retain their original 3-ring optimization pupil. Shape and Hubble
problems retain 12 rings plus a separate 24-ring endpoint evaluation. No
coefficient, variable, ray, weight, bound or starting state changed.

| Public task | Optimization ratio | 24-ring ratio | Optimization calls, original → candidate |
| --- | ---: | ---: | ---: |
| hubble_two_mirror-000 | 0.99548695 | 0.99548633 | 1500 → 1500 |
| hubble_two_mirror-001 | 0.89143177 | 0.89143005 | 1500 → 1500 |
| hubble_two_mirror-002 | 0.99999848 | 0.99999848 | 1500 → 202 |
| aspheric_double_gauss-000 | 0.99996260 | 0.99996443 | 1500 → 1500 |
| aspheric_double_gauss-001 | 1.00260589 | 1.00260878 | 1500 → 1500 |
| aspheric_double_gauss-002 | 0.99902471 | 0.99902216 | 1500 → 1500 |
| aspheric_singlet-000 | 1.00306862 | 1.00156523 | 1500 → 552 |
| aspheric_singlet-001 | 1.00185245 | 1.01072975 | 1500 → 209 |
| aspheric_singlet-002 | 1.00115627 | 1.01698859 | 1500 → 198 |
| aspheric_tessar-000 | 0.89734942 | 0.89726432 | 1500 → 1500 |
| aspheric_tessar-001 | 1.00310332 | 1.00306484 | 1500 → 1500 |
| aspheric_tessar-002 | 1.00475815 | 1.00465652 | 1500 → 1500 |
| double_gauss-000 | 1.00202058 | — | 1500 → 1500 |
| petzval-000 | 1.00000000 | — | 949 → 1033 |
| retrofocus-000 | 1.00493312 | — | 1500 → 1500 |
| telephoto-000 | 0.99229255 | — | 1500 → 1500 |
| tessar-000 | 1.00000000 | — | 858 → 769 |
| triplet-000 | 1.00000000 | — | 631 → 652 |

The Hubble seed-1 fine-pupil RMS spot changed from **28.1678 µm to
25.1079 µm**. The saved matched-budget TRF endpoint was **21.7036 µm**;
the corrected structured method still had 15.69% higher fine MF. Hubble
seed 0 now had 0.449% lower fine MF than TRF, while seed 2 remained 1.93%
higher. The correction does not remove the reflected-family performance gap.

Tessar seed-0 fine RMS changed from **0.35346 µm to 0.31760 µm**. The other
two Tessar starts worsened slightly. The three singlet fine RMS values were
**0.12249–0.12433 nm**, compared with **0.12226–0.12246 nm** before. Their
relative losses describe a very small absolute spot floor.

The candidate used **20,115 optimization forwards**, compared with **24,938**
in the saved controls. It additionally used **18 initialization calls and 42
endpoint checks**. The five-call mechanism probe is separate. Much of the
reduced call count came from earlier `damping_limit` termination in Hubble
seed 2 and the singlets, rather than uniform faster convergence.

The 7593 recorded proposals included **3431 inactive certificates and 4162
original QP solves**. Certificate calculations took 1.576 s in total, included
in the 1145.0 s sum of optimizer wall times. These were concurrent jobs;
their wall-time sum is not campaign elapsed time. Timings use the same hosts
as the historical controls but were not simultaneous isolated measurements.

The certificate applied on 1470 Hubble seed-1 proposals, six of which were
rejected. It applied on only six Tessar seed-0 proposals; its subsequent 367
subproblems still used the original QP. A change to early steps can change a
later trajectory, so the final Tessar gain cannot be attributed to repeatedly
solving inactive subproblems near its endpoint. The two original failure
mechanisms remain distinct: numerical subproblem termination and finite-step
optical model error.

## Reproduction and scope

The executed candidate source is `7554bd18d42862e853a3c9785f1a0bf7e41c0fae`.
Controls are the completed `20df873` classical, `0a8bfd6` shape and `25403cc`
reflected campaigns. The fixed task JSON and initial MF are identical in
each pair. Later default-disabled observable/continuation features and the
reflection extension preserve these controls' active numerical paths. The
later OSQP status handling permits `solved inaccurate`, whereas all reused
controls had completed without that exception. No old failed case was
reclassified. Each candidate ran on its control's original host and numerical
environment. These generated starts reuse known prescriptions; this batch is
not an unseen-topology test or a Zemax benchmark.

Run a frozen task with:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python experiments/run_optiland.py \
  --task benchmarks/optical/optiland-reflected/hubble_two_mirror-001.json \
  --method structured --coordinates physical --evaluations 1500 \
  --inactive-ls --output /tmp/hubble-inactive-ls
```

[JSON](data/inactive-ls-20261206/comparison.json) and
[CSV](data/inactive-ls-20261206/comparison.csv) retain all eighteen outcomes,
optical components, computation and TRF references. The same directory keeps
the zero-forward spectral observations and five-call probe. The scripts
`inspect_saved_lm_model.py`, `evaluate_saved_lm_proposals.py`,
`summarize_inactive_ls.py` and `plot_inactive_ls.py` reproduce the corresponding
analysis from saved states and trajectories. The fixed-model unit, equality,
hinge and unchanged-QP checks passed, together with the affected existing
composite and half-step checks: **37 checks**.

The supported next question is the numerical representation of active
composite subproblems under widely separated residual sensitivities. The
current result gives no reason to lower the damping floor, weaken optical
acceptance or change the default optimizer.
