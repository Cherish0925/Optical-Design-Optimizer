# Learning one Jacobian refresh decision

The fixed learned rule did **not** improve the selected continuation endpoints
across excluded refractive families. Of 48 requested states, 47 yielded matched
labels; the remaining Cooke state was unavailable after the baseline reached
its damping limit. All 94 acquired-state continuations completed without an
algorithm exception. The missing state remains in the data.

| Initial boundary action | Wins / ties / losses against reuse | Geometric mean MF ratio | Worst MF ratio |
| --- | ---: | ---: | ---: |
| Refresh | 14 / 8 / 25 | 1.010227 | 1.223990 |
| Learned, complete family excluded | 3 / 37 / 7 | 1.000462 | 1.056333 |
| Hindsight best of the two branches | 14 / 33 / 0 | 0.990016 | 1.000000 |

Lower ratios are better; a relative `1e-6` tolerance defines ties. The learned
rule selected refresh 11 times. These are initial boundary actions: both
branches still perform the baseline's later failure-triggered refreshes.
The small hindsight advantage limits this particular action/horizon/state
distribution. It does not imply that derivative decisions never matter.

| Excluded family | States | Refresh/reuse geometric MF ratio | Learned/reuse geometric MF ratio |
| --- | ---: | ---: | ---: |
| Variable-asphere Double Gauss | 8 | 1.009219 | 1.001279 |
| Variable-asphere Tessar | 8 | 0.992420 | 1.001984 |
| Petzval | 8 | 1.013481 | 1.000000 |
| Retrofocus | 8 | 1.046774 | 1.000000 |
| Telephoto | 8 | 0.999108 | 0.999455 |
| Cooke triplet | 7 | 1.000002 | 1.000000 |

All 32 finer-grid shape endpoint checks were valid. With the same learned
decisions, the shape subset had one win, 13 ties and two losses at 24 rings;
its geometric MF ratio was 1.001640. Finer sampling does not reverse the result.
The study spent **6,289 acquisition + 14,953 counterfactual + 32 verification =
21,274 optical forwards**. Development work is not treated as free policy gain.

## Frozen transfer to a reflected family

After fitting the full 47-state model once, its coefficients were frozen before
any Hubble-family state acquisition. Every prediction was written with its
state before either counterfactual ran. No reflected label was used for fitting.

Two new starts yielded five states, with three further requested states missing
after a damping limit. The rule always chose refresh and predicted log gains
0.121–0.143; observed changes were within about `1.1e-6` in MF ratio. It obtained
zero wins, three ties and two losses. Early termination used 652 continuation
calls versus 724 for reuse, but the predicted 11–13% MF decrease did not occur.
Including acquisition and 24-ring checks, this observation used 2,054 forwards.

A separate previously identified difficult start tested the same frozen model.
All four predictions selected refresh, with predicted log gain 0.108–0.124.
All four endpoints were slightly worse: geometric MF ratio **1.00001954**.
The 24-ring spots stayed at **28.171–28.174 micrometres**; a one-time refresh did
not approach the [previous 1,500-call TRF endpoint](reflected-path-comparison.md)
near 21.70 micrometres. These short continuations are not a matched-budget
comparison with that TRF run.
This targeted observation used 1,690 forwards, including eight finer checks.
It is reported separately from the two new starts and did not retrain the rule.

![Predicted and observed refresh values](figures/jacobian-refresh-choice-20261206.png)

The transfer failure includes a measurable extrapolation. Reflected states
have log merit around -6.3 to -6.5, versus a training range -4.56 to -3.35;
their scaled-gradient feature and derivative-cost fraction also extend below
the training ranges. The fitted linear predictor assigns large positive gains
to those values without corresponding optical improvement. Its log-merit
feature is also not invariant to a global residual multiplier: multiplying
residuals by ten, while holding the other ideal scale-invariant features fixed,
shifts its predicted log gain by -0.03481. This is a property of the fitted
formula, not an additional optical experiment. No threshold, family exception
or refit was added after observing these failures.

The supported result is an unsuccessful compact refresh predictor, a fully
costed counterfactual dataset and exact solver continuation. It does not
establish a better optical optimizer or a learned multi-step policy. Further
work must distinguish improvements to the joint step model from mere early
derivative replacement, and use representations whose meaning transfers
between optical scales.

## Fixed experiment

The decision is whether the next continuation should pay for a fresh optical
Jacobian or reuse its current secant model. The objective, variable space,
composite spacing model, damping rule and subsequent baseline decisions remain
identical. Refresh work counts inside the same 160-forward continuation cap.

This is supervised learning of one sequential decision from matched
counterfactual continuations. It does not train a multi-step RL policy or
establish improvement when a learned policy repeatedly changes its own state
distribution.

The fixed experiment uses Cooke triplet, Petzval, retrofocus, telephoto,
variable-asphere Double Gauss and variable-asphere Tessar tasks, each with new
perturbation seeds 3 and 4. Acquisition runs the ordinary monotone structured
method. It saves the first reused-Jacobian boundary after 64, 128, 256 and 512
actual calls, with a 640-call acquisition cap. Missing states and failed
continuations remain recorded. Shape tasks retain 12-ring optimization and
separate 24-ring endpoint verification; classical tasks retain their original
three-ring definitions.

Each fork preserves `x`, residual, Jacobian, accumulated column scales,
initial scales, damping, derivative freshness, and the measured derivative
time. The numerical-difference cache, previous response column norms,
perturbation intervals and domain-failure history are copied too. Both forks
instantiate equivalent deterministic optical evaluators. Only the first
refresh decision differs, after which the unchanged solver continues.

Features are available before either counterfactual is evaluated:

- log merit and log damping;
- log-one-plus accepted secant age and calls since the last measured Jacobian;
- log absolute disagreement of the preceding reduction ratio from one;
- log column-scaled model-gradient alignment with the residual;
- log preceding predicted reduction divided by its old objective;
- last measured Jacobian call cost divided by the continuation cap.

No lens identifier or future outcome is a feature. The target is
`log(MF_reuse / MF_refresh)` after the matched cap. A single ridge regression
uses training-fold feature means and standard deviations, an unpenalized
intercept and fixed penalty one. Positive predicted value selects refresh.
There is no parameter search. Each transfer fold excludes both starts and all
states of one complete family. Comparisons retain always-reuse, always-refresh,
the learned decision and the hindsight best of the two recorded branches.

Acquisition calls, all counterfactual calls and separate finer-grid checks are
reported in full. Four states from the same trajectory are correlated;
48 state labels are not 48 independent optical families. A label unavailable
because of a failed branch is not assigned a synthetic merit or silently
counted as a win.

`retracted_lm.solve` has an optional iteration-boundary continuation interface;
ordinary calls use their existing path. It currently covers ordinary/composite
LM without the additional curvature or soft-observable memories. Snapshots also
retain the optional nonmonotone reference `C`, weight `Q`, current point and
residual, best incumbent and its residual/cost/iteration, and the next absolute
iteration index. Resume uses the saved current point even when its merit is
worse than the incumbent; resetting the reference at that point would change
the accepted path. The memory parameter must retain its saved value.

Analytic and actual Cooke optical-prefix checks establish identical resumed
variables, merits, acceptance decisions, damping and forward counts. Additional
Rosenbrock and 32-iteration Cooke checks split after an actually accepted uphill
move and reproduce the reference sequence, incumbent and full later trajectory
exactly. Prefix plus continuation forward and Jacobian counts equal those of the
uninterrupted run. Each invocation's work limits remain local to its continuation;
the caller retains the evaluator and finite-difference state separately. Measured
wall time is not replayed. A forced refresh consumes the continuation work.
This compatibility update does not change the completed monotone experiment.

Additionally, 36 acquired-state reuse branches overlap their original optical
acquisition trajectories: **2,208 comparable iterations match exactly** in
variables, MF, acceptance, damping, reduction predictions and derivative
freshness. This comparison used no additional optical forwards.

Executed refractive source is `8ff8252`; fixed fitting/report code was
`e78c8fc`. Model `4c7b272` was frozen before reflected runs at `d1b9485`, which
adds the signed reflected-path adapter without changing the frozen solver.
The [data directory](data/jacobian-refresh-choice-20261206/) contains all 48
original state slots, the frozen coefficients, both reflected observations,
the exact-prefix comparison and a compact decision CSV. Large Jacobian states
and full trajectories remain in the execution archive.

Run a fixed task with:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:experiments \
python experiments/jacobian_refresh_choice.py --task task.json --output result
```

Use the existing `run_jobs.py` runner for independent tasks, then
`fit_refresh_decision.py --campaign ARCHIVE --output learning.json` for the
fixed whole-family exclusion experiment. The full-data model is saved only
after those predictions, for a subsequent new-family transfer observation.
Pass `--policy frozen-model.json` during acquisition to record a fixed model's
prediction before the continuations; analyze it with
`fit_refresh_decision.py --frozen-policy frozen-model.json` without fitting.
The plotted predictions can be regenerated without optical evaluations:

```sh
python experiments/plot_refresh_decision.py \
  --data docs/data/jacobian-refresh-choice-20261206 \
  --figure docs/figures/jacobian-refresh-choice-20261206.png
```
