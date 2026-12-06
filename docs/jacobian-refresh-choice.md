# Learning one Jacobian refresh decision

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

Run a fixed task with:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:experiments \
python experiments/jacobian_refresh_choice.py --task task.json --output result
```

Use the existing `run_jobs.py` runner for independent tasks, then
`fit_refresh_decision.py --campaign ARCHIVE --output learning.json` for the
fixed whole-family exclusion experiment. The full-data model is saved only
after those predictions, for a subsequent new-family transfer observation.
