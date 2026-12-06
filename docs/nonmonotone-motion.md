# Controlled nonmonotone optical motion

The completed fixed comparison gives **9 wins, 6 losses and 18 practical ties**
on the original objectives of 33 public optical starts. The averaged-reference
candidate uses 40,354 optimization forwards against 36,159 for the monotone
control, an **11.60% increase**. Results are mixed across families; the candidate
remains optional and the default stays monotone. These are Optiland comparisons,
not Zemax measurements.

The question is whether a bounded temporary increase of the original optical
objective can lead to a better accepted lens at the same forward-evaluation
cost. Finite-step rejection and a high-merit straight segment to another
endpoint motivate the question; neither establishes that nonmonotonicity helps.

## Reference value and original objective

Write the original objective as `F(x) = ||r_primary(x)||^2 / 2`. Auxiliary
observations do not enter it. Let `P_k > 0` be the existing composite model's
predicted reduction, including the actual trial's half-step contraction when
used. The optional acceptance rule is

```
F(x_trial) < C_k - sigma * P_k,       sigma = 1e-4
Q_0 = 1,                            C_0 = F(x_0)
Q_next = eta * Q_k + 1
C_next = C_k + (F(x_trial) - C_k) / Q_next
```

Only accepted steps update `C` and `Q`. Failed optical calls are rejected and
charged as before. `eta=0` retains the exact existing monotone path. The fixed
candidate uses `eta=.85`, the constant used in the numerical experiments of
[Zhang and Hager (2004)](https://www.math.lsu.edu/~hozhang/papers/nonmonotone.pdf).
Their method uses a weighted reference in line search; this experiment applies
that known reference to the current LM model-decrease acceptance test.
Nonmonotone trust-region methods also predate this work; see
[Toint (1997)](https://doi.org/10.1007/BF02614518). No novelty is claimed for
nonmonotone reference values.

For an accepted step, the update is a convex combination of `C_k` and the new
objective. Consequently,

```
F(x_next) <= C_next < C_k
C_k - C_next > sigma * P_k / Q_next
1 <= Q_next <= 1 / (1-eta)            for 0 <= eta < 1.
```

Thus the reference decreases even when the current optical cost rises. If the
objective is bounded below, the sum of accepted predicted reductions is finite.
This elementary relation does not prove stationarity for the present inexact,
piecewise-smooth optical models or evaluator-domain failures. It also does not
create a direction across a barrier: the proposal mechanism remains unchanged.
Every accepted point remains below the original starting cost `C_0`. Restarting
from a stalled endpoint sets `C_0=F_endpoint` and provides no initial upward
allowance. This experiment tests trajectory selection from the original start;
it offers no guarantee of crossing an endpoint-to-reference barrier or reaching
a different basin.

## Model quality and the returned lens

The existing ratio `(F_current-F_trial)/P_k` still measures local model quality.
The reference acceptance ratio `(C_k-F_trial)/P_k` is recorded separately.
Historical slack cannot cause the solver to expand a step on the claim that an
uphill trial accurately followed a descending model. Motion admitted only by
the reference retains the ordinary rejection response: multiply damping by
four and, for a reused Jacobian, refresh at the new point. The normal response
to an accurate descending full step and the existing contracted-step response
remain unchanged.

The current trajectory and best accepted incumbent are separate. Each callback
records `x/accepted_mf` for the current point and `best_x/best_mf` for the best
accepted point. The solver returns the incumbent, retaining `terminal_x` and
`terminal_mf`. Budget interruption and strict-time reporting use the same
incumbent ownership; an unaccepted finite-difference probe cannot become a
result. Coordinate adapters transform both current and best vectors.

The candidate supports ordinary/composite least squares. Nonlinear equality
retraction uses an iteration-dependent Lagrangian correction and is outside
this experiment, as are the separate curvature corrections. The default memory
is zero; installed optical workers are unaffected.

## Matched public comparison

The numerical source is `7529deca82d573c878139387195d9b54641bd90e`.
`run_optiland.py --nonmonotone-memory 0` and `.85` ran from identical task copies
with physical coordinates, the same secant/half-step method and a 1500-forward
allowance. All forwards used for differences, failed trials and motion count.
Each pair ran on the same single-thread CPU host; there was one run per method
and start. Early termination can use fewer calls than the common allowance.
The settings were fixed before these runs and were not selected per lens.

The 24 classical starts retain their three-ring objectives and original focal
convention. Nine variable-asphere starts retain 12-ring optimization and the
vertex-curvature focal definition. All receive separate 24-ring initial and
endpoint evaluations without solver feedback. These are starts from reused
prescriptions, not 33 independent lens designs. All 66 runs returned and all
24-ring endpoints were evaluable. There were 29 damping-limit exits and 37
evaluation-limit exits; neither status proves stationarity or a local minimum.

The relative tie band is `1e-6`. The separate 24-ring comparison gives **12 wins,
6 losses and 15 ties**. Its three extra wins are the original-objective ties
Petzval 000/001 and Tessar 000, differing by only 1.1--3.1 parts per million on
the finer objective. They do not establish three additional substantial gains.

The strongest improvement is variable-asphere Tessar 000: original MF decreases
10.24%, finer-grid MF decreases 10.25%, and finer-grid geometric RMS spot changes
from 0.35346 to 0.31769 micrometers. Classical Double Gauss improves on all three
starts by 1.05--1.62% in original MF. Retrofocus loses on all three starts by
0.53--2.18%. Telephoto and variable-asphere Double Gauss have mixed outcomes.
These endpoint comparisons do not identify a unique mechanism or establish
whether a result shares a basin with another coordinate method.

Actual temporary increases occurred: 1,039 accepted uphill steps, of which
1,002 exceed `64*machine_epsilon` in relative cost rise. This threshold resolves
arithmetic-scale differences; it is not an optical uncertainty estimate.
391 increases exceed one part per million and occur in 26 of 33 tasks. Here
relative cost rise is `(F_new-F_old)/max(F_new,F_old)`. The three variable-asphere
singlet controls have exactly identical accepted/rejected states and damping
sequences, with zero uphill steps. Their finer-grid geometric RMS spots are
about 0.122 nanometers in this idealized ray model; they provide no evidence of
a nonmonotone benefit.

The retained incumbent, final current point and final reference are recorded
separately. In four tasks the final current merit exceeds the retained best
merit by more than `1e-10` relatively; the largest difference is 0.0994% on
Retrofocus 002. Reported final results use the best accepted incumbent. Every
accepted step has positive model reduction and a reference acceptance ratio
above `1e-4`; the current cost stays below the decreasing reference. The three
singlet trajectories are unchanged despite enabling the optional rule, so
their ties are not counted as evidence that upward motion was tested there.

Summed optimization time is 1,947.80 seconds for the control and 2,083.50 seconds
for the candidate (+6.97%). These are shared-CPU timings, with setup and endpoint
verification excluded. Jacobian requests increase from 951 to 1,290. Several
nearly identical endpoints become more expensive: fixed-shape singlet calls
sum to 314 versus 1,229, and achromat calls to 744 versus 1,360. The present rule
therefore changes some useful finite-budget trajectories while often spending
extra work near already attained endpoints. It does not support a general
performance improvement or a default change.

The [complete JSON](data/nonmonotone-20261206/comparison.json) and
[CSV](data/nonmonotone-20261206/comparison.csv) retain all 33 pairs, task
definitions, absolute merits and spot sizes, current/best/reference states,
uphill counts, costs and outcomes. `experiments/report_nonmonotone.py` rebuilds
them from the campaign manifest, returned results and archived trajectories.

## All paired outcomes

Ratios are averaged-reference / monotone; lower is better. The two counts are
actual optimization forwards. `Up >1 ppm` counts accepted cost increases as
defined above. The shape collection varies surface coefficients; the classical
aspheric singlet retains its fixed shape coefficients.

| Collection / start | Original MF ratio | 24-ring MF ratio | Outcome | Forwards (control / candidate) | Up >1 ppm |
| --- | ---: | ---: | --- | ---: | ---: |
| classical / achromat-000 | 1.000000000 | 0.999999997 | tie | 222 / 493 | 2 |
| classical / achromat-001 | 1.000000000 | 0.999999995 | tie | 256 / 409 | 2 |
| classical / achromat-002 | 1.000000000 | 0.999999993 | tie | 266 / 458 | 0 |
| classical / aspheric_singlet-000 | 1.000000000 | 0.999999971 | tie | 101 / 402 | 0 |
| classical / aspheric_singlet-001 | 1.000000000 | 1.000000044 | tie | 99 / 424 | 0 |
| classical / aspheric_singlet-002 | 1.000000000 | 0.999999927 | tie | 114 / 403 | 0 |
| classical / double_gauss-000 | 0.983846376 | 0.984829781 | win | 1500 / 1500 | 10 |
| classical / double_gauss-001 | 0.986336164 | 0.987537789 | win | 1500 / 1500 | 10 |
| classical / double_gauss-002 | 0.989518075 | 0.990048358 | win | 1500 / 1500 | 9 |
| classical / petzval-000 | 1.000000000 | 0.999996948 | tie | 949 / 1500 | 21 |
| classical / petzval-001 | 1.000000000 | 0.999998894 | tie | 1206 / 1348 | 21 |
| classical / petzval-002 | 1.000000000 | 0.999999242 | tie | 1117 / 1479 | 19 |
| classical / retrofocus-000 | 1.021843420 | 1.022062543 | loss | 1500 / 1500 | 29 |
| classical / retrofocus-001 | 1.005327421 | 1.005577692 | loss | 1500 / 1500 | 29 |
| classical / retrofocus-002 | 1.013234185 | 1.013730238 | loss | 1500 / 1500 | 31 |
| classical / telephoto-000 | 0.983090984 | 0.968681976 | win | 1500 / 1500 | 25 |
| classical / telephoto-001 | 1.007744063 | 1.014577488 | loss | 1500 / 1500 | 17 |
| classical / telephoto-002 | 1.013986857 | 1.026006709 | loss | 1500 / 1500 | 19 |
| classical / tessar-000 | 1.000000000 | 0.999998523 | tie | 858 / 1325 | 4 |
| classical / tessar-001 | 1.000000000 | 1.000000575 | tie | 989 / 1318 | 4 |
| classical / tessar-002 | 1.000000000 | 0.999999768 | tie | 1090 / 1082 | 6 |
| classical / triplet-000 | 1.000000000 | 1.000000044 | tie | 631 / 874 | 5 |
| classical / triplet-001 | 1.000000000 | 1.000000012 | tie | 606 / 994 | 4 |
| classical / triplet-002 | 1.000000000 | 1.000000090 | tie | 655 / 845 | 4 |
| shape / aspheric_double_gauss-000 | 0.998385983 | 0.998390192 | win | 1500 / 1500 | 9 |
| shape / aspheric_double_gauss-001 | 1.006069518 | 1.006079954 | loss | 1500 / 1500 | 8 |
| shape / aspheric_double_gauss-002 | 0.996079024 | 0.996083113 | win | 1500 / 1500 | 10 |
| shape / aspheric_singlet-000 | 1.000000000 | 1.000000000 | tie | 1500 / 1500 | 0 |
| shape / aspheric_singlet-001 | 1.000000000 | 1.000000000 | tie | 1500 / 1500 | 0 |
| shape / aspheric_singlet-002 | 1.000000000 | 1.000000000 | tie | 1500 / 1500 | 0 |
| shape / aspheric_tessar-000 | 0.897600967 | 0.897509449 | win | 1500 / 1500 | 29 |
| shape / aspheric_tessar-001 | 0.999754384 | 0.999766973 | win | 1500 / 1500 | 28 |
| shape / aspheric_tessar-002 | 0.999538749 | 0.999528862 | win | 1500 / 1500 | 36 |
