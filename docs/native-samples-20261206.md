# Original-sample comparisons with native Zemax DLS

One fixed independent candidate improves native merit by about **3% on two
multi-configuration zoom problems** in a fourteen-original-sample comparison.
At up to ten times each measured native DLS duration, the relative `1e-6`
rule gives **three numerical wins, eight ties and three losses**. The third
win reduces an already near-zero Cylinder merit from `1.64e-11` to `4.54e-12`
and does not establish a material optical gain. Mirror zoom remains
substantially worse. All fourteen are complete; there are no pending cases
in this snapshot.

Both methods use OpticStudio **26.1.0**, the same original lens state, variable
set, configurations, merit operands, weights and constraints. Native DLS uses
`DampedLeastSquares`, `Automatic` cycles and the core count shown below. The
independent method uses secant Jacobians, forward-first response-scaled finite
differences, domain contraction, a half-step trial and the optional
[inactive/whitened composite solve](composite-subproblem-units.md). Original
geometric scales and available center-penalty models are prepared from each
problem. No per-sample optimizer settings are selected from the outcomes.
All fourteen retain their original variable sets, including the one-variable
problems; none has a negative-weight hard-equality row.

Executed source is `051e119177732473b499ac4bcb346040331735ac`.
The [public reproduction revision](https://github.com/Cherish0925/Optical-Design-Optimizer/tree/39b21a2bcdf1f72804bc749ec112f1d29cd077db)
has identical `src/` and `experiments/` directories. The complete Git trees
differ in other files. Later equality and curvature changes are outside this
result set.

`V/R/C` means variables / active residuals / configurations. “Ours MF” is the
latest accepted native merit inside the ten-times allowance. Seconds are the
complete optimization wall times, including numerical differentiation and RPC;
opening and closing the application are separate.

| Installed sample | V/R/C | Cores | Native DLS MF | Ours MF | DLS s | Ours s | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Doublet | 2/9/1 | 16 | 0.002428111559 | 0.002428111559 | 0.5032 | 0.3032 | Tie |
| Relay lens | 3/37/1 | 16 | 0.013201962709 | 0.013201961663 | 0.4974 | 3.0681 | Tie |
| Apochromat | 4/35/1 | 16 | 0.002082249873 | 0.002082249876 | 0.5052 | 1.7600 | Tie |
| sc_grin3 — Gradium | 5/111/1 | 16 | 0.024917582043 | 0.024917582041 | 0.5092 | 5.0617 | Tie |
| Mirror zoom | 10/15/5 | 16 | 0.365555800531 | 0.710842102119 | 2.0215 | 19.8856 | Loss |
| sc_grin2 — standard glass | 5/39/1 | 16 | 0.102002049073 | 0.102002046814 | 0.5008 | 2.9320 | Tie |
| sc_zoom2 | 27/210/3 | 16 | 0.032147795166 | 0.031179632264 | 19.1422 | 190.3809 | Win |
| sc_zoom3 | 27/201/3 | 16 | 0.029948600766 | 0.029053724576 | 32.7938 | 326.2038 | Win |
| Dual Zone CD-DVD — Binary3 | 12/47/2 | 16 | 0.000299749461 | 0.000299751399 | 0.4997 | 1.8816 | Loss, 6.46 ppm |
| sc_abin | 2/12/1 | 4 | 0.013540223657 | 0.013540223680 | 0.5014 | 2.0200 | Tie |
| Cylinder — toroidal | 1/1/1 | 4 | 1.63611347e-11 | 4.53770355e-12 | 0.5102 | 0.1564 | Numerical-floor win |
| Grid GRIN — GridGradient | 1/1/1 | 4 | 0.980699029370 | 0.996455653978 | 42.9627 | 10.2665 | Loss |
| Selfoc — Gradient9 | 1/1/1 | 4 | 0.023847616539 | 0.023847618122 | 2.5276 | 2.2423 | Tie |
| sc_temp1, original single configuration | 4/10/1 | 4 | 0.001889399404 | 0.001889399404 | 0.5014 | 0.2175 | Tie |

The first nine samples give two wins, five ties and two losses. The five
additional originals contribute the numerical-floor win, three ties and the
Grid GRIN loss. Ties satisfy `abs(ours/native - 1) <= 1e-6`; full precision is
retained in the data. Several tied samples already start very near their native
DLS endpoints, so their count is weak evidence of optimization capability.

![Accepted native merit at fixed fractions of native DLS time](figures/native-samples-20261206.png)

The markers show actual accepted incumbents at `1/2/5/10×` native time. The
right panel enlarges the zoom curves near unity. sc_zoom2 first improves on
native DLS at **97.8412 s, or 5.111×**, and reaches a **3.0116%** gain at
190.3809 s. sc_zoom3 first crosses at **53.0290 s, or 1.617×**, and finishes
**2.9880%** lower at 326.2038 s. These are quality-versus-time results, not
faster arrival at the final quality. All fourteen exact prefix merits and
their recorded times are in [prefixes.csv](data/native-samples-20261206/prefixes.csv).

Mirror zoom has no explicit composite groups, so active whitening is not used
there. Its original-start endpoint is **94.46%** above native DLS. A separate
same-endpoint experiment loads the independent method's saved lens at MF
`0.710842102146` and initializes both solvers anew. Native DLS reaches
`0.220602386732` in 3.05665 s; the independent method reaches `0.367861998744`
in 30.39095 s. This additional pair is excluded from the fourteen original
starts. It shows substantial remaining descent and a persistent solver gap;
it is not a successful continuation counted as another win.

Grid GRIN ends **1.6067%** above native DLS with `damping_limit` after 10.2665 s,
well before its 429.6265-second allowance. Its one-variable original problem is
executable; the early algorithm termination is a failure to exploit the allowed
time. Binary3's 6.46-ppm regression is retained as a loss under the stated rule,
although its absolute MF difference is small.

The fourteen optimizations use **9,101 residual evaluations and 312 finite-
difference Jacobian requests**, plus fourteen final API checks. Every derivative
forward is included in the residual count. Native internal forward/Jacobian
work is not exposed. The separate Mirror restart uses 901 forwards and 47
Jacobian requests, plus its final check. Application opening takes 9.45–52.77 s
and is retained separately in [results.json](data/native-samples-20261206/results.json).
These are single wall-time observations on the same VM within each pair,
not repeated timing estimates. Prefix call counts belong to the saved
checkpoint; they omit any additional derivative work between that checkpoint
and the cutoff.

Only four problems supply explicit center-composite groups: sc_grin2,
sc_grin3, sc_zoom2 and sc_zoom3. Their traces record respectively 43, 40, 482
and 596 active whitened subproblems; no inactive certificate is selected.
The other ten cases use the ordinary smooth step.
This batch evaluates the whole fixed candidate against native DLS; it does
not isolate whitening from the rest of the optimizer. The larger failures
motivate work on the coupled smooth optical model and useful termination,
while the zoom gains require transfer and cost improvement before a general
advantage can be claimed.

The public data contain relative installed-sample identifiers and scalar
results only. Lens files, prescriptions, complete merit definitions, raw
residuals and customer materials are not redistributed. For a local rerun,
use the listed samples from an OpticStudio 2026 R1 installation,
`prepare_native_problems.py` with profile `existing`, and
`paired_retracted.py` with the fixed arguments recorded in `results.json`,
the listed per-pair core count, prepared physical scales and available center
groups. Grid GRIN and Selfoc have an original object-distance variable and zero
object drawing semi-aperture: their preparation supplies the absolute original
object distance as the length scale through the existing `physical_scales`
input. No native variable or merit setting changes. Each reference is fresh on
the same VM; restore its original state before the independent run.

The compact exporter takes private lane manifests and comparisons without
copying their optical data:

```bash
python experiments/summarize_native_samples.py \
  --manifest /path/to/lane/manifest.json \
  --output report-data
python experiments/plot_native_samples.py \
  --data docs/data/native-samples-20261206/results.json \
  --output docs/figures/native-samples-20261206
```

The JSON and [result CSV](data/native-samples-20261206/results.csv) preserve
all fourteen endpoints, work counts, termination reasons and per-pair cores.
