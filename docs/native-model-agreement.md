# Model agreement on native optical trajectories

A fixed classical acceptance rule improves three controls, while two still
lose to native OpticStudio DLS. Let the original objective decrease be
`a = F(x)-F(x+s)` and the local-model decrease be `p = m(0)-m(s)`. The experiment
changes the existing acceptance condition from `a > 0, a/p > 1e-4` to
`a > 0, a/p > 0.1`. There is no threshold sweep. All step construction, scaling,
derivative reuse, half-trial and refresh rules retain their existing behavior.

The question arose from Grid GRIN: the independent solver accepted a first
large step with model ratio 0.00204, although one native cycle already produced
a better endpoint than its full trajectory. Accepting a tiny fraction of a
predicted decrease can alter the subsequent basin and derivative model. A
stricter ratio tests that explanation without inferring native damping rules.

Each pair uses the unchanged installed sample, original variables and native
merit on OpticStudio 26.1.0. Native DLS uses Automatic cycles and 16 cores. Both
independent arms reuse the same native reference, start with bitwise identical
`x`, residual, measured Jacobian and finite-difference intervals, and receive
ten times its duration. Source `d312d702` adds this one option to the frozen
`051e119` numerical candidate. The default remains unchanged. The option is
`paired_retracted.py --minimum-model-agreement 0.1`.

| Original sample | Native DLS MF | Default MF | Ratio 0.1 MF | Improvement over control | Optimization forwards, default / 0.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grid GRIN | 0.980699029370 | 0.996455653978 | 0.994495091488 | 0.197% | 115 / 90 |
| Mirror zoom | 0.365555800531 | 0.691429562836 | 0.663005258887 | 4.111% | 612 / 744 |
| sc_zoom2 | 0.032147795166 | 0.031190413230 | 0.030883895334 | 0.983% | 2,980 / 2,965 |

Grid terminates at the damping limit after 10.742 / 8.171 seconds, well before
its 452.517-second allowance. The stricter rule's first accepted displacement
is 0.06428, against 0.41963, with ratio 0.18527. It improves both calls and
endpoint, but does not resolve premature termination or the native gap.

Mirror uses 20.192 / 20.005 seconds within a 20.315-second allowance. The first
36 iterations agree. At iteration 36 the default accepts a full step with ratio
0.05946; the stricter arm instead accepts its contracted trial with ratio
0.30372 and lower actual merit. Later half trials, refreshes and damping all
change. At the shared 612-call prefix the improvement is 1.531%, so additional
throughput contributes to the larger time-budget result.

Zoom2 retains all 12 original composite groups, with 27 variables, 210 residuals
and three configurations. Both arms use 84 measured Jacobians and about
200.4 seconds within a 201.356-second allowance. The stricter candidate is
slightly worse at one native duration, then better at two, five and ten.
At the common 2,965-call prefix it improves 1.106%. Both remain below native's
final MF, while neither reaches that quality in native's own duration.

The original Mirror attempt mixed an API-precision initial center after reset
with a bulk-precision center after reference reuse. It remains in the work
record but is excluded from the matched causal comparison above. The complete
campaign counts 8,756 optimization forwards including that attempt, eight
additional final checks and two fresh native reference optimizations; native
internal call counts are unavailable. Opening/preparation time is separate.

The [scalar data](data/native-model-agreement-20261207.json) retain native
settings, work, strict time prefixes, equal-call comparisons and the unmatched
attempt. These outcomes support further transfer of a standard acceptance
control. They do not establish a new optimization principle or broad superiority.
