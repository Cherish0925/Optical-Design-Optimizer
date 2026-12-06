# Public optical comparisons, 6 December 2026

The fixed structured solver reaches lower residual norms than SciPy TRF on
18 of 24 classical starts, with six ties. A focal-coordinate chart has mixed
transfer. On 18 additional starts, the hybrid derivative backend also has mixed
transfer, and three structured finite-difference runs fail in the quadratic
subproblem. These are real Optiland ray-tracing results; they do not compare
against Zemax or establish a generally superior optical optimizer.

![Paired public optical results](figures/optiland-20261206.svg)

Each point is one fixed start. Ratios below one favor the numerator. Panels use
their own axis ranges; wide ranges are logarithmic. Red crosses retain the
partial outcomes of failed methods and are excluded from win/tie/loss counts.
A tie means a ratio in `[1-1e-6, 1+1e-6]`; this numerical tolerance is not an
optical manufacturing tolerance.

## Fixed definitions and methods

The reported merit is `M = ||r||`, where `r` contains weighted polychromatic
spot displacements, focal error and individual spacing penalties. The extended
finite-conjugate UV tasks also retain the original nominal transverse
magnification. All targets remain fixed across the three starts per
prescription: nominal, and two deterministic perturbations preserving the sum
of thin-surface powers and the sum of axial thicknesses. See the
[optical definitions](optiland.md). Aspheric coefficients
stay fixed in the aspheric-singlet task.

The structured method uses the same composite spacing model, secant Jacobian
updates, half-step trial and initial damping throughout. It uses response-scaled
forward differences. SciPy TRF uses Jacobian column scaling and geometric
forward-difference intervals. Both count failed optical calls; TRF contracts
its trust region when a trial has an invalid optical residual. This compares
complete methods, so an advantage cannot be attributed to one component alone.

The focal chart preserves the initial physical tangent and changes subsequent
finite motion. The hybrid backend keeps NumPy forward evaluations and uses
Torch automatic derivatives of the same optical residual. Hybrid changes both
derivative cost and derivative accuracy; it is not a pure timing substitution.

All pairs use the same problem and compute host, with one BLAS/OpenMP thread.
Hosts were shared, and each method/start was run once. Setup and the explicit
final verification are outside the optimization allowance. The committed data
retain actual work, wall time, termination, optical failures and selected lens
variables.

## Classical set: 72 runs, 1,500 forward calls

Eight prescriptions, three starts and three methods were evaluated with a
common allowance of 1,500 actual forward evaluations; methods can terminate
earlier. Source:
[`0b25bae`](https://github.com/Cherish0925/Optical-Design-Optimizer/commit/0b25bae142c96f3d843d11cab127de814054ce7f).

| Candidate / reference | Wins | Ties | Losses | Failed pairs | Median merit ratio |
|---|---:|---:|---:|---:|---:|
| Structured FD / TRF | 18 | 6 | 0 | 0 | 0.841021 |
| Focal chart / physical structured FD | 3 | 15 | 6 | 0 | 1.000000 |

The strongest structured/TRF reduction is on a retrofocus start, with a merit
ratio of 0.134044. The overall median wall-time ratio is 0.987883. Equal merits
can conceal a substantial cost regression: on the three aspheric-singlet
starts, structured/TRF wall time has a median ratio of 9.517. Complete timing
and call counts are in the CSV.

The focal chart wins only on the three Double-Gauss starts. Its largest
improvement is 2.00%; its largest regression is 2.78%. Preserving the initial
tangent does not make the subsequent nonlinear chart uniformly advantageous.

Both structured variants terminate at the damping limit on 15 starts and at
the evaluation limit on nine. Their endpoints are valid, but these termination
reasons do not establish stationarity. TRF reaches its evaluation limit on 14
starts and reports its numerical stopping criteria on ten.

## Extended set: 54 processes, 51 runs without algorithm exceptions

Six further prescriptions cover infrared, two microscope objectives, a
wide-angle eye, a telescope doublet and UV projection, with 8–84 variables.
Three starts per prescription were compared using structured FD, structured
hybrid AD and TRF. The common limit is 60 seconds, with a nonbinding cap of
1,000,000 forward calls. Source:
[`5dbc643`](https://github.com/Cherish0925/Optical-Design-Optimizer/commit/5dbc6434d27fa63a08ec921ef2e9cbea4a2076bf).

| Candidate / reference | Wins | Ties | Losses | Failed pairs | Median merit ratio* |
|---|---:|---:|---:|---:|---:|
| Structured FD / TRF | 11 | 3 | 1 | 3 | 0.499454 |
| Hybrid AD / structured FD | 5 | 3 | 7 | 3 | 1.000000 |
| Hybrid AD / TRF | 13 | 3 | 2 | 0 | 0.857332 |

\* Median over pairs in which neither method raises an algorithm exception.
The three failed pairs all contain the structured-FD infrared-triplet run,
which raises `osqp.interface.OSQPException: 2`. Their partial accepted states
remain in the data; they are not counted as wins. Any later numerical repair
requires a separate comparison and does not replace this cohort.

Hybrid's largest valid regression against structured FD is 31.45%; its largest
improvement is 26.29%. The small UV computational probes that motivated hybrid
therefore did not establish a general improvement. The extended UV tasks retain
the nominal magnification target `-0.2499819296638154`, unlike those earlier
spot/focal/spacing-only probes.

For the time-limited comparison, the selected endpoint is the last state
confirmed in the optimizer trajectory for which both its recorded solver time
and its matching residual evaluation's CLI time are at most 60 seconds. These
clocks have different origins in the structured runner, so both are retained.
Unaccepted finite-difference probes are never eligible. Thirty-one returned
runs exceed 60 seconds because a last operation completes after the limit;
18 returned merit values change when the accepted prefix is selected. The
returned values remain in separate columns and are not used in the table.

## Separate numerical correction: three infrared reruns

The QP wrapper previously raised an exception on OSQP's `solved inaccurate`
status. The correction returns that approximate local step to the unchanged
nonlinear optical acceptance rule, while retaining its solver status and
accuracy. It still rejects unsuccessful subproblems. Source:
[`6e7c6ae`](https://github.com/Cherish0925/Optical-Design-Optimizer/commit/6e7c6ae38840413fc450a3be4c51fcccce7b335f).

The three affected starts were rerun on their original compute hosts with the
same tasks and budgets. All three now terminate at the time limit without an
algorithm exception. The table uses the same strict two-clock cutoff:

| Infrared start | Original partial merit at failure | Corrected merit by 60 s | Forward calls at selected state |
|---|---:|---:|---:|
| 000 | 6.816251e-6 | 6.434449e-6 | 3,846 |
| 001 | 7.327521e-6 | 6.931280e-6 | 3,953 |
| 002 | 8.351831e-6 | 6.804799e-6 | 4,266 |

The returned trajectories contain 17, 36 and 40 `solved inaccurate` proposals,
respectively. This resolves a numerical exception and permits continued
optimization; it does not supply a new optimizer comparison. The original
54-run table and figure retain all three failures.

## Data and reproduction

The public datasets contain every run, including failures:

- Classical: [JSON](../benchmarks/results/optiland-20261206/classical.json),
  [CSV](../benchmarks/results/optiland-20261206/classical.csv).
- Extended: [JSON](../benchmarks/results/optiland-20261206/extended.json),
  [CSV](../benchmarks/results/optiland-20261206/extended.csv).
- Separate correction: [JSON](../benchmarks/results/optiland-20261206/qp-followup.json),
  [CSV](../benchmarks/results/optiland-20261206/qp-followup.csv).

The environment uses Python 3.12.13, Optiland 0.6.3, NumPy 2.5.5, SciPy 1.18.1
and OSQP 1.1.3; hybrid uses Torch 2.11.0 with CPU execution. Exact task settings
and public source revisions are in the JSON. Optiland's bundled prescriptions
are loaded from the [MIT-licensed upstream package](https://github.com/optiland/optiland).

Recreate the figure and printed counts from the committed data:

```bash
python experiments/report_optiland.py plot \
  benchmarks/results/optiland-20261206/classical.json \
  benchmarks/results/optiland-20261206/extended.json \
  --output docs/figures/optiland-20261206
```

To repeat an experiment, use the corresponding source revision and task file.
For example, the extended hybrid command is:

```bash
PYTHONPATH=src python experiments/run_optiland.py \
  --task benchmarks/optical/optiland-extended/uv_projection-001.json \
  --method structured --backend hybrid --derivative reverse-ad \
  --seconds 60 --evaluations 1000000 --output results/uv-hybrid
```

Use `--method structured --derivative fd` or `--method trf --derivative fd`
for its paired references. Classical runs use `--evaluations 1500`, with
`--coordinates focal` only for the focal-chart candidate. The generator's
`export` command reads collected result, problem, trajectory and evaluation
files and reproduces the endpoint selection without rerunning optical work.
Its `followup` command takes `--previous` for the original public JSON,
`--runs` for the collected corrected result directories, `--public-source`
and `--output`; it retains the original outcomes alongside corrected states.

These starts measure transfer across the stated public prescriptions and small
physical perturbations. They do not cover freeforms, reflective paths, zoom,
multiple configurations or independent industrial acceptance requirements.
