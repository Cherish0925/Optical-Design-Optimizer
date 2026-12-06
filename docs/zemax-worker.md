# Direct Zemax worker

The worker keeps one licensed OpticStudio Standalone instance alive for a lens
session. The Linux optimizer uses a persistent JSON-lines connection. Its process
command can use SSH or a relay to a Windows node. The transport does not require
an MCP server or GUI automation.

## Install

On Windows, install OpticStudio and verify that it opens under the worker's
Windows account. Install this repository in a separate Python environment:

```powershell
python -m venv C:\OpticalDesign\venv
C:\OpticalDesign\venv\Scripts\python.exe -m pip install ".[zemax]"
C:\OpticalDesign\venv\Scripts\python.exe -m optical_design_optimizer.zemax.worker --workspace C:\OpticalDesign\runs
```

The last command reads requests from stdin. Each line is one request:

```json
{"id":1,"operation":"probe","parameters":{}}
{"id":2,"operation":"open","parameters":{"lens_path":"C:\\Lenses\\example.zmx"}}
```

Use the returned `session` in subsequent `describe`, `evaluate`,
`evaluate_batch`, `reset`, `run_reference_local_optimization`, `save` and `close`
requests. `probe` actually tries to connect to the licensed engine. Missing
installation or license is a structured error, not a synthetic optical result.
Pass `--install-dir` and `--net-helper` when using a selected side-by-side
installation or a nonstandard Zemax data directory.

On Linux, store the exact process argument list in a private `worker-command.json`.
For example, using an already configured SSH host alias:

```json
["ssh", "-T", "zemax-vm", "C:\\OpticalDesign\\venv\\Scripts\\python.exe -u -m optical_design_optimizer.zemax.worker --workspace C:\\OpticalDesign\\runs"]
```

Configure SSH authentication outside this repository. The command launches one
worker for the entire client connection, not one process per evaluation.

```bash
python -m optical_design_optimizer.zemax.compare \
  --command-file /private/worker-command.json \
  --lens 'C:\Lenses\example.zmx' \
  --output /private/experiments/new-run
```

The output directory must be new. Initial state, problem description, reference
result and baseline result are written incrementally, retaining completed work
if a later step fails. The worker keeps an immutable initial `.zos` snapshot,
final lenses and an `evaluations.jsonl` trace inside its private session folder.
The input lens is never saved over. External catalogs and other lens dependencies
must also be available in the Windows environment.

## Numerical meaning

For active weighted operands the adapter uses

$$r_i=\sqrt{\frac{|w_i|}{\sum_j|w_j|}}(v_i-t_i).$$

Thus `norm(r) = engine_MF`, while the solver's `F = engine_MF**2 / 2`.
Each evaluation checks the reconstructed norm against `CalculateMeritFunction`.
Boundary operands already encode satisfied inequalities in their returned
values; they are not converted into invented box bounds. Negative weights
represent Lagrangian constraints in Zemax. They are reported explicitly; the
unconstrained baseline comparison refuses to claim an equivalent problem until
that constraint handling is connected. Scalar evaluation and reference runs
remain accessible.

The API's row `IsActive` indicates that the row exists. Blank and control rows
may still have inactive numeric cells returning NaN or infinity. The adapter
uses the weight cell's activity to identify evaluable rows and represents
unavailable numeric metadata as `null`. A nonfinite value in a weighted
evaluation remains an error; it is never silently removed from the objective.
The full-precision reader obtains the editor once per table and each numeric
cell's activity once per row, avoiding repeated remote property calls. Targets,
weights and values remain fresh native doubles; no metadata is reused across
calculations.

The adapter scans the editor-provided column ranges, including multi-configuration
variables and the varying model-glass coordinates. Surface radius is exposed
as curvature, permitting finite coordinates at planar surfaces. The number of
mapped variables is checked against the commercial local optimizer. An unmapped
degree of freedom produces an actionable error instead of a silently smaller
problem. Explicit independent box bounds have not been extracted; all original
merit operands and solves are preserved.

No native Jacobian is connected yet. The existing finite-difference evaluator
supplies derivatives, with `--step-scale-file`, `--fd-method`, `--fd-relative-step` and
`--fd-minimum-step` available for the actual variable coordinates. Default
steps are not established as appropriate for high-order optical coefficients.
Both the baseline comparison and `experiments/paired_retracted.py` expose
`--fd-method central|forward|forward-first` and `--fd-relative-step`, and record those settings
with their results. The default remains central differences. Without a step
override, central differences use machine epsilon to the one-third power and
one-sided methods its square root. `forward-first` uses one additional residual
call per free column, reversing direction when the available interval requires
it and dividing by the actual representable step. The existing `forward`
method retains its second-order one-sided stencil using two extra calls when
room permits. Central differences use a second-order one-sided stencil at an
explicit bound. A caller can choose a larger first-order step
when evaluator precision requires it.
An `EvaluationFailure` at a perturbation can use the valid opposite side at
the same interval. Previously sampled points are reused. If the second
one-sided point fails, the available first-order slope is retained; if neither
side is valid, the Jacobian request fails with its column and interval. Failed
calls count toward residual work and `paired_retracted.py` records recovered
failures in `derivative-domains.jsonl`. This does not change successful
stencils, shrink intervals, or retry transport/programming errors.
With `--coordinates`, the relative step is applied in those supplied coordinates.
The experimental `paired_retracted.py --fd-response-scaled` option shortens
subsequent intervals using the current native residual norm and the previous
measured Jacobian's column norms. Appended observations are excluded. The first
Jacobian and default behavior are unchanged; see the [formula and limitations](experiment-design.md#experimental-local-response-intervals).

The optional contracted trial also retains nonlinear equality constraints.
After halving a rejected step, the solver applies the same equality correction
as for the full step, counts those forward calls, and accepts only after the
original feasibility tolerance and corrected objective decrease hold. Running
out of evaluation budget during correction leaves the previous accepted state.

## Variable assignment and timing

Each evaluation reads the actual current coordinates before applying the
requested vector. Setters are skipped only for exactly equal coordinates in
that fresh snapshot. The adapter still reads back the complete vector; a
mismatch caused by setters or solves falls back to the original full write.
Failure rollback always uses full writes. No cached requested vector stands
in for the engine state.

This can reduce assignment overhead for repeated or sparse coordinate changes.
A full state transition may need every setter and should be timed separately.
`total_seconds - residual_seconds` includes variable access and other
bookkeeping; it does not isolate setter time. An evaluator speedup does not by
itself establish a faster or better completed optimization.

Skipping an unchanged setter and reapplying the same logical coordinate need
not produce bitwise identical optical output. Coordinate conversion and native
state updates can introduce small floating-point differences. Compare actual
coordinates, residuals, raw observations and native merit, and report the
observed differences instead of assuming exact identity. A controlled
derivative comparison should reproduce the same applied native state before
comparing Jacobians; a freshly loaded file and its fully reapplied coordinate
vector are not guaranteed to agree in their last bits. Validation on one lens
does not establish equivalence for every solve or configuration type.

## Bulk residual values

`evaluate` and `evaluate_batch` accept `value_source="merit_file"`. This uses
`SaveMeritFunction` to retrieve the entire value column in one engine call.
The export contains 13 significant decimal digits; the default `"api"` returns
native double values. Use API values for final comparisons and account for the
export precision when choosing finite-difference increments.

```python
evaluator = ZemaxResidualEvaluator(client, session, value_source="merit_file")
```

The optional `observation_rows=[...]` argument returns raw values from selected
one-based merit-editor rows in an `observations` array, including zero-weight
rows. It does not change the residual vector or its normalization. Experimental
composite models can use these geometric outputs without treating them as
additional objective terms; see [the composite model](composite-model.md).

On a 398-residual sample, full evaluation through this bulk path took about
45 ms, compared with about 2.5 s when repeatedly reading all editor metadata.
Switching the per-row loop from Python to C# did not materially reduce its
cross-process cost. These timings describe one local optical node.

OpticStudio's `9e9` failed-evaluation result raises `EvaluationFailure`; stale
operand values are not returned as a residual. A finite-difference wrapper
counts failed forward calls. An optimizer can reject that trial and contract
its step while unrelated transport and programming errors remain visible.

## Comparison and concurrency

The reference uses DLS and Automatic cycles, records the selected core count,
and always starts from the saved initial snapshot. GUI equivalence still needs
measurement under matching settings. The baseline reloads the same snapshot.
After differentiation it reapplies the accepted final vector before saving.
Zemax-internal evaluation counts are unavailable and represented as `null`.
The baseline reports primitive residual calls and Jacobian requests separately.
Wall time, Linux process CPU time, worker dispatch time and optical residual
time are distinguished; dispatch overhead includes serialization and waiting,
so it is not labeled pure network latency.

One worker serializes access to one mutable optical system. `evaluate_batch`
reduces round trips but is sequential inside that worker. Independent workers
have independent processes and lens states; their admitted concurrency and
CPU allocation should follow measured throughput and available license capacity.
Disconnects are not automatically replayed. EOF closes the owned application.

## Validation status

The transport and paired-run tests use an explicitly named analytic fixture.
They establish persistence, session isolation, initial-state restoration, work
accounting and saving the accepted state after numerical differentiation.
Native descriptor and Windows standard-handle writes are tested separately to
ensure engine diagnostics cannot corrupt the JSON protocol, including shutdown.

On 2026-12-05, a local OpticStudio 2026 R1 experiment loaded a shipped course
lens, enabled radius variables in a copy, reconstructed its native MF from the
operand residuals, ran DLS with Automatic cycles and saved the final lens.
That experiment exercises the actual API. It does not establish GUI equivalence,
customer-lens coverage or an independent optimizer's performance. Its course
merit function includes a Lagrangian operand, so the unconstrained paired runner
cannot claim an equivalent comparison on it.

Two simultaneous Linux clients were also checked against independent instances:
one changed a curvature while the other retained its initial MF. Both restored
the initial variables and saved the same final optical state. This establishes
two-client isolation on that sample, not a large-scale throughput result.

API references:

- [Standalone Python example](https://developer.synopsys.com/docs/zos-api-interface-2025-r2/page_ex01_py.xhtml)
- [Merit definition and negative weights](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v261/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Modifying_the_merit_function.html)
- [Editor cells and solve types](https://developer.synopsys.com/docs/zos-api-interface-2025-r2-sp04/interface_z_o_s_a_p_i_1_1_editors_1_1_i_editor_cell.xhtml)
- [Model-glass coordinates](https://developer.synopsys.com/docs/zemax-opticstudio-zos-api-2026-r1/reference/interface_z_o_s_a_p_i_1_1_editors_1_1_i_solve_material_model.md)
- [Local optimization](https://developer.synopsys.com/docs/zos-api-interface-2024-r2/interface_z_o_s_a_p_i_1_1_tools_1_1_optimization_1_1_i_local_optimization.xhtml)
