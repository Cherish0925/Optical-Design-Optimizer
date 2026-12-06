# Optical evaluator worker contract

This document defines semantics, not a transport. SSH, HTTP, gRPC or another local protocol may be used without changing the optimizer.

The first implementation uses persistent JSON lines over a process or SSH;
see [usage and numerical semantics](zemax-worker.md). JSON is used for residuals
until measured serialization cost justifies binary transport.

## Purpose

A Windows worker turns a licensed optical engine into a deterministic evaluator for a Linux research process. It contains no optimizer policy.

## Session model

Each session owns a private copy of one lens state. Parallel sessions must not share mutable optical state.

### Open

Input:

```json
{"lens_path": "controlled/path/lens.zmx"}
```

Output:

```json
{
  "session": "opaque-id",
  "engine": "configured OpticStudio release",
  "n_variables": null,
  "n_residuals": null,
  "capabilities": {
    "residual_vector": true,
    "native_jacobian": false,
    "bounds": true,
    "reference_local_optimizer": true
  }
}
```

The worker fills the dimensions from the loaded lens; the example contains no lens-specific values.

`open` also returns `description`, the full initial description already computed
while loading that snapshot. Clients can pass it to `ZemaxResidualEvaluator`
without recalculating the merit or reading all operand values again. For older
workers that omit it, request `describe` once. The returned description remains
an initial-state record; later evaluations do not refresh it.
The experiment commands save it once in `problem.json`; iteration progress
does not copy the full operand table into every status update.

### Describe

Return variable identifiers, current values, lower and upper bounds, natural units or scale hints when available, and enough merit-operand metadata to explain how the residual vector is formed.

### Reset

`reset` reloads the session's immutable initial snapshot and rediscovers its
variables. The initial operand definition is retained separately from mutable
values, allowing the first `merit_file` evaluation after reset to use a fresh
bulk export. This avoids a duplicate full API table read inside the optimizer
timer. If an inactive row has a numeric value that the bulk reader cannot
refresh, reset retains the fresh-API path. An explicit `describe` always reads
the current table through the API; reopening another lens replaces the saved
definition.
The first bulk residual now has the same 13-digit export precision as later
bulk residuals. The native merit scalar remains full precision; bitwise
optimizer trajectories are not implied by this initialization change.

### Evaluate

Input:

```json
{
  "session": "opaque-id",
  "x": [0.0],
  "want_residual": true,
  "want_jacobian": false
}
```

Output:

```json
{
  "merit": 0.0,
  "residual": [0.0],
  "jacobian": null,
  "timing": {
    "total_seconds": 0.0,
    "residual_seconds": 0.0,
    "jacobian_seconds": 0.0
  },
  "work": {
    "residual_evaluations": 1,
    "native_jacobian_evaluations": 0
  }
}
```

The residual must already include the intended operand weights. Its norm must have a documented relation to the engine merit value. If exact equality to $F=\tfrac12\|r\|^2$ is impossible, the adapter must state and preserve the transformation.

`value_source` selects residual operand values: `api` reads native doubles,
while `merit_file` reads the bulk export's 13 significant decimal digits.
Both return the same full-precision native `CalculateMeritFunction` scalar in
`merit`; selecting bulk residuals does not round that scalar. Record the
residual source when comparing residual vectors or objective decompositions.
`paired_retracted.py --final-value-source merit_file` also uses bulk values for
the final residual read. Its default is `api`. Both reapply the accepted native
vector before evaluation and saving, and report the full-precision native MF.

A Jacobian may be omitted. The Linux side can use the repository's bounds-aware finite-difference evaluator if residual vectors are available.

The native adapter reads the actual variable vector before each evaluation.
It can skip setters whose requested values exactly equal that live snapshot,
then reads the complete vector back. A mismatch or nonfinite readback retries
the original full-write path, retaining cross-variable solve behavior. Failure
rollback always writes the complete previous vector. No last-request cache or
tolerance-based suppression of small perturbations is used.

Optional `observation_rows` reads existing one-based MFE Value cells. Optional
`observation_operands` reads native `GetOperandValue` queries, without adding
merit rows or changing weights. Each query has `type` and eight `parameters`
in native parameter-column order; the first two parameters must be integers.
For example, ETVA parameters `[surface, 0, 0, 1, 0, 0, 0, 0]` read the native
positive-y edge thickness at the clear semi-diameters (Mode 1). Mode 0 selects
the mechanical convention. These values keep the engine's lens units.

Returned `observations` contains row values first, then direct operand values,
in the respective request order. They are auxiliary outputs and never enter
the native residual norm. Their execution time is included in residual time;
`work.native_operand_evaluations` counts the direct queries separately. Each
direct query requires an integer `configuration` in multi-configuration systems.
The adapter selects that configuration for the native call and restores the original
configuration after the query batch, including on failure. A single-configuration
query may omit the field. Observing an existing MFE row remains a read of its
saved Value cell from the full merit calculation; it does not switch context.

### Run reference local optimization

Input identifies the session and requests the engine's default local optimizer from the session's initial state. Output includes final variables, initial and final merit, elapsed time, the settings actually used, and any exposed work counts.

The reference run must use a fresh copy of the same initial lens used by the independent optimizer.

### Save and close

Saving is optional and writes only inside the controlled workspace. Closing releases the optical application state and any license seat held by the session.

For a sequential campaign, `close_lens` closes the current session and its trace
while retaining the optical application and license. A subsequent `open` creates
a new session, loads another source, and establishes its own initial snapshot,
variables and merit cache. The old session identifier is no longer usable.
`close` and worker shutdown retain their application-release behavior. A campaign
can therefore amortize startup while each paired comparison restores its own
initial lens before independent optimization.

## Array transport

The semantic contract is independent of serialization. JSON is adequate for control messages. Large residual vectors and Jacobians should use a compact binary representation such as NumPy arrays, MessagePack or protobuf rather than decimal JSON.

## Failure semantics

Return a structured error when the optical engine cannot trace the lens, evaluate an operand, apply a variable value or access a license. Include the operation and engine message. Do not silently substitute a penalty value unless the experiment explicitly defines that mathematical behavior.

## Timing semantics

Separate:

- optimizer CPU time on Linux;
- worker transport time;
- optical residual time;
- optical Jacobian time;
- total wall time.

This prevents a faster communication path from being mistaken for a better numerical method.
