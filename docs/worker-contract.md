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

### Describe

Return variable identifiers, current values, lower and upper bounds, natural units or scale hints when available, and enough merit-operand metadata to explain how the residual vector is formed.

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

A Jacobian may be omitted. The Linux side can use the repository's bounds-aware finite-difference evaluator if residual vectors are available.

The native adapter reads the actual variable vector before each evaluation.
It can skip setters whose requested values exactly equal that live snapshot,
then reads the complete vector back. A mismatch or nonfinite readback retries
the original full-write path, retaining cross-variable solve behavior. Failure
rollback always writes the complete previous vector. No last-request cache or
tolerance-based suppression of small perturbations is used.

### Run reference local optimization

Input identifies the session and requests the engine's default local optimizer from the session's initial state. Output includes final variables, initial and final merit, elapsed time, the settings actually used, and any exposed work counts.

The reference run must use a fresh copy of the same initial lens used by the independent optimizer.

### Save and close

Saving is optional and writes only inside the controlled workspace. Closing releases the optical application state and any license seat held by the session.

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
