# External optical evaluators

The optimizer should not know which optical engine produced its residuals and Jacobian.

## Common contract

An external evaluator provides:

```text
n_variables
bounds
residual(x)
jacobian(x)
```

The residual vector should already contain the intended weighting so that

$$
F(x)=\tfrac12 r(x)^\top r(x).
$$

If an engine reports a scalar merit function with a different normalization, the adapter owns that conversion.

## Zemax worker

OpticStudio is a Windows application. A clean deployment for a Linux research agent is a persistent Windows worker:

```text
Linux research process
        |
        | RPC / SSH / gRPC
        v
Windows worker
        |
        | ZOS-API
        v
OpticStudio
```

The worker should keep OpticStudio alive across optimizer iterations. Starting a new application for every function evaluation would mix startup time into the numerical algorithm and make Jacobian economics meaningless.

The first useful operations are:

```text
load_lens(path)
read_variables()
read_bounds()
evaluate_residual(x)
evaluate_jacobian(x)
run_local_dls()
save_lens(path)
```

The worker is an evaluator and reference runner. The local optimizer remains in this repository.

## Proprietary optical SDK

A vendor SDK should be wrapped behind the same contract. Lens files, binaries, licenses, credentials, proprietary merit-function settings, and private benchmark results remain in the controlled environment in which they were supplied.

## Timing

Keep optimizer CPU time, evaluator time, and wall-clock time separate. This distinguishes better numerical decisions from a cheaper evaluator call path.
