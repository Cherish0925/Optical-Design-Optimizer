# External optical evaluators

The optimizer must not know which optical engine produced its residuals and derivatives.

## Common contract

An evaluator supplies:

```text
n_variables
bounds
residual(x)
jacobian(x)  # native or numerical
work
```

The residual vector already contains the intended weighting. The adapter documents its relation to the engine's scalar merit.

## Zemax worker

OpticStudio is a Windows application. The intended deployment is:

```text
Linux research process
        |
        | local network / VM transport
        v
persistent Windows worker
        |
        | ZOS-API
        v
configured OpticStudio release
```

Keep OpticStudio alive across evaluations. Repeated application startup would contaminate numerical timing and waste a license seat.

The semantic operations are defined in [`worker-contract.md`](worker-contract.md).

## Other optical engines

A proprietary optical SDK can implement the same contract later. Adding an engine must not change optimizer mathematics.

## Private material

Lens files, binaries, licenses, credentials, private merit settings and private benchmark results remain in the controlled environment where they were supplied. Public code contains adapters and interfaces only.
