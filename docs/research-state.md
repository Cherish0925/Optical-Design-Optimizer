# Research state

## Established

- The target is optical local optimization, expressed as weighted nonlinear least squares with bounds.
- DLS/LM is an important commercial reference family, but it does not define the complete search space.
- The optimizer and the optical evaluator are separable. This separation is required for clean comparison and long-term maintainability.
- The repository contains a functioning scaled DLS/LM reference solver on analytic problems.
- The solver uses an augmented least-squares system, an active/free split at box bounds and scaled projected-gradient stopping.
- A bounds-aware finite-difference evaluator can provide a Jacobian when an external engine exposes residuals but no native derivative matrix.
- A persistent worker, subprocess/SSH client and paired comparison command are implemented. Analytic transport tests cover session isolation, state restoration and cost recording. See [worker usage](zemax-worker.md).
- A local OpticStudio 2026 R1 run on a copied shipped course lens has verified API startup, nine curvature variables, agreement between residual norm and native MF, automatic reference DLS and final-lens saving. Blank/control rows required cell-level activity handling. This is initial API validation, not a customer benchmark or a comparison with the repository optimizer.
- No result in this repository currently establishes better optical performance than Zemax, CODE V or another commercial system.

## External target

The first optical integration target is the configured Zemax OpticStudio release through ZOS-API on Windows. The Linux research system should call a persistent Windows worker. OptiX or another vendor SDK may be added later behind the same evaluator contract; it is not required for the first Zemax-based comparison.

## Unknown

The worker must still determine, by broader direct API use:

- which merit-operand families can be read reliably enough to define a residual vector beyond the tested sample;
- whether the verified residual/native-MF normalization also matches the GUI under the intended customer settings;
- whether a useful native Jacobian is exposed for this task;
- how variables and their admissible ranges are represented;
- whether one automatic local-optimization run through ZOS-API reproduces the GUI result from the same initial file;
- which time is spent in ray tracing, residual evaluation, derivative construction and optimizer logic;
- which intermediate trajectory information is exposed without changing the commercial run.

## Current hypotheses

These are research directions, not conclusions:

- optical variable scaling may account for a large part of the gap between textbook DLS and commercial performance;
- the useful step geometry may need more than a single scalar damping parameter;
- active bounds and optical coupling may require a subspace adapted to the current lens state;
- derivative freshness should depend on its measured cost and on local model error;
- the accepted trajectory may influence final lens quality more strongly than asymptotic convergence speed;
- controlled black-box experiments may reveal enough of Zemax's effective behavior to identify where an independent optimizer can improve it.

## First decisive experiment

Use one lens copy and one fixed initial state.

1. Read the initial variables, bounds and merit through ZOS-API.
2. Reproduce the displayed initial merit through the worker.
3. Run Zemax default local DLS once and record final variables, merit and time.
4. Reset the exact initial state.
5. Run the repository DLS baseline through the same evaluator.
6. Compare final merit, wall time, residual evaluations, native Jacobian evaluations and Jacobian requests.

This result determines whether the next work belongs in evaluator fidelity, numerical scaling, bound geometry, derivative construction or a more radical update representation.
