# Experiments

## Comparison unit

The irreducible comparison is one initial lens state optimized by two methods under the same optical definition:

$$
(x_0,\text{variables},L,U,\text{merit})
\xrightarrow{\text{method}}
(x_{\mathrm{final}},F_{\mathrm{final}}).
$$

Keep fixed:

- the initial lens file and configuration;
- variable identities and bounds;
- merit operands, targets and weights;
- optical-engine version;
- stopping interpretation;
- available CPU resources where time is compared.

## Quantities to report

For every run record:

- initial and final merit;
- final variable vector or final lens artifact in the controlled workspace;
- termination reason;
- wall time;
- optimizer CPU time;
- residual-vector evaluations;
- native Jacobian evaluations;
- Jacobian requests;
- ray-trace or operand failures;
- the exact method settings.

Aggregates across lenses should show the distribution, not only the average. Report how often each method wins, the size of the merit difference, and whether any method reaches a different lens basin.

## Three stages

### 1. Evaluator fidelity

The worker must reproduce the GUI's initial merit and default local-optimization result from the same file. Until this is true, algorithm comparisons are ambiguous.

### 2. Reference solver

Run the repository DLS/LM baseline through the same evaluator. This establishes how much of the gap is explained by a clean public implementation and where it fails.

### 3. Research methods

Change one mathematical representation at a time: metric, damping, feasible geometry, subspace, derivative policy or trajectory policy. Each change should answer a specific question and be compared against both the repository reference and the commercial reference.

## Public problems

Use analytic and public nonlinear least-squares problems to isolate mathematics, especially invariance, rank deficiency, bounds and derivative cost. Do not optimize the public suite at the expense of real optical behavior.

## Claims

A claim about optical improvement requires real optical evaluations. A claim about a general mathematical property requires problems outside one private lens family. State the domain supported by the result.
