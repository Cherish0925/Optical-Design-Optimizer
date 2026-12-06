# Distributed research on the optical optimizer

## Goal

Use the five servers to discover one optical local optimizer that transfers across lens structures and reaches lower native merit than OpticStudio 2026 R1 at practical computation cost.

The object being improved is executable optimizer code. It can change the coordinate representation, metric, local model, feasible motion, search subspace, step length, derivative use and trajectory through local basins.

The final method must explain its choices through observable optical and numerical state. Separate code paths chosen by lens name do not form a general optimizer.

## Current outer loop

The most direct route now is executable program improvement:

1. derive one mathematical hypothesis;
2. implement the corresponding code change;
3. run the candidate on several optical structures from identical initial definitions;
4. compare native merit and actual computation;
5. identify the state variable or relation that explains the result;
6. incorporate the relation into one common optimizer or abandon the route.

This uses the useful part of AlphaEvolve and FunSearch: proposed programs are judged by execution. The optical evaluator, rather than an agent's prose, determines whether the code improves the lens.

Maintain several executable candidates while their mathematical differences are unresolved. Remove candidates that are consistently dominated or whose gains disappear outside the problems that produced them. Preserve a losing candidate only when it reveals a distinct and useful relation.

## Optical problems and candidate code

Run candidates on the problems defined in `docs/optical-problems.md`. Public and generated problems supply breadth. OpticStudio supplies high-fidelity optical comparison. Private lenses measure engineering transfer.

A candidate may change

$$
(R,D,M,S,\Delta,q,p),
$$

where $R$ is the variable representation, $D$ the metric, $M$ the local model, $S$ the search subspace, $\Delta$ the step scale, $q$ the derivative decision and $p$ the physical step.

Each candidate should correspond to one clear mathematical change or one coherent replacement. Avoid accumulating independent switches without a state variable that explains when they help.

## Five-server execution

Use one shared job queue. Each job fixes:

$$
(\text{candidate code},\text{optical problem},\text{initial state},\text{evaluator},\text{budget}).
$$

A worker executes the job and returns the complete trajectory and final result. Jobs can run concurrently across candidates, problems, starts and coordinate representations. The causal steps of one optimization trajectory remain sequential unless the evaluator supports a valid batch.

The main work types are:

- create and normalize public or generated optical problems;
- propose and implement optimizer changes;
- run large numbers of open-simulator trajectories;
- run selected OpticStudio trajectories through persistent workers;
- compare trajectories and derive relations that transfer.

A physical server may perform any work according to available CPU, optical evaluator and license capacity. Use separate worktrees or branches for independent hypotheses. Merge a change after its mathematical meaning is clear and its behavior has been measured outside the problem that produced it.

## Comparison

For candidate $A$ and problem $\tau$, use

$$
g(A,\tau)=\log\frac{F_{\rm Zemax}(\tau)+\epsilon}{F_A(\tau)+\epsilon}
$$

to express native-merit improvement, while retaining wall time, residual work, derivative work, feasibility, optical failures and final lens state separately.

Across an optical family report:

- fraction of problems won;
- typical and lower-tail merit gain;
- largest regression;
- computation ratio;
- whether a different lens basin was reached.

Use the same candidate settings throughout the reported family. Choosing a different optimizer after seeing each lens result produces a collection of winners, not one optimizer.

## Reinforcement learning

Develop learning experiments alongside the optical problem collection and the
numerical algorithms. Start with executable choices whose consequences can be
compared from the same optical state. Expand training as useful trajectories
and optical structures become available; broad coverage is required for a
generalization claim, not for beginning a learning experiment.

The first learned component should make structured decisions

$$
\pi_\phi(s_k)\mapsto(R_k,D_k,M_k,S_k,\Delta_k,q_k),
$$

while the numerical core computes the physical step. Useful state can include residual size, singular values of the local sensitivity, model agreement, active constraints, derivative age, recent accepted steps and measured evaluator cost.

Open optical simulation can supply high-throughput experience. Native
OpticStudio comparisons run throughout the research and directly influence
policy evaluation and selection. Compare native DLS with the policy-controlled
optimizer through the same engine and problem definition; an open-engine score
does not establish a Zemax reward. Evaluate transfer on optical families that
did not influence the policy and count every adaptation evaluation.

A learned update direction is also a research option if its representation
handles different numbers of surfaces, variables and configurations. Compare
it with structured decisions and the numerical core on the same tasks and
computation allowance. Keep a learned component when it improves transfer,
including all task-specific adaptation in its cost.

The relevant lesson from AlphaZero and AlphaProof is generated experience followed by better decisions in a verifiable environment. The optical setting differs because ray tracing has finite precision, derivatives may be numerical and evaluation can fail. Native optical re-evaluation remains the source of the final merit.

## Research loop

Continue the following loop:

$$
\text{optical problems}
\rightarrow
\text{candidate code}
\rightarrow
\text{parallel trajectories}
\rightarrow
\text{shared relation}
\rightarrow
\text{simpler common optimizer}
\rightarrow
\text{new optical problems}.
$$

The useful output of a round is a stronger relation between observable state and effective update. The number of runs or code changes is not itself progress.

## Executing independent jobs

`experiments/run_jobs.py` runs a finite shared queue through local or SSH
workers. Each node has an explicit number of independent lanes. A lane keeps
its transport open and runs one experiment process at a time. Optical state
belongs to that experiment; `evaluate_batch` in a single native worker does
not imply concurrent ray tracing.

Prepare the same code and dependencies on the selected nodes, then write a
local manifest. For example:

```json
{
  "nodes": [{
    "name": "local",
    "slots": 4,
    "python": "/opt/optical-env/bin/python",
    "workspace": "/work/optical-optimizer",
    "output_root": "/work/optical-results/batch-01"
  }],
  "jobs": [{
    "id": "triplet-start-03",
    "argv": ["{python}", "{workspace}/experiments/run_optiland.py",
             "--task", "{workspace}/problems/triplet-start-03.json",
             "--output", "{output}/experiment"],
    "result_file": "experiment/result.json",
    "metadata": {"candidate": "fixed-code-revision", "family": "triplet"}
  }]
}
```

The task command and input define its numerical and time budgets. The runner
does not change them. A job may supply `"node": "local"` to keep a paired
comparison on the same hardware; otherwise the next available lane takes it.
A remote node additionally supplies an SSH argument
array such as `"ssh": ["ssh", "compute-node"]`; its other paths refer to that
remote filesystem. Replace the illustrative task command with an actual
installed experiment entry point.

```sh
python experiments/run_jobs.py run --manifest jobs.json --output batch-results
```

The coordinator saves each result as it arrives. Each worker keeps the exact
job, logs, result and experiment artifacts under its output directory. A
compact `result_file` is returned to the coordinator; large trajectories stay
at the reported location. Repeating the same manifest returns saved completed
results, including failures, without executing those experiments again. An
interrupted job remains attached to its original host and is reported for
continuation; a missing transport reply never authorizes repeating a running
optical computation.

BLAS and OpenMP use one thread per experiment by default. A job can override
that through its `env` mapping. Set lane counts from measured CPU, memory,
GPU and native-instance throughput, while preserving other running research.
An available GPU is useful only for code that actually uses it efficiently;
record traced rays or completed trajectories per second before expanding a
batch. Independent native instances may run in parallel when supported by
the installed engine and available license capacity.

## Completion

The research is complete when one unchanged optimizer implementation, or one structured learned policy with a fixed numerical core, maintains lower native merit than the 2026 R1 reference across broad unseen optical families at practical computation cost.

The final software should include:

- the mature numerical optimizer core;
- public optical problems and generators;
- distributed experiment runner;
- trajectory reader and comparison tools;
- an industrial C++ implementation of the stable algorithm;
- a technical account of the small number of mathematical relations responsible for the improvement.

The goal is independent optical optimization capability. Alpha systems provide useful methods for program improvement, generated experience and learned decisions; they do not define the optical algorithm.
