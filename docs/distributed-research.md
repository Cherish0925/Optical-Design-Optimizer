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

Reinforcement learning begins after the project has broad optical problems, stable evaluator interfaces and enough trajectories to represent different structures.

The first learned component should make structured decisions

$$
\pi_\phi(s_k)\mapsto(R_k,D_k,M_k,S_k,\Delta_k,q_k),
$$

while the numerical core computes the physical step. Useful state can include residual size, singular values of the local sensitivity, model agreement, active constraints, derivative age, recent accepted steps and measured evaluator cost.

Train first in high-throughput open optical simulation. Use OpticStudio for selected high-fidelity learning and comparison. Evaluate the learned policy on optical families that did not influence it and on private industrial lenses. Count every evaluation used for adaptation in the reported computation.

A policy over raw lens coefficients is postponed until it can represent varying numbers of surfaces, variables and configurations without depending on one file layout. The learned component remains only if it improves unseen families at matched computation cost.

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