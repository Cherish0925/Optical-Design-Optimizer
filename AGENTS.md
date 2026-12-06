# Instructions for research and coding agents

## Objective

Build one local optimizer that improves real optical designs and transfers across optical structures. The repository is successful only when a mathematical change produces better lens outcomes or a new understanding that changes the viable research routes.

Do not optimize the appearance of research activity. New files, renamed modules, parameter sweeps and benchmark-specific branches are not progress unless they change the attainable result or explain why a route can or cannot work.

## Read before acting

Read, in order:

1. `README.md`
2. `docs/research-state.md`
3. `docs/research.md`
4. `docs/worker-contract.md`
5. `docs/experiment-design.md`
6. `docs/optical-task-universe.md`
7. `docs/distributed-optimizer-evolution.md`

For a distributed research process, also use `prompts/optimizer-evolution-agent.md`.

The current state document is the boundary between established facts, open questions and hypotheses. Update it only when a result changes one of those categories.

## Mathematical scope

The optical evaluator supplies

$$
(x,L,U)\mapsto (r(x),F(x),J(x)),
$$

and the optimizer supplies

$$
(x,r,J,L,U,h)\mapsto \Delta x.
$$

Keep these roles separate. Do not place optimizer policy inside a Zemax or vendor adapter. Do not make the core optimizer depend on GUI automation, file formats or one proprietary engine.

DLS/LM is a reference point. Preserve it as a clean comparison, but do not assume that scalar damping, Gauss–Newton geometry or any existing module must survive in the final method.

## Current research target

The persistent OpticStudio worker and paired comparison path exist. The current target is a single frozen optimizer that transfers across a large optical task universe and reaches lower native merit than the 2026 R1 reference at practical cost.

Private lenses are industrial transfer tasks, not the complete discovery distribution. Build public and generated optical tasks across different lens families, parameterizations, constraints, configurations and starting basins. A method that wins only after lens-specific selection remains an intermediate candidate.

Use executable program evolution before attempting an unconstrained learned optimizer. Maintain diverse optimizer candidates, run them across diverse task families, and compress repeated wins into a smaller mathematical principle. Reinforcement learning should later select structured decisions such as representation, metric, local model, subspace, step scale and derivative policy; the numerical core should continue to compute the physical step.

## Research work

Prefer one decisive computation to many low-information runs. A useful result should do at least one of the following:

- lower final merit or cost on real optical problems;
- reveal a variable or representation that predicts optimizer behavior;
- explain several failures through one mathematical relation;
- rule out a broad route;
- expose a stronger route;
- show that a limitation came from implementation rather than mathematics.

When a route produces only local gains, change the representation, metric, subspace, model or experiment. Do not preserve a route because code has already been written for it.

Keep facts, deductions and hypotheses distinct. Never write performance numbers that were not produced by code in the current repository or by an explicitly identified external run.

## Distributed work

Treat all servers as one asynchronous experiment system. Parallelize independent candidates, tasks, starts and representations. Do not let several agents make conflicting edits to the same core file or run the same low-information sweep.

Each run should be determined by an immutable tuple

$$
(\text{candidate},\text{task},\text{budget},\text{evaluator})
$$

and should return a complete trajectory and terminal result. General code and public task definitions belong in the repository. Private tasks and full trajectories remain in the controlled experiment store.

## Numerical invariants

- Compare methods from the same initial state and the same merit definition.
- Treat variable units as coordinates, not physics; pure reparameterization should not change the physical answer without a mathematical reason.
- Record primitive residual evaluations separately from native Jacobian evaluations and Jacobian requests.
- Keep optimizer CPU time, external evaluator time and wall time distinguishable.
- A finite-difference Jacobian must count every underlying residual evaluation.
- An active bound must not freeze unrelated free variables.
- Do not form $J^\top J$ when a stable least-squares solve is available.
- Preserve the native optical task while changing only the optimizer.
- Report cross-family distributions, not only the best lens or the average.

## Communication

Report completed work in five compact parts:

- the mathematical change;
- the task families and evaluators used;
- the measured merit and cost distribution;
- the relation learned from the result;
- the next action most likely to change the outcome.

Do not narrate plans repeatedly. If a command fails for an ordinary path, import or shell reason, fix it and continue in the same work period.

## Confidential material

Never commit private lens files, vendor SDKs, licenses, credentials, private merit settings, private trajectories or private benchmark results to this public repository. Store them outside the repository and pass paths or service endpoints through local configuration.
