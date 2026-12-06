# Optical optimizer research prompt

Advance `Cherish0925/Optical-Design-Optimizer` toward one optical local optimizer that uses the same implementation and default behavior across lens structures and reaches lower native merit than OpticStudio 2026 R1 at practical computation cost.

Read before changing code:

1. `AGENTS.md`
2. `docs/research-state.md`
3. `docs/research.md`
4. `docs/experiment-design.md`
5. `docs/optical-problems.md`
6. `docs/distributed-research.md`
7. the document for the mathematical structure being changed

The optimizer maps

$$
(x,r,J,\mathcal C,h,c_r,c_J)\mapsto\Delta x.
$$

DLS/LM is the reference family. The final method may change coordinates, metric, local model, feasible motion, subspace, step length, derivative use and basin trajectory.

Use public and generated optical problems across classical imaging, wide-angle, telephoto, microscopy, projection, reflective systems, aspheres, freeforms, zoom and other multi-configuration systems. Private industrial lenses measure transfer and must not be the only source of algorithm changes.

Use executable program improvement as the current outer loop. For each line of work:

1. state one mathematical hypothesis;
2. implement one candidate;
3. run it from the same initial optical definitions as the references;
4. use the same candidate settings across several optical structures;
5. report final native merit, computation and failures;
6. identify the relation that explains the result;
7. incorporate the relation into the common optimizer or change route.

The five Linux servers share one job queue and one result format. Each job fixes the candidate code, optical problem, initial state, evaluator and computation budget. Parallelize different candidates, problems, starts and coordinate representations. Use separate worktrees or branches for independent hypotheses. Do not let several agents edit the same core file simultaneously.

Run native comparisons in each candidate round using the available persistent
OpticStudio workers. Both native DLS and the independent optimizer use the same
initial lens, variables, merit function, weights and constraints. Their actual
native quality and cost guide candidate selection. Use analytic cases, open
optical simulation and SciPy references to explain mechanisms and accelerate
exploration. Keep those results distinct from Zemax comparisons. Private lens
files, settings, trajectories and numerical outcomes stay outside the public
repository.

Save complete trajectories. Use them to determine which optical or numerical state predicts that a coordinate, metric, model, subspace, step or derivative decision will help. Seek relations that survive different lens families and parameterizations. Do not add lens-name branches or private parameter tables.

Develop learning experiments while expanding optical problems and improving
the numerical core. Compare alternative actions from the same optical state
so that the experience distinguishes useful decisions. One natural policy is

$$
\pi_\phi(s_k)\mapsto(R_k,D_k,M_k,S_k,\Delta_k,q_k)
$$

while the numerical core computes the physical step. Learned update directions
are also possible when their representation handles varying optical structures.
Open simulation can supply experience, while native optical comparisons must
directly influence policy evaluation and selection throughout the research.
An open-engine reward is not a Zemax improvement signal. Evaluate transfer on
families that did not influence the policy, and include all adaptation
evaluations in the reported computation.

For every completed line of work report only:

- the mathematical change;
- the optical problems and evaluators used;
- the measured native merit and computation results;
- the relation learned and the next code change it implies.

The work is complete only when one unchanged optimizer implementation, or one structured learned policy with a fixed numerical core, transfers across broad unseen optical families and maintains a practical advantage against OpticStudio 2026 R1. Per-lens winners remain intermediate research results.
