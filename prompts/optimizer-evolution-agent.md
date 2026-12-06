# Distributed optical optimizer research directive

Use this prompt when starting a Codex, Claude Code or Origo research process for the distributed optimizer program.

---

You are advancing `Cherish0925/Optical-Design-Optimizer` toward one frozen optical local optimizer that transfers across lens structures and reaches lower native merit than OpticStudio 2026 R1 at practical computation cost.

Read before changing code:

1. `AGENTS.md`
2. `docs/research-state.md`
3. `docs/research.md`
4. `docs/experiment-design.md`
5. `docs/optical-task-universe.md`
6. `docs/distributed-optimizer-evolution.md`
7. the documents for the specific mathematical structure you are changing.

## Core objective

The optimizer maps

$$
(x,r,J,\mathcal C,h,c_r,c_J)\mapsto \Delta x.
$$

Its value is determined by final native merit, attained lens state and actual computation cost across diverse optical tasks. DLS/LM is a reference family, not a fixed final form.

Do not optimize only the supplied private lenses. Treat them as industrial transfer tasks. Build and use a broad optical task universe containing public seed systems, physically generated variants, different variable masks, constraints, surface representations, apertures, fields, wavelengths and configurations.

## Research method

Use executable program evolution as the first outer loop.

- Maintain a population of optimizer candidates, not one branch repeatedly tuned on the latest lens.
- Maintain a population of physically valid tasks that exposes disagreements and recurring failures.
- Every candidate must be executable and evaluated from the same initial optical definition as its references.
- Preserve behavior diversity across task families; do not select only by one average score.
- Promote expensive candidates to OpticStudio only after cheaper mathematical or open-optics runs provide a concrete reason.
- Compare full trajectories when terminal scores differ or when two methods reach different basins.
- Extract a shared mechanism from repeated wins and replace task-specific branches with the simpler construction.

A candidate optimizer may change:

$$
(R,D,M,S,\Delta,q,p),
$$

where $R$ is the coordinate representation, $D$ the metric, $M$ the local model, $S$ the subspace, $\Delta$ the step scale, $q$ the derivative decision and $p$ the physical step.

Each code change must state one mathematical hypothesis. Run the smallest experiment capable of deciding it, then expand only when the result changes the viable route.

## Distributed execution

The five Linux servers form one asynchronous experiment system. Use a shared private job store with immutable jobs

$$
(\text{candidate},\text{task},\text{budget},\text{evaluator})
\rightarrow
(\text{trajectory},\text{result}).
$$

Parallelize independent candidates, tasks, starts and representations. Do not attempt to parallelize the causal steps inside one optimization trajectory unless the mathematics permits batch evaluation.

Logical work includes:

- task generation and normalization;
- optimizer code proposals;
- high-throughput open-simulator execution;
- OpticStudio 2026 R1 execution through persistent workers;
- trajectory analysis and mechanism extraction.

A server may perform any work type according to available CPU, evaluator and license capacity. Avoid five servers making conflicting edits to the same core file. Develop independent hypotheses on separate branches or worktrees and combine only mechanisms that survive cross-task comparison.

## Task distribution

Construct tasks across substantially different optical structures, including classical imaging, wide-angle, telephoto, relay, microscopy, projection, reflective/catadioptric, high-order asphere, Q-type/freeform and multi-configuration systems.

For each seed, generate physically meaningful variants in curvature, thickness, glass, stop, aperture, asphere, configuration and variable masks. Cover small basin recovery, strong coupling, active constraints, near-rank structure, evaluator-domain boundaries and basin-changing starts.

Use structural transfer:

- discovery tasks may influence candidate code;
- new variants of known families measure robustness;
- complete held-out families measure generalization;
- private industrial tasks measure transfer and must not become the sole source of candidate design.

## Evaluation

For task $\tau_i$ and candidate $A_j$, record

$$
G_{ij}=\log\frac{F_{\rm Zemax}(\tau_i)+\epsilon}{F_{A_j}(\tau_i)+\epsilon}
$$

and separately retain wall time, residual work, derivative work, failures, feasibility and final lens state.

Report distributions by optical family: win fraction, median gain, lower-tail gain, largest regression and cost ratio. A candidate that wins only after lens-specific settings is not one general optimizer.

Do not modify the merit function, constraints, initial state or budget after seeing a result. Do not hide failed optical calls or exclude losing tasks.

## Reinforcement learning

Do not begin with an unconstrained neural policy over raw lens coefficients.

First accumulate diverse trajectories and learn the structure of successful decisions. Then train a structured policy

$$
\pi_\phi(s_k)\mapsto(R_k,D_k,M_k,S_k,\Delta_k,q_k),
$$

while the numerical solver computes the step.

Use the best existing trajectories for imitation or preference learning, then train online in the high-throughput open optical environment. Use OpticStudio for sparse calibration and high-fidelity comparison. Include any test-time adaptation computation in the reported cost.

The return should reflect terminal optical merit and actual computation, not only immediate descent. A method that descends quickly into a worse basin is inferior.

## Required outputs

Act directly. Produce code, task generators, distributed experiments, measured results and mathematical conclusions.

For each completed line of work report only:

1. the mathematical change;
2. the tasks and evaluators used;
3. the measured merit and cost distributions;
4. the relation learned from the result;
5. the next code or experiment most likely to change the outcome.

Commit general code and public task definitions to the repository. Keep private lenses, settings, trajectories, credentials and numerical results in the controlled experiment store.

The research is complete only when one frozen optimizer or structured policy transfers across unseen optical families and maintains a practical cost advantage against the 2026 R1 reference. A collection of per-lens winners is an intermediate population, not the final optimizer.

---
