# Research instructions

## Goal

Build one optical local optimizer that uses the same implementation and default behavior across many lens structures and reaches lower native merit than OpticStudio 2026 R1 at practical computation cost.

A useful change must improve the attainable lens, reduce computation, or reveal a mathematical relation that changes the research route. More files, more parameters, renamed components and per-lens code paths do not count by themselves.

## Read before changing code

Read, in order:

1. `README.md`
2. `docs/research-state.md`
3. `docs/research.md`
4. `docs/experiment-design.md`
5. `docs/optical-problems.md`
6. `docs/distributed-research.md`
7. the document for the mathematical structure being changed

Use `prompts/optimizer-research-agent.md` when starting a new Codex, Claude Code or Origo research process.

## Mathematical boundary

The optical evaluator supplies

$$
(x,L,U)\mapsto(r(x),F(x),J(x)),
$$

and the optimizer supplies

$$
(x,r,J,L,U,h)\mapsto\Delta x.
$$

Keep optics and optimization separate. The optimizer must not depend on a GUI, one lens file, one private evaluator or one proprietary engine. DLS/LM is the reference family; scalar damping and Gauss–Newton geometry are not assumed to be the final method.

## Research

Start from a precise question about representation, metric, local model, feasible motion, search subspace, step length, derivative use or basin selection. Express the proposed change mathematically, implement it, and run the same candidate on more than one optical family.

Keep a change when the same relation survives different structures and parameterizations. When a route gives only lens-specific gains, change the representation or model instead of adding another exception.

Private lenses measure engineering transfer. They must not be the only source of algorithm changes. Build public and generated optical problems across classical imaging, wide-angle, telephoto, microscopy, projection, reflective systems, aspheres, freeforms, zoom and other multi-configuration systems.

The primary comparison runs native OpticStudio DLS and the independent optimizer
on the same OpticStudio problem, preserving its initial state, variables, merit,
weights and constraints. Include native comparisons in each candidate round and
use those outcomes to select further changes. Open optical engines and SciPy
TRF support mechanism research; their results cannot stand in for Zemax wins.

Facts, deductions and hypotheses must remain distinct. Performance numbers must come from executable runs whose task, evaluator and computation are identified.

## Five-server work

The five servers share one job queue and one result format. Each run fixes:

$$
(\text{optimizer code},\text{optical problem},\text{initial state},\text{evaluator},\text{budget}).
$$

The worker returns the complete trajectory and final result. Parallelize different candidates, optical problems, starts and coordinate representations. Steps inside one optimization trajectory remain sequential unless the evaluator supports a mathematically valid batch.

Use separate worktrees or branches for independent hypotheses. Do not let several agents edit the same core file simultaneously. General code and public optical problems belong in the repository. Private lenses and complete private trajectories remain in the controlled experiment storage.

## Program improvement and learning

The current outer loop improves executable optimizer code: propose a mathematical change, run it, compare it across optical structures, and incorporate only relations that transfer.

Develop learning experiments alongside broader optical problems and numerical
algorithms. Compare decisions from the same optical state and scale training
with the available experience. Structured choices such as representation,
metric, local model, subspace, step scale and derivative refresh are natural
starting points; learned directions are also possible with a representation
that handles varying optical structures. Retain a learned component when it
improves unseen families at matched computation cost, including adaptation.

## Numerical requirements

- Compare methods from the same initial lens state and the same native merit definition.
- Treat units as coordinates rather than physics.
- Record residual evaluations, derivative work, evaluator time, optimizer time and wall time separately.
- Count every forward call used by numerical differentiation.
- Preserve native constraints and variable relationships.
- Use stable least-squares and constrained solves instead of explicitly forming $J^\top J$ when avoidable.
- Report results across optical families, including the worst regressions and computation cost.

## Reporting

For each completed line of work, state:

1. the mathematical change;
2. the optical problems and evaluators used;
3. final native merit and computation results;
4. the relation learned and the next change it implies.

Do not repeatedly narrate plans. Resolve ordinary path, import and command failures and continue the research in the same work period.

## Private material

Do not commit private lens files, vendor software, licenses, credentials, private merit settings, private trajectories or private numerical results to this public repository. Pass them through local paths or evaluator endpoints.
