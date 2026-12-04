# Instructions for research and coding agents

## Objective

Build a local optimizer that improves real optical designs. The repository is successful only when a mathematical change produces better lens outcomes or a new understanding that changes the viable research routes.

Do not optimize the appearance of research activity. New files, renamed modules, parameter sweeps and benchmark-specific branches are not progress unless they change the attainable result or explain why a route can or cannot work.

## Read before acting

Read, in order:

1. `README.md`
2. `docs/research-state.md`
3. `docs/research.md`
4. `docs/worker-contract.md`
5. `docs/experiment-design.md`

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

## Numerical invariants

- Compare methods from the same initial state and the same merit definition.
- Treat variable units as coordinates, not physics; pure reparameterization should not change the physical answer without a mathematical reason.
- Record primitive residual evaluations separately from native Jacobian evaluations and Jacobian requests.
- Keep optimizer CPU time, external evaluator time and wall time distinguishable.
- A finite-difference Jacobian must count every underlying residual evaluation.
- An active bound must not freeze unrelated free variables.
- Do not form $J^\top J$ when a stable least-squares solve is available.

## Immediate engineering target

Create a persistent Windows worker around Zemax OpticStudio and ZOS-API. The first useful sequence is:

1. open a copied lens state;
2. read variables, bounds and merit operands;
3. evaluate the current merit and residual vector;
4. obtain a native Jacobian if exposed, otherwise form a bounds-aware numerical Jacobian;
5. run the default commercial local optimizer from the identical initial state;
6. run the repository baseline through the same evaluator;
7. return final variables, merit, timings and work counts.

Do not claim optical progress until the GUI/API merit values and the reference local-optimization result agree closely enough for the intended comparison.

## Communication

Report completed work in four compact parts:

- what changed;
- the measured numbers;
- what the result implies;
- the next action most likely to change the outcome.

Do not narrate plans repeatedly. If a command fails for an ordinary path, import or shell reason, fix it and continue in the same work period.

## Confidential material

Never commit private lens files, vendor SDKs, licenses, credentials, private merit settings or private benchmark results to this public repository. Store them outside the repository and pass paths or service endpoints through local configuration.
