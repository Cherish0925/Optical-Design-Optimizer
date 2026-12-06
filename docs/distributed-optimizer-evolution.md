# Distributed optimizer evolution

## Research target

Build one optical local optimizer that transfers across lens structures and reaches lower native merit than OpticStudio 2026 R1 at practical computation cost.

The evolving object is executable optimizer code, not a list of per-lens settings. Write the optimizer as

$$
\mathcal A_\theta(s_k,\tau)\mapsto a_k,
$$

where $\tau$ is an optical task, $s_k$ is the current optimization state and

$$
a_k=(R_k,D_k,M_k,S_k,\Delta_k,q_k,p_k)
$$

selects a representation, metric, local model, subspace, step scale, derivative decision and physical step.

The final result should be a compact method whose choices follow from observable local structure. Hundreds of unrelated branches are not a general optimizer.

## What to take from the Alpha systems

The useful ideas are different across the Alpha family.

### AlphaEvolve and FunSearch: evolve executable programs

The closest direct model is program evolution:

1. an LLM proposes a code change;
2. executable evaluators run the candidate;
3. measured results enter a program population;
4. promising and behaviorally diverse candidates become parents for later proposals.

The key property is that quality is decided by execution, not by the model's description of its own idea. For this repository, candidates can change optimizer mathematics, task generation or the run-time selection policy, but they must preserve the evaluator definition.

### AlphaZero: learn search from repeated interaction

AlphaZero combines a learned policy/value model with search and improves from generated experience. Its direct analogue becomes useful only after the optical environment and task distribution are stable enough to define repeated episodes.

The early project should not replace the optimizer with an unstructured neural policy over raw lens variables. A more natural learning target is the structured decision

$$
\pi_\phi(s_k)
\mapsto
(R_k,D_k,M_k,S_k,\Delta_k,q_k),
$$

while a numerical solver computes the final step within the selected structure.

### AlphaProof: synthetic variants, verifiable outcomes and test-time adaptation

AlphaProof learns in a formal environment, trains on a large generated problem distribution and can adapt through related variants of a difficult target problem. The optical analogue is:

- generate physically valid variants around many seed systems;
- use the optical evaluator as the source of objective outcomes;
- learn general update behavior across the large task distribution;
- for a new lens, spend a bounded adaptation budget on nearby starts or task variants;
- include all adaptation computation in the reported cost.

The optical evaluator is not a formal proof kernel: ray tracing, finite precision and incomplete derivative access matter. Outcomes therefore require native re-evaluation and explicit cost accounting.

### AlphaDev: search low-level algorithm space when the evaluator is exact

AlphaDev shows that reinforcement learning can discover better low-level algorithms when correctness and latency are automatically measurable. This idea is most relevant to stable numerical kernels, linear algebra and batched evaluation after the higher-level optical update law is understood. It should not distract from discovering the right optical geometry.

## Two interacting populations

Maintain two evolving populations.

### Optimizer population

An optimizer candidate contains executable code plus its behavior vector across task families. Candidate changes may alter:

- coordinate representation;
- local metric;
- local residual or composite model;
- feasible-space treatment;
- search subspace;
- damping, trust radius or line search;
- Jacobian refresh, reuse or low-rank update;
- curvature probes;
- basin-transition behavior;
- run-time policy selecting among these structures.

Prefer coherent replacements or one interpretable structural change. A candidate that adds a lens-name branch or memorized private parameter is invalid as a general method.

### Task population

A task candidate contains a physically valid optical problem and metadata describing the structure it probes. Tasks evolve by:

- perturbing physical variable blocks;
- changing variable masks and parameterizations;
- varying aperture, field, wavelength and configurations;
- activating or deactivating constraints through valid starting states;
- moving between easy basin recovery and basin-changing starts;
- searching for problems where strong optimizers disagree.

The task population prevents the optimizer population from collapsing onto a small fixed benchmark.

## Candidate behavior and selection

For task $\tau_i$ and candidate $A_j$, record

$$
G_{ij}=\log\frac{F_Z(\tau_i)+\epsilon}{F_{A_j}(\tau_i)+\epsilon},
$$

along with wall time, residual work, derivative work, failures, feasibility and final lens state.

Do not reduce the population immediately to one weighted scalar. Preserve candidates that occupy different useful regions of behavior space:

- broad cross-family improvement;
- exceptional performance on a structurally important difficult family;
- substantially lower evaluator cost at similar final merit;
- a simpler mechanism explaining several previous failures.

The final solver is selected for robust transfer, not for being the best member on one task. A portfolio can be useful during research, but it is not evidence that one optimizer generalizes.

## Evaluation cascade

Use progressively more expensive environments.

### 1. Mathematical execution

Run analytic and algebraic cases to establish invariance, feasibility, coordinate correctness and the intended local model. These runs remove impossible candidates cheaply.

### 2. Large open optical population

Run broad generated task families in an open optical simulator. This tier supplies scale, diversity and trajectories. It is also the natural place for online reinforcement learning because evaluator throughput is high.

### 3. OpticStudio 2026 R1

Promote selected candidates and tasks to the persistent ZOS-API workers. Use native merit, the same initial state and the same physical task. Select promotions by uncertainty, disagreement, family coverage and the likelihood of changing the current conclusion.

### 4. Industrial transfer

Run frozen candidates on private industrial tasks. Do not use repeated private feedback to grow lens-specific branches. If a failure reveals a general optical structure, reproduce that structure in public or generated tasks and solve it there.

## Five-server execution

Treat the five servers as one asynchronous experiment system rather than five isolated research conversations.

Logical work types are:

1. generate and normalize optical tasks;
2. propose optimizer code changes;
3. run high-throughput open-simulator trajectories;
4. run license-limited OpticStudio trajectories;
5. analyze trajectories and extract cross-task mechanisms.

Servers should pull independent jobs from a shared queue. A physical server need not have a permanent role; scheduling should follow available evaluator, CPU and license capacity.

Each job is immutable:

$$
(\text{candidate},\text{task},\text{budget},\text{evaluator})
\rightarrow
(\text{trajectory},\text{result}).
$$

This permits parallel execution without allowing one worker to silently change the task definition. Results should be append-only in the private experiment store. The public repository receives general code, task generators, public seeds and conclusions.

## Evolution cycle

A productive cycle is:

1. sample tasks to improve structural coverage or expose current uncertainty;
2. select parent programs using both performance and behavioral diversity;
3. ask agents for a precise mathematical hypothesis and a code patch;
4. run cheap mathematical and open-optics evaluations;
5. promote informative candidates to OpticStudio;
6. compare trajectories, not only terminal scores;
7. identify a repeated structural relation;
8. replace or simplify the optimizer around that relation;
9. evaluate the frozen candidate on family transfer and industrial transfer tasks.

The unit of progress is a stronger relation between observable state and effective update, not the number of cycles.

## Reinforcement learning phase

Deep reinforcement learning becomes valuable after the task universe and trajectory schema are sufficiently broad.

### State

Use compact optical and numerical features, for example

$$
s_k=\{
\|r_k\|,
\sigma(J_k),
\kappa(J_k),
\rho_{k-1},
\text{constraint activity},
\text{derivative age},
\text{model-error history},
\text{variable blocks},
 c_r,c_J
\}.
$$

Raw lens coefficients can be supplied through structured block encoders, but the policy should not depend on a fixed number or ordering of surfaces.

### Action

Start with structured decisions:

- coordinate or metric family;
- GN/composite/low-rank-curvature model;
- subspace dimension and basis source;
- damping or trust-radius update;
- full, contracted or non-monotone trial;
- derivative refresh, reuse, rank-one update or directional probe.

Let the numerical core solve the selected subproblem. This preserves interpretability and makes transfer across variable dimensions easier.

### Return

Use terminal optical outcome and actual computation cost. A representative return is

$$
R(\tau,A)=
\log\frac{F_0+\epsilon}{F_{\rm final}+\epsilon}
-\alpha\log\left(1+\frac{T}{T_Z}\right)
-\beta N_{\rm fail},
$$

with feasibility violations represented by their native optical effect rather than an invented reward. One-step merit reduction alone is insufficient because it can favor trajectories that enter a poor basin.

### Training route

1. learn from the best existing trajectories through supervised imitation or preference learning;
2. train online in the open optical task universe;
3. calibrate on a limited set of OpticStudio tasks;
4. evaluate the frozen policy on unseen families and private industrial tasks;
5. include test-time adaptation cost in the final comparison.

Do not begin by training a large policy on the private lens set. That would increase model capacity while reducing the supported domain.

## Test-time adaptation

For a new task $\tau$, bounded adaptation can generate nearby starts, short trajectories or controlled parameterization variants. It may update the structured policy or select among archived mechanisms. The complete adaptation budget belongs to the optimizer cost.

The core solver and task-independent representation remain frozen. Adaptation that uses repeated full optimization of the target lens until a favorable setting is found is ordinary per-lens tuning, not generalization.

## Mechanism extraction

Program evolution can discover many winning patches. The research contribution comes from compressing repeated wins into a smaller principle.

For each family of successes, ask:

- Which state variable predicted the win?
- Which part of the update changed the reachable design?
- Does the same relation survive a different lens family and parameterization?
- Can several candidate branches be replaced by one mathematical construction?
- Does the construction predict a new task on which it should win?

Promote a mechanism into the core optimizer only after its prediction survives tasks that did not produce it.

## Common failure modes

- Evolving only on the private lenses.
- Selecting the best method separately for every test lens and presenting the portfolio as one optimizer.
- Maximizing average merit gain while hiding severe regressions.
- Rewarding short-term descent without final basin quality.
- Training a high-capacity policy before building task diversity.
- Using OpticStudio for every speculative candidate when a cheaper evaluator can reject it.
- Mutating the merit function, constraints or budget after seeing which method wins.
- Accumulating modules without a state variable that explains when each is useful.

## Deliverables

The completed research system should produce:

1. a large, structured optical task universe with family-level transfer splits;
2. a distributed runner for candidate–task experiments;
3. a population and archive of executable optimizer candidates;
4. complete trajectories with physical and numerical state;
5. a frozen optimizer or structured policy that transfers across optical families;
6. an industrial C++ implementation of the mature numerical core;
7. a technical account of the small number of principles responsible for the improvement.

The target is not an imitation of any Alpha system. The target is to use the parts that fit this scientific object: executable program evolution, generated experience, strong automatic evaluation, task curricula, structured search and eventual policy learning.

## Primary references

- Silver et al., [Mastering the game of Go without human knowledge](https://www.nature.com/articles/nature24270), 2017.
- Google DeepMind, [AlphaZero and MuZero](https://deepmind.google/research/alphazero-and-muzero/).
- Google DeepMind, [FunSearch](https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/).
- Google DeepMind, [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/).
- Hubert et al., [Olympiad-level formal mathematical reasoning with reinforcement learning](https://www.nature.com/articles/s41586-025-09833-y), AlphaProof.
- Google DeepMind, [AlphaDev discovers faster sorting algorithms](https://deepmind.google/blog/alphadev-discovers-faster-sorting-algorithms/).
