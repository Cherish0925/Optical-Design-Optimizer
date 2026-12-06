# Optical task universe

## Purpose

A local optimizer cannot be made general by repeatedly improving a small private lens set. Private lenses are high-value industrial transfer problems. They are not the complete discovery distribution.

The research object is a distribution of optical local-optimization tasks

$$
\tau=(\mathcal L,x_0,\mathcal V,\mathcal C,r,F,\mathcal E,B),
$$

where

- $\mathcal L$ is the optical structure and configuration state;
- $x_0$ is the initial design;
- $\mathcal V$ defines the variable identities, parameterization and units;
- $\mathcal C$ contains equality, inequality, solve and configuration coupling;
- $r$ and $F$ are the native residual vector and scalar merit;
- $\mathcal E$ is the evaluator implementation and optical-engine release;
- $B$ is the available computation budget.

The optimizer should improve tasks drawn from a broad $\mathcal D_{\rm optics}$, not memorize a finite list of lens files.

## Task sources

Use four complementary sources.

### 1. Analytic optical and numerical microproblems

These isolate one mathematical structure at a time:

- unit and coordinate changes;
- rank loss and nearly dependent sensitivities;
- active sum and maximum penalties;
- nonlinear equalities and retraction;
- finite-difference domain boundaries;
- expensive derivatives;
- smooth residual curvature;
- multiple basins.

They establish why a method behaves as it does. They are not evidence of optical superiority by themselves.

### 2. Open optical systems

Assemble a public seed library spanning substantially different optical structures. Useful families include:

- singlets, achromatic doublets and Cooke triplets;
- Tessar, Petzval and Double-Gauss forms;
- retrofocus, wide-angle and fisheye systems;
- telephoto and long-focus systems;
- macro, relay and projection systems;
- microscope and telescope objectives;
- reflective and catadioptric systems;
- spherical, conic, polynomial-asphere, Q-type and freeform surfaces;
- zoom, focus and other multi-configuration systems.

The list is a coverage map, not a fixed taxonomy. Add a family when it introduces a new optimization structure: a different coupling pattern, constraint geometry, variable representation, evaluation domain or basin topology.

Open optical engines can generate and evaluate large task populations cheaply. Selected tasks should then be translated to the high-fidelity evaluator without changing their physical definition.

### 3. Programmatically generated variants

For a seed design $x^*$, generate local-optimization starts

$$
x_0=x^*+S\delta,
$$

where $S$ maps dimensionless perturbations into physical optical coordinates. Independent Gaussian noise in raw coefficient units is not a sufficient generator. Perturbations should act on meaningful blocks:

- curvature and optical power;
- air and glass thickness;
- stop position and aperture;
- glass index and dispersion;
- conic and high-order asphere coefficients;
- configuration-owned and configuration-shared variables;
- compensators and constrained groups.

Vary the distance from the seed so that tasks range from local basin recovery to basin-changing starts. Also vary:

- variable masks and parameterizations;
- field, wavelength and aperture sets;
- merit weights and target levels while preserving the physical task;
- active and initially inactive constraints;
- evaluator cost and derivative availability;
- configuration coupling.

Each generated task must remain a valid optical problem. A generator that creates mostly ray failures teaches the optimizer little about useful design motion.

### 4. Private industrial tasks

Private lenses measure transfer to real engineering distributions. Keep files, settings, trajectories and numerical results outside the public repository.

Do not let private results become the sole source of candidate generation. A method discovered by repeatedly observing the same private tasks has unknown transfer. Use private tasks periodically to test whether mechanisms learned elsewhere survive real optical complexity.

## Difficulty coordinates

Describe task difficulty by physical and numerical variables rather than by a single label:

$$
d(\tau)=
\{
\kappa(J),\operatorname{rank}_\epsilon(J),
\text{scale separation},
\text{active-constraint structure},
\text{model error},
\text{domain failures},
\text{configuration coupling},
\text{basin distance},
 c_r,c_J
\}.
$$

This description allows the research system to ask which mechanism transfers across tasks with the same underlying structure, even when the lens forms look different.

## Fidelity hierarchy

Use a hierarchy so that compute scale does not become license-bound brute force.

### Tier A: analytic and algebraic

Run exact or inexpensive problems in very large numbers. Use them to reject mathematically inconsistent candidates and understand invariance, curvature and constraints.

### Tier B: open optical simulation

Run thousands to millions of generated optical trajectories on CPU or GPU. Use the same task schema and optimizer interface as the high-fidelity evaluator.

### Tier C: OpticStudio 2026 R1

Run selected candidates and tasks through the persistent ZOS-API workers. Promote tasks that are representative, uncertain, adversarial to the current optimizer, or likely to change the research conclusion.

### Tier D: private industrial optics

Use the supplied industrial tasks as transfer measurements and final engineering targets. Their scarcity makes them more valuable, not more suitable for repeated tuning.

A candidate should move from cheap to expensive fidelity only when the cheaper result gives a concrete reason to spend the higher-fidelity computation.

## Generalization splits

Randomly splitting perturbations from the same lens family is weak evidence. Use structural separation.

- **Discovery tasks:** open families and generated variants available to algorithm development.
- **Development transfer:** new perturbations, variable masks and merit settings from known families.
- **Family transfer:** complete optical families absent from candidate generation.
- **Industrial transfer:** private lenses and configurations not used to choose the candidate implementation.

For example, training on many Double-Gauss perturbations and evaluating on another Double-Gauss start measures local robustness. Evaluating on a held-out fisheye, zoom or catadioptric family measures stronger transfer.

## Task population and adversarial generation

Maintain a population of tasks alongside the population of optimizers. A task is valuable when it is physically valid and separates plausible methods.

Given incumbent $A$ and challenger $A'$, task generation can search for

$$
\tau^*=\arg\max_\tau
\left|
\log\frac{F_A(\tau)+\epsilon}{F_{A'}(\tau)+\epsilon}
\right|
$$

subject to optical validity and a bounded evaluation budget.

This is the closest analogue of self-play for optimizer research: the task population evolves to expose weaknesses in the current champion, while the optimizer population evolves to remove recurring weaknesses. Do not mutate the merit definition after seeing a result merely to make one candidate win.

## Measurements across a task family

For candidate $A$ and task $\tau$, define the native merit gain over reference $Z$ as

$$
g(A,\tau)=\log\frac{F_Z(\tau)+\epsilon}{F_A(\tau)+\epsilon}.
$$

Record computation separately:

$$
c(A,\tau)=
\left(T, N_r, N_J, N_{\rm fail}\right).
$$

Across a family, retain the distribution rather than one average:

- win fraction;
- median and lower-tail merit gain;
- largest regression;
- wall-time and evaluator-work ratios;
- feasibility and termination state;
- final basin or lens-form change when identifiable.

A high average can hide catastrophic failures. A method that wins only after task-specific parameter selection is not one fixed optimizer.

## Trajectory data

Each accepted or rejected trial should produce a compact transition record

$$
(s_k,a_k,y_k),
$$

with

$$
s_k=\{x_k,r_k,J_k,\sigma(J_k),\mathcal C_k,\rho_{k-1},h_k,c_r,c_J\},
$$

$$
a_k=\{R_k,D_k,M_k,S_k,\Delta_k,q_k,p_k\},
$$

and

$$
y_k=\{F_{k+1},\text{actual reduction},\text{cost},\text{failure},F_{\rm final}\}.
$$

Here $R$ is the coordinate representation, $D$ the metric, $M$ the local model, $S$ the search subspace, $\Delta$ the step scale, $q$ the derivative decision and $p$ the proposed physical step.

Store full private trajectories outside the public repository. Commit general task generators, schemas, public seeds and conclusions that survive across tasks.

## Required outcome

The task universe is successful when it supports a single frozen optimizer whose advantages persist across unseen optical structures. More tasks alone do not create generality. Their purpose is to expose the variables and relations that determine when an update law works, so that several task-specific successes can be compressed into one simpler and more general method.
