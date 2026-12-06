# Optical problems used to develop the optimizer

## Goal

A general optical optimizer requires problems from many optical structures. Private industrial lenses are final engineering targets; repeated tuning on a small private set cannot establish transfer.

Represent one local-optimization problem as

$$
\tau=(\mathcal L,x_0,\mathcal V,\mathcal C,r,F,\mathcal E,B),
$$

where $\mathcal L$ is the optical system, $x_0$ the initial design, $\mathcal V$ the variables and their parameterization, $\mathcal C$ the physical relationships and constraints, $r$ and $F$ the native residual and merit, $\mathcal E$ the evaluator, and $B$ the available computation.

The same optimizer implementation and default behavior must be used across the optical problems being compared.

## Problem sources

### Small mathematical and optical cases

Use compact problems to isolate one structure:

- coordinate and unit changes;
- nearly dependent sensitivities;
- active sum or maximum penalties;
- nonlinear equalities;
- evaluator-domain boundaries;
- expensive derivatives;
- smooth residual curvature;
- multiple local basins.

These problems explain algorithms. They do not establish optical superiority.

### Public optical designs

Build a public collection spanning distinct optical structures, including:

- singlets, achromatic doublets and Cooke triplets;
- Tessar, Petzval and Double-Gauss forms;
- retrofocus, wide-angle and fisheye systems;
- telephoto and long-focus systems;
- macro, relay and projection systems;
- microscope and telescope objectives;
- reflective and catadioptric systems;
- spherical, conic, polynomial-asphere, Q-type and freeform surfaces;
- zoom, focus and other multi-configuration systems.

Add a design when it contributes a different coupling pattern, constraint structure, variable representation, valid evaluation domain or basin structure.

### Generated optical variants

For a seed design $x^*$, create starts

$$
x_0=x^*+S\delta,
$$

where $S$ maps dimensionless changes to meaningful optical coordinates. Do not generate problems by adding independent noise to raw coefficients alone.

Vary physical blocks such as:

- curvature and optical power;
- air and glass thickness;
- stop position and aperture;
- glass index and dispersion;
- conic and high-order asphere coefficients;
- configuration-owned and shared variables;
- compensators and constrained groups.

Also vary the perturbation size, variable subset, parameterization, field, wavelength, aperture, constraint activity, configuration coupling and derivative cost. Generated systems must remain valid optical problems and must contain useful design motion rather than mostly ray failures.

### Private industrial lenses

Use private lenses to measure transfer to real engineering problems. Keep their files, settings, trajectories and numerical results outside the public repository.

When a private failure reveals a general structure, reproduce that structure with a public or generated problem and solve it there. Do not grow a lens-name branch or a private parameter table.

## Separation between development and evaluation

New perturbations of a known lens family measure robustness. Stronger evidence comes from complete optical families that did not influence the algorithm code. Private industrial lenses provide the final transfer measurement.

For example, many Double-Gauss starts do not substitute for evaluation on an unseen fisheye, zoom, microscope or catadioptric family.

## Computation path

Use the environments for complementary purposes:

1. analytic and algebraic cases for exact mathematical properties;
2. open optical simulation for large numbers of physically valid trajectories;
3. OpticStudio 2026 R1 for selected high-value comparisons;
4. private industrial optics for engineering transfer.

Native OpticStudio comparisons run in every candidate round and guide method
selection. The native reference and independent optimizer share the same optical
engine and unchanged problem definition. Open-engine experiments can explain a
failure or suggest a method, but cannot substitute for the native comparison or
establish a reward for beating Zemax.

## Results

For every run record:

- initial and final native merit;
- final lens state;
- termination reason;
- wall time and optimizer time;
- residual and derivative work;
- optical evaluation failures;
- method settings and code identity.

For each optical family report the win fraction against the reference, typical merit gain, lower-tail result, largest regression and computation ratio. A method that requires different settings for each lens is not one general optimizer.

## Trajectories

Save each optimization step as

$$
(s_k,a_k,y_k),
$$

where $s_k$ contains the current optical and numerical state, $a_k$ contains the representation, metric, local model, subspace, step scale, derivative decision and proposed step, and $y_k$ contains the next native merit, actual reduction, computation and final outcome.

The trajectory store should answer concrete questions:

- which state predicts that a coordinate or metric will help;
- when derivative reuse is accurate enough;
- when curvature information changes the attainable lens;
- which constraint structures require a different local model;
- which accepted paths reach better basins.

## Required result

The problem collection succeeds when it produces one unchanged optimizer version whose advantage persists on optical families that did not shape its code. The purpose of scale is to reveal a small number of relations that explain many successful updates, then express those relations in one simpler optimizer.
