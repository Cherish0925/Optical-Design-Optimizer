# Native observations and local models

The composite model exposes geometry before a boundary operation while keeping
the original weighted residual as the objective. This improves the information
available to a step without changing targets, weights or native variables. The
following distinctions determine whether that representation is faithful.

## A native edge observation includes aperture motion

For coaxial surfaces, write the native edge observation as

\[
e_i(x)=t_i(x)+z_{i+1}(x,a_{i+1}(x))-z_i(x,a_i(x)).
\]

Each sag uses its own surface radius. OpticStudio's edge-thickness solve uses a
different convention, evaluating both sags at the first surface's radius to
avoid feedback through an automatically computed aperture. The solve formula
therefore cannot substitute for the merit operand's definition.
[Native edge definition](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26103/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Edge_Thickness.html).

Where these maps are differentiable, the chain rule gives

\[
De_i=Dt_i+\partial_x z_{i+1}-\partial_x z_i
       +\partial_a z_{i+1}\,Da_{i+1}-\partial_a z_i\,Da_i.
\]

The partial derivatives hold the evaluation radius fixed. An analytic sag
formula evaluated at the initial aperture can reproduce the initial value
exactly while omitting both aperture-derivative terms. Automatic apertures
can depend on rays affected by distant variables, so the resulting Jacobian
need not be local to the two surfaces. Agreement of initial values is
insufficient evidence for derivative agreement. At aperture-selection changes,
the classical derivative may itself fail to exist.

ETVA's native Mode 0 selects mechanical semi-diameters and Mode 1 selects clear
semi-diameters. The supported +y query preserves that mode and lets the optical
engine recompute the forward quantity at every trial. It does not establish
minimum separation for arbitrary apertures, tilted surfaces or freeforms.
[Operand definitions](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26103/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Optimization_Operands_Alphabetically.html).

A fixed aperture may still define a legitimate coordinate metric. With an
invertible map `x = x0 + B q`, retaining the original bounds preserves the allowed
variable space, and `J_q = J_x B` wherever the derivative exists. Native solves and aperture updates
remain part of evaluating `r(x0 + B q)`. Freezing a reference radius in `B`
does not justify freezing it in the forward observation. Finite differences
must evaluate the complete native map, including those updates.

## Boundary direction changes the local problem

For linearized primitives `f_j + g_j p`, an upper bound on their maximum has
violation `max(0, max_j(f_j + g_j p) - t)`. Its squared penalty has an exact
convex epigraph QP. A lower bound instead satisfies

\[
[t-\max_j f_j]_+=\min_j[t-f_j]_+.
\]

Its square is a finite minimum of convex hinge-square branches after primitive
linearization, generally nonconvex. Replacing that minimum with a maximum
changes the objective. Selecting a branch active at the current point gives
an upper model touching the local envelope there; competing branches can become
better away from that point. Branch models are a possible future route. The
current exporter retains unsupported lower-maximum residuals unchanged.

## Validate predictions and their cost

Inactive hinges can hide observation errors behind a zero residual. Check raw
observations, reconstructed weighted residuals, and representative boundary
crossings. Sum and maximum aggregation require distinct checks, especially at
ties. Acceptance always uses the original native residual vector.

A secant update supplies historical directional information at lower immediate
cost than a full difference sweep. Rejections can force frequent refreshes,
so extra iterations alone do not establish derivative savings. Report completed
Jacobian sweeps, primitive calls, achieved reduction and elapsed time. Compare
the accepted state at native elapsed time separately from a predeclared longer
budget, and retain imaging and soft-constraint cost contributions: lower total
merit need not improve every component. These are modeling and evaluation
requirements, not a general performance claim.
