# A focal-length coordinate

A focal-length residual can have a poor finite-step linear model even when its
numerical Jacobian is accurate. For a centered, fixed-index refracting system,
effective focal length can replace one existing independent curvature or
thickness as a coordinate. Focal length remains free and the number of
variables is unchanged.

In ray coordinates `(height, refractive_index * angle)`, refraction and
translation at surface `i` are

\[
R_i=\begin{pmatrix}1&0\\-(n_{i+1}-n_i)c_i&1\end{pmatrix},\qquad
T_i=\begin{pmatrix}1&t_i/n_{i+1}\\0&1\end{pmatrix}.
\]

Let `M = T_N R_N ... T_1 R_1` and `C = M[1,0]`. Image-space effective focal
length is `f = -n_image/C`. Holding the other variables fixed, `C` is affine in
any single independent curvature or thickness: `C = C0 + beta*x_p`. A
curvature appears in one `R_i` and a thickness in one `T_i`, each affine in
that variable; all other matrix factors are fixed for this solve. The inverse
coordinate map is therefore

\[
x_p=\frac{-n_{\rm image}/f-C_0}{\beta}.
\]

`C0` and `beta` are recomputed at the current values of every other variable.
They are not frozen when shared curvatures or retained gaps change. This is
an algebraic inverse and requires no Newton iteration or extra optical calls.
The chosen variable must independently occupy one slot: a pickup or solve
that makes it alter several surfaces requires its actual dependency model.

All other variables pass through unchanged. A finite step in these coordinates
therefore follows a curved path in the original curvature/thickness variables.
If the native focal operand follows this paraxial model, its residual is affine
in `f`, while the imaging residuals still require numerical evaluation. The
original native merit function decides acceptance; this construction does not
fix focal length or introduce a new constraint.

`experiments/focal_coordinates.py` propagates the matrix derivatives and supplies
the exact inverse-map Jacobian. If `g = grad_x(f)`, its pivot row is
`dx_p/df = 1/g_p` and `dx_p/dz_j = -g_j/g_p`. A surrounding full-rank linear
coordinate map can retain the existing asphere basis. Physical Jacobians must
be recovered through the full nonlinear chain rule, not through the linear
basis factor alone.

`IndependentFocalMaps` composes several `ParaxialFocalMap` instances without
changing this interface. Each configuration contributes one distinct pivot
and one free focal coordinate. Shared nonpivot variables may affect every
configuration, but no configuration may depend on another configuration's
pivot. This condition is checked from the declared curvature/thickness slots;
each configuration's slots must include all native variables that change its
paraxial system. In particular, with two independent local gaps, one can be
replaced by focal length while the other remains an independent gap.

For configuration `k`, let `g_k = grad_x(f_k)` and pivot `p_k`. The simultaneous
inverse Jacobian is identity with row `p_k` replaced by
`dx_p_k/df_k = 1/g_k[p_k]` and
`dx_p_k/dz_j = -g_k[j]/g_k[p_k]` for nonpivot `j`. Entries against other focal
coordinates vanish by independence. A shared curvature change compensates
every affected pivot while retaining each chosen focal length. Coupled pivots
are rejected rather than solved by an order-dependent sequence of charts.
The inverse Jacobian determinant is the product of `1/g_k[p_k]`, so nonzero
pivot sensitivities retain every native variable direction. Coordinate scales
and the chosen damping metric still affect an optimizer's trajectory.

Constraints must follow the same nonlinear map `x = phi(z)`. A native affine
gap primitive `a^T x + b` becomes `a^T phi(z) + b`, with local derivative
`a^T Dphi(z)`. Apply the original hinge, sum or maximum after evaluating these
primitive values. In particular, a native thickness bound is generally not
affine in its new focal coordinate; reusing its old coefficient vector in the
new coordinates changes the modeled constraint. The native evaluator still
decides whether the complete trial actually improves the original objective.

`paired_retracted.py --focal-map map.json` accepts the original `variable_ids`
and a `maps` list. Each entry gives `curvatures`, `thicknesses`, `indices`,
`curvature_slots`, `thickness_slots` and `pivot` as defined by
`ParaxialFocalMap`. When `--coordinates` is also supplied, its offset and
full-rank basis are native coordinates. At that offset the command transforms
the complete basis through the focal chart, retaining the original native
tangent basis, including shared-variable cross terms. If the old basis is
`B = diag(s) inv(F)`, the chart factor is
`F_chart = F diag(1/s) Dphi(z0) diag(s_chart)`. Thus
`Dphi(z0) diag(s_chart) inv(F_chart) = B`. The initial damping geometry is
unchanged; finite steps follow the nonlinear chart. This identity does not
require the local metric to remain identical at later states.

With `--penalties`, native affine primitives are composed with the complete
map before their local linearization. Observed primitives already have their
Jacobian in the current coordinates. Final vectors, saved lenses and reported
physical Jacobians are converted back to the original variable definition;
the directly measured coordinate Jacobian is retained alongside them.

The present implementation covers fixed refractive indices, ordinary centered
refraction, and additional variables that do not alter paraxial power. Conics
and terms of order four or higher have that property at the axis; quadratic
asphere terms do not. Reflective, decentered, diffractive, varying-glass and
coupled-configuration systems need their actual first-order model. Each
independent configuration also needs its own verified indices, surface data
and native-variable mapping; numerical chart algebra does not establish that
the native focal operand uses the same model. Native box bounds generally
become coupled nonlinear inequalities and are not represented by this
experimental residual wrapper. The chart requires nonzero focal length and
nonzero pivot sensitivity. A final image-space translation, for example,
cannot set system power. Small pivot sensitivity can make the inverse ill
conditioned; there is no automatic pivot switch or guarantee that one chart
covers every trial.

For an even asphere written as a base conic plus `a2*r^2+a4*r^4+...`, the
near-axis sag is `(c/2+a2)*r^2+O(r^4)`. Its physical vertex curvature is
`c_eff=c+2*a2`; the conic constant and fourth/higher-order terms do not change
this coefficient. A fixed quadratic coefficient therefore enters the
refracting matrix as a fixed curvature offset. `ParaxialFocalMap` accepts an
optional `curvature_offsets` vector and adds it **after** substituting all
native curvature variables. Both the nominal curvature and a variable's
updated value receive the offset. The curvature derivative remains one, and
`C` stays affine in a single pivot, so the same inverse and inverse Jacobian
apply. Under a length-unit change by `s`, this offset scales as `1/s`.

The Optiland builder selects this behavior only when the evaluator declares
`focal_definition="vertex_curvature"`, reading `2*coefficients[0]` from each
supported `EvenAsphere`. It verifies the resulting chart against the
evaluator's selected `_focal_length()`. The default `engine` mode retains the
original base-radius convention and numerical path, including older tasks
whose fixed quadratic terms are ignored by the engine's first-order API.
Fourth/higher-order coefficients and conics pass through the chart as free
directions. A variable quadratic coefficient would require its own dependency
map and is not silently treated as a fixed offset. This selects the focal
operand's meaning; it does not transform the actual surface or its ray trace.

Tests compare curvature and thickness pivots against the independent
thick-lens maker formula, including analytic thickness-inverse derivatives.
A ten-configuration fixture with three shared thin refracting groups checks
its separate power polynomial, complete inverse derivatives, independent
local gaps, retained unused directions and length-unit changes. These checks
establish the coordinate algebra. A completed original-start native comparison
is still required to establish optimization value.
