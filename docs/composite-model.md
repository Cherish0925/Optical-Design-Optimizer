# Preserve the geometry inside a boundary penalty

A native boundary operand can aggregate several violations before squaring.
For individual geometric violations `v_j(x)`, one weighted residual is

\[
r_b(x)=s_b a_b\sum_j[v_j(x)]_+,
\qquad a_b=\sqrt{w_b/\sum_i|w_i|}.
\]

The sign `s_b` distinguishes lower and upper operands. The objective contribution
is the square of this sum. Independent squared violations define a different
objective. This aggregation is documented in
[Understanding Boundary Operands](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v25202/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Understanding_Boundary_Operands.html).

Consider two thicknesses at the same lower limit, displaced by `(d, -d)`.
Their aggregate residual is `-a*abs(d)`. Central differencing gives a zero
directional derivative at zero, whereas its squared penalty is `a²*d²`.
A local least-squares model of the aggregate residual loses that curvature.
Native API measurements on the current optical sample confirm this behavior.

The experimental step instead minimizes

\[
\frac12\|r_s+J_s p\|^2+
\frac12\sum_b a_b^2\left(\sum_j[v_{bj}+G_{bj}p]_+\right)^2+
\frac\lambda2\|Dp\|^2,
\qquad c+Cp=0.
\]

Here `r_s` contains the remaining positive-weight residuals, and `c` contains
the native negative-weight equalities. Center thickness is affine in the
supported variable map. Edge thickness is a native forward output and is
linearized before the positive-part operation. The observed geometry is not
an additional objective term. The original native residuals determine acceptance.

Introducing nonnegative variables `z_bj >= v_bj + G_bj p` gives a convex quadratic
subproblem: its objective is monotone in each nonnegative violation, so the
optimal sum equals the sum of positive parts. QR compresses the smooth residual
block; auxiliary residual variables avoid explicitly forming normal equations.
The implementation uses [OSQP](https://osqp.org/docs/interfaces/python.html).
Nonlinear equality correction and secant reuse remain in `retracted_lm.py`.
This is a composite Gauss–Newton construction, not a claim of a new general theory.

## One model for the original optical aggregation

The boundary construction and the measured [native wavefront components](aggregate-residual-curvature.md)
share the representation

\[
F(x)=\Phi(g(x)),\qquad
m_x(p)=\Phi(g(x)+J_g p)+\frac{\lambda}{2}\|Dp\|^2.
\]

The inner map contains the optical quantities actually used by the original
merit definition: signed wavefront samples, ray coordinates, geometric gaps
or other native outputs. The outer map retains their weights, targets,
normalization, sums, norms and extrema. Configuration-dependent quantities
keep their original variable dependencies and row context. Extra observations
do not become new objective terms. This is the composite proximal model studied
by [Lewis and Wright](https://people.orie.cornell.edu/aslewis/publications/hc_17.pdf),
whose framework includes suitably regular nonconvex outer functions. Its
conditions do not establish convergence for an arbitrary optical evaluator
with invalid rays or changing state.

For a zero-target RMS group, keeping its correctly weighted signed components
gives `Phi(q)=||q||²/2`. For an original thickness operand it gives the square
of the original sum or maximum of positive violations. These two constructions
retain different outer operations; replacing the latter by independent
violation squares changes the problem.

A positive norm target instead requires `Phi(q)=(||q||-t)²/2`. At a nonzero
component vector, with `rho=||q||` and `u=q/rho`, its Hessian is

\[
\nabla^2\Phi(q)=uu^T+(1-t/\rho)(I-uu^T).
\]

It has negative transverse curvature when `rho<t` and is nonsmooth at zero
when `t>0`. The zero-target component expansion and convex hinge QP therefore
do not implement this case. Preserving the original target remains necessary
even when its local model requires a different subproblem solver.

Where the maps are twice differentiable, the chain rule separates the curvature:

\[
\nabla^2F=J_g^T\nabla^2\Phi(g)J_g+
\sum_i[\nabla\Phi(g)]_i\nabla^2 g_i.
\]

Retaining the outer aggregation already supplies the first term. A curvature
memory learned for the old aggregate residual cannot simply be added after
expansion: it may contain the same outer curvature again. Any additional
correction must be defined relative to the current representation. The native
MF still decides whether a proposed step improves the original design.

For the smooth squared-norm block, thin QR of `[q J_q D^{-1}]` preserves its
whole local model as `||R [1; Dp]||²`, including the constant. There are at most
`n+1` compressed rows. The existing QP compresses `J` and its projected right
hand side; its omitted orthogonal residual contributes only a step-independent
constant, while actual prediction and acceptance retain the original residual.
Norm groups with different nonzero targets and geometric primitives must keep
their aggregation identities; a QR mixing those groups does not preserve their
outer map. More components can improve the model without requiring a larger
variable-space solve, but their native extraction and derivative costs still
count.

The implementation stores auxiliary violations in weighted-residual units,
`z_bj >= a_b*[v_bj+G_bj*p]_+`. This is an exact change of QP variables:
the group residual is their sum or maximum. Rescaling a measured length or
angle and compensating its coefficient leaves both the objective and the
numerical subproblem unchanged.

Each group may set `aggregation="max"` to model
`r_b = s_b*a_b*max(0, v_b1, ..., v_bk)` instead. The default remains `"sum"`.
For a maximum, the QP bounds a group variable below by every nonnegative
primitive violation times `a_b`, and minimizes half its square. This preserves
the maximum even when several primitives tie; replacing it with a sum would
change the native objective. Both affine and observed primitives use the same
aggregation in the local model. Native residuals still determine acceptance.

An empty primitive group leaves its native residual in the ordinary
least-squares block. An empty group list is an ordinary local model, retaining
any observation exclusions and equality constraints. Neither case removes a
native residual or changes its weight normalization. The optional curvature
experiment uses the winning primitive for a maximum; at positive ties it uses
a barycentric subgradient, since no classical Hessian exists there.

## Reproduction

Install the optional numerical tools with `pip install -e '.[experiments]'`.
On Windows, export a copied lens with `export_center_penalties.py`, then use
`observe_edge_thickness.py` when edge groups are present. The latter queries
ETVA through native `GetOperandValue`, preserving the original merit rows,
source file and weights. It verifies that the original residual vector
and native scalar MF are unchanged. Save the resulting JSON definition beside
the private experiment. Current extraction supports one sequential configuration,
fixed/variable center thicknesses, and +y edge definitions with Zone 0 and
Mode 0 (mechanical) or Mode 1 (clear semi-diameters). The original group mode
selects each native query; neither mode is substituted for the other. Nonzero
Zone and configuration-dependent observations remain unsupported.

The pure `center_bound_groups` exporter also accepts resolved per-configuration
surface snapshots and original MFE row contexts. A snapshot identifies each
thickness's independent variable, including an MCE cell when it owns the gap.
Shared LDE thicknesses then enter several configuration groups, while each
MCE gap enters only its own groups. Material selection, weights, global row
numbers and the original sum-before-square operation are preserved. Fixed
thicknesses remain constants; dependent solves need their actual variable
relation. This extension supplies affine center models and does not make
configuration-dependent edge queries available.

For nonlinear solver coordinates `x=phi(q)`, `MappedHingePenalties` retains a
native affine primitive `A*x+b` as `A*phi(q)+b`. Its step model uses
`A*phi(q)+b + A*phi'(q)*p` before the original positive-part aggregation. This
is needed when a focal coordinate replaces a thickness participating in a
center bound. The hinge remains exact at the current native point; only the
smooth coordinate map is linearized. Observation-based primitives already use
the solver-coordinate Jacobian and are not transformed a second time. The
map is evaluated once per distinct point and shared by the groups. This model
does not include second derivatives of the coordinate map.

The [native observation model note](native-observation-models.md) derives the
aperture-motion terms that a fixed-radius sag Jacobian can miss, and distinguishes
the convex upper-maximum model from a lower-maximum envelope.

For independently variable or fixed conics, `export_center_penalties.py
--conic-bounds` also exports the original `COGT`/`COLT` soft penalties. For conic
`k`, lower target `L` and upper target `U`, these residuals are exactly
`-a*[L-k]_+` and `a*[k-U]_+`. The conic remains a free design variable; the
original weighted penalties remain in the merit function. A satisfied bound
therefore has zero residual while its potential activation is retained in the
step model. These single-primitive groups use the same QP as thickness groups.
The [native operand definitions](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26103/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Optimization_Operands_Alphabetically.html)
specify the surface and target. A pickup or another dependent conic solve needs
its actual variable dependence and is not treated as a fixed constant.

For existing operand-reference constraints, `export_operand_penalties.py` runs
offline on a full `SaveMeritFunction` export and an API description from the
same initial state:

```sh
python experiments/export_operand_penalties.py --definition initial.mf \
  --description problem.json --output operand-penalties.json
```

It maps direct `OPGT`/`OPLT` bounds on supported scalar primitives and upper
bounds on `MAXX` ranges. It checks the definition, all active initial values,
the maximum value, and each reconstructed boundary residual. Observations read
existing native Value cells, in their original units, and do not add objective
terms. A primitive's original nonzero-weight residual remains in the objective.
Value comparison allows the 13-digit export precision plus 64 machine epsilons
of absolute reevaluation noise in native output units; the measured differences
and tolerances are recorded. Both weighted residual vectors must reproduce the
native MF. Zero-weight values are checked individually even when a satisfied
bound hides their changes from the objective.
The supported primitive types are listed in the exporter. Unsupported operand
references remain native residuals and appear in `retained_boundary_rows`;
other residual families are untouched. Fixed positive `CONF` blocks retain
global row references and the configuration under which each existing Value
cell was calculated. A boundary can reference an earlier configuration's row;
it must not silently use the current configuration instead. Conditional flow,
implicit configuration prefixes and other dynamic state need their actual
semantics before extraction. Initial agreement alone does not validate boundary
crossings or changes of the maximizing primitive.

Backward-reference `DIFF` graphs are supported when every leaf is a supported
native scalar, including locally valid `DISG` values. The exporter checks each
subtraction against its referenced API values and records the dependency rows
and configuration labels. It observes the existing difference rows and models
an upper bound as `a * max(0, d1 - target, ..., dn - target)`, so the local QP
can change the maximizing difference. It does not differentiate only the
currently largest branch. The [native math definitions](https://ansyshelp.ansys.com/public/views/secured/zemax/v26103/en/opticstudio_user_guide/OpticStudio_Help/topics/General_Math_Operands.html)
define `DIFF` as subtraction; the [aberration operand definitions](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26103/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Aberrations_optimization_operands_by_category.html)
describe the units and validity restrictions of generalized distortion `DISG`.
This support does not imply smoothness through invalid ray traces or other
optical singularities.

A lower bound on a maximum is not the convex maximum-hinge model. `OPVA` is an
ordinary signed equality residual. Neither is converted into a one-sided
maximum group. Other nested graphs and full-thickness extraction remain
unsupported; a difference containing a hinge or extremum stays native.

Run `paired_retracted.py` on Linux with `--command-file`, the worker's `--lens`,
a private `--output`, `--penalties` pointing to that JSON, `--damping 0`, and
`--jacobian-policy secant`. `--seconds` enables an elapsed-time budget. An
in-flight forward call finishes; a new full derivative sweep is not started
when its last measured cost exceeds the remaining time. Report actual elapsed
time, termination status and final native MF, not only the requested budget.

`characterize_native_cycles.py` separately measures repeated Automatic runs,
fixed cycles, or a continuous run with `--cycles Infinite --seconds 5`. These
are stronger behavioral comparisons, separate from the formal one-Automatic-run
reference. No runs in these experiments use the independent optimizer's final
state as the native starting state.

## Approximate convex steps

OSQP can return `solved inaccurate` when its optimality conditions hold at
ten times the requested tolerances. Such a result remains a candidate local
step; its predicted model decrease and actual optical decrease go through the
same nonlinear acceptance rule as every other step. The trajectory records
the QP status, iterations and primal/dual residuals. Infeasible, unfinished or
otherwise unsuccessful subproblems remain explicit errors. See the
[OSQP status definitions](https://osqp.org/docs/interfaces/status_values.html).

This distinction matters on the public infrared triplet: the earlier wrapper
aborted on `solved inaccurate` even with primal residual `1.364e-9` and dual
residual `6.766e-12`. Uniform rescaling preserved the physical step and these
errors. Returning the approximate step lets the nonlinear optical model
determine its usefulness, without changing the objective or hiding its accuracy.

## Current limits

A completed course-sample run illustrates lower MF than one native Automatic
run within ten times its optimizer time. Broader original-start comparisons
are private and use the configured 2026 R1 reference. Fixed configuration
contexts, independent/shared thickness variables and full-dimensional asphere
coordinates are implemented; performance depends on the actual optical model
and derivative costs. A single uniformly stronger method is not established.
The maximum model does not implement FTGT/full-thickness extraction or
configuration-dependent native edge queries. Their actual primitive geometry
and aggregation still need to be connected.
