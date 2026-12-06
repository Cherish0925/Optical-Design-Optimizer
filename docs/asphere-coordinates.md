# Preserve the variable space while changing asphere coordinates

For the existing variable powers `P` in a polynomial sag increment,

\[
\Delta z(r)=\sum_{p\in P}\Delta a_p r^p,
\quad \rho=r/R_0,
\quad b_p=R_0^{p-1}\Delta a_p,
\]

the normalized sag is `sum(b_p*rho**p)` and the slope is
`sum(p*b_p*rho**(p-1))`. Choose a fixed reference aperture `R0` for the coordinate
map. This diagonal normalization handles units, but it does not remove the
coupling between high powers.

For circular area averaging, the exact sag and slope Gram matrices are

\[
(G_z)_{pq}=\frac{2}{p+q+2},\qquad
(G_s)_{pq}=\frac{2pq}{p+q}.
\]

For powers 4, 6, ..., 30, the normalized sag evaluation operator has condition
number about `7.10e10`; normalizing each column still leaves about `5.58e10`.
These are analytic basis calculations, not measurements on a customer lens.

Build a weighted sag or slope sampling matrix `B` using only the columns that
are already variable. A full-rank thin QR gives `B=QT`. With `b=T^-1*y`,
geometry increments become `Q*y`. Use triangular solves, not an explicit inverse.
Writing the complete physical map as `a=a0+S*y` preserves the original reachable
coefficient space. Truncating singular directions would change that space and
must be treated as a separate algorithm choice.

Finite differences must evaluate `r(a +/- h*S[:,i])` directly. Multiplying an
already inaccurate coordinate Jacobian by `S` does not recover lost information.
Original constraints become `c(a0+S*y)`; physical box bounds become coupled
linear inequalities `L-a0 <= S*y <= U-a0`, not independent bounds on `y`.
Merit weights and the original aggregation of boundary violations stay fixed.

A coordinate change alone does not imply a different optimization step.
Preserving an old damping term requires `lambda*||D_old*S*delta_y||^2`.
Using `lambda*||delta_y||^2` instead deliberately adopts the chosen geometric
metric and is an algorithm change whose value needs an optical comparison.

For the contiguous even powers 4 through 30, an explicit sag-orthonormal basis is

\[
q_n(\rho)=\sqrt{2n+5}\,\rho^4P_n^{(0,4)}(2\rho^2-1),
\qquad n=0,\ldots,13.
\]

It spans exactly those powers. Missing or fixed coefficients require a basis
for the actual allowed columns. High-order orthogonal modes can require large,
cancelling monomial coefficients; external coordinate changes cannot remove
rounding error inside an engine that evaluates the original representation.

The QR metric controls sag and slope on the reference interval `0 <= rho <= 1`.
It does not bound either quantity outside that interval. If an automatic clear
aperture later grows beyond `R0`, a fixed coordinate map still preserves the
variable space, but its physical conditioning can change substantially. A
high-order coordinate is an entire cancelling polynomial,

\[
\phi_j(\rho)=\sum_{p\in P}(T^{-1})_{pj}\rho^p,
\]

so its extrapolation gain is not just the radius ratio raised to the highest
power. Evaluate the actual dense column and its derivative over the enlarged
domain. Use sufficient arithmetic precision to resolve cancellations when
comparing the reference and current apertures. A small dimensionless coordinate
step can then explain a large physical sag change or a ray-trace failure.

Physical unit scaling alone cannot correct that changed response. A residual
response interval based on the previous measured Jacobian can shorten the
difference step, while keeping the original coordinates, variables and native
objective. Its reliability still requires native checks: compare directional
derivatives at two nearby intervals, distinguish truncation from numerical
noise, and retain failed evaluations in the work count. An available opposite
side resolves a one-sided evaluation domain failure; it does not establish that
a large surviving interval gives an accurate derivative.

The optional `domain_contraction` experiment halves the bounded interval when
both available sides fail. It reuses attempted points, retains failed calls in
the cost, and stops if no closer distinct floating-point point exists. The
paired runner exposes it as `--fd-domain-contraction`; successful original
stencils are unchanged. This establishes availability, not derivative accuracy:
in a transformed coordinate system, a distinct coordinate can still map to an
unchanged or poorly aligned native vector. Native displacement and derivative
consistency remain separate quantities to measure.

## Surface definitions determine the map

An [Extended Asphere](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Extended_Asphere.html)
uses normalized powers `alpha_p*(r/N)^p`. For that definition, use
`b_p=delta_alpha_p*(R0/N)^p/R0`, with the reference normalization recorded.
Do not apply the unnormalized coefficient formula merely because the surface
is called an asphere. Q-type and freeform surfaces require their actual basis
functions and domain. A varying normalization or conic/base curvature also
requires distinguishing the fixed coordinate map from changing local geometry.

Before a lens experiment, obtain the surface definition, normalization radius,
enabled terms, variable mask, solve/configuration relationships, aperture and
coefficient constraints. This note defines a candidate representation; it has
not established an improvement on the supplied customer lenses.

## Residual-coordinate prototype

`evaluators.sag_slope_factor(powers, slope_weight=1)` constructs the QR factor
for the exact circular-area integral of normalized sag squared plus slope
squared. Gauss quadrature with `max(powers)+1` nodes integrates the polynomial
products exactly in real arithmetic. The supplied power list is the entire
allowed coefficient span; no missing term is added and no direction is removed.
`slope_weight=0` selects the sag metric alone. These are explicit metric choices.

`LinearCoordinateResidual` evaluates

```
x = x0 + physical_scales * solve(factor, y)
```

where `factor` is identity outside the chosen coefficient blocks. It solves
with the factor directly instead of forming its inverse. For example:

```python
factor = np.eye(len(x0))
factor[np.ix_(coefficient_indices, coefficient_indices)] = sag_slope_factor(powers)
coordinates = LinearCoordinateResidual(native, x0, physical_scales, factor)
differenced = FiniteDifferenceLeastSquares(coordinates, step_scale=np.ones(len(x0)))
# Optimize from np.zeros(len(x0)); convert every saved result back with
# coordinates.to_native(result.x) before sending it to the optical engine.
```

The wrapper forwards the original residual and primitive work counts. It
supports exact box transformation for diagonal factors and rejects coupled
maps when the underlying evaluator has finite box bounds: this interface
cannot represent the resulting coupled inequalities. Merit constraints remain
inside the original residual. Analytic checks establish unit consistency,
allowed-span preservation and direct directional derivatives; they do not
establish native optical derivative fidelity or optimizer performance.

The comparison command accepts `--coordinates coordinates.npz`, containing
`offset`, `scale`, `factor` and the native `variable_ids`. It differences the
coordinate residual directly, transforms affine penalty models consistently,
and converts reported and saved lens variables back to native units. Model
files retain both Jacobians. `--reference-result` can reuse a completed native
reference from the identical source, engine version and CPU setting; it does
not run the reference optimizer again.
