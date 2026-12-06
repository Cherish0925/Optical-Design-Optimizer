# A focal-length coordinate

A focal-length residual can have a poor finite-step linear model even when its
numerical Jacobian is accurate. For a centered, fixed-index refracting system,
effective focal length can replace one existing curvature as a coordinate.
Focal length remains free and the number of variables is unchanged.

In ray coordinates `(height, refractive_index * angle)`, refraction and
translation at surface `i` are

\[
R_i=\begin{pmatrix}1&0\\-(n_{i+1}-n_i)c_i&1\end{pmatrix},\qquad
T_i=\begin{pmatrix}1&t_i/n_{i+1}\\0&1\end{pmatrix}.
\]

Let `M = T_N R_N ... T_1 R_1` and `C = M[1,0]`. Image-space effective focal
length is `f = -n_image/C`. Holding the other variables fixed, `C` is affine in
any single curvature: `C = C0 + beta*c_p`. The inverse coordinate map is

\[
c_p=\frac{-n_{\rm image}/f-C_0}{\beta}.
\]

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

The present implementation covers fixed refractive indices, ordinary centered
refraction, and additional variables that do not alter paraxial power. Conics
and terms of order four or higher have that property at the axis; quadratic
asphere terms do not. Reflective, decentered, diffractive, varying-glass and
multi-configuration systems need their actual first-order model. Native box
bounds generally become coupled nonlinear inequalities and are not represented
by this experimental residual wrapper. The chart requires nonzero focal length
and nonzero pivot sensitivity; one fixed chart need not cover every lens state.

Tests compare against the independent thick-lens maker formula, differentiate
the inverse map, preserve the unused variable directions and change length
units. These checks establish the coordinate algebra. A completed original-start
native comparison is still required to establish optimization value.
