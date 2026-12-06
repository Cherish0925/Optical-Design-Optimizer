# Exact Qcon polynomial expansion

The rotational Qcon departure is

\[
D(r)=(r/N)^4\sum_{m=0}^{M-1}a_m Q_m((r/N)^2),
\qquad Q_m(t)=P_m^{(0,4)}(2t-1).
\]

This is the definition in [Forbes (2007), equations 3 and 8](https://qedtech.com/wp-content/uploads/2022/01/Shape-specification-for-axially-symmetric.pdf).
Expanding the shifted Jacobi polynomial gives the finite identity

\[
Q_m(t)=\sum_{k=0}^m(-1)^{m-k}
 {m\choose k}{m+k+4\choose m}t^k.
\]

Consequently, the coefficient of the physical radial power \(r^{2k+4}\) is

\[
A_{2k+4}=N^{-(2k+4)}\sum_{m=k}^{M-1}
 (-1)^{m-k}{m\choose k}{m+k+4\choose m}a_m.
\]

`qcon_monomial_matrix` returns the integer transform.
`qcon_even_power_coefficients` returns exact `Fraction` coefficients for the
supplied numbers. Decimal strings preserve decimal input; floating inputs
preserve their represented binary values. The output retains all \(M\) terms
at powers 4 through \(2M+2\), including any zero coefficients.

This is a change of polynomial representation with no sag fitting or order
truncation. The base curvature and conic stay separate. The triangular
transform has nonzero diagonal, so it retains the complete coefficient span.
If coefficients are variables, their bounds and solves must also be
transformed; independently freeing the new coefficients can change the
original problem.

Exact algebra does not guarantee equal floating-point evaluation. Monomial
coefficients can have severe cancellation, especially at high orders or
outside the normalization radius. Converting the fractions to a native
floating format requires independent sag, slope and ray checks across the
intended range. An equivalent surface formula can still select a different
native implementation. The helper does not alter an optical file or assert
engine equivalence. Qbfs and freeform surfaces require their own formulas.

Tests establish exact circular-area orthogonality and agreement of mixed sag
and slope with an independent Jacobi recurrence through radial order 30,
including radii beyond normalization. These are algebraic checks, not optical
optimizer benchmarks.
