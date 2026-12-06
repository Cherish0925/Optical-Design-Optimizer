"""Exact coefficient algebra for the rotationally symmetric Qcon departure."""
from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction
from math import comb
from operator import index


Coefficient = int | float | str | Decimal | Fraction


def qcon_monomial_matrix(n_terms: int) -> tuple[tuple[int, ...], ...]:
    """Return B with Q_m(t) = sum_k B[k][m] t**k, using exact integers.

    Q_m(t) = P_m^(0,4)(2*t-1). Rows are ascending powers of t and
    columns are Qcon orders 0 through n_terms-1. No term is truncated.
    The surface departure has an additional t**2 factor, t=(r/N)**2.
    """
    n = index(n_terms)
    if n < 0:
        raise ValueError("n_terms must be nonnegative")
    return tuple(
        tuple(
            (-1) ** (m - k) * comb(m, k) * comb(m + k + 4, m)
            if m >= k else 0
            for m in range(n)
        )
        for k in range(n)
    )


def qcon_even_power_coefficients(
    coefficients: Iterable[Coefficient],
    normalization_radius: Coefficient = 1,
) -> tuple[Fraction, ...]:
    """Expand Qcon departure into physical radial powers 4, 6, ..., 2*M+2.

    For M input coefficients a_m and u=r/N, return A_k such that
    u**4 * sum_m a_m*Q_m(u**2) = sum_k A_k*r**(2*k+4).
    Fractions preserve the represented input values exactly. Decimal strings
    avoid rounding a decimal prescription before conversion; floats preserve
    their binary values. Conversion of the result to float is a separate
    rounding step and can amplify cancellation at high polynomial orders.

    This expands only the additive Qcon polynomial. The base curvature and
    conic remain separate. Qbfs and freeform surfaces use different formulas.
    This function neither changes native surface types nor fits sampled sag.
    """
    try:
        radius = Fraction(normalization_radius)
        values = tuple(Fraction(value) for value in coefficients)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        raise ValueError("coefficients and radius must be finite rational values") from error
    if radius <= 0:
        raise ValueError("normalization_radius must be positive")
    matrix = qcon_monomial_matrix(len(values))
    return tuple(
        sum((integer * value for integer, value in zip(row, values)), Fraction())
        / radius ** (2 * k + 4)
        for k, row in enumerate(matrix)
    )
