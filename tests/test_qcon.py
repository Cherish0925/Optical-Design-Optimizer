from fractions import Fraction as F

import pytest

from optical_design_optimizer.evaluators import (
    qcon_even_power_coefficients,
    qcon_monomial_matrix,
)


def test_first_polynomials_fix_order_sign_and_normalization():
    matrix = qcon_monomial_matrix(4)
    assert tuple(zip(*matrix)) == (
        (1, 0, 0, 0),
        (-5, 6, 0, 0),
        (15, -42, 28, 0),
        (-35, 168, -252, 120),
    )


def test_exact_circular_area_orthogonality_through_radial_order_30():
    # The departure is u^4 Q_m(u^2), so area weighting becomes t^4 dt.
    # Integrate polynomial products exactly, independently of the binomial
    # construction; both off-diagonal cancellation and normalization matter.
    columns = tuple(zip(*qcon_monomial_matrix(14)))
    for m, first in enumerate(columns):
        for n, second in enumerate(columns):
            integral = sum(
                (F(a * b, i + j + 5)
                 for i, a in enumerate(first)
                 for j, b in enumerate(second)),
                F(),
            )
            assert integral == (F(1, 2 * m + 5) if m == n else 0)


def _recurrence_with_derivative(order, t):
    """Independent three-term Jacobi recurrence, differentiated in t."""
    if order == 0:
        return F(1), F(0)
    previous, value = F(1), 6 * t - 5
    previous_derivative, derivative = F(0), F(6)
    for n in range(2, order + 1):
        a = (2 * n + 3) * ((n + 1) * (n + 2) * (2 * t - 1) - 4)
        da = 2 * (2 * n + 3) * (n + 1) * (n + 2)
        b = (n - 1) * (n + 2) * (n + 3)
        denominator = n * (n + 1) * (n + 4)
        next_value = (a * value - b * previous) / denominator
        next_derivative = (da * value + a * derivative - b * previous_derivative) / denominator
        previous, value = value, next_value
        previous_derivative, derivative = derivative, next_derivative
    return value, derivative


@pytest.mark.parametrize("u", [F(0), F(1, 3), F(1), F(5, 4)])
def test_mixed_sag_and_slope_equal_independent_recurrence(u):
    values = tuple(F((-1) ** m, (m + 3) ** 3) for m in range(14))
    radius = F(5, 3)
    r = u * radius
    t = u**2
    expanded = qcon_even_power_coefficients(values, radius)
    assert len(expanded) == len(values)
    q = [_recurrence_with_derivative(m, t) for m in range(len(values))]
    value = sum((a * pair[0] for a, pair in zip(values, q)), F())
    derivative = sum((a * pair[1] for a, pair in zip(values, q)), F())
    expected_sag = t**2 * value
    expected_slope = (2 * t * value + t**2 * derivative) * 2 * r / radius**2
    sag = sum((a * r ** (2 * k + 4) for k, a in enumerate(expanded)), F())
    slope = sum(((2 * k + 4) * a * r ** (2 * k + 3)
                 for k, a in enumerate(expanded)), F())
    assert sag == expected_sag
    assert slope == expected_slope


@pytest.mark.parametrize("length_unit", [F(1, 1000), F(1000)])
def test_unit_change_preserves_physical_sag_and_all_orders(length_unit):
    values = (F(1, 100), F(-1, 17), F(0), F(1, 55))
    radius = F(7, 4)
    original = qcon_even_power_coefficients(values, radius)
    changed = qcon_even_power_coefficients(
        (length_unit * a for a in values), length_unit * radius,
    )
    assert len(changed) == len(values)
    assert changed == tuple(a * length_unit ** (1 - (2 * k + 4))
                            for k, a in enumerate(original))


def test_decimal_input_is_not_rounded_before_exact_conversion():
    assert qcon_even_power_coefficients(["0.1", "-0.02"], "1.5") == (
        F(1, 5) / F(3, 2)**4,
        F(-3, 25) / F(3, 2)**6,
    )
    # Float inputs intentionally represent the exact supplied binary value.
    assert qcon_even_power_coefficients([0.1]) == (F.from_float(0.1),)


def test_zero_departure_and_invalid_definition():
    assert qcon_monomial_matrix(0) == ()
    assert qcon_even_power_coefficients([]) == ()
    with pytest.raises(ValueError, match="nonnegative"):
        qcon_monomial_matrix(-1)
    with pytest.raises(TypeError):
        qcon_monomial_matrix(2.5)
    for radius in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            qcon_even_power_coefficients([1], radius)
    with pytest.raises(ValueError, match="finite rational"):
        qcon_even_power_coefficients([float("inf")])
