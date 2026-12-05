"""SABR: limits of the formulas, agreement at beta = 1, Monte Carlo at short expiry, density
and fitting."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing.errors import InvalidParameterError
from quant_pricing.implied_vol import black76_implied_vol
from quant_pricing.sabr import (
    SabrParams,
    density,
    fit_sabr,
    implied_vol,
    monte_carlo_calls,
)

P = SabrParams(alpha=0.25, beta=0.5, rho=-0.3, nu=0.8)
K = np.exp(np.linspace(-0.8, 0.8, 17))


@pytest.mark.parametrize("formula", ["obloj", "hagan"])
def test_atm_is_continuous_and_matches_the_known_limit(formula: str) -> None:
    eps = np.array([1 - 1e-7, 1.0, 1 + 1e-7])
    v = implied_vol(1.0, eps, 0.5, P, formula)  # type: ignore[arg-type]
    np.testing.assert_allclose(v, v[1], atol=1e-7)
    b, a, r, n = P.beta, P.alpha, P.rho, P.nu
    i1 = (1 - b) ** 2 * a * a / 24 + r * b * n * a / 4 + (2 - 3 * r * r) * n * n / 24
    assert v[1] == pytest.approx(a * (1 + i1 * 0.5), abs=1e-14)


def test_formulas_agree_at_beta_one_and_differ_below() -> None:
    p1 = SabrParams(0.3, 1.0, -0.4, 1.2)
    np.testing.assert_allclose(implied_vol(1.0, K, 1.0, p1), implied_vol(1.0, K, 1.0, p1, "hagan"),
                               atol=1e-14)  # fmt: skip
    gap = implied_vol(1.0, K, 1.0, SabrParams(0.25, 0.0, -0.3, 0.8)) - implied_vol(
        1.0, K, 1.0, SabrParams(0.25, 0.0, -0.3, 0.8), "hagan"
    )
    assert np.max(np.abs(gap)) > 1e-3


def test_zero_vol_of_vol_with_beta_one_is_black_scholes() -> None:
    p = SabrParams(0.2, 1.0, 0.0, 0.0)
    np.testing.assert_allclose(implied_vol(100.0, 100 * K, 2.0, p), 0.2, atol=1e-15)


def test_short_expiry_matches_monte_carlo() -> None:
    t = 0.1
    k = np.exp(np.array([-0.08, 0.0, 0.08]))
    price, se = monte_carlo_calls(1.0, k, t, P, 50, 200_000, 11)
    target = implied_vol(1.0, k, t, P)
    sd = target * math.sqrt(t)
    vega = (
        math.sqrt(t) * np.exp(-0.5 * (np.log(1 / k) / sd + 0.5 * sd) ** 2) / math.sqrt(2 * math.pi)
    )
    mc_vol = black76_implied_vol(price, 1.0, k, t, True)
    assert np.all(np.abs(mc_vol - target) < 4 * se / vega + 2e-3)


def test_density_integrates_to_one_where_it_is_valid_and_goes_negative_long_dated() -> None:
    grid = np.linspace(0.2, 4.0, 3001)
    d = density(1.0, grid, 0.25, P)
    assert d.min() > 0
    assert np.trapezoid(d, grid[1:-1]) == pytest.approx(
        1.0, abs=2e-3
    )  # mass beyond 0.2..4 is small
    assert density(1.0, np.linspace(0.005, 3.0, 600), 5.0, P).min() < 0


def test_fit_recovers_parameters_with_beta_fixed() -> None:
    v = implied_vol(1.0, K, 0.5, P)
    fit = fit_sabr(1.0, K, 0.5, v, P.beta)
    np.testing.assert_allclose([fit.params.alpha, fit.params.rho, fit.params.nu],
                               [P.alpha, P.rho, P.nu], rtol=1e-7)  # fmt: skip
    assert fit.rmse_vol_pts < 1e-8


def test_inputs_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        SabrParams(alpha=0.2, beta=1.5, rho=0.0, nu=0.5)
    with pytest.raises(InvalidParameterError):
        implied_vol(1.0, [-1.0], 1.0, P)
    with pytest.raises(InvalidParameterError):
        density(1.0, [0.5, 0.7, 1.2], 1.0, P)  # uneven grid
    with pytest.raises(InvalidParameterError):
        fit_sabr(1.0, [0.9, 1.1], 1.0, [0.2, 0.2], 0.5)
