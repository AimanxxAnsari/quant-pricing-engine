"""Heston: characteristic function identities, COS against Lewis and Black-Scholes, the little
trap, QE Monte Carlo, engines and calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing import Black76, Exercise, OptionKind, VanillaOption
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError
from quant_pricing.heston import (
    Heston,
    HestonCOSEngine,
    HestonLewisEngine,
    HestonParams,
    char_function,
    cos_prices,
    cumulants,
    lewis_price,
)
from quant_pricing.heston_calibration import VolQuotes, calibrate, model_vols
from quant_pricing.heston_mc import HestonMonteCarloEngine, terminal_forwards

BENCH = HestonParams(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
CRYPTO = HestonParams(v0=0.30, kappa=3.0, theta=0.25, xi=1.8, rho=-0.35)
STRIKES = np.array([70.0, 85.0, 100.0, 115.0, 140.0])


@pytest.mark.parametrize("p", [BENCH, CRYPTO])
def test_characteristic_function_identities(p: HestonParams) -> None:
    u = np.linspace(-20, 20, 41)
    phi = char_function(u, 1.0, p)
    assert complex(char_function(0.0, 1.0, p)) == pytest.approx(1.0, abs=1e-15)
    assert complex(char_function(-1j, 1.0, p)) == pytest.approx(1.0, abs=1e-12)  # E[F_T] = F
    np.testing.assert_allclose(char_function(-u, 1.0, p), np.conj(phi), atol=1e-14)
    assert np.all(np.abs(phi) <= 1 + 1e-12)


def test_cumulant_mean_matches_the_expected_integrated_variance() -> None:
    p, t = BENCH, 2.0
    expected = -0.5 * (p.theta * t + (p.v0 - p.theta) * (1 - math.exp(-p.kappa * t)) / p.kappa)
    assert cumulants(t, p)[0] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("p", [BENCH, CRYPTO])
@pytest.mark.parametrize("t", [5 / 365, 0.25, 2.0])
def test_cos_matches_lewis(p: HestonParams, t: float) -> None:
    m = Heston(100.0, 0.03, p)
    k = 100 * np.exp(np.linspace(-1, 1, 5) * math.sqrt(t * p.theta + 0.005))
    call = k >= 100
    lewis = [lewis_price(m, float(x), t, bool(c)) for x, c in zip(k, call, strict=True)]
    np.testing.assert_allclose(cos_prices(m, k, t, call), lewis, atol=1e-7)


def test_cos_satisfies_put_call_parity() -> None:
    m = Heston(100.0, 0.05, CRYPTO)
    c = cos_prices(m, STRIKES, 0.5, True)
    p = cos_prices(m, STRIKES, 0.5, False)
    np.testing.assert_allclose(c - p, math.exp(-0.05 * 0.5) * (100 - STRIKES), atol=1e-10)


def test_tiny_vol_of_variance_is_black_scholes() -> None:
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=-0.5)
    m = Heston(100.0, 0.02, p)
    bs = [
        AnalyticEngine().price(VanillaOption(OptionKind.CALL, k, 1.0), Black76(100.0, 0.02, 0.2))
        for k in STRIKES
    ]
    np.testing.assert_allclose(cos_prices(m, STRIKES, 1.0, True), bs, atol=2e-4)


def test_original_formula_falls_into_the_little_trap() -> None:
    m = Heston(100.0, 0.0, BENCH)
    right = lewis_price(m, 100.0, 5.0, True)
    assert right == pytest.approx(float(cos_prices(m, 100.0, 5.0, True)[0]), abs=1e-7)
    assert lewis_price(m, 100.0, 5.0, True, "original") - right > 5.0
    assert lewis_price(m, 100.0, 1.0, True, "original") == pytest.approx(
        lewis_price(m, 100.0, 1.0, True), abs=1e-9
    )


def test_qe_monte_carlo_agrees_with_cos_and_euler_is_biased() -> None:
    m = Heston(100.0, 0.0, BENCH)
    opt = VanillaOption(OptionKind.CALL, 100.0, 1.0)
    ref = HestonCOSEngine().price(opt, m)
    qe = HestonMonteCarloEngine(paths=100_000, steps=32, seed=5).estimate(opt, m)
    assert qe.within(ref, 4.0)
    euler = HestonMonteCarloEngine(paths=100_000, steps=1, seed=5, scheme="euler").estimate(opt, m)
    assert abs(euler.value - ref) > 10 * euler.std_error
    f_t = terminal_forwards(m, 1.0, 4, 100_000, 9)  # the martingale correction
    assert abs(f_t.mean() - 100.0) < 4 * f_t.std() / math.sqrt(f_t.size)


def test_engines_and_their_limits() -> None:
    m = Heston(100.0, 0.01, CRYPTO)
    opt = VanillaOption(OptionKind.PUT, 90.0, 0.5)
    assert HestonCOSEngine().price(opt, m) == pytest.approx(
        HestonLewisEngine().price(opt, m), abs=1e-7
    )
    assert HestonCOSEngine().price(VanillaOption(OptionKind.PUT, 90.0, 0.0), m) == 0.0
    with pytest.raises(UnsupportedProductError):
        HestonCOSEngine().price(VanillaOption(OptionKind.PUT, 90.0, 0.5, Exercise.AMERICAN), m)
    with pytest.raises(UnsupportedProductError):
        HestonCOSEngine().price(opt, Black76(100.0, 0.0, 0.2))  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        HestonParams(v0=0.04, kappa=0.0, theta=0.04, xi=0.5, rho=0.0)
    with pytest.raises(InvalidParameterError):
        HestonParams(v0=0.04, kappa=1.0, theta=0.04, xi=0.5, rho=1.0)
    assert not BENCH.feller and HestonParams(0.04, 2.0, 0.04, 0.3, 0.0).feller


def test_calibration_recovers_known_parameters() -> None:
    e, f, k = [], [], []
    for d in (14, 60, 180):
        t = d / 365
        strikes = 100 * np.exp(np.linspace(-0.4, 0.4, 9) * math.sqrt(t / 0.25))
        e += [t] * strikes.size
        f += [100.0] * strikes.size
        k += list(strikes)
    grid = VolQuotes.build(e, f, k, np.full(len(e), 0.5))
    q = VolQuotes.build(e, f, k, model_vols(CRYPTO, grid))
    c = calibrate(q)
    np.testing.assert_allclose(c.params.as_tuple(), CRYPTO.as_tuple(), rtol=1e-6)
    assert c.rmse_vol_pts < 1e-6
    with pytest.raises(InvalidParameterError):
        VolQuotes.build([0.1], [100.0], [100.0], [-0.2])
