"""SVI and SSVI: closed-form derivatives, the butterfly test g(k), densities, fits, arbitrage
checks, and the market-surface fit on a synthetic Deribit snapshot."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing.errors import InvalidParameterError
from quant_pricing.ssvi import SsviSurface, fit_ssvi
from quant_pricing.surface_fit import MODELS, fit_surface, quoted_grid
from quant_pricing.svi import (
    G_TOLERANCE,
    SviParams,
    calendar_violation,
    check_grid,
    density,
    derivatives,
    fit_svi,
    g_function,
    min_g,
    total_variance,
)
from quant_pricing.vol_surface import build_surface
from tests.test_vol_surface import synthetic_chain

P = SviParams(a=0.02, b=0.35, rho=-0.45, m=0.05, s=0.18)
VOGT = SviParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, s=0.4153)
K = np.linspace(-12, 12, 48001)


def test_derivatives_match_finite_differences() -> None:
    k, h = np.linspace(-1, 1, 21), 1e-5
    w, w1, w2 = derivatives(k, P)
    up, down = total_variance(k + h, P), total_variance(k - h, P)
    np.testing.assert_allclose(w, total_variance(k, P))
    np.testing.assert_allclose(w1, (up - down) / (2 * h), atol=1e-9)
    np.testing.assert_allclose(w2, (up - 2 * w + down) / h**2, atol=1e-5)


def test_flat_smile_has_g_one_and_the_lognormal_density() -> None:
    # b = 0 is a flat smile: Black-Scholes, so g = 1 and p is the normal density of k
    flat = SviParams(a=0.04, b=0.0, rho=0.0, m=0.0, s=0.1)
    np.testing.assert_allclose(g_function(K, flat), 1.0)
    p = density(K, flat)
    normal = np.exp(-((K + 0.02) ** 2) / (2 * 0.04)) / math.sqrt(2 * math.pi * 0.04)
    np.testing.assert_allclose(p, normal, atol=1e-14)


def test_arbitrage_free_density_integrates_to_one_with_the_right_mean() -> None:
    # the left wing has slope 0.51: a fat tail, so the grid has to reach far to the left
    k = np.linspace(-80, 40, 600001)
    p = density(k, P)
    assert min_g(P, k) > 0
    assert np.trapezoid(p, k) == pytest.approx(1.0, abs=1e-9)
    assert np.trapezoid(p * np.exp(k), k) == pytest.approx(1.0, abs=1e-9)  # E[S_T] = F


def test_vogt_smile_has_a_negative_density_and_the_refit_removes_it() -> None:
    k = np.linspace(-1.5, 1.5, 31)
    grid = check_grid(k)
    assert min_g(VOGT, grid) < -0.03
    assert density(grid, VOGT).min() < 0
    free = fit_svi(k, total_variance(k, VOGT), no_butterfly=True)
    assert min_g(free, grid) >= -G_TOLERANCE
    assert np.trapezoid(density(K, free), K) == pytest.approx(1.0, abs=1e-6)
    gap = np.sqrt(total_variance(k, free)) - np.sqrt(total_variance(k, VOGT))
    assert np.sqrt(np.mean(gap**2)) < 0.01  # under a vol point at T = 1


def test_fit_recovers_known_parameters_and_respects_lee() -> None:
    k = np.linspace(-0.6, 0.6, 25)
    fit = fit_svi(k, total_variance(k, P))
    np.testing.assert_allclose(fit.as_tuple(), P.as_tuple(), atol=1e-9)
    noisy = total_variance(k, P) * (1 + 0.02 * np.random.default_rng(1).standard_normal(k.size))
    rough = fit_svi(k, noisy)
    assert max(rough.wing_slopes) <= 2 + 1e-9 and rough.min_variance >= -1e-12


def test_floor_keeps_the_later_slice_above_the_earlier_one() -> None:
    k = np.linspace(-0.5, 0.5, 21)
    earlier = SviParams(a=0.03, b=0.3, rho=-0.3, m=0.0, s=0.2)
    # a later smile that dips below the earlier one in the left wing
    later_w = total_variance(k, SviParams(a=0.05, b=0.15, rho=0.2, m=0.0, s=0.2))
    grid = np.linspace(-0.5, 0.5, 201)
    assert calendar_violation(earlier, fit_svi(k, later_w), grid) > 0.01
    fixed = fit_svi(k, later_w, no_butterfly=True, floor=earlier, floor_grid=grid)
    assert calendar_violation(earlier, fixed, grid) <= G_TOLERANCE
    assert min_g(fixed, check_grid(k)) >= -G_TOLERANCE


def test_svi_inputs_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        SviParams(a=0.0, b=-0.1, rho=0.0, m=0.0, s=0.1)
    with pytest.raises(InvalidParameterError):
        SviParams(a=-0.5, b=0.1, rho=0.0, m=0.0, s=0.1)  # negative variance
    with pytest.raises(InvalidParameterError):
        fit_svi([0.0, 0.1, 0.2], [0.04, 0.04, 0.04])
    with pytest.raises(InvalidParameterError):
        fit_svi(np.linspace(-1, 1, 9), np.full(9, 0.04), floor=P)


TS = (7 / 365, 30 / 365, 91 / 365, 1.0)
SURF = SsviSurface(-0.35, 1.3, 0.45, TS, tuple(0.36 * t for t in TS))


def test_ssvi_slices_are_svi_slices_without_arbitrage() -> None:
    assert SURF.arbitrage_free
    grid = np.linspace(-3, 3, 601)
    for i in range(len(TS)):
        sp = SURF.slice_params(i)
        np.testing.assert_allclose(total_variance(grid, sp), SURF.total_variance(grid, i),
                                   atol=1e-15)  # fmt: skip
        assert min_g(sp, grid) > 0
        if i:
            assert calendar_violation(SURF.slice_params(i - 1), sp, grid) == 0.0


def test_ssvi_fit_recovers_a_known_surface() -> None:
    ks, ws, idx = [], [], []
    for i, t in enumerate(TS):
        k = np.linspace(-0.4, 0.3, 15) * math.sqrt(t / 0.25)
        ks.append(k)
        ws.append(SURF.total_variance(k, i))
        idx.append(np.full(k.size, i))
    fit = fit_ssvi(np.concatenate(ks), np.concatenate(ws), np.concatenate(idx), TS)
    assert (fit.rho, fit.eta, fit.gamma) == pytest.approx((-0.35, 1.3, 0.45), abs=1e-7)
    np.testing.assert_allclose(fit.theta, SURF.theta, rtol=1e-7)


def test_ssvi_parameters_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        SsviSurface(0.0, 1.0, 0.7, TS, SURF.theta)  # gamma above 1/2
    with pytest.raises(InvalidParameterError):
        SsviSurface(0.0, 1.0, 0.4, TS, tuple(reversed(SURF.theta)))  # theta falling


def test_quoted_grid_is_the_overlap_of_the_two_ranges() -> None:
    g = quoted_grid((-0.2, 0.3), (-0.5, 0.1))
    assert (g[0], g[-1]) == (-0.2, 0.1)
    np.testing.assert_array_equal(quoted_grid((-0.2, -0.1), (0.1, 0.2)), [0.0])


def test_market_fit_on_a_synthetic_snapshot_has_no_arbitrage_where_promised() -> None:
    surf = build_surface(synthetic_chain(days=(7, 30, 90, 180)))
    fit = fit_surface(surf)
    assert len(fit.slices) == 4
    for s in fit.slices:
        assert s.scores["SVI, arbitrage-free"].min_g >= -G_TOLERANCE
        assert s.scores["SSVI"].min_g >= -G_TOLERANCE
        # the test smile is quadratic in vol, which SVI can only approximate
        assert s.scores["SVI"].rmse_vol_pts < 1.0
    for m in ("SVI, arbitrage-free", "SSVI"):
        assert max(fit.calendar_quoted[m]) <= G_TOLERANCE
    assert max(fit.calendar_wings["SSVI"]) <= G_TOLERANCE
    assert set(fit.calendar_quoted) == set(MODELS)
    with pytest.raises(InvalidParameterError):
        fit_surface(build_surface(synthetic_chain(days=(30,))))
