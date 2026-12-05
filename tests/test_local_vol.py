"""Dupire local vol: flat surface, derivatives, existence, forward PDE repricing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing.errors import InvalidParameterError
from quant_pricing.implied_vol import black76_implied_vol
from quant_pricing.local_vol import (
    PdeGrid,
    SsviTimeSurface,
    SviTimeSurface,
    forward_dupire_calls,
    local_variance,
    prices_at,
)
from quant_pricing.ssvi import SsviSurface
from quant_pricing.svi import SviParams

TS = (7 / 365, 30 / 365, 91 / 365, 1.0)
SURF = SsviSurface(-0.35, 1.2, 0.4, TS, tuple(0.25 * t * (1 - 0.1 * math.sqrt(t)) for t in TS))


def _flat(vol: float) -> SviTimeSurface:
    return SviTimeSurface(TS, tuple(SviParams(vol**2 * t, 0.0, 0.0, 0.0, 0.1) for t in TS))


def _pde_vols(surface: object, t: float, k: np.ndarray, grid: PdeGrid) -> np.ndarray:
    y, out = forward_dupire_calls(surface, [t], grid)  # type: ignore[arg-type]
    c = prices_at(y, out[t], k)
    price = np.where(k >= 0, c, c - (1 - np.exp(k)))
    return black76_implied_vol(price, 1.0, np.exp(k), t, k >= 0)


def test_flat_surface_has_flat_local_vol_and_the_pde_reprices_black() -> None:
    k = np.linspace(-0.5, 0.5, 11)
    for t in (0.01, 0.2, 0.7):
        np.testing.assert_allclose(local_variance(_flat(0.4), k, t), 0.16, rtol=1e-12)
    vols = _pde_vols(_flat(0.4), 0.5, k, PdeGrid(points=1601, steps_per_year=400))
    np.testing.assert_allclose(vols, 0.4, atol=1e-4)


def test_ssvi_time_derivatives_match_finite_differences() -> None:
    ts = SsviTimeSurface(SURF)
    k, h = np.linspace(-1, 1, 9), 1e-6
    for t in (0.01, 0.2, 1.5):  # inside the first segment, between expiries, beyond the last
        w, w_k, w_kk, w_t = ts.derivs(k, t)
        np.testing.assert_allclose(w_t, (ts.derivs(k, t + h)[0] - ts.derivs(k, t - h)[0]) / (2 * h),
                                   rtol=1e-6)  # fmt: skip
        np.testing.assert_allclose(w_k, (ts.derivs(k + h, t)[0] - ts.derivs(k - h, t)[0]) / (2 * h),
                                   rtol=1e-6, atol=1e-10)  # fmt: skip
        np.testing.assert_allclose(
            w_kk, (ts.derivs(k + 1e-4, t)[0] - 2 * w + ts.derivs(k - 1e-4, t)[0]) / 1e-8, rtol=1e-4
        )


def test_crossing_slices_have_no_local_vol_and_the_pde_refuses() -> None:
    crossing = SviTimeSurface((0.1, 0.2), (SviParams(0.02, 0.3, -0.5, 0.0, 0.1),
                                           SviParams(0.04, 0.05, 0.5, 0.0, 0.1)))  # fmt: skip
    var = local_variance(crossing, np.linspace(-2, 2, 41), 0.15)
    assert np.isnan(var).any() and np.isfinite(var).any()
    with pytest.raises(InvalidParameterError):
        forward_dupire_calls(crossing, [0.2])


def test_pde_reprices_the_ssvi_surface() -> None:
    # one sweep through every expiry, as the study runs it (worst seen there: 2.2e-4)
    grid = PdeGrid(points=3201, steps_per_year=800, min_steps=80)
    y, out = forward_dupire_calls(SsviTimeSurface(SURF), TS, grid)
    for i, t in enumerate(TS):
        k = np.linspace(-1.5, 1.5, 7) * math.sqrt(SURF.theta[i])
        c = prices_at(y, out[t], k)
        price = np.where(k >= 0, c, c - (1 - np.exp(k)))
        vols = black76_implied_vol(price, 1.0, np.exp(k), t, k >= 0)
        np.testing.assert_allclose(vols, np.sqrt(SURF.total_variance(k, i) / t), atol=3e-4)


def test_local_skew_is_about_twice_implied_skew() -> None:
    ts = SsviTimeSurface(SURF)
    k, t = np.array([-1e-3, 1e-3]), TS[0]
    implied = np.sqrt(ts.derivs(k, t)[0] / t)
    local = np.sqrt(local_variance(ts, k, t))
    ratio = (local[1] - local[0]) / (implied[1] - implied[0])
    assert 1.5 < ratio < 2.1


def test_inputs_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        SviTimeSurface((0.2, 0.1), (SviParams(0.02, 0.1, 0, 0, 0.1),) * 2)
    with pytest.raises(InvalidParameterError):
        forward_dupire_calls(_flat(0.2), [0.0])
