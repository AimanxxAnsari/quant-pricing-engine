"""Fit SVI (per expiry) and SSVI (whole surface) to cleaned market quotes, and score the fits.

Three fits of the same quotes, each in total variance w = sigma_mid^2 T with weight
1 / (w_ask - w_bid), so a quote with a tight market counts more than a wide one:

* ``SVI``: raw SVI on each expiry alone, no arbitrage constraints;
* ``SVI, arbitrage-free``: Gatheral and Jacquier's section 5 recipe. Expiries are fitted in
  order; each keeps g >= 0 on its own widened grid (``svi.check_grid``: no butterfly
  arbitrage) and stays at or above the previous expiry's fitted total variance over the
  strikes both expiries quote (no calendar arbitrage there). The matching SSVI slice and
  the previous slice serve as arbitrage-free starting points;
* ``SSVI``: one surface for all expiries, arbitrage free by construction.

Scores per expiry and model: RMSE of fitted vol against mid vol (vol points), the share of
quotes whose fitted vol lies inside the bid-ask vol range, and min g. Calendar arbitrage between
consecutive expiries is measured twice: over the strikes both expiries quote, and over the
widened grid, where at least one slice is extrapolated.

Expiries with fewer than ``MIN_QUOTES`` quotes are not fitted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.ssvi import SsviSurface, fit_ssvi
from quant_pricing.svi import (
    G_GRID_POINTS,
    SviParams,
    calendar_violation,
    check_grid,
    fit_svi,
    min_g,
    total_variance,
)
from quant_pricing.vol_surface import SurfaceQuotes

MIN_QUOTES = 8
MIN_SPREAD_W = 1e-8  # floor on the bid-ask width in total variance, so weights stay finite
MODELS = ("SVI", "SVI, arbitrage-free", "SSVI")


@dataclass(frozen=True)
class Score:
    rmse_vol_pts: float
    inside_bid_ask: float
    min_g: float


@dataclass(frozen=True)
class SliceFit:
    """One expiry: the quotes' log-moneyness range and the three fitted slices as raw SVI."""

    expiry_ms: int
    expiry: float
    quotes: int
    k_range: tuple[float, float]
    params: dict[str, SviParams]
    scores: dict[str, Score]


@dataclass(frozen=True)
class SurfaceFit:
    slices: tuple[SliceFit, ...]
    ssvi: SsviSurface
    # per model, the largest calendar violation (in total variance) between each pair of
    # consecutive expiries: over the quoted strikes, and over the widened grid
    calendar_quoted: dict[str, tuple[float, ...]]
    calendar_wings: dict[str, tuple[float, ...]]


def weights(q: SurfaceQuotes) -> FloatArray:
    width = (q.iv_ask**2 - q.iv_bid**2) * q.expiry
    return np.asarray(1.0 / np.maximum(width, MIN_SPREAD_W), dtype=float)


def score(q: SurfaceQuotes, p: SviParams, grid: FloatArray) -> Score:
    vol = np.sqrt(total_variance(q.log_moneyness, p) / q.expiry)
    inside = (vol >= q.iv_bid) & (vol <= q.iv_ask)
    rmse = float(np.sqrt(np.mean((vol - q.iv_mid) ** 2)) * 100)
    return Score(rmse, float(np.mean(inside)), min_g(p, grid))


def quoted_grid(a: tuple[float, float], b: tuple[float, float]) -> FloatArray:
    """Log-moneyness over the strikes quoted on both expiries: a calendar spread needs the same
    strike on each. Beyond that, one of the two slices is extrapolated. If the ranges do not
    overlap, just the at-the-money point."""
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return np.linspace(lo, hi, G_GRID_POINTS) if lo < hi else np.zeros(1)


def _fit_slice(q: SurfaceQuotes, ssvi: SsviSurface, i: int, previous: SliceFit | None) -> SliceFit:
    k, w, wt = q.log_moneyness, q.total_variance, weights(q)
    k_range = (float(k.min()), float(k.max()))
    floor = None if previous is None else previous.params["SVI, arbitrage-free"]
    floor_grid = None if previous is None else quoted_grid(previous.k_range, k_range)
    params = {
        "SVI": fit_svi(k, w, wt),
        "SVI, arbitrage-free": fit_svi(
            k,
            w,
            wt,
            no_butterfly=True,
            feasible_start=ssvi.slice_params(i),
            floor=floor,
            floor_grid=floor_grid,
        ),
        "SSVI": ssvi.slice_params(i),
    }
    grid = check_grid(k)
    scores = {name: score(q, p, grid) for name, p in params.items()}
    return SliceFit(int(q.expiry_ms[0]), float(q.expiry[0]), len(k), k_range, params, scores)


def fit_surface(q: SurfaceQuotes) -> SurfaceFit:
    """Fit every expiry with at least MIN_QUOTES quotes; SSVI is fitted to all of them."""
    slices = [q.slice(int(e)) for e in q.expiries()]
    slices = [s for s in slices if len(s.names) >= MIN_QUOTES]
    if len(slices) < 2:
        raise InvalidParameterError("need at least two expiries with enough quotes")
    k = np.concatenate([s.log_moneyness for s in slices])
    w = np.concatenate([s.total_variance for s in slices])
    wt = np.concatenate([weights(s) for s in slices])
    idx = np.concatenate([np.full(len(s.names), i) for i, s in enumerate(slices)])
    ssvi = fit_ssvi(k, w, idx, [float(s.expiry[0]) for s in slices], wt)
    fits: list[SliceFit] = []
    for i, s in enumerate(slices):
        fits.append(_fit_slice(s, ssvi, i, fits[-1] if fits else None))
    wide = check_grid(k)
    pairs = list(zip(fits, fits[1:], strict=False))
    quoted = {
        m: tuple(
            calendar_violation(a.params[m], b.params[m], quoted_grid(a.k_range, b.k_range))
            for a, b in pairs
        )
        for m in MODELS
    }
    wings = {
        m: tuple(calendar_violation(a.params[m], b.params[m], wide) for a, b in pairs)
        for m in MODELS
    }
    return SurfaceFit(tuple(fits), ssvi, quoted, wings)
