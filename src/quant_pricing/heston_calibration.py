"""Calibrate Heston to an implied-volatility surface.

The residual for each quote is

    (Heston COS price - market price) / market vega * weight

which to first order is the vol error (model vol - market vol) * weight, so cheap far
out-of-the-money options count like at-the-money ones. Prices are undiscounted Black-76 (forward
terms) for the out-of-the-money side of each strike. Fitting the vega-scaled price rather than
the model's implied vol keeps the residual defined and smooth everywhere: an earlier version
inverted every model price to a vol, and deep out-of-the-money quotes a few days from expiry,
whose model price is below what COS can resolve, had no vol and a flat penalty, which stalled
the optimiser at its start. Vega is floored at ``VEGA_FLOOR`` x F sqrt(T) so near-worthless
quotes cannot dominate.

Parameters are searched by bounded least squares (trust-region reflective) from a few starts,
best kept. Bounds keep every parameter in a range where COS is well behaved:

    v0, theta in [1e-4, 4] (vol 1% to 200%), kappa in [1e-2, 25], xi in [1e-2, 6],
    rho in [-0.99, 0.99].

The reported fit error is in implied vol, over the quotes whose model price has a vol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.special import ndtr

from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.heston import Heston, HestonParams, cos_prices
from quant_pricing.implied_vol import black76_implied_vol
from quant_pricing.paths import FloatArray

LOWER = np.array([1e-4, 1e-2, 1e-4, 1e-2, -0.99])
UPPER = np.array([4.0, 25.0, 4.0, 6.0, 0.99])
VEGA_FLOOR = 1e-6


def _black76_otm(f: FloatArray, k: FloatArray, t: FloatArray, vol: FloatArray) -> FloatArray:
    sd = vol * np.sqrt(t)
    d1 = np.log(f / k) / sd + 0.5 * sd
    d2 = d1 - sd
    call = f * ndtr(d1) - k * ndtr(d2)
    put = k * ndtr(-d2) - f * ndtr(-d1)
    return np.asarray(np.where(k >= f, call, put), dtype=float)


@dataclass(frozen=True)
class VolQuotes:
    """Quotes for calibration, one entry each: expiry (years), forward and strike (price
    units), market vol (decimal) and weight. ``price`` and ``vega`` are the undiscounted
    Black-76 price of the out-of-the-money option at the market vol and its vega (floored)."""

    expiry: FloatArray
    forward: FloatArray
    strike: FloatArray
    vol: FloatArray
    weight: FloatArray
    price: FloatArray
    vega: FloatArray

    @classmethod
    def build(
        cls,
        expiry: ArrayLike,
        forward: ArrayLike,
        strike: ArrayLike,
        vol: ArrayLike,
        weight: ArrayLike | None = None,
    ) -> VolQuotes:
        t, f, k, v = (np.asarray(a, dtype=float) for a in (expiry, forward, strike, vol))
        w = np.ones_like(t) if weight is None else np.asarray(weight, dtype=float)
        if len({a.shape for a in (t, f, k, v, w)}) != 1 or t.ndim != 1:
            raise InvalidParameterError("quote arrays must be 1-d and the same length")
        if not all(np.all(a > 0) for a in (t, f, k, v, w)):
            raise InvalidParameterError("expiry, forward, strike, vol and weight must be > 0")
        sd = v * np.sqrt(t)
        d1 = np.log(f / k) / sd + 0.5 * sd
        vega = f * np.sqrt(t) * np.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
        vega = np.maximum(vega, VEGA_FLOOR * f * np.sqrt(t))
        return cls(t, f, k, v, w, _black76_otm(f, k, t, v), vega)


def model_prices(p: HestonParams, q: VolQuotes) -> FloatArray:
    """Undiscounted Heston COS prices of the out-of-the-money option of every quote."""
    out = np.empty_like(q.vol)
    for t in np.unique(q.expiry):
        for f in np.unique(q.forward[q.expiry == t]):
            idx = np.flatnonzero((q.expiry == t) & (q.forward == f))
            k = q.strike[idx]
            out[idx] = cos_prices(Heston(float(f), 0.0, p), k, float(t), k >= f)
    return out


def model_vols(p: HestonParams, q: VolQuotes) -> FloatArray:
    """Black-76 vols of the Heston COS prices (NaN where the price has no vol, for example a
    deep out-of-the-money price below what COS resolves)."""
    price = model_prices(p, q)
    return black76_implied_vol(price, q.forward, q.strike, q.expiry, q.strike >= q.forward,
                               strict=False)  # fmt: skip


def residuals(x: FloatArray, q: VolQuotes) -> FloatArray:
    price = model_prices(HestonParams(*(float(v) for v in x)), q)
    return np.asarray((price - q.price) / q.vega * q.weight, dtype=float)


def default_starts(q: VolQuotes) -> list[HestonParams]:
    """Starts from the data: v0 from the shortest expiry's vols, theta from the longest."""
    v_short = float(np.median(q.vol[q.expiry == q.expiry.min()]) ** 2)
    v_long = float(np.median(q.vol[q.expiry == q.expiry.max()]) ** 2)
    return [
        HestonParams(v_short, kappa, v_long, xi, rho)
        for kappa, xi, rho in ((2.0, 1.0, -0.5), (5.0, 2.0, 0.0), (1.0, 0.5, -0.8))
    ]


@dataclass(frozen=True)
class Calibration:
    params: HestonParams
    rmse_vol_pts: float  # unweighted, over the quotes whose model price has a vol
    unpriced: int  # quotes whose model price has no vol
    evaluations: int


def calibrate(q: VolQuotes, starts: list[HestonParams] | None = None) -> Calibration:
    best = None
    evaluations = 0
    for s in starts or default_starts(q):
        x0 = np.clip(np.array(s.as_tuple()), LOWER, UPPER)
        res = least_squares(residuals, x0, bounds=(LOWER, UPPER), args=(q,),
                            x_scale="jac", xtol=1e-10, ftol=1e-12, gtol=1e-10)  # fmt: skip
        evaluations += int(res.nfev)
        if best is None or res.cost < best.cost:
            best = res
    if best is None or not best.success:
        raise ConvergenceError("Heston calibration failed")
    params = HestonParams(*(float(v) for v in best.x))
    vol = model_vols(params, q)
    ok = np.isfinite(vol)
    rmse = float(np.sqrt(np.mean((vol[ok] - q.vol[ok]) ** 2)) * 100)
    return Calibration(params, rmse, int(np.sum(~ok)), evaluations)
