"""Implied volatility: the volatility at which the closed form reproduces a given price.

The price is strictly increasing in volatility (vega > 0), so there is at most one answer, and
it exists only inside the no-arbitrage bounds:

    D max(s (F - K), 0)  <  V  <  D F (call, lognormal)  or  D K (put, lognormal)

(the Bachelier upper bound is unbounded). Outside those bounds the price is an arbitrage and
there is no volatility to find, so we raise rather than return something. Inside, Brent's
method on a bracket finds the root to ``XTOL``; Brent never leaves the bracket, unlike Newton,
which can jump to a negative volatility from a poor start far from the money.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import ndtr

from quant_pricing.analytic import AnalyticEngine
from quant_pricing.core import Bachelier, BlackScholes, Model, VanillaOption
from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.paths import FloatArray

BoolArray = NDArray[np.bool_]

XTOL = 1e-14
MAX_LOGNORMAL_VOL = 20.0  # 2,000% a year: above any traded option
IV_MAX_ITER = 200  # bisection alone halves the bracket each time; Newton needs about 10
IV_STEP_TOL = 1e-14


def _forward(model: Model, expiry: float) -> float:
    return model.forward(expiry) if isinstance(model, BlackScholes) else model.forward


def _bounds(option: VanillaOption, model: Model) -> tuple[float, float]:
    t = option.expiry
    d, f = model.discount(t), _forward(model, t)
    lower = d * max(option.sign * (f - option.strike), 0.0)
    if isinstance(model, Bachelier):
        return lower, math.inf
    return lower, d * (f if option.sign > 0 else option.strike)


def implied_vol(price: float, option: VanillaOption, model: Model) -> float:
    """Volatility (lognormal, or normal for Bachelier) that reprices ``option`` at ``price``.

    The volatility already set on ``model`` is ignored. Raises ``InvalidParameterError`` if the
    price is outside the no-arbitrage bounds and ``ConvergenceError`` if the root is not found.
    """
    if option.expiry <= 0:
        raise InvalidParameterError("implied volatility needs expiry > 0")
    lower, upper = _bounds(option, model)
    if not lower < price < upper:
        raise InvalidParameterError(
            f"price {price} is outside the no-arbitrage bounds ({lower}, {upper})"
        )
    engine = AnalyticEngine()
    field = "normal_vol" if isinstance(model, Bachelier) else "vol"

    def gap(vol: float) -> float:
        return engine.price(option, replace(model, **{field: vol})) - price  # type: ignore[arg-type]

    hi = MAX_LOGNORMAL_VOL
    if isinstance(model, Bachelier):
        # a normal std of a few times the price itself is far above any sensible answer
        hi = (
            10.0
            * (price / model.discount(option.expiry) + abs(model.forward))
            / math.sqrt(option.expiry)
        )
    if gap(hi) < 0:
        raise ConvergenceError(f"no volatility below {hi} reaches price {price}")
    try:
        root, info = brentq(gap, 0.0, hi, xtol=XTOL, full_output=True)
    except (ValueError, RuntimeError) as e:
        raise ConvergenceError(f"implied volatility search failed: {e}") from e
    if not info.converged:
        raise ConvergenceError(f"implied volatility did not converge: {info.flag}")
    return float(root)


def _otm_black(s: FloatArray, f: FloatArray, k: FloatArray, call_side: BoolArray) -> FloatArray:
    """Undiscounted Black-76 price of the out-of-the-money option, as a function of
    s = sigma sqrt(T). Calls above the forward, puts below."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(f / k) / s + 0.5 * s
    d2 = d1 - s
    call = f * ndtr(d1) - k * ndtr(d2)
    put = k * ndtr(-d2) - f * ndtr(-d1)
    out = np.where(call_side, call, put)
    return np.asarray(np.where(s > 0, out, 0.0), dtype=float)


def black76_implied_vol(
    price: ArrayLike,
    forward: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    is_call: ArrayLike,
    discount: ArrayLike = 1.0,
    strict: bool = True,
) -> FloatArray:
    """Black-76 implied volatility for many options at once (all inputs broadcast together).

    price: option prices in the same currency as forward and strike, discounted by
        ``discount`` (1.0 when prices are quoted in forward terms).
    expiry: years, > 0. is_call: True for calls, False for puts.

    Each price is first turned into the price of the out-of-the-money option with the same
    strike (put-call parity), so in-the-money quotes do not lose precision to the intrinsic
    value. Then, per option, a Newton step in s = sigma sqrt(T) guarded by a bisection bracket
    [0, MAX_LOGNORMAL_VOL sqrt(T)]: a Newton step that leaves the bracket is replaced by its
    midpoint, so every option converges.

    strict=True raises ``InvalidParameterError`` if any price is outside the no-arbitrage
    bounds; strict=False returns NaN for those entries instead (for cleaning market quotes).
    """
    p, f, k, t, c, d = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (price, forward, strike, expiry, is_call)),
        np.asarray(discount, dtype=float),
    )
    if np.any(~(t > 0)) or np.any(~(f > 0)) or np.any(~(k > 0)) or np.any(~(d > 0)):
        raise InvalidParameterError("implied vol needs expiry, forward, strike, discount > 0")
    call_side = k >= f
    undiscounted = p / d
    # price of the out-of-the-money option with the same strike: C - P = F - K (undiscounted)
    is_c = c > 0.5
    otm = np.where(is_c == call_side, undiscounted, undiscounted + np.where(is_c, k - f, f - k))
    hi = MAX_LOGNORMAL_VOL * np.sqrt(t)
    valid = (otm > 0) & (otm < np.minimum(f, k)) & (otm < _otm_black(hi, f, k, call_side))
    if strict and not np.all(valid):
        bad = int(np.flatnonzero(~valid.ravel())[0])
        raise InvalidParameterError(
            f"price {p.ravel()[bad]} (entry {bad}) is outside the no-arbitrage bounds"
        )
    lo = np.zeros_like(t)
    target = np.where(valid, otm, 1.0)
    x = np.abs(np.log(f / k))
    # start at the inflection point sqrt(2|x|) of the price in s (a standard safe start); at
    # the money use the first-order approximation price ~ F s / sqrt(2 pi)
    s = np.where(x > 1e-12, np.sqrt(2.0 * x), target / f * math.sqrt(2.0 * math.pi))
    s = np.clip(s, 1e-8, hi)
    done = ~valid
    log_target = np.log(np.where(valid, otm, 1.0))
    for _ in range(IV_MAX_ITER):
        # Newton on log price: far from the money the price is tiny and changes by orders of
        # magnitude with s, so a step in price space crawls while a step in log price does not
        model = _otm_black(s, f, k, call_side)
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = np.log(model) - log_target
            d1 = np.log(f / k) / s + 0.5 * s
            slope = f * np.exp(-0.5 * d1**2) / math.sqrt(2.0 * math.pi) / model
            step = s - gap / slope
        hi = np.where(gap > 0, s, hi)
        lo = np.where(gap <= 0, s, lo)
        # the bracket ends are closed: at an exact root the step lands on lo and must stay
        inside = np.isfinite(step) & (step >= lo) & (step <= hi)
        new = np.where(inside, step, 0.5 * (lo + hi))
        converged = np.abs(new - s) <= IV_STEP_TOL * (1.0 + s)
        s = np.where(done, s, new)
        done |= converged
        if np.all(done):
            break
    if not np.all(done):
        raise ConvergenceError(f"{int(np.sum(~done))} implied vols did not converge")
    vol = s / np.sqrt(t)
    return np.asarray(np.where(valid, vol, np.nan), dtype=float)
