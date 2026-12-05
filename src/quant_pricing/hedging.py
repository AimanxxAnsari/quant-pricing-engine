"""Delta-hedging simulator: sell an option, hedge it with the underlying, see what is left.

The seller receives the option's price at the implied volatility sigma_i, then holds
delta(sigma_h) units of the underlying, rebalanced at every point of the given price path, with
the rest in cash earning r (dividends on the shares, at yield q, go into cash). At expiry the
seller pays the payoff. The P&L is reported in today's money, per option sold.

Where the P&L comes from (continuous-time intuition, hedging at sigma_h = sigma_i): over each
step the hedged short option gains

    1/2 Gamma S^2 (sigma_i^2 dt - (dS / S)^2)

so the seller earns the gap between implied and realised variance, weighted by gamma.
``gamma_pnl`` is this sum along each path, the discrete version of
1/2 int e^{-rt} Gamma S^2 (sigma_i^2 - sigma_realised^2) dt.

Hedging at sigma_h different from sigma_i adds the locked-in part V(sigma_i) - V(sigma_h);
hedging at the true realised vol of a GBM path makes the P&L almost certain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtr

from quant_pricing.analytic import AnalyticEngine
from quant_pricing.core import BlackScholes, Exercise, VanillaOption
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError
from quant_pricing.paths import FloatArray


def bs_delta_gamma(
    s: FloatArray, strike: float, tau: float, model: BlackScholes, sign: int
) -> tuple[FloatArray, FloatArray]:
    """Black-Scholes delta and gamma for an array of spot prices, time to expiry ``tau`` > 0."""
    sq = math.sqrt(tau)
    std = model.vol * sq
    d1 = (np.log(s / strike) + (model.rate - model.dividend + 0.5 * model.vol**2) * tau) / std
    dq = math.exp(-model.dividend * tau)
    delta = sign * dq * ndtr(sign * d1)
    gamma = dq * np.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi) / (s * std)
    return np.asarray(delta, dtype=float), np.asarray(gamma, dtype=float)


@dataclass(frozen=True)
class HedgeResult:
    """Per path: total P&L of the hedged short option and its gamma-theta approximation,
    both in today's money per option sold. ``premium`` is the price received."""

    pnl: FloatArray
    gamma_pnl: FloatArray
    premium: float


def delta_hedge(
    paths: FloatArray,
    option: VanillaOption,
    model: BlackScholes,
    hedge_vol: float | None = None,
    cash_dividends: FloatArray | None = None,
) -> HedgeResult:
    """Sell ``option`` at ``model.vol`` (the implied vol) and delta-hedge along each path.

    paths: (n_paths, steps + 1) prices on an even grid from today to expiry; column 0 must be
        ``model.spot``. They can come from any process, or from real data (one row per trade).
    hedge_vol: volatility used for the hedge ratio (default: the implied vol).
    cash_dividends: optional (n_paths, steps) cash dividend per share going ex at each step's end
        (real data). If given, the shares earn these instead of the continuous yield q; q is
        still used to price the option and its delta.
    """
    if option.exercise is not Exercise.EUROPEAN:
        raise UnsupportedProductError("the hedging simulator handles European options")
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise InvalidParameterError("paths must have shape (n_paths, steps + 1) with steps >= 1")
    if not np.allclose(paths[:, 0], model.spot):
        raise InvalidParameterError("every path must start at model.spot")
    if option.expiry <= 0 or model.vol <= 0:
        raise InvalidParameterError("hedging needs expiry > 0 and implied vol > 0")
    hv = model.vol if hedge_vol is None else hedge_vol
    if hv <= 0:
        raise InvalidParameterError("hedge_vol must be positive")
    hedge_model = replace(model, vol=hv)
    if cash_dividends is not None and cash_dividends.shape != (paths.shape[0], paths.shape[1] - 1):
        raise InvalidParameterError("cash_dividends must have shape (n_paths, steps)")
    steps = paths.shape[1] - 1
    dt = option.expiry / steps
    k, sign, r, q = option.strike, option.sign, model.rate, model.dividend
    premium = AnalyticEngine().price(option, model)

    delta, gamma = bs_delta_gamma(paths[:, 0], k, option.expiry, hedge_model, sign)
    cash = premium - delta * paths[:, 0]
    gamma_pnl = np.zeros(paths.shape[0])
    for i in range(steps):
        s_now, s_next = paths[:, i], paths[:, i + 1]
        ret = s_next / s_now - 1.0
        gamma_pnl += math.exp(-r * i * dt) * 0.5 * gamma * s_now**2 * (hv**2 * dt - ret**2)
        income = (
            delta * s_now * (math.exp(q * dt) - 1.0)
            if cash_dividends is None
            else delta * cash_dividends[:, i]
        )
        cash = cash * math.exp(r * dt) + income
        if i + 1 < steps:
            new_delta, gamma = bs_delta_gamma(s_next, k, option.expiry - (i + 1) * dt,
                                              hedge_model, sign)  # fmt: skip
            cash -= (new_delta - delta) * s_next
            delta = new_delta
    final = cash + delta * paths[:, -1] - option.payoff(paths[:, -1])
    locked_in = premium - AnalyticEngine().price(option, hedge_model)
    return HedgeResult(
        pnl=final * math.exp(-r * option.expiry),
        gamma_pnl=gamma_pnl + locked_in,
        premium=premium,
    )
