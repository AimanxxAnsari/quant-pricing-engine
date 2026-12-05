"""Asian (average-price) options under Black-Scholes.

The payoff at expiry T is max(phi (A - K), 0), where A averages the spot at fixing times
0 < t_1 < ... < t_n <= T (phi = +1 call, -1 put).

**Geometric average, exact** (Kemna and Vorst 1990, discrete form). ln G = (1/n) sum ln S(t_i)
is Gaussian with

    mean  m = ln S + (r - q - sigma^2/2) tbar,          tbar = (1/n) sum t_i
    var   v = sigma^2 / n^2 sum_i sum_j min(t_i, t_j),

so the price is Black's formula on the "forward" exp(m + v/2) with total variance v, discounted
from T. Continuous averaging over [0, T] is the limit: tbar = T/2, v = sigma^2 T / 3.

**Arithmetic average.** No closed form.

* Monte Carlo with the geometric option as a control variate (same paths): the two payoffs are
  almost perfectly correlated, so estimating arithmetic minus geometric and adding back the
  exact geometric price removes most of the variance. The coefficient is estimated from the
  paths (the regression slope); with it the estimate has a bias of order 1/paths, negligible
  here.
* Levy (1992) / Turnbull and Wakeman (1991): treat A as lognormal with its exact first two
  moments, M1 = (1/n) sum F(t_i), M2 = (1/n^2) sum_i sum_j F(t_i) F(t_j) exp(sigma^2 min(t_i,t_j)),
  and price with Black on forward M1 and total variance ln(M2 / M1^2). Fast and usually close;
  how close is measured against the Monte Carlo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from quant_pricing.analytic import black76_value
from quant_pricing.core import BlackScholes, OptionKind
from quant_pricing.errors import InvalidParameterError
from quant_pricing.montecarlo import Estimate
from quant_pricing.paths import FloatArray

BATCH = 20_000


class Average(StrEnum):
    ARITHMETIC = "arithmetic"
    GEOMETRIC = "geometric"


@dataclass(frozen=True)
class AsianOption:
    kind: OptionKind
    strike: float
    expiry: float
    fixings: tuple[float, ...]  # years, increasing, in (0, expiry]

    def __post_init__(self) -> None:
        t = np.asarray(self.fixings, dtype=float)
        if not self.strike > 0 or not self.expiry > 0:
            raise InvalidParameterError("Asian options need a positive strike and expiry")
        if t.size == 0 or t[0] <= 0 or t[-1] > self.expiry + 1e-12 or np.any(np.diff(t) <= 0):
            raise InvalidParameterError("fixings must increase within (0, expiry]")

    @classmethod
    def equally_spaced(cls, kind: OptionKind, strike: float, expiry: float, n: int) -> AsianOption:
        if n < 1:
            raise InvalidParameterError("need at least one fixing")
        return cls(kind, strike, expiry, tuple(expiry * (i + 1) / n for i in range(n)))

    @property
    def phi(self) -> int:
        return 1 if self.kind is OptionKind.CALL else -1


def _black(option: AsianOption, model: BlackScholes, forward: float, total_var: float) -> float:
    t = option.expiry
    vol = math.sqrt(max(total_var, 0.0) / t)
    return black76_value(option.phi, forward, option.strike, t, vol, model.discount(t))


def geometric_moments(option: AsianOption, model: BlackScholes) -> tuple[float, float]:
    """Mean and variance of ln G."""
    t = np.asarray(option.fixings)
    mu = model.rate - model.dividend - 0.5 * model.vol**2
    mean = math.log(model.spot) + mu * float(t.mean())
    var = model.vol**2 * float(np.minimum.outer(t, t).sum()) / t.size**2
    return mean, var


def geometric_price(option: AsianOption, model: BlackScholes) -> float:
    m, v = geometric_moments(option, model)
    return _black(option, model, math.exp(m + 0.5 * v), v)


def geometric_continuous_price(option: AsianOption, model: BlackScholes) -> float:
    """Continuous geometric average over [0, expiry] (the fixings are ignored)."""
    t = option.expiry
    mu = model.rate - model.dividend - 0.5 * model.vol**2
    m, v = math.log(model.spot) + mu * t / 2, model.vol**2 * t / 3
    return _black(option, model, math.exp(m + 0.5 * v), v)


def levy_price(option: AsianOption, model: BlackScholes) -> float:
    """Arithmetic Asian by matching a lognormal to the average's first two moments."""
    t = np.asarray(option.fixings)
    f = model.spot * np.exp((model.rate - model.dividend) * t)
    m1 = float(f.mean())
    m2 = float((np.outer(f, f) * np.exp(model.vol**2 * np.minimum.outer(t, t))).sum()) / t.size**2
    return _black(option, model, m1, math.log(m2 / (m1 * m1)))


@dataclass(frozen=True)
class AsianMC:
    plain: Estimate  # arithmetic Monte Carlo, no control variate
    controlled: Estimate  # with the geometric control variate
    beta: float  # control-variate coefficient used
    variance_ratio: float  # plain variance / controlled variance


def monte_carlo(option: AsianOption, model: BlackScholes, paths: int, seed: int,
                batch: int = BATCH) -> AsianMC:  # fmt: skip
    """Arithmetic Asian by exact simulation at the fixing dates, with and without the geometric
    control variate. Batched from one seeded generator."""
    if paths < 3:
        raise InvalidParameterError("need at least three paths")
    t = np.r_[0.0, np.asarray(option.fixings)]
    dt = np.diff(t)
    drift = (model.rate - model.dividend - 0.5 * model.vol**2) * dt
    sd = model.vol * np.sqrt(dt)
    rng = np.random.default_rng(seed)
    disc = model.discount(option.expiry)
    arith, geo = [], []
    done = 0
    while done < paths:
        n = min(batch, paths - done)
        logs = math.log(model.spot) + np.cumsum(drift + sd * rng.standard_normal((n, dt.size)),
                                                axis=1)  # fmt: skip
        arith.append(disc * np.maximum(option.phi * (np.exp(logs).mean(axis=1) - option.strike), 0))
        geo.append(disc * np.maximum(option.phi * (np.exp(logs.mean(axis=1)) - option.strike), 0))
        done += n
    a, g = np.concatenate(arith), np.concatenate(geo)
    return _control(a, g, geometric_price(option, model))


def _control(a: FloatArray, g: FloatArray, g_exact: float) -> AsianMC:
    n = a.size
    cov = np.cov(a, g, ddof=1)
    beta = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 0 else 0.0
    y = a - beta * (g - g_exact)
    var_a, var_y = float(cov[0, 0]), float(y.var(ddof=1))
    return AsianMC(
        Estimate(float(a.mean()), math.sqrt(var_a / n)),
        Estimate(float(y.mean()), math.sqrt(var_y / n)),
        beta,
        var_a / var_y if var_y > 0 else math.inf,
    )
