"""Closed-form prices and Greeks: Black-Scholes, Black-76 and Bachelier (European only).

All three are one formula on the forward F for the option's expiry, with s = +1 for a call and
-1 for a put and D = exp(-r T) the discount factor:

* lognormal (Black-76; Black-Scholes is Black-76 with F = S exp((r - q) T)):
      d1 = (ln(F / K) + sigma^2 T / 2) / (sigma sqrt T),  d2 = d1 - sigma sqrt T
      V  = D [ s F N(s d1) - s K N(s d2) ]
* normal (Bachelier):
      d = (F - K) / (sigma_n sqrt T)
      V = D [ s (F - K) N(s d) + sigma_n sqrt T n(d) ]

When sigma sqrt T = 0 (expiry now, or no volatility) the forward is certain and the price is
D max(s (F - K), 0). N is the standard normal CDF, n its density. Units: docs/design/conventions.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.special import ndtr

from quant_pricing.core import Bachelier, Black76, BlackScholes, Exercise, Model, VanillaOption
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError

SQRT_2PI = math.sqrt(2.0 * math.pi)


def _cdf(x: float) -> float:
    return float(ndtr(x))


def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def black76_value(sign: int, forward: float, strike: float, expiry: float, vol: float,
                  discount: float) -> float:  # fmt: skip
    """Discounted lognormal option value on a forward (the Black-76 formula)."""
    if strike <= 0:
        raise InvalidParameterError(f"lognormal models need a positive strike, got {strike}")
    std = vol * math.sqrt(expiry)
    if std == 0.0:
        return discount * max(sign * (forward - strike), 0.0)
    d1 = math.log(forward / strike) / std + 0.5 * std
    d2 = d1 - std
    return discount * sign * (forward * _cdf(sign * d1) - strike * _cdf(sign * d2))


def bachelier_value(sign: int, forward: float, strike: float, expiry: float, normal_vol: float,
                    discount: float) -> float:  # fmt: skip
    """Discounted normal-model option value on a forward (the Bachelier formula)."""
    std = normal_vol * math.sqrt(expiry)
    if std == 0.0:
        return discount * max(sign * (forward - strike), 0.0)
    d = (forward - strike) / std
    return discount * (sign * (forward - strike) * _cdf(sign * d) + std * _pdf(d))


@dataclass(frozen=True)
class Greeks:
    """First and second derivatives of the price (units in docs/design/conventions.md).

    delta and gamma are with respect to the spot for Black-Scholes and the forward for Black-76
    and Bachelier. theta is the change per year as calendar time passes (usually negative).
    rho is with respect to the discount rate; for Black-Scholes the forward moves with it, for
    Black-76 and Bachelier the forward is held fixed.
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _check_european(option: VanillaOption) -> None:
    if option.exercise is not Exercise.EUROPEAN:
        raise UnsupportedProductError(
            "closed forms price European options only; use a tree, PDE or Longstaff-Schwartz"
        )


@dataclass(frozen=True)
class AnalyticEngine:
    """Closed-form pricing for European options under all three models."""

    def price(self, option: VanillaOption, model: Model) -> float:
        _check_european(option)
        s, k, t = option.sign, option.strike, option.expiry
        match model:
            case BlackScholes():
                return black76_value(s, model.forward(t), k, t, model.vol, model.discount(t))
            case Black76():
                return black76_value(s, model.forward, k, t, model.vol, model.discount(t))
            case Bachelier():
                return bachelier_value(s, model.forward, k, t, model.normal_vol, model.discount(t))
        raise UnsupportedProductError(f"no closed form for {type(model).__name__}")

    def greeks(self, option: VanillaOption, model: Model) -> Greeks:
        """Analytic Greeks. Needs expiry > 0 and volatility > 0, where they are defined."""
        _check_european(option)
        vol = model.normal_vol if isinstance(model, Bachelier) else model.vol
        if option.expiry <= 0 or vol <= 0:
            raise InvalidParameterError("Greeks need expiry > 0 and volatility > 0")
        match model:
            case BlackScholes():
                return _black_scholes_greeks(option, model)
            case Black76():
                return _black76_greeks(option, model)
            case Bachelier():
                return _bachelier_greeks(option, model)
        raise UnsupportedProductError(f"no closed-form Greeks for {type(model).__name__}")


def _black_scholes_greeks(option: VanillaOption, m: BlackScholes) -> Greeks:
    s, k, t = option.sign, option.strike, option.expiry
    if k <= 0:
        raise InvalidParameterError(f"lognormal models need a positive strike, got {k}")
    sq = math.sqrt(t)
    d1 = (math.log(m.spot / k) + (m.rate - m.dividend + 0.5 * m.vol**2) * t) / (m.vol * sq)
    d2 = d1 - m.vol * sq
    dq, dr = math.exp(-m.dividend * t), math.exp(-m.rate * t)
    price = s * (m.spot * dq * _cdf(s * d1) - k * dr * _cdf(s * d2))
    return Greeks(
        price=price,
        delta=s * dq * _cdf(s * d1),
        gamma=dq * _pdf(d1) / (m.spot * m.vol * sq),
        vega=m.spot * dq * _pdf(d1) * sq,
        theta=(
            -m.spot * dq * _pdf(d1) * m.vol / (2 * sq)
            - s * m.rate * k * dr * _cdf(s * d2)
            + s * m.dividend * m.spot * dq * _cdf(s * d1)
        ),
        rho=s * k * t * dr * _cdf(s * d2),
    )


def _black76_greeks(option: VanillaOption, m: Black76) -> Greeks:
    s, k, t, f = option.sign, option.strike, option.expiry, m.forward
    if k <= 0:
        raise InvalidParameterError(f"lognormal models need a positive strike, got {k}")
    sq = math.sqrt(t)
    d1 = math.log(f / k) / (m.vol * sq) + 0.5 * m.vol * sq
    d2 = d1 - m.vol * sq
    dr = m.discount(t)
    price = dr * s * (f * _cdf(s * d1) - k * _cdf(s * d2))
    return Greeks(
        price=price,
        delta=dr * s * _cdf(s * d1),
        gamma=dr * _pdf(d1) / (f * m.vol * sq),
        vega=dr * f * _pdf(d1) * sq,
        theta=-dr * f * _pdf(d1) * m.vol / (2 * sq) + m.rate * price,
        rho=-t * price,
    )


def _bachelier_greeks(option: VanillaOption, m: Bachelier) -> Greeks:
    s, k, t, f = option.sign, option.strike, option.expiry, m.forward
    sq = math.sqrt(t)
    std = m.normal_vol * sq
    d = (f - k) / std
    dr = m.discount(t)
    price = dr * (s * (f - k) * _cdf(s * d) + std * _pdf(d))
    return Greeks(
        price=price,
        delta=dr * s * _cdf(s * d),
        gamma=dr * _pdf(d) / std,
        vega=dr * sq * _pdf(d),
        theta=-dr * m.normal_vol * _pdf(d) / (2 * sq) + m.rate * price,
        rho=-t * price,
    )
