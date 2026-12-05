"""Caps, floors and European swaptions on a single (OIS) curve, Black-76 or Bachelier.

**Caplet on a compounded overnight rate (SONIA, SOFR).** Over a period [s, e] with accrual tau
the rate R is daily compounding of the overnight rate, known only at e. It pays
N tau max(R - K, 0) at e (a floorlet pays N tau max(K - R, 0)). Under the e-forward measure the
expected rate is the simple forward on the curve, F = (D(s) / D(e) - 1) / tau, so

    caplet = N tau D(e) Black(F, K, T_var, sigma)   or   N tau D(e) Bachelier(F, K, T_var, sigma_n)

where Black / Bachelier are the undiscounted call (put for a floorlet) formulas of
``analytic``. The rate keeps fixing during the period, so its uncertainty does not stop at s.
With a constant volatility on the overnight rate, the variance of the period's average rate
is that of a rate fixed at T_var = t_s + (t_e - t_s) / 3 (Lyashenko and Mercurio 2019,
"Looking forward to backward-looking rates"), times in years from the curve date. Periods
that have already started need the partial-period formula and some known fixings; they are
not supported and raise. ``in_arrears=False`` gives the old forward-looking (LIBOR-style)
caplet instead, fixed at the start: T_var = t_s.

A cap is the sum of caplets on the periods of an ``OisSwap`` schedule (same dates, frequency
and day count). Cap - floor at the same strike is exactly a payer swap at fixed rate K with
that schedule on both legs: sum tau D(e) (F - K) = D(start) - D(end) - K A.

**European swaption** into an ``OisSwap`` starting at expiry (no settlement lag): with forward
swap rate S (the swap's par rate) and annuity A,

    payer = N A Black(S, K, T, sigma),  receiver = N A Black_put(S, K, T, sigma)

(or Bachelier). Payer - receiver = N A (S - K), the forward swap's PV.

Volatilities: lognormal (Black) as decimals, normal (Bachelier) in rate units (0.01 = 100 bp).
Time is ACT/365F from the curve date. Black needs positive forwards and strikes.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from scipy.optimize import brentq

from quant_pricing.analytic import bachelier_value, black76_value
from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.rates.bootstrap import year
from quant_pricing.rates.daycount import year_fraction
from quant_pricing.rates.instruments import DiscountFn, OisSwap

VOL_BRACKET = (1e-8, 5.0)  # implied vol search: lognormal up to 500%, normal up to 5 (500 pts)


class VolModel(StrEnum):
    BLACK = "Black-76"
    BACHELIER = "Bachelier"


def _option(
    model: VolModel, sign: int, forward: float, strike: float, t: float, vol: float
) -> float:
    """Undiscounted option value on a rate (discount factor 1)."""
    if vol < 0:
        raise InvalidParameterError("volatility must be non-negative")
    t = max(t, 0.0)
    if model is VolModel.BLACK:
        if forward <= 0:
            raise InvalidParameterError("Black-76 needs a positive forward; use Bachelier")
        return black76_value(sign, forward, strike, t, vol, 1.0)
    return bachelier_value(sign, forward, strike, t, vol, 1.0)


@dataclass(frozen=True)
class Caplet:
    """One period of a cap (``cap=True``) or floor on a compounded overnight rate."""

    start: dt.date
    end: dt.date
    tau: float
    cap: bool = True
    in_arrears: bool = True

    def forward(self, df: DiscountFn) -> float:
        return (df(self.start) / df(self.end) - 1.0) / self.tau

    def variance_time(self, curve_date: dt.date) -> float:
        ts, te = year(curve_date, self.start), year(curve_date, self.end)
        if ts < 0:
            raise InvalidParameterError("caplet period has already started (needs fixings)")
        return ts + (te - ts) / 3.0 if self.in_arrears else ts

    def value(self, df: DiscountFn, curve_date: dt.date, strike: float, vol: float,
              model: VolModel) -> float:  # fmt: skip
        """Value per unit notional."""
        f = self.forward(df)
        opt = _option(model, 1 if self.cap else -1, f, strike, self.variance_time(curve_date), vol)
        return self.tau * df(self.end) * opt


@dataclass(frozen=True)
class CapFloor:
    """A cap or floor on the periods of ``swap``'s schedule (its fixed rate is ignored)."""

    swap: OisSwap
    strike: float
    notional: float
    cap: bool = True
    in_arrears: bool = True

    def __post_init__(self) -> None:
        if not self.notional > 0:
            raise InvalidParameterError("notional must be positive")

    def caplets(self) -> list[Caplet]:
        dc = self.swap.day_count
        return [
            Caplet(a, b, year_fraction(a, b, dc), self.cap, self.in_arrears)
            for a, b in self.swap.schedule.periods
        ]

    def value(self, df: DiscountFn, curve_date: dt.date, vol: float, model: VolModel) -> float:
        return self.notional * sum(
            c.value(df, curve_date, self.strike, vol, model) for c in self.caplets()
        )

    def implied_vol(self, price: float, df: DiscountFn, curve_date: dt.date,
                    model: VolModel) -> float:  # fmt: skip
        """The flat volatility (same for every caplet) that reprices ``price``."""
        return _solve_vol(lambda v: self.value(df, curve_date, v, model), price)


@dataclass(frozen=True)
class Swaption:
    """European option to enter ``swap`` (payer: pay fixed) at its start date."""

    swap: OisSwap
    strike: float
    notional: float
    payer: bool = True

    def __post_init__(self) -> None:
        if not self.notional > 0:
            raise InvalidParameterError("notional must be positive")

    def expiry(self, curve_date: dt.date) -> float:
        return year(curve_date, self.swap.schedule.adjusted[0])

    def value(self, df: DiscountFn, curve_date: dt.date, vol: float, model: VolModel) -> float:
        t = self.expiry(curve_date)
        if t < 0:
            raise InvalidParameterError("the swaption has expired")
        a = self.swap.annuity(df)
        s = self.swap.par_rate(df)
        return self.notional * a * _option(model, 1 if self.payer else -1, s, self.strike, t, vol)

    def implied_vol(self, price: float, df: DiscountFn, curve_date: dt.date,
                    model: VolModel) -> float:  # fmt: skip
        return _solve_vol(lambda v: self.value(df, curve_date, v, model), price)


def _solve_vol(price_of: Callable[[float], float], price: float) -> float:
    lo, hi = VOL_BRACKET
    if not price_of(lo) < price < price_of(hi):
        raise InvalidParameterError("price is outside what any volatility in range can give")
    try:
        return float(brentq(lambda v: price_of(v) - price, lo, hi, xtol=1e-14, rtol=1e-13))
    except (ValueError, RuntimeError) as e:  # pragma: no cover - bracketed above
        raise ConvergenceError("implied volatility did not converge") from e


def atm_normal_from_black(forward: float, t: float, black_vol: float) -> float:
    """Normal vol giving the same at-the-money price as a Black vol (exact, ATM only):
    F (2 N(sigma sqrt(t) / 2) - 1) = sigma_n sqrt(t / (2 pi))."""
    from scipy.special import ndtr

    std = black_vol * math.sqrt(t)
    return forward * (2 * float(ndtr(std / 2)) - 1) / math.sqrt(t / (2 * math.pi))
