"""Swap positions and curve risk by bumping market quotes.

**Swap position.** An ``OisSwap`` (its ``rate`` is the fixed rate; its start may be in the
future) held with a notional, paying or receiving fixed. Single curve, so the floating leg is
worth D(start) - D(end):

    PV(payer) = N (D(s) - D(e) - K A),   A = sum of accrual x D(payment)   (annuity)

and the par rate is (D(s) - D(e)) / A. PV is in currency units per the notional.

**Risk.** A ``CurveBuilder`` holds the market quotes and the curve method. Risk is the change
in PV when quotes move and the curve is rebuilt, the way a desk measures it (not a bump of the
zero curve, which would leave the quotes unpriced):

* ``key_rate_deltas``: move one quote at a time by ``bump`` (1 bp) up and down and rebuild;
  delta_i = (PV(+bump) - PV(-bump)) / 2, the PV change for a 1 bp rise in quote i (central
  difference, error of order bump^2);
* ``parallel_dv01``: all quotes up and down together, same convention.

Signs: a payer swap gains when rates rise, so its deltas are positive; a bond or a receiver
swap has negative ones. Where the price is smooth in the quotes, the key-rate deltas add up to
the parallel DV01 (to order bump^2). Monotone convex is only piecewise smooth: each interval
uses one of Hagan and West's four formulas, chosen by the signs and ratio of its g0 and g1, and
a 1 bp move can switch an interval to another formula. The price then has a kink, the up and
down deltas differ, and the key-rate deltas need not add up to the DV01 (seen: 9% on a 13-year
SONIA swap; ``risk_reports`` returns the one-sided deltas so this can be checked).
Each rebuild starts from the unbumped curve (``bootstrap(..., guess=...)``).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.rates.bootstrap import bootstrap, discount_fn
from quant_pricing.rates.curve import DiscountCurve, Extrapolation, Interpolation, SmithWilson
from quant_pricing.rates.instruments import Deposit, DiscountFn, OisSwap, ParBond

BUMP = 1e-4  # 1 basis point
Pricer = Callable[[DiscountFn], float]
Quote = Deposit | OisSwap | ParBond


@dataclass(frozen=True)
class SwapPosition:
    swap: OisSwap
    notional: float
    payer: bool = True  # pay fixed, receive floating

    def __post_init__(self) -> None:
        if not self.notional > 0:
            raise InvalidParameterError("notional must be positive")

    def pv(self, df: DiscountFn) -> float:
        value = self.swap.floating_leg(df) - self.swap.rate * self.swap.annuity(df)
        return self.notional * (value if self.payer else -value)

    def par_rate(self, df: DiscountFn) -> float:
        return self.swap.par_rate(df)

    def pv01(self, df: DiscountFn) -> float:
        """PV change for a 1 bp rise in the fixed-rate gap, curve held: N x A x 1 bp."""
        return self.notional * self.swap.annuity(df) * BUMP * (1 if self.payer else -1)


def quote_value(q: Quote) -> float:
    return q.coupon if isinstance(q, ParBond) else q.rate


def bumped(q: Quote, h: float) -> Quote:
    """The same instrument quoted ``h`` higher (rate or coupon)."""
    if isinstance(q, ParBond):
        return replace(q, coupon=q.coupon + h)
    return replace(q, rate=q.rate + h)


@dataclass(frozen=True)
class CurveBuilder:
    """Market quotes and the curve method: everything needed to rebuild the curve."""

    curve_date: dt.date
    quotes: tuple[Quote, ...]
    interpolation: Interpolation = Interpolation.LOG_LINEAR_DF
    extrapolation: Extrapolation = Extrapolation.FLAT_FORWARD
    smith_wilson: SmithWilson = field(default_factory=SmithWilson)

    def build(
        self, quotes: Sequence[Quote] | None = None, guess: DiscountCurve | None = None
    ) -> DiscountCurve:
        return bootstrap(
            self.curve_date, list(quotes or self.quotes), self.interpolation,
            self.extrapolation, self.smith_wilson, guess,
        )  # fmt: skip

    def df(self, curve: DiscountCurve) -> DiscountFn:
        return discount_fn(curve, self.curve_date)

    def with_method(self, interpolation: Interpolation) -> CurveBuilder:
        return replace(self, interpolation=interpolation)


def _central(builder: CurveBuilder, price: Pricer, shift: Callable[[float], list[Quote]],
             base: DiscountCurve, bump: float) -> float:  # fmt: skip
    up = price(builder.df(builder.build(shift(bump), base)))
    down = price(builder.df(builder.build(shift(-bump), base)))
    return (up - down) / 2


def key_rate_deltas(builder: CurveBuilder, price: Pricer, bump: float = BUMP) -> FloatArray:
    """PV change for a 1 bp rise in each quote, in the order of ``builder.quotes``."""
    base = builder.build()
    quotes = list(builder.quotes)
    out = []
    for i in range(len(quotes)):

        def shift(h: float, i: int = i) -> list[Quote]:
            return [bumped(q, h) if j == i else q for j, q in enumerate(quotes)]

        out.append(_central(builder, price, shift, base, bump))
    return np.array(out)


def parallel_dv01(builder: CurveBuilder, price: Pricer, bump: float = BUMP) -> float:
    """PV change for a 1 bp rise in every quote at once."""
    base = builder.build()
    return _central(builder, price, lambda h: [bumped(q, h) for q in builder.quotes], base, bump)


def risk_reports(builder: CurveBuilder, pricers: dict[str, Pricer]) -> dict[str, dict[str, Any]]:
    """PV, parallel DV01 and key-rate deltas of several positions on one curve method. The
    bumped curves are built once and shared by every position."""
    base = builder.build()
    quotes = list(builder.quotes)

    def prices(qs: list[Quote]) -> dict[str, float]:
        df = builder.df(builder.build(qs, base))
        return {k: p(df) for k, p in pricers.items()}

    pv = prices(quotes)

    def sides(shift: Callable[[float], list[Quote]]) -> tuple[dict[str, float], dict[str, float]]:
        up, down = prices(shift(BUMP)), prices(shift(-BUMP))
        return {k: up[k] - pv[k] for k in pricers}, {k: pv[k] - down[k] for k in pricers}

    par_up, par_down = sides(lambda h: [bumped(q, h) for q in quotes])

    def one(i: int) -> Callable[[float], list[Quote]]:
        return lambda h: [bumped(q, h) if j == i else q for j, q in enumerate(quotes)]

    keys = [sides(one(i)) for i in range(len(quotes))]
    return {
        k: {
            "pv": pv[k],
            "dv01": (par_up[k] + par_down[k]) / 2,
            "key_rate": [(u[k] + d[k]) / 2 for u, d in keys],
            # one-sided deltas: far apart where the price has a kink near today's quotes
            "key_rate_up": [u[k] for u, _ in keys],
            "key_rate_down": [d[k] for _, d in keys],
        }
        for k in pricers
    }


def risk_report(builder: CurveBuilder, price: Pricer) -> dict[str, Any]:
    """PV, parallel DV01 and key-rate deltas of one position on one curve method."""
    return risk_reports(builder, {"position": price})["position"]
