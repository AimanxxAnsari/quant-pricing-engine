"""Curve instruments: deposits, overnight index swaps (OIS) and par bonds.

Each instrument knows its last payment date (its pillar) and its value given discount factors,
written so that a correct curve gives zero (``residual``).

* ``Deposit``: borrow 1 at ``start``, repay 1 + r tau at ``end``:
  residual = D(start) - (1 + r tau) D(end).
* ``OisSwap``: fixed rate against daily compounded overnight (SONIA or SOFR). Compounding the
  overnight rate from start to end and discounting on the same curve telescopes, so the floating
  leg is worth D(start) - D(end) (single-curve OIS, payment lag 0). Fixed leg: rate x accrual x
  D(payment) per period, annual by default. residual = fixed leg - floating leg.
* ``ParBond``: a bond with coupon equal to its par yield (US Treasury par yield curve: semi-annual
  coupons, ACT/ACT ICMA, so a regular coupon is c / 2) priced at par:
  residual = sum c / f D(t_i) + D(T) - 1. Maturities of six months or less are treated as one
  payment, (1 + c tau) D(T) = 1 with tau = ACT/365F, a simplification stated in the design doc.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.daycount import DayCount, year_fraction
from quant_pricing.rates.schedule import Schedule, Tenor, add_tenor, schedule

DiscountFn = Callable[[dt.date], float]


@dataclass(frozen=True)
class Deposit:
    start: dt.date
    end: dt.date
    rate: float
    day_count: DayCount = DayCount.ACT_365F

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise InvalidParameterError("deposit end must be after its start")

    @property
    def pillar(self) -> dt.date:
        return self.end

    def residual(self, df: DiscountFn) -> float:
        tau = year_fraction(self.start, self.end, self.day_count)
        return df(self.start) - (1 + self.rate * tau) * df(self.end)


@dataclass(frozen=True)
class OisSwap:
    start: dt.date
    tenor: str
    rate: float
    cal: Calendar
    day_count: DayCount = DayCount.ACT_365F
    frequency: str = "1Y"
    rule: BusinessDay = BusinessDay.MODIFIED_FOLLOWING
    end_of_month: bool = False  # QuantLib turns this on by default for some tenors: say which

    @property
    def schedule(self) -> Schedule:
        end = add_tenor(self.start, self.tenor, self.end_of_month)
        t = Tenor.parse(self.tenor)
        months = t.months
        if months is not None and months < (Tenor.parse(self.frequency).months or 12):
            # shorter than one fixed period: a single period
            return schedule(self.start, end, f"{months}M", self.cal, self.rule, self.end_of_month)
        if months is None:  # days or weeks: one period
            adjusted = (self.cal.adjust(self.start, self.rule), self.cal.adjust(end, self.rule))
            return Schedule((self.start, end), adjusted, 0)
        return schedule(self.start, end, self.frequency, self.cal, self.rule, self.end_of_month)

    @property
    def pillar(self) -> dt.date:
        return self.schedule.adjusted[-1]

    def annuity(self, df: DiscountFn) -> float:
        """Sum of accrual x discount factor over the fixed periods (PV of 1 a year)."""
        return sum(year_fraction(a, b, self.day_count) * df(b) for a, b in self.schedule.periods)

    def floating_leg(self, df: DiscountFn) -> float:
        s = self.schedule.adjusted
        return df(s[0]) - df(s[-1])

    def residual(self, df: DiscountFn) -> float:
        return self.rate * self.annuity(df) - self.floating_leg(df)

    def par_rate(self, df: DiscountFn) -> float:
        return self.floating_leg(df) / self.annuity(df)


@dataclass(frozen=True)
class ParBond:
    settle: dt.date
    tenor: str
    coupon: float
    cal: Calendar
    frequency: str = "6M"
    rule: BusinessDay = BusinessDay.FOLLOWING

    @property
    def maturity(self) -> dt.date:
        return add_tenor(self.settle, self.tenor)

    @property
    def pillar(self) -> dt.date:
        return self.cal.adjust(self.maturity, self.rule)

    def residual(self, df: DiscountFn) -> float:
        months = Tenor.parse(self.tenor).months or 0
        f_months = Tenor.parse(self.frequency).months or 6
        if months <= f_months:
            tau = year_fraction(self.settle, self.maturity, DayCount.ACT_365F)
            return (1 + self.coupon * tau) * df(self.pillar) - 1
        s = schedule(self.settle, self.maturity, self.frequency, self.cal, self.rule)
        per_year = 12 / f_months
        coupons = 0.0
        for i in range(1, len(s.adjusted)):
            ua, ub = s.unadjusted[i - 1], s.unadjusted[i]
            # ACT/ACT ICMA on the unadjusted reference period: a regular coupon is c / f
            accrual = year_fraction(ua, ub, DayCount.ACT_ACT_ICMA, ua, ub, int(per_year))
            coupons += self.coupon * accrual * df(s.adjusted[i])
        return coupons + df(s.adjusted[-1]) - 1
