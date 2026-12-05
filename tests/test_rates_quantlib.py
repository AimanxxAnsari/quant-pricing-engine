"""Independent cross-checks against QuantLib (a test-only dependency): day counts on random dates
and the UK and US calendars on every day from 1990 to 2040."""

from __future__ import annotations

import datetime as dt
import random

import QuantLib as ql

from quant_pricing.rates.calendars import Calendar
from quant_pricing.rates.daycount import DayCount, year_fraction


def _q(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def test_day_counts_match_quantlib_on_random_dates() -> None:
    pairs = {
        DayCount.ACT_365F: ql.Actual365Fixed(),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),  # ISDA 4.16(f)
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),  # ISDA 4.16(g)
    }
    rng = random.Random(7)
    for _ in range(3000):
        a = dt.date(1995, 1, 1) + dt.timedelta(days=rng.randrange(15000))
        b = a + dt.timedelta(days=rng.randrange(4000))
        for ours, theirs in pairs.items():
            assert abs(year_fraction(a, b, ours) - theirs.yearFraction(_q(a), _q(b))) < 1e-14


def test_calendars_match_quantlib_every_day_1990_to_2040() -> None:
    pairs = {
        "UK": ql.UnitedKingdom(ql.UnitedKingdom.Settlement),
        "US": ql.UnitedStates(ql.UnitedStates.FederalReserve),
    }
    for name, theirs in pairs.items():
        ours, d = Calendar(name), dt.date(1990, 1, 1)
        while d < dt.date(2040, 1, 1):
            assert ours.is_business_day(d) == theirs.isBusinessDay(_q(d)), (name, d)
            d += dt.timedelta(days=1)
