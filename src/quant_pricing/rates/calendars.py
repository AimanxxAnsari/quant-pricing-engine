"""Holiday calendars and business-day adjustment.

Calendars are rule based (so they work for any year), plus the one-off holidays listed below.

**UK (England and Wales; London, used for SONIA and gilts).** New Year's Day, Good Friday,
Easter Monday, early May (first Monday), spring (last Monday of May), summer (last Monday of
August), Christmas and Boxing Day. A holiday on a weekend moves to the next weekday not already
a holiday. Exceptions: early May moved to 8 May in 1995 and 2020; spring moved to 4 June in 2002
and 2012 and to 2 June in 2022; one-offs on 31 Dec 1999, 3 Jun 2002, 29 Apr 2011, 5 Jun 2012,
3 Jun 2022, 19 Sep 2022 and 8 May 2023.

**US (Federal Reserve; used for SOFR and Treasury settlement).** New Year's Day, Martin Luther
King Jr. Day (third Monday of January, a federal holiday from 1986), Washington's Birthday
(third Monday of February), Memorial Day (last Monday of May), Juneteenth (19 June, from 2022),
Independence Day, Labor Day (first Monday of September), Columbus Day (second Monday of
October), Veterans Day (11 November), Thanksgiving (fourth Thursday of November) and Christmas.
A holiday on a Sunday is observed on Monday; on a Saturday the Fed does not move it.

Business-day conventions (ISDA 2006, section 4.12): following, modified following (following
unless that crosses into the next month, then preceding), preceding, modified preceding.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

from quant_pricing.errors import InvalidParameterError

MON, THU, SAT, SUN = 0, 3, 5, 6


class BusinessDay(StrEnum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified preceding"


def easter_sunday(year: int) -> dt.date:
    """Gregorian Easter Sunday (the anonymous algorithm, as in Meeus)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return dt.date(year, month, day + 1)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th given weekday of a month (n = -1 for the last)."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = dt.date(year + month // 12, month % 12 + 1, 1) - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _next_free_weekday(day: dt.date, taken: set[dt.date]) -> dt.date:
    while day.weekday() >= SAT or day in taken:
        day += dt.timedelta(days=1)
    return day


@lru_cache(maxsize=512)
def uk_holidays(year: int) -> frozenset[dt.date]:
    easter = easter_sunday(year)
    out = {easter - dt.timedelta(days=2), easter + dt.timedelta(days=1)}
    early_may = {1995: dt.date(1995, 5, 8), 2020: dt.date(2020, 5, 8)}
    spring = {2002: dt.date(2002, 6, 4), 2012: dt.date(2012, 6, 4), 2022: dt.date(2022, 6, 2)}
    out.add(early_may.get(year, nth_weekday(year, 5, MON, 1)))
    out.add(spring.get(year, nth_weekday(year, 5, MON, -1)))
    out.add(nth_weekday(year, 8, MON, -1))
    out.add(_next_free_weekday(dt.date(year, 1, 1), out))
    christmas = _next_free_weekday(dt.date(year, 12, 25), out)
    out.add(christmas)
    out.add(_next_free_weekday(dt.date(year, 12, 26), out))
    specials = {
        dt.date(1999, 12, 31), dt.date(2002, 6, 3), dt.date(2011, 4, 29), dt.date(2012, 6, 5),
        dt.date(2022, 6, 3), dt.date(2022, 9, 19), dt.date(2023, 5, 8),
    }  # fmt: skip
    out |= {d for d in specials if d.year == year}
    return frozenset(out)


@lru_cache(maxsize=512)
def us_holidays(year: int) -> frozenset[dt.date]:
    fixed = [dt.date(year, 1, 1), dt.date(year, 7, 4), dt.date(year, 11, 11), dt.date(year, 12, 25)]
    if year >= 2022:
        fixed.append(dt.date(year, 6, 19))
    out = {d + dt.timedelta(days=1) if d.weekday() == SUN else d for d in fixed}
    out |= {
        nth_weekday(year, 2, MON, 3), nth_weekday(year, 5, MON, -1), nth_weekday(year, 9, MON, 1),
        nth_weekday(year, 10, MON, 2), nth_weekday(year, 11, THU, 4),
    }  # fmt: skip
    if year >= 1986:
        out.add(nth_weekday(year, 1, MON, 3))
    return frozenset(d for d in out if d.weekday() < SAT)  # a Saturday holiday is not moved


@dataclass(frozen=True)
class Calendar:
    name: str

    def __post_init__(self) -> None:
        if self.name not in ("UK", "US"):
            raise InvalidParameterError("calendar must be 'UK' or 'US'")

    def holidays(self, year: int) -> frozenset[dt.date]:
        return uk_holidays(year) if self.name == "UK" else us_holidays(year)

    def is_business_day(self, d: dt.date) -> bool:
        return d.weekday() < SAT and d not in self.holidays(d.year)

    def adjust(self, d: dt.date, rule: BusinessDay) -> dt.date:
        if rule is BusinessDay.UNADJUSTED or self.is_business_day(d):
            return d
        step = 1 if rule in (BusinessDay.FOLLOWING, BusinessDay.MODIFIED_FOLLOWING) else -1
        out = d
        while not self.is_business_day(out):
            out += dt.timedelta(days=step)
        if rule in (BusinessDay.MODIFIED_FOLLOWING, BusinessDay.MODIFIED_PRECEDING) and (
            out.month != d.month
        ):
            out = self.adjust(d, BusinessDay.PRECEDING if step == 1 else BusinessDay.FOLLOWING)
        return out

    def add_business_days(self, d: dt.date, n: int) -> dt.date:
        """Move n business days (n may be negative); n = 0 rolls to a business day forward."""
        out = d
        if n == 0:
            return self.adjust(out, BusinessDay.FOLLOWING)
        step = 1 if n > 0 else -1
        for _ in range(abs(n)):
            out += dt.timedelta(days=step)
            while not self.is_business_day(out):
                out += dt.timedelta(days=step)
        return out
