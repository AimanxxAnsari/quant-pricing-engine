"""Tenors and coupon schedules.

A tenor is a string such as "1D", "2W", "3M" or "10Y". Adding months keeps the day of month
where it exists and otherwise takes the month's last day (31 Jan + 1M = 28 or 29 Feb); with the
end-of-month rule, a month-end start stays on month-ends.

``schedule`` builds the coupon dates of a swap or bond leg the market's usual way: rolling
backward from the maturity by whole periods, so any odd (short) period is the first one, then
moving each date onto a business day with the chosen rule. The unadjusted dates are kept too:
ACT/ACT ICMA uses them as reference periods.
"""

from __future__ import annotations

import calendar as _cal
import datetime as dt
import re
from dataclasses import dataclass

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import BusinessDay, Calendar

_TENOR = re.compile(r"^(\d+)([DWMY])$")


@dataclass(frozen=True)
class Tenor:
    n: int
    unit: str  # D, W, M or Y

    @classmethod
    def parse(cls, text: str) -> Tenor:
        m = _TENOR.match(text.strip().upper())
        if m is None:
            raise InvalidParameterError(f"not a tenor: {text!r} (use forms like 3M or 10Y)")
        return cls(int(m.group(1)), m.group(2))

    @property
    def months(self) -> int | None:
        """Whole months in the tenor (None for days and weeks)."""
        return {"M": self.n, "Y": 12 * self.n}.get(self.unit)

    def __str__(self) -> str:
        return f"{self.n}{self.unit}"


def is_month_end(d: dt.date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


def add_months(d: dt.date, months: int, end_of_month: bool = False) -> dt.date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    last = _cal.monthrange(year, month)[1]
    day = last if end_of_month and is_month_end(d) else min(d.day, last)
    return dt.date(year, month, day)


def add_tenor(d: dt.date, tenor: Tenor | str, end_of_month: bool = False) -> dt.date:
    t = Tenor.parse(tenor) if isinstance(tenor, str) else tenor
    if t.unit == "D":
        return d + dt.timedelta(days=t.n)
    if t.unit == "W":
        return d + dt.timedelta(weeks=t.n)
    return add_months(d, t.months or 0, end_of_month)


@dataclass(frozen=True)
class Schedule:
    """Coupon dates, first = start. ``unadjusted`` and ``adjusted`` have the same length."""

    unadjusted: tuple[dt.date, ...]
    adjusted: tuple[dt.date, ...]
    frequency_months: int

    @property
    def periods(self) -> list[tuple[dt.date, dt.date]]:
        return list(zip(self.adjusted[:-1], self.adjusted[1:], strict=True))


def schedule(
    start: dt.date,
    end: dt.date,
    frequency: Tenor | str,
    cal: Calendar,
    rule: BusinessDay = BusinessDay.MODIFIED_FOLLOWING,
    end_of_month: bool = False,
) -> Schedule:
    """Dates from ``start`` to ``end`` every ``frequency`` (whole months or years), generated
    backward from ``end``; a short first period if the span is not a whole number of periods.
    The start and end dates are adjusted with the same rule."""
    f = Tenor.parse(frequency) if isinstance(frequency, str) else frequency
    months = f.months
    if not months or months <= 0:
        raise InvalidParameterError("coupon frequency must be whole months or years")
    if end <= start:
        raise InvalidParameterError("schedule end must be after its start")
    eom = end_of_month and is_month_end(end)
    dates = [end]
    k = 1
    while True:
        d = add_months(end, -months * k, eom)
        if d <= start:
            break
        dates.append(d)
        k += 1
    dates.append(start)
    unadjusted = tuple(reversed(dates))
    adjusted = tuple(cal.adjust(d, rule) for d in unadjusted)
    if any(b <= a for a, b in zip(adjusted, adjusted[1:], strict=False)):
        raise InvalidParameterError("schedule has a period of zero length after adjustment")
    return Schedule(unadjusted, adjusted, months)
