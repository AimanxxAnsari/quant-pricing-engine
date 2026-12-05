"""Day-count conventions: the year fraction between two dates.

* ACT/365F: actual days / 365 (GBP OIS and SONIA).
* ACT/360: actual days / 360 (USD money markets and SOFR).
* ACT/ACT ISDA: days in each calendar year / that year's length (365 or 366), summed.
* ACT/ACT ICMA: actual days / (frequency x days in the reference coupon period) (bonds,
  including US Treasuries); a regular coupon is exactly 1 / frequency.
* 30/360 (ISDA bond basis) and 30E/360 (Eurobond basis): months of 30 days.

Formulas follow the 2006 ISDA definitions, section 4.16. Dates are ``datetime.date``.
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from quant_pricing.errors import InvalidParameterError


class DayCount(StrEnum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"


def _days_in_year(year: int) -> int:
    return 366 if dt.date(year, 12, 31).timetuple().tm_yday == 366 else 365


def _act_act_isda(d1: dt.date, d2: dt.date) -> float:
    if d1.year == d2.year:
        return (d2 - d1).days / _days_in_year(d1.year)
    first = (dt.date(d1.year + 1, 1, 1) - d1).days / _days_in_year(d1.year)
    last = (d2 - dt.date(d2.year, 1, 1)).days / _days_in_year(d2.year)
    return first + (d2.year - d1.year - 1) + last


def _thirty_360(d1: dt.date, d2: dt.date, european: bool) -> float:
    day1, day2 = min(d1.day, 30), d2.day
    if european:
        day2 = min(day2, 30)
    elif day2 == 31 and day1 == 30:
        day2 = 30
    return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)) / 360


def year_fraction(
    d1: dt.date,
    d2: dt.date,
    convention: DayCount,
    ref_start: dt.date | None = None,
    ref_end: dt.date | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction from d1 to d2 (negative if d2 < d1).

    ACT/ACT ICMA needs the reference coupon period [ref_start, ref_end] containing [d1, d2] and
    the coupon frequency per year; for a regular coupon it gives exactly 1 / frequency.
    """
    if d2 < d1:
        return -year_fraction(d2, d1, convention, ref_start, ref_end, frequency)
    days = (d2 - d1).days
    match convention:
        case DayCount.ACT_365F:
            return days / 365
        case DayCount.ACT_360:
            return days / 360
        case DayCount.ACT_ACT_ISDA:
            return _act_act_isda(d1, d2)
        case DayCount.ACT_ACT_ICMA:
            if ref_start is None or ref_end is None or not frequency or ref_end <= ref_start:
                raise InvalidParameterError("ACT/ACT ICMA needs a reference period and frequency")
            return days / (frequency * (ref_end - ref_start).days)
        case DayCount.THIRTY_360:
            return _thirty_360(d1, d2, european=False)
        case DayCount.THIRTY_E_360:
            return _thirty_360(d1, d2, european=True)
    raise InvalidParameterError(f"unknown day count {convention!r}")
