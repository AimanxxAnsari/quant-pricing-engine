"""Day counts, holiday calendars, business-day rules, tenors and schedules."""

from __future__ import annotations

import datetime as dt

import pytest

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import BusinessDay, Calendar, easter_sunday, us_holidays
from quant_pricing.rates.daycount import DayCount, year_fraction
from quant_pricing.rates.schedule import Tenor, add_months, add_tenor, schedule

D = dt.date
UK, US = Calendar("UK"), Calendar("US")


def test_act_act_isda_and_icma_on_the_isda_example() -> None:
    # ISDA "Actual/Actual" memo: 1 Nov 2003 to 1 May 2004, a regular semi-annual coupon
    a, b = D(2003, 11, 1), D(2004, 5, 1)
    assert year_fraction(a, b, DayCount.ACT_ACT_ISDA) == pytest.approx(61 / 365 + 121 / 366)
    assert year_fraction(a, b, DayCount.ACT_ACT_ICMA, a, b, 2) == 0.5
    assert year_fraction(b, a, DayCount.ACT_365F) == -182 / 365
    assert year_fraction(a, b, DayCount.ACT_360) == 182 / 360
    with pytest.raises(InvalidParameterError):
        year_fraction(a, b, DayCount.ACT_ACT_ICMA)


def test_thirty_360_month_end_rules() -> None:
    # ISDA 30/360: day 31 becomes 30 at the end only if the start is the 30th or 31st
    assert year_fraction(D(2026, 1, 30), D(2026, 3, 31), DayCount.THIRTY_360) == 60 / 360
    assert year_fraction(D(2026, 1, 15), D(2026, 3, 31), DayCount.THIRTY_360) == 76 / 360
    assert year_fraction(D(2026, 1, 15), D(2026, 3, 31), DayCount.THIRTY_E_360) == 75 / 360
    assert year_fraction(D(2025, 1, 1), D(2026, 1, 1), DayCount.THIRTY_360) == 1.0


def test_easter_and_uk_holidays_match_published_dates() -> None:
    assert [easter_sunday(y) for y in (2000, 2024, 2026)] == [D(2000, 4, 23), D(2024, 3, 31),
                                                              D(2026, 4, 5)]  # fmt: skip
    # gov.uk, England and Wales (our rules matched its full 2019 to 2028 list when checked)
    published = {
        2020: [D(2020, 1, 1), D(2020, 4, 10), D(2020, 4, 13), D(2020, 5, 8), D(2020, 5, 25),
               D(2020, 8, 31), D(2020, 12, 25), D(2020, 12, 28)],
        2022: [D(2022, 1, 3), D(2022, 4, 15), D(2022, 4, 18), D(2022, 5, 2), D(2022, 6, 2),
               D(2022, 6, 3), D(2022, 8, 29), D(2022, 9, 19), D(2022, 12, 26), D(2022, 12, 27)],
        2023: [D(2023, 1, 2), D(2023, 4, 7), D(2023, 4, 10), D(2023, 5, 1), D(2023, 5, 8),
               D(2023, 5, 29), D(2023, 8, 28), D(2023, 12, 25), D(2023, 12, 26)],
    }  # fmt: skip
    for year, days in published.items():
        assert sorted(UK.holidays(year)) == days


def test_us_federal_reserve_holidays() -> None:
    assert sorted(us_holidays(2024)) == [
        D(2024, 1, 1), D(2024, 1, 15), D(2024, 2, 19), D(2024, 5, 27), D(2024, 6, 19),
        D(2024, 7, 4), D(2024, 9, 2), D(2024, 10, 14), D(2024, 11, 11), D(2024, 11, 28),
        D(2024, 12, 25),
    ]  # fmt: skip
    # 1 Jan 2022 was a Saturday: the Fed does not move it; Juneteenth 2022 (a Sunday) is Monday
    assert D(2021, 12, 31) not in us_holidays(2021) and D(2022, 6, 20) in us_holidays(2022)


def test_business_day_rules() -> None:
    # Sunday 31 May 2026: following crosses into June, so modified following goes back to Friday
    sunday = D(2026, 5, 31)
    assert UK.adjust(sunday, BusinessDay.FOLLOWING) == D(2026, 6, 1)
    assert UK.adjust(sunday, BusinessDay.MODIFIED_FOLLOWING) == D(2026, 5, 29)
    assert UK.adjust(D(2026, 8, 1), BusinessDay.MODIFIED_PRECEDING) == D(2026, 8, 3)
    # two business days after Maundy Thursday 2026 skips Good Friday and Easter Monday
    assert UK.add_business_days(D(2026, 4, 2), 2) == D(2026, 4, 8)
    # 4 Jul 2026 is a Saturday, which the Fed does not move, so Friday 3 Jul is a business day
    assert US.add_business_days(D(2026, 7, 6), -1) == D(2026, 7, 3)
    with pytest.raises(InvalidParameterError):
        Calendar("JP")


def test_tenors_and_month_arithmetic() -> None:
    assert Tenor.parse("10y") == Tenor(10, "Y") and Tenor.parse("3M").months == 3
    assert add_months(D(2026, 1, 31), 1) == D(2026, 2, 28)
    assert add_months(D(2026, 2, 28), 1, end_of_month=True) == D(2026, 3, 31)
    assert add_tenor(D(2026, 1, 1), "2W") == D(2026, 1, 15)
    with pytest.raises(InvalidParameterError):
        Tenor.parse("3X")


def test_schedules_roll_backward_with_a_short_first_period() -> None:
    s = schedule(D(2026, 12, 3), D(2029, 6, 15), "1Y", UK, BusinessDay.MODIFIED_FOLLOWING)
    assert s.unadjusted == (D(2026, 12, 3), D(2027, 6, 15), D(2028, 6, 15), D(2029, 6, 15))
    eom = schedule(D(2026, 8, 31), D(2028, 8, 31), "6M", UK, BusinessDay.UNADJUSTED, True)
    assert eom.unadjusted[1:4] == (D(2027, 2, 28), D(2027, 8, 31), D(2028, 2, 29))
    adj = schedule(D(2026, 1, 5), D(2031, 1, 5), "1Y", UK)
    assert all(UK.is_business_day(d) for d in adj.adjusted) and len(adj.periods) == 5
    with pytest.raises(InvalidParameterError):
        schedule(D(2026, 1, 5), D(2031, 1, 5), "2W", UK)
