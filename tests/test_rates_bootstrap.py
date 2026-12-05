"""Bootstrapping: every instrument repriced, and the curves equal QuantLib's with the same
conventions (SONIA OIS and US Treasury par bonds, log-linear discount factors)."""

from __future__ import annotations

import datetime as dt

import pytest
import QuantLib as ql

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.bootstrap import bootstrap, discount_fn
from quant_pricing.rates.calendars import Calendar
from quant_pricing.rates.curve import Interpolation
from quant_pricing.rates.instruments import Deposit, OisSwap, ParBond

UK, US = Calendar("UK"), Calendar("US")
CD = dt.date(2026, 11, 30)  # a month-end: the end-of-month rule matters
OIS = {"1W": 0.0400, "1M": 0.0398, "3M": 0.0392, "6M": 0.0380, "1Y": 0.0360, "2Y": 0.0340,
       "3Y": 0.0335, "5Y": 0.0340, "7Y": 0.0350, "10Y": 0.0365, "15Y": 0.0380, "20Y": 0.0385,
       "30Y": 0.0375, "50Y": 0.0355}  # fmt: skip
PAR = {"1Y": 0.0410, "2Y": 0.0395, "3Y": 0.0390, "5Y": 0.0395, "7Y": 0.0405, "10Y": 0.0420,
       "20Y": 0.0460, "30Y": 0.0455}  # fmt: skip


def _q(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


@pytest.mark.parametrize("method", list(Interpolation))
def test_every_ois_swap_reprices_at_par(method: Interpolation) -> None:
    swaps = [OisSwap(CD, t, r, UK) for t, r in OIS.items()]
    df = discount_fn(bootstrap(CD, swaps, method), CD)
    for s in swaps:
        assert abs(s.residual(df)) < 1e-14
        assert s.par_rate(df) == pytest.approx(s.rate, abs=1e-13)


def test_sonia_ois_curve_equals_quantlib() -> None:
    swaps = [OisSwap(CD, t, r, UK) for t, r in OIS.items()]
    df = discount_fn(bootstrap(CD, swaps), CD)
    ql.Settings.instance().evaluationDate = _q(CD)
    helpers = [
        ql.OISRateHelper(0, ql.Period(t), ql.QuoteHandle(ql.SimpleQuote(r)), ql.Sonia(),
                         telescopicValueDates=True, paymentConvention=ql.ModifiedFollowing,
                         endOfMonth=False)
        for t, r in OIS.items()
    ]  # fmt: skip
    theirs = ql.PiecewiseLogLinearDiscount(_q(CD), helpers, ql.Actual365Fixed())
    for s in swaps:
        assert df(s.pillar) == pytest.approx(theirs.discount(_q(s.pillar)), abs=1e-12)


def test_treasury_par_curve_equals_quantlib() -> None:
    bonds = [ParBond(CD, t, c, US) for t, c in PAR.items()]
    df = discount_fn(bootstrap(CD, bonds), CD)
    ql.Settings.instance().evaluationDate = _q(CD)
    cal = ql.UnitedStates(ql.UnitedStates.FederalReserve)
    helpers = []
    for t, c in PAR.items():
        end = _q(CD) + ql.Period(t)
        sch = ql.Schedule(_q(CD), end, ql.Period(ql.Semiannual), cal, ql.Unadjusted,
                          ql.Unadjusted, ql.DateGeneration.Backward, False)  # fmt: skip
        helpers.append(ql.FixedRateBondHelper(
            ql.QuoteHandle(ql.SimpleQuote(100.0)), 0, 100.0, sch, [c],
            ql.ActualActual(ql.ActualActual.ISMA, sch), ql.Following,
        ))  # fmt: skip
    theirs = ql.PiecewiseLogLinearDiscount(_q(CD), helpers, ql.Actual365Fixed())
    for b in bonds:
        assert abs(b.residual(df)) < 1e-14
        assert df(b.pillar) == pytest.approx(theirs.discount(_q(b.pillar)), abs=1e-12)


def test_deposits_and_swaps_together_and_a_flat_market() -> None:
    insts: list[Deposit | OisSwap] = [
        Deposit(CD, dt.date(2026, 12, 7), 0.04),
        Deposit(CD, dt.date(2027, 3, 1), 0.04),
    ]
    insts += [OisSwap(CD, t, 0.04, UK) for t in ("1Y", "2Y", "5Y", "10Y")]
    curve = bootstrap(CD, insts)
    df = discount_fn(curve, CD)
    assert all(abs(i.residual(df)) < 1e-14 for i in insts)
    # annual 4% on ACT/365F is close to a flat 3.92% continuous curve beyond a year
    assert curve.zero(5.0)[0] == pytest.approx(0.0392, abs=2e-4)


def test_bootstrap_inputs_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        bootstrap(CD, [OisSwap(CD, "1Y", 0.04, UK), OisSwap(CD, "12M", 0.04, UK)])
    with pytest.raises(InvalidParameterError):
        bootstrap(CD, [])
