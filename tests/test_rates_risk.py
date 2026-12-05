"""Swap PV and curve risk: known answers, and swap prices against QuantLib."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
import QuantLib as ql

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.curve import Interpolation
from quant_pricing.rates.instruments import OisSwap, ParBond
from quant_pricing.rates.risk import (
    BUMP,
    CurveBuilder,
    SwapPosition,
    bumped,
    key_rate_deltas,
    parallel_dv01,
    quote_value,
    risk_report,
)
from quant_pricing.rates.schedule import add_tenor

UK = Calendar("UK")
CD = dt.date(2026, 11, 27)
OIS = {"1M": 0.0405, "3M": 0.0420, "6M": 0.0440, "1Y": 0.0465, "2Y": 0.0478, "3Y": 0.0475,
       "5Y": 0.0470, "7Y": 0.0472, "10Y": 0.0480, "15Y": 0.0495, "20Y": 0.0500,
       "30Y": 0.0490}  # fmt: skip
QUOTES = tuple(OisSwap(CD, t, r, UK) for t, r in OIS.items())


def _builder(method: Interpolation = Interpolation.LOG_LINEAR_DF) -> CurveBuilder:
    return CurveBuilder(CD, QUOTES, method)


@pytest.mark.parametrize("method", list(Interpolation))
def test_an_on_market_curve_swap_has_risk_only_on_its_own_quote(method: Interpolation) -> None:
    # PV = N A (S - K); with K = S the curve reprices it whatever the other quotes do, so only
    # its own quote matters, with delta N A per unit of S.
    b = _builder(method)
    own = list(OIS).index("10Y")
    pos = SwapPosition(QUOTES[own], notional=1.0)
    krd = key_rate_deltas(b, pos.pv)
    pv01 = pos.pv01(b.df(b.build()))
    assert krd[own] == pytest.approx(pv01, rel=1e-6)
    assert np.max(np.abs(np.delete(krd, own))) < 1e-12


@pytest.mark.parametrize("method", list(Interpolation))
def test_key_rate_deltas_add_up_to_the_parallel_dv01(method: Interpolation) -> None:
    b = _builder(method)
    fwd = OisSwap(add_tenor(CD, "4Y"), "9Y", 0.05, UK)  # off-pillar, off-market, forward start
    pos = SwapPosition(fwd, notional=1e6, payer=False)
    # Additivity is a first-order fact, so it is checked with a tiny bump. At 1 bp monotone
    # convex is off by about 0.1% (its gap shrinks as bump^2: it is smooth but curved).
    tiny = 1e-6
    krd = key_rate_deltas(b, pos.pv, tiny)
    assert krd.sum() == pytest.approx(parallel_dv01(b, pos.pv, tiny), rel=1e-6)
    assert krd.sum() < 0  # a receiver loses when rates rise


def test_payer_and_receiver_are_mirror_images() -> None:
    b = _builder()
    df = b.df(b.build())
    s = OisSwap(CD, "8Y", 0.045, UK)
    pay, rec = SwapPosition(s, 5e6), SwapPosition(s, 5e6, payer=False)
    assert pay.pv(df) == pytest.approx(-rec.pv(df), abs=1e-9)
    # at the par rate the PV is zero
    par = SwapPosition(OisSwap(CD, "8Y", s.par_rate(df), UK), 5e6)
    assert abs(par.pv(df)) < 1e-6


def test_a_par_bond_quote_bumps_its_coupon() -> None:
    bond = ParBond(CD, "5Y", 0.04, Calendar("US"))
    assert quote_value(bumped(bond, BUMP)) == pytest.approx(0.0401)
    assert quote_value(bumped(QUOTES[0], -BUMP)) == pytest.approx(0.0404)


def test_risk_report_and_validation() -> None:
    b = _builder()
    pos = SwapPosition(OisSwap(CD, "12Y", 0.048, UK), 1e7)
    rep = risk_report(b, pos.pv)
    assert len(rep["key_rate"]) == len(QUOTES)
    assert rep["dv01"] == pytest.approx(sum(rep["key_rate"]), rel=1e-6)
    with pytest.raises(InvalidParameterError):
        SwapPosition(QUOTES[0], 0.0)


def test_warm_start_gives_the_same_curve() -> None:
    b = _builder(Interpolation.MONOTONE_CONVEX)
    cold = b.build()
    warm = b.build(guess=cold)
    np.testing.assert_allclose(warm.discounts, cold.discounts, rtol=0, atol=1e-14)


# --- QuantLib -------------------------------------------------------------------------------


def _q(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


@pytest.mark.parametrize(("start", "tenor", "fixed"), [("0D", "7Y", 0.045), ("10Y", "5Y", 0.05)])
def test_swap_pv_and_fair_rate_equal_quantlib(start: str, tenor: str, fixed: float) -> None:
    ql.Settings.instance().evaluationDate = _q(CD)
    helpers = [
        ql.OISRateHelper(0, ql.Period(t), ql.QuoteHandle(ql.SimpleQuote(r)), ql.Sonia(),
                         telescopicValueDates=True, paymentConvention=ql.ModifiedFollowing,
                         endOfMonth=False)
        for t, r in OIS.items()
    ]  # fmt: skip
    curve = ql.PiecewiseLogLinearDiscount(_q(CD), helpers, ql.Actual365Fixed())
    handle = ql.YieldTermStructureHandle(curve)
    theirs = ql.MakeOIS(
        ql.Period(tenor), ql.Sonia(handle), fixed, ql.Period(start),
        receiveFixed=False, nominal=1e7, telescopicValueDates=True,
        paymentAdjustmentConvention=ql.ModifiedFollowing, endOfMonth=False,
        discountingTermStructure=handle,
    )  # fmt: skip
    b = _builder()
    df = b.df(b.build())
    s = OisSwap(UK.adjust(add_tenor(CD, start), BusinessDay.MODIFIED_FOLLOWING), tenor, fixed, UK)
    pos = SwapPosition(s, 1e7)
    assert pos.pv(df) == pytest.approx(theirs.NPV(), abs=1e-12 * pos.notional)
    assert pos.par_rate(df) == pytest.approx(theirs.fairRate(), abs=1e-12)


# --- the risk study on a handmade market ------------------------------------------------------


def test_risk_study_runs_on_a_handmade_market() -> None:
    from quant_pricing.studies import rates_risk_study as study

    strip_price, strip_zero = study._strip(CD, "13Y")
    market = {
        "market": "test",
        "builder": CurveBuilder(CD, QUOTES),
        "tenors": list(OIS),
        "pricers": {"13Y STRIP": strip_price},
        "rates": {"13Y STRIP": strip_zero},
        "truth_rate": {},
    }
    res = study.run_market(market)
    ll = res["methods"][Interpolation.LOG_LINEAR_DF.value]["13Y STRIP"]
    cubic = res["methods"][Interpolation.CUBIC_ZERO.value]["13Y STRIP"]
    assert ll["dv01"] < 0  # a long bond loses when rates rise
    # log-linear: a 13-year cash flow sits between the 10Y and 15Y swaps; earlier quotes only
    # enter through the coupons of those two, so the risk stays on few quotes
    assert ll["carrying"] <= cubic["carrying"]
    assert abs(ll["sum_gap_share"]) < 1e-4 and ll["asymmetry_share"] < 1e-2


def test_one_sided_deltas_agree_where_the_curve_is_smooth() -> None:
    b = _builder(Interpolation.LINEAR_ZERO)
    pos = SwapPosition(OisSwap(CD, "13Y", 0.049, UK), 1e7, payer=False)
    rep = risk_report(b, pos.pv)
    up, down = np.array(rep["key_rate_up"]), np.array(rep["key_rate_down"])
    assert np.max(np.abs(up - down)) < 1e-3 * abs(rep["dv01"])
