"""Caps, floors and swaptions: parity, limits, implied vols, and swaptions against QuantLib."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest
import QuantLib as ql

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.instruments import OisSwap
from quant_pricing.rates.options import (
    CapFloor,
    Caplet,
    Swaption,
    VolModel,
    atm_normal_from_black,
)
from quant_pricing.rates.risk import CurveBuilder, SwapPosition
from quant_pricing.rates.schedule import add_tenor

UK = Calendar("UK")
CD = dt.date(2026, 11, 27)
OIS = {"1M": 0.0405, "3M": 0.0420, "6M": 0.0440, "1Y": 0.0465, "2Y": 0.0478, "3Y": 0.0475,
       "5Y": 0.0470, "7Y": 0.0472, "10Y": 0.0480, "15Y": 0.0495, "20Y": 0.0500,
       "30Y": 0.0490}  # fmt: skip
BUILDER = CurveBuilder(CD, tuple(OisSwap(CD, t, r, UK) for t, r in OIS.items()))
DF = BUILDER.df(BUILDER.build())
VOLS = {VolModel.BLACK: 0.20, VolModel.BACHELIER: 0.0090}
N = 1e7


def _fwd_start(tenor: str) -> dt.date:
    return UK.adjust(add_tenor(CD, tenor), BusinessDay.MODIFIED_FOLLOWING)


@pytest.mark.parametrize("model", list(VolModel))
@pytest.mark.parametrize("strike", [0.03, 0.047, 0.065])
def test_cap_minus_floor_is_a_payer_swap(model: VolModel, strike: float) -> None:
    swap = OisSwap(CD, "5Y", strike, UK, frequency="3M")
    cap = CapFloor(swap, strike, N).value(DF, CD, VOLS[model], model)
    floor = CapFloor(swap, strike, N, cap=False).value(DF, CD, VOLS[model], model)
    assert cap - floor == pytest.approx(SwapPosition(swap, N).pv(DF), abs=1e-12 * N)


@pytest.mark.parametrize("model", list(VolModel))
@pytest.mark.parametrize("strike", [0.03, 0.0525, 0.07])
def test_payer_minus_receiver_is_the_forward_swap(model: VolModel, strike: float) -> None:
    swap = OisSwap(_fwd_start("5Y"), "10Y", strike, UK)
    pay = Swaption(swap, strike, N).value(DF, CD, VOLS[model], model)
    rec = Swaption(swap, strike, N, payer=False).value(DF, CD, VOLS[model], model)
    assert pay - rec == pytest.approx(SwapPosition(swap, N).pv(DF), abs=1e-12 * N)


@pytest.mark.parametrize("model", list(VolModel))
def test_zero_vol_gives_intrinsic_value(model: VolModel) -> None:
    swap = OisSwap(CD, "3Y", 0.0, UK, frequency="3M")
    cap = CapFloor(swap, 0.045, N)
    intrinsic = N * sum(c.tau * DF(c.end) * max(c.forward(DF) - 0.045, 0.0) for c in cap.caplets())
    assert cap.value(DF, CD, 0.0, model) == pytest.approx(intrinsic, rel=1e-14)


def test_atm_bachelier_caplet_has_its_closed_form() -> None:
    # at the money, Bachelier is sigma sqrt(T / 2 pi) times the discounted accrual
    s, e = _fwd_start("2Y"), _fwd_start("27M")
    c = Caplet(s, e, (e - s).days / 365)
    f, t, vol = c.forward(DF), c.variance_time(CD), 0.009
    expected = c.tau * DF(e) * vol * math.sqrt(t / (2 * math.pi))
    assert c.value(DF, CD, f, vol, VolModel.BACHELIER) == pytest.approx(expected, rel=1e-13)


def test_in_arrears_variance_runs_a_third_into_the_period() -> None:
    s, e = _fwd_start("1Y"), _fwd_start("15M")
    arrears, forward_looking = Caplet(s, e, 0.25), Caplet(s, e, 0.25, in_arrears=False)
    ts, te = (s - CD).days / 365, (e - CD).days / 365
    assert arrears.variance_time(CD) == pytest.approx(ts + (te - ts) / 3)
    assert forward_looking.variance_time(CD) == pytest.approx(ts)
    # a period starting today still has value in arrears, none if fixed at the start
    first = Caplet(CD, _fwd_start("3M"), 0.25)
    k = first.forward(DF)
    assert first.value(DF, CD, k, 0.009, VolModel.BACHELIER) > 0
    fixed = Caplet(CD, _fwd_start("3M"), 0.25, in_arrears=False)
    assert fixed.value(DF, CD, k, 0.009, VolModel.BACHELIER) == pytest.approx(0, abs=1e-15)


@pytest.mark.parametrize("model", list(VolModel))
def test_implied_vol_round_trip(model: VolModel) -> None:
    cap = CapFloor(OisSwap(CD, "7Y", 0.0, UK, frequency="3M"), 0.05, N)
    price = cap.value(DF, CD, VOLS[model], model)
    assert cap.implied_vol(price, DF, CD, model) == pytest.approx(VOLS[model], rel=1e-9)
    swpt = Swaption(OisSwap(_fwd_start("2Y"), "5Y", 0.0, UK), 0.048, N, payer=False)
    price = swpt.value(DF, CD, VOLS[model], model)
    assert swpt.implied_vol(price, DF, CD, model) == pytest.approx(VOLS[model], rel=1e-9)


def test_atm_normal_vol_matches_the_black_price() -> None:
    swpt = Swaption(OisSwap(_fwd_start("5Y"), "5Y", 0.0, UK), 0.0, N)
    s, t = swpt.swap.par_rate(DF), swpt.expiry(CD)
    atm = Swaption(swpt.swap, s, N)
    sigma_n = atm_normal_from_black(s, t, 0.25)
    assert atm.value(DF, CD, sigma_n, VolModel.BACHELIER) == pytest.approx(
        atm.value(DF, CD, 0.25, VolModel.BLACK), rel=1e-12
    )


def test_validation() -> None:
    swap = OisSwap(CD, "2Y", 0.0, UK)
    with pytest.raises(InvalidParameterError, match="non-negative"):
        CapFloor(swap, 0.04, N).value(DF, CD, -0.1, VolModel.BLACK)
    with pytest.raises(InvalidParameterError, match="notional"):
        Swaption(swap, 0.04, 0.0)
    with pytest.raises(InvalidParameterError, match="already started"):
        Caplet(CD - dt.timedelta(days=10), CD + dt.timedelta(days=80), 0.25).variance_time(CD)
    with pytest.raises(InvalidParameterError, match="outside"):
        CapFloor(swap, 0.04, N).implied_vol(-1.0, DF, CD, VolModel.BLACK)
    flat_neg = OisSwap(CD, "2Y", 0.0, UK)
    neg_df = lambda d: math.exp(0.01 * (d - CD).days / 365)  # noqa: E731 - negative rates
    with pytest.raises(InvalidParameterError, match="Bachelier"):
        Swaption(flat_neg, 0.01, N).value(neg_df, CD, 0.2, VolModel.BLACK)
    assert Swaption(flat_neg, -0.01, N).value(neg_df, CD, 0.005, VolModel.BACHELIER) > 0


# --- QuantLib ---------------------------------------------------------------------------------


def _q(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


@pytest.mark.parametrize("model", list(VolModel))
@pytest.mark.parametrize(("expiry", "tenor", "strike"), [("1Y", "5Y", 0.045), ("5Y", "10Y", 0.052)])
def test_swaption_equals_quantlib(model: VolModel, expiry: str, tenor: str, strike: float) -> None:
    ql.Settings.instance().evaluationDate = _q(CD)
    helpers = [
        ql.OISRateHelper(0, ql.Period(t), ql.QuoteHandle(ql.SimpleQuote(r)), ql.Sonia(),
                         telescopicValueDates=True, paymentConvention=ql.ModifiedFollowing,
                         endOfMonth=False)
        for t, r in OIS.items()
    ]  # fmt: skip
    handle = ql.YieldTermStructureHandle(
        ql.PiecewiseLogLinearDiscount(_q(CD), helpers, ql.Actual365Fixed())
    )
    swap = ql.MakeOIS(
        ql.Period(tenor), ql.Sonia(handle), strike, ql.Period(expiry), receiveFixed=False,
        nominal=N, telescopicValueDates=True, paymentAdjustmentConvention=ql.ModifiedFollowing,
        endOfMonth=False, discountingTermStructure=handle,
    )  # fmt: skip
    exercise = ql.EuropeanExercise(swap.startDate())
    theirs = ql.Swaption(swap, exercise)
    vol = ql.QuoteHandle(ql.SimpleQuote(VOLS[model]))
    engine = (
        ql.BlackSwaptionEngine(handle, vol, ql.Actual365Fixed())
        if model is VolModel.BLACK
        else ql.BachelierSwaptionEngine(handle, vol, ql.Actual365Fixed())
    )
    theirs.setPricingEngine(engine)
    ours = Swaption(OisSwap(_fwd_start(expiry), tenor, strike, UK), strike, N)
    assert ours.swap.schedule.adjusted[0] == dt.date(*map(int, swap.startDate().ISO().split("-")))
    assert ours.value(DF, CD, VOLS[model], model) == pytest.approx(theirs.NPV(), rel=1e-10)
    assert np.isfinite(theirs.NPV())


def test_options_study_pieces_on_a_handmade_curve() -> None:
    from quant_pricing.studies import rates_options_study as study

    smile = study._smile(DF, CD)
    for tenor in study.CAP_TENORS:
        vols = np.array(smile[tenor]["black_vol"])
        assert np.all(np.diff(vols) < 0)  # flat normal vol is a falling Black smile
    arrears = study._arrears(DF, CD)
    assert arrears["caplets"][0]["forward_looking"] == pytest.approx(0, abs=1e-9)
    assert arrears["total"]["arrears"] > arrears["total"]["forward_looking"]
    sw = study._swaptions(DF, CD)
    assert sw["parity_max_gap"] < 1e-12 * study.NOTIONAL
    by = study._by_method(BUILDER)
    assert by["vega_per_bp"] > 0
