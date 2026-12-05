"""Hull-White: the curve is repriced, analytic = tree = Monte Carlo = QuantLib, calibration."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest
import QuantLib as ql

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.curve import DiscountCurve, Interpolation
from quant_pricing.rates.hull_white import (
    HullWhite,
    TrinomialTree,
    calibrate,
    mc_discount_and_x,
    mc_swaption,
    swaption_value,
)
from quant_pricing.rates.instruments import OisSwap
from quant_pricing.rates.options import Swaption, VolModel
from quant_pricing.rates.risk import CurveBuilder
from quant_pricing.rates.schedule import add_tenor

UK = Calendar("UK")
CD = dt.date(2026, 11, 27)
OIS = {"1M": 0.0405, "3M": 0.0420, "6M": 0.0440, "1Y": 0.0465, "2Y": 0.0478, "3Y": 0.0475,
       "5Y": 0.0470, "7Y": 0.0472, "10Y": 0.0480, "15Y": 0.0495, "20Y": 0.0500,
       "30Y": 0.0490}  # fmt: skip
BUILDER = CurveBuilder(CD, tuple(OisSwap(CD, t, r, UK) for t, r in OIS.items()))
CURVE = BUILDER.build()  # log-linear, as QuantLib's curve below
DF = BUILDER.df(CURVE)
MODEL = HullWhite(CURVE, 0.03, 0.01)


def _start(tenor: str) -> dt.date:
    return UK.adjust(add_tenor(CD, tenor), BusinessDay.MODIFIED_FOLLOWING)


def _atm(expiry: str, tenor: str, payer: bool = True) -> Swaption:
    swap = OisSwap(_start(expiry), tenor, 0.0, UK)
    return Swaption(OisSwap(swap.start, tenor, swap.par_rate(DF), UK), swap.par_rate(DF), 1e7,
                    payer)  # fmt: skip


def test_bond_prices_start_on_the_curve() -> None:
    for t in (0.5, 3.0, 12.0):
        assert MODEL.zcb(0.0, t, 0.0) == pytest.approx(MODEL.p0(t), rel=1e-14)


def test_flat_curve_theta_has_its_closed_form() -> None:
    r, a, s = 0.04, 0.05, 0.012
    t = np.linspace(0.5, 30, 60)
    flat = HullWhite(DiscountCurve(tuple(t), tuple(np.exp(-r * t))), a, s)
    for u in (1.0, 5.0, 20.0):
        expected = a * r + s * s / (2 * a) * (1 - math.exp(-2 * a * u))
        # theta needs the forward's slope, a difference of numerical forwards: noise ~1e-8
        assert flat.theta(u) == pytest.approx(expected, abs=1e-7)


def test_martingale_property_by_monte_carlo() -> None:
    # E[D(0, t) P(t, T)] = P(0, T): bonds priced in the model agree with today's curve
    d, x = mc_discount_and_x(MODEL, 2.0, 200_000, 3)
    v = d * np.asarray(MODEL.zcb(2.0, 7.0, x))
    pairs = 0.5 * (v[:100_000] + v[100_000:])
    se = pairs.std(ddof=1) / math.sqrt(pairs.size)
    assert abs(pairs.mean() - MODEL.p0(7.0)) < 4 * se


def test_bond_option_parity_and_zero_vol() -> None:
    k = MODEL.p0(5.0) / MODEL.p0(1.0) * 1.01
    call, put = MODEL.zcb_option(1.0, 5.0, k, True), MODEL.zcb_option(1.0, 5.0, k, False)
    assert call - put == pytest.approx(MODEL.p0(5.0) - k * MODEL.p0(1.0), abs=1e-15)
    still = HullWhite(CURVE, 0.03, 0.0)
    assert still.zcb_option(1.0, 5.0, k, False) == pytest.approx(
        MODEL.p0(1.0) * (k - MODEL.p0(5.0) / MODEL.p0(1.0)), rel=1e-12
    )


def test_tree_reprices_the_curve_and_converges_to_the_analytic_option() -> None:
    k = MODEL.p0(5.0) / MODEL.p0(1.0)
    exact = MODEL.zcb_option(1.0, 5.0, k, True)
    errors = []
    for steps in (100, 200, 400):
        tree = TrinomialTree(MODEL, 5.0, steps)
        for i in range(0, steps + 1, steps // 5):
            assert tree.discount(i * tree.dt) == pytest.approx(MODEL.p0(i * tree.dt), abs=1e-14)
        errors.append(abs(tree.zcb_option(1.0, 5.0, k, True) - exact))
    assert errors[2] < errors[1] < errors[0] and errors[2] < 2e-3 * exact


def test_tree_rejects_times_off_its_grid() -> None:
    with pytest.raises(InvalidParameterError, match="grid"):
        TrinomialTree(MODEL, 5.0, 100).discount(1.234)


@pytest.mark.parametrize("payer", [True, False])
def test_jamshidian_swaption_against_monte_carlo(payer: bool) -> None:
    sw = _atm("5Y", "10Y", payer)
    value = swaption_value(MODEL, sw, CD)
    mc, se = mc_swaption(MODEL, sw, CD, 200_000, 11)
    assert abs(mc - value) < 4 * se


def test_swaption_parity_in_hull_white() -> None:
    pay, rec = _atm("2Y", "5Y"), _atm("2Y", "5Y", payer=False)
    k = 0.051
    p = Swaption(pay.swap, k, 1e7)
    r = Swaption(rec.swap, k, 1e7, payer=False)
    forward_swap = 1e7 * (DF(p.swap.start) - DF(p.swap.pillar) - k * p.swap.annuity(DF))
    assert swaption_value(MODEL, p, CD) - swaption_value(MODEL, r, CD) == pytest.approx(
        forward_swap, abs=1e-6
    )


def test_calibration_recovers_known_parameters() -> None:
    truth = HullWhite(CURVE, 0.05, 0.011)
    sws = [_atm(e, n) for e, n in (("1Y", "9Y"), ("3Y", "7Y"), ("5Y", "5Y"), ("7Y", "3Y"),
                                   ("9Y", "1Y"), ("2Y", "2Y"), ("5Y", "10Y"))]  # fmt: skip
    vols = np.array(
        [sw.implied_vol(swaption_value(truth, sw, CD), DF, CD, VolModel.BACHELIER) for sw in sws]
    )
    fit = calibrate(CURVE, CD, sws, vols)
    assert fit.model.a == pytest.approx(0.05, abs=1e-5)
    assert fit.model.sigma == pytest.approx(0.011, abs=1e-7)
    assert fit.rmse_bp < 1e-4


def test_validation() -> None:
    with pytest.raises(InvalidParameterError, match="a > 0"):
        HullWhite(CURVE, 0.0, 0.01)
    with pytest.raises(InvalidParameterError, match="sigma"):
        HullWhite(CURVE, 0.1, -0.01)
    with pytest.raises(InvalidParameterError, match="expiry"):
        MODEL.zcb_option(5.0, 1.0, 0.9, True)
    with pytest.raises(InvalidParameterError, match="even"):
        mc_swaption(MODEL, _atm("1Y", "2Y"), CD, 101, 1)


# --- QuantLib ---------------------------------------------------------------------------------


def _q(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


@pytest.mark.parametrize(("expiry", "tenor", "strike"), [("1Y", "5Y", 0.045), ("5Y", "10Y", 0.052)])
def test_jamshidian_equals_quantlib(expiry: str, tenor: str, strike: float) -> None:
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
        nominal=1e7, telescopicValueDates=True, paymentAdjustmentConvention=ql.ModifiedFollowing,
        endOfMonth=False, discountingTermStructure=handle,
    )  # fmt: skip
    theirs = ql.Swaption(swap, ql.EuropeanExercise(swap.startDate()))
    theirs.setPricingEngine(ql.JamshidianSwaptionEngine(ql.HullWhite(handle, 0.03, 0.01)))
    ours = Swaption(OisSwap(_start(expiry), tenor, strike, UK), strike, 1e7)
    # The price moves by about 29 per 1e-6 of error in the critical rate, so QuantLib's looser
    # root solve (about 1e-9 in that rate) shows up at the 1e-8 level.
    assert swaption_value(MODEL, ours, CD) == pytest.approx(theirs.NPV(), rel=1e-7)


def test_monotone_convex_curve_also_works() -> None:
    curve = BUILDER.with_method(Interpolation.MONOTONE_CONVEX).build()
    m = HullWhite(curve, 0.03, 0.01)
    tree = TrinomialTree(m, 10.0, 200)
    assert tree.discount(10.0) == pytest.approx(m.p0(10.0), abs=1e-14)


def test_tree_is_first_order_with_the_strike_on_a_node() -> None:
    # with no kink between nodes, doubling the steps halves the error
    errs = []
    for steps in (100, 200, 400):
        tree = TrinomialTree(MODEL, 5.0, steps)
        nodes = tree.zcb_at_nodes(1.0, 5.0)
        k = float(nodes[nodes.size // 2])
        exact = MODEL.zcb_option(1.0, 5.0, k, True)
        errs.append((tree.zcb_option(1.0, 5.0, k, True) - exact) / exact * steps)
    assert errs[1] == pytest.approx(errs[0], rel=0.02)
    assert errs[2] == pytest.approx(errs[1], rel=0.02)
