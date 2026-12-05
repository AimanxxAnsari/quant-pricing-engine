"""Closed forms and Greeks against known answers, identities and each other."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_pricing import (
    Bachelier,
    Black76,
    BlackScholes,
    Exercise,
    Model,
    OptionKind,
    VanillaOption,
)
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.bump import bump_greeks
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError

CALL, PUT = OptionKind.CALL, OptionKind.PUT
ENGINE = AnalyticEngine()


def test_hull_black_scholes_example() -> None:
    # Hull, Options, Futures and Other Derivatives, Example 15.6: c = 4.76, p = 0.81
    m = BlackScholes(spot=42.0, rate=0.10, vol=0.20)
    assert ENGINE.price(VanillaOption(CALL, 40.0, 0.5), m) == pytest.approx(4.7594, abs=1e-4)
    assert ENGINE.price(VanillaOption(PUT, 40.0, 0.5), m) == pytest.approx(0.8086, abs=1e-4)


def test_hull_black76_example() -> None:
    # Hull, Example 18.6: put on crude oil futures, F = K = 20, r = 9%, 4 months, vol 25%: 1.12
    m = Black76(forward=20.0, rate=0.09, vol=0.25)
    assert ENGINE.price(VanillaOption(PUT, 20.0, 4 / 12), m) == pytest.approx(1.1166, abs=1e-4)


def test_bachelier_at_the_money_closed_form() -> None:
    # at the money the formula collapses to D sigma_n sqrt(T) / sqrt(2 pi)
    m = Bachelier(forward=70.0, rate=0.03, normal_vol=8.0)
    expected = math.exp(-0.03 * 0.5) * 8.0 * math.sqrt(0.5) / math.sqrt(2 * math.pi)
    for kind in (CALL, PUT):
        assert ENGINE.price(VanillaOption(kind, 70.0, 0.5), m) == pytest.approx(expected, rel=1e-14)


def test_bachelier_prices_options_on_negative_forwards() -> None:
    m = Bachelier(forward=-37.6, rate=0.0, normal_vol=30.0)
    call = ENGINE.price(VanillaOption(CALL, -10.0, 1 / 12), m)
    put = ENGINE.price(VanillaOption(PUT, -10.0, 1 / 12), m)
    assert call > 0 and put > 0
    assert call - put == pytest.approx(-37.6 + 10.0, abs=1e-12)


def test_black_scholes_is_black76_on_the_forward() -> None:
    bs = BlackScholes(spot=100.0, rate=0.04, vol=0.3, dividend=0.015)
    b76 = Black76(forward=bs.forward(0.75), rate=0.04, vol=0.3)
    for kind in (CALL, PUT):
        o = VanillaOption(kind, 95.0, 0.75)
        assert ENGINE.price(o, bs) == pytest.approx(ENGINE.price(o, b76), rel=1e-14)


def test_bachelier_and_black_agree_near_the_money_for_small_vol() -> None:
    # with sigma_n = sigma F the two models match at the money as sigma sqrt(T) -> 0
    f, t = 100.0, 0.25
    for vol in (0.2, 0.05, 0.01):
        black = ENGINE.price(VanillaOption(CALL, f, t), Black76(f, 0.0, vol))
        normal = ENGINE.price(VanillaOption(CALL, f, t), Bachelier(f, 0.0, vol * f))
        assert abs(black / normal - 1) < 0.01 * vol  # the gap shrinks like vol^2


@settings(max_examples=300, deadline=None)
@given(
    spot=st.floats(1.0, 500.0),
    strike=st.floats(1.0, 500.0),
    expiry=st.floats(0.0, 5.0),
    rate=st.floats(-0.02, 0.15),
    dividend=st.floats(0.0, 0.08),
    vol=st.floats(0.0, 1.5),
)
def test_put_call_parity_and_bounds(
    spot: float, strike: float, expiry: float, rate: float, dividend: float, vol: float
) -> None:
    m = BlackScholes(spot, rate, vol, dividend)
    c = ENGINE.price(VanillaOption(CALL, strike, expiry), m)
    p = ENGINE.price(VanillaOption(PUT, strike, expiry), m)
    d = m.discount(expiry)
    assert c - p == pytest.approx(d * (m.forward(expiry) - strike), abs=1e-9 * (spot + strike))
    assert c >= d * max(m.forward(expiry) - strike, 0) - 1e-9 * spot
    assert -1e-12 <= c <= spot * math.exp(-dividend * expiry) * (1 + 1e-12)


def test_edge_cases_expiry_and_vol_zero() -> None:
    m = BlackScholes(spot=100.0, rate=0.05, vol=0.25)
    assert ENGINE.price(VanillaOption(CALL, 90.0, 0.0), m) == 10.0
    assert ENGINE.price(VanillaOption(PUT, 90.0, 0.0), m) == 0.0
    flat = replace(m, vol=0.0)
    expected = 100.0 - 90.0 * math.exp(-0.05)  # the forward is certain: discounted F - K
    assert ENGINE.price(VanillaOption(CALL, 90.0, 1.0), flat) == pytest.approx(expected)
    assert ENGINE.price(VanillaOption(PUT, 90.0, 1.0), flat) == 0.0


def test_deep_in_and_out_of_the_money_stay_finite_and_sensible() -> None:
    m = BlackScholes(spot=100.0, rate=0.05, vol=0.2)
    far_otm = ENGINE.price(VanillaOption(CALL, 1e6, 1.0), m)
    deep_itm = ENGINE.price(VanillaOption(CALL, 1e-6, 1.0), m)
    assert far_otm == 0.0 or 0 < far_otm < 1e-300
    assert deep_itm == pytest.approx(100.0 - 1e-6 * math.exp(-0.05), rel=1e-14)


def test_price_rises_with_volatility() -> None:
    o = VanillaOption(PUT, 100.0, 1.0)
    prices = [ENGINE.price(o, BlackScholes(100.0, 0.03, v)) for v in (0.05, 0.1, 0.2, 0.4, 0.8)]
    assert prices == sorted(prices)


def test_american_and_bad_strikes_are_refused() -> None:
    m = BlackScholes(spot=36.0, rate=0.06, vol=0.2)
    with pytest.raises(UnsupportedProductError):
        ENGINE.price(VanillaOption(PUT, 40.0, 1.0, Exercise.AMERICAN), m)
    with pytest.raises(InvalidParameterError):
        ENGINE.price(VanillaOption(PUT, 0.0, 1.0), m)
    with pytest.raises(InvalidParameterError):
        ENGINE.greeks(VanillaOption(PUT, 40.0, 0.0), m)


MODELS = [
    BlackScholes(spot=100.0, rate=0.05, vol=0.25, dividend=0.02),
    Black76(forward=80.0, rate=0.04, vol=0.35),
    Bachelier(forward=70.0, rate=0.03, normal_vol=12.0),
]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("moneyness", [0.8, 1.0, 1.25])
def test_analytic_greeks_match_bump_and_reprice(
    model: Model, kind: OptionKind, moneyness: float
) -> None:
    under = model.spot if isinstance(model, BlackScholes) else model.forward
    option = VanillaOption(kind, under * moneyness, 0.7)
    exact, bumped = ENGINE.greeks(option, model), bump_greeks(ENGINE, option, model)
    assert exact.price == pytest.approx(ENGINE.price(option, model), rel=1e-12)
    for name in ("delta", "vega", "theta", "rho"):
        assert getattr(bumped, name) == pytest.approx(getattr(exact, name), rel=1e-6, abs=1e-8)
    assert bumped.gamma == pytest.approx(exact.gamma, rel=1e-4, abs=1e-8)


@settings(max_examples=200, deadline=None)
@given(
    moneyness=st.floats(0.5, 2.0),
    expiry=st.floats(0.05, 3.0),
    rate=st.floats(-0.01, 0.1),
    dividend=st.floats(0.0, 0.06),
    vol=st.floats(0.05, 0.9),
    kind=st.sampled_from([CALL, PUT]),
)
def test_greeks_satisfy_the_black_scholes_pde(
    moneyness: float, expiry: float, rate: float, dividend: float, vol: float, kind: OptionKind
) -> None:
    # theta + (r - q) S delta + 1/2 sigma^2 S^2 gamma - r V = 0 for any European payoff
    m = BlackScholes(100.0, rate, vol, dividend)
    g = ENGINE.greeks(VanillaOption(kind, 100.0 * moneyness, expiry), m)
    residual = (
        g.theta + (rate - dividend) * m.spot * g.delta + 0.5 * vol**2 * m.spot**2 * g.gamma
        - rate * g.price
    )  # fmt: skip
    assert abs(residual) < 1e-10 * max(1.0, abs(g.theta))
