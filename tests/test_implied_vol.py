"""Implied volatility: round trips, refusal outside the no-arbitrage bounds, and the
vectorised Black-76 solver."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_pricing import Bachelier, Black76, BlackScholes, Model, OptionKind, VanillaOption
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.errors import InvalidParameterError
from quant_pricing.implied_vol import black76_implied_vol, implied_vol

ENGINE = AnalyticEngine()


@settings(max_examples=300, deadline=None)
@given(
    moneyness=st.floats(0.6, 1.6),
    expiry=st.floats(0.02, 5.0),
    vol=st.floats(0.01, 2.0),
    rate=st.floats(-0.01, 0.1),
    kind=st.sampled_from([OptionKind.CALL, OptionKind.PUT]),
)
def test_black_scholes_round_trip(
    moneyness: float, expiry: float, vol: float, rate: float, kind: OptionKind
) -> None:
    m = BlackScholes(100.0, rate, vol)
    o = VanillaOption(kind, 100.0 * moneyness, expiry)
    price = ENGINE.price(o, m)
    vega = ENGINE.greeks(o, m).vega
    # where vega is tiny the price barely depends on vol, so vol cannot be pinned down
    if vega < 1e-6 or price < 1e-10:
        return
    assert implied_vol(price, o, replace(m, vol=0.5)) == pytest.approx(vol, abs=1e-8 / vega + 1e-12)


@pytest.mark.parametrize(
    ("model", "true_vol"),
    [(Black76(80.0, 0.04, 0.3), 0.3), (Bachelier(-5.0, 0.02, 20.0), 20.0)],
)
def test_forward_models_round_trip(model: Model, true_vol: float) -> None:
    for strike in (
        (-20.0, 60.0, 80.0, 100.0) if isinstance(model, Bachelier) else (60.0, 80.0, 100.0)
    ):
        o = VanillaOption(OptionKind.CALL, strike, 0.5)
        assert implied_vol(ENGINE.price(o, model), o, model) == pytest.approx(true_vol, rel=1e-9)


def test_prices_outside_the_bounds_are_refused() -> None:
    m = BlackScholes(100.0, 0.0, 0.2)
    call = VanillaOption(OptionKind.CALL, 90.0, 1.0)
    for bad in (9.99, 10.0, 100.0, 120.0):  # below intrinsic, at intrinsic, at or above S
        with pytest.raises(InvalidParameterError):
            implied_vol(bad, call, m)
    with pytest.raises(InvalidParameterError):
        implied_vol(1.0, VanillaOption(OptionKind.CALL, 90.0, 0.0), m)


def _b76(f: float, k: float, t: float, vol: float, call: bool) -> float:
    kind = OptionKind.CALL if call else OptionKind.PUT
    return ENGINE.price(VanillaOption(kind, k, t), Black76(forward=f, rate=0.0, vol=vol))


# --- vectorised Black-76 implied vol ------------------------------------------------------


def test_vectorised_implied_vol_recovers_known_vols_out_of_the_money() -> None:
    rng = np.random.default_rng(5)
    n = 3000
    f = 100.0
    k = f * np.exp(rng.uniform(-1.5, 1.5, n))
    t = rng.uniform(0.002, 3.0, n)
    vol = rng.uniform(0.03, 3.0, n)
    call = k >= f
    price = np.array([_b76(f, *a) for a in zip(k, t, vol, call, strict=True)])
    iv = black76_implied_vol(price, f, k, t, call, strict=False)
    assert np.isnan(iv[price == 0]).all()  # the price underflowed: no vol to find
    priced = price > 1e-280  # subnormal prices carry too few digits to pin the vol down
    np.testing.assert_allclose(iv[priced], vol[priced], rtol=0, atol=1e-10)


def test_vectorised_matches_the_scalar_solver_with_discounting_and_itm_quotes() -> None:
    f, r = 100.0, 0.04
    cases = [(80.0, 0.5, 0.3, True), (120.0, 1.0, 0.25, False), (100.0, 0.1, 0.6, True)]
    for k, t, vol, call in cases:
        kind = OptionKind.CALL if call else OptionKind.PUT
        opt, model = VanillaOption(kind, k, t), Black76(forward=f, rate=r, vol=vol)
        price = AnalyticEngine().price(opt, model)
        got = black76_implied_vol(price, f, k, t, call, discount=math.exp(-r * t))
        assert float(got) == pytest.approx(implied_vol(price, opt, model), abs=1e-11)


def test_vectorised_implied_vol_fails_loudly_or_returns_nan_outside_bounds() -> None:
    # a call priced below intrinsic value (F - K = 10)
    with pytest.raises(InvalidParameterError):
        black76_implied_vol([5.0, 12.0], 100.0, 90.0, 1.0, True)
    out = black76_implied_vol([5.0, 12.0], 100.0, 90.0, 1.0, True, strict=False)
    assert math.isnan(out[0]) and out[1] > 0
    with pytest.raises(InvalidParameterError):
        black76_implied_vol(1.0, 100.0, 100.0, 0.0, True)
