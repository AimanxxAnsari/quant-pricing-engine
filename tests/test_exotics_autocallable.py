"""Autocallable: payment rules on handmade paths, static replication under Black-Scholes, Heston
and local vol, model limits on many dates, fair coupon, and delta estimators."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from quant_pricing.analytic import black76_value
from quant_pricing.errors import InvalidParameterError
from quant_pricing.exotics.autocallable import (
    Autocallable,
    bs_deltas,
    bs_normals,
    bs_performance,
    cashflows,
    static_price,
)
from quant_pricing.heston import Heston, HestonParams, cos_prices
from quant_pricing.heston_mc import log_forward_paths
from quant_pricing.local_vol import SsviTimeSurface, log_moneyness_paths
from quant_pricing.ssvi import SsviSurface

T = 0.75
ONE = Autocallable((T,), coupon_barrier=0.7, knock_in=0.6)
MONTHLY = Autocallable(tuple((i + 1) / 12 for i in range(9)))
COUPON = 0.05
PATHS = 100_000


def test_payments_on_handmade_paths() -> None:
    note = Autocallable((1.0, 2.0, 3.0), autocall=1.0, coupon_barrier=0.7, knock_in=0.6)
    perf = np.array([
        [1.10, 0.50, 0.50],  # called at the first date with its coupon
        [0.65, 0.80, 0.90],  # misses one coupon, then pays two (memory) and one more
        [0.50, 0.50, 0.55],  # never pays; knocked in at maturity, repays 0.55
        [0.80, 1.20, 0.10],  # coupon, then called at the second date with a coupon
        [0.60, 0.60, 0.65],  # no coupons, above the knock-in: repays 1
    ])  # fmt: skip
    c = cashflows(note, perf)
    np.testing.assert_allclose(c.redemption, [1.0, 1.0, 0.55, 1.0, 1.0])
    np.testing.assert_allclose(c.coupons, [1, 3, 0, 2, 0])
    np.testing.assert_array_equal(c.ended, [0, 2, 2, 1, 2])
    np.testing.assert_array_equal(c.knocked_in, [False, False, True, False, False])
    plain = cashflows(Autocallable((1.0, 2.0, 3.0), memory=False), perf)
    np.testing.assert_allclose(plain.coupons, [1, 2, 0, 2, 0])


def _bs_static(vol: float) -> float:
    sd = vol * math.sqrt(T)

    def digital(k: float) -> float:
        return float(norm.cdf((-math.log(k) - 0.5 * sd * sd) / sd))

    def put(k: float) -> float:
        return black76_value(-1, 1.0, k, T, vol, 1.0)

    return static_price(ONE, COUPON, digital, put)


def test_black_scholes_matches_its_static_replication() -> None:
    c = cashflows(ONE, bs_performance(ONE, 1.0, 0.5, bs_normals(ONE, PATHS, 1)))
    price, se = c.price(COUPON)
    assert abs(price - _bs_static(0.5)) < 4 * se


def test_heston_paths_match_cos_static_replication() -> None:
    p = HestonParams(0.25, 10.0, 0.25, 3.0, -0.4)  # made-up: fast mean reversion, high vol of vol
    m = Heston(1.0, 0.0, p)
    h = 1e-4

    def put(k: float) -> float:
        return float(cos_prices(m, [k], T, False)[0])

    def digital(k: float) -> float:  # P(R >= k) = 1 - P(R < k) = 1 - dPut/dk
        return 1.0 - (put(k + h) - put(k - h)) / (2 * h)

    x = log_forward_paths(p, np.array([T]), 100, PATHS, 2)
    price, se = cashflows(ONE, np.exp(x)).price(COUPON)
    assert abs(price - static_price(ONE, COUPON, digital, put)) < 4 * se


SKEWED = SsviTimeSurface(
    SsviSurface(
        rho=-0.3, eta=1.0, gamma=0.4, expiry=(0.25, 0.5, 1.0), theta=(0.0625, 0.12, 0.23)
    )  # fmt: skip
)


def test_local_vol_paths_match_the_surface_static_replication() -> None:
    h = 1e-4

    def call(k: float) -> float:
        w = float(SKEWED.derivs(np.array([math.log(k)]), T)[0][0])
        return black76_value(1, 1.0, k, T, math.sqrt(w / T), 1.0)

    def put(k: float) -> float:
        return call(k) - (1.0 - k)

    def digital(k: float) -> float:
        return -(call(k + h) - call(k - h)) / (2 * h)

    x = log_moneyness_paths(SKEWED, [T], 100, PATHS, 3)
    price, se = cashflows(ONE, np.exp(x)).price(COUPON)
    assert abs(price - static_price(ONE, COUPON, digital, put)) < 4 * se


def test_both_path_models_reduce_to_black_scholes_on_many_dates() -> None:
    vol = 0.5
    times = np.asarray(MONTHLY.observations)
    bs_paths = bs_performance(MONTHLY, 1.0, vol, bs_normals(MONTHLY, PATHS, 4))
    bs, bs_se = cashflows(MONTHLY, bs_paths).price(0.02)
    # Heston with almost no vol of variance and v0 = theta is Black-Scholes
    nearly_bs = HestonParams(vol**2, 2.0, vol**2, 1e-3, 0.0)
    hx = log_forward_paths(nearly_bs, times, 100, PATHS, 5)
    h, h_se = cashflows(MONTHLY, np.exp(hx)).price(0.02)
    assert abs(h - bs) < 4 * math.hypot(h_se, bs_se)
    # an SSVI surface with almost no smile and total variance vol^2 T is Black-Scholes too
    flat = SsviTimeSurface(SsviSurface(rho=0.0, eta=1e-6, gamma=0.5, expiry=(1.0,),
                                       theta=(vol**2,)))  # fmt: skip
    lx = log_moneyness_paths(flat, times, 100, PATHS, 6)
    lv, lv_se = cashflows(MONTHLY, np.exp(lx)).price(0.02)
    assert abs(lv - bs) < 4 * math.hypot(lv_se, bs_se)


def test_fair_coupon_prices_the_note_at_par() -> None:
    c = cashflows(MONTHLY, bs_performance(MONTHLY, 1.0, 0.5, bs_normals(MONTHLY, PATHS, 7)))
    assert c.price(c.fair_coupon())[0] == pytest.approx(1.0, abs=1e-12)
    summary = c.summary(9, MONTHLY.observations)
    assert sum(summary["call_probability"]) + summary["to_maturity"] == pytest.approx(1.0)
    assert 0 < summary["expected_life"] <= MONTHLY.maturity


def test_unreachable_barriers_give_back_the_notional() -> None:
    note = Autocallable((0.5, 1.0), autocall=1e9, coupon_barrier=1e9, knock_in=1e-9)
    c = cashflows(note, bs_performance(note, 1.0, 0.8, bs_normals(note, 1000, 8)))
    assert c.price(0.1) == (1.0, 0.0)


def test_pathwise_delta_misses_the_jumps() -> None:
    d = bs_deltas(MONTHLY, 0.02, 0.5, 200_000, 3)
    (b, b_se), (lr, lr_se), (pw, pw_se) = d["bump"], d["likelihood_ratio"], d["pathwise"]
    assert abs(b - lr) < 4 * math.hypot(b_se, lr_se)
    assert b - pw > 10 * math.hypot(b_se, pw_se)  # the digital part is most of the delta


def test_validation() -> None:
    with pytest.raises(InvalidParameterError):
        Autocallable((0.5, 0.4))
    with pytest.raises(InvalidParameterError):
        Autocallable((1.0,), knock_in=0.0)
    with pytest.raises(InvalidParameterError, match="shape"):
        cashflows(MONTHLY, np.ones((3, 2)))
    with pytest.raises(InvalidParameterError, match="single observation"):
        static_price(MONTHLY, 0.0, lambda k: 0.0, lambda k: 0.0)
