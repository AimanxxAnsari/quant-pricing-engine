"""Exposure simulation: exact moments, the swap's value today, the E[D V] identity, EE* equal to
Jamshidian swaptions at reset dates, and netting."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import BusinessDay, Calendar
from quant_pricing.rates.curve import Interpolation
from quant_pricing.rates.hull_white import HullWhite
from quant_pricing.rates.instruments import OisSwap
from quant_pricing.rates.risk import CurveBuilder, SwapPosition
from quant_pricing.rates.schedule import add_tenor
from quant_pricing.xva.exposure import (
    Paths,
    SimSwap,
    build_grid,
    profiles,
    remaining_value,
    sim_swap,
    simulate,
    swap_values,
)

UK = Calendar("UK")
CD = dt.date(2026, 11, 27)
OIS = {"1M": 0.0405, "3M": 0.0420, "6M": 0.0440, "1Y": 0.0465, "2Y": 0.0478, "3Y": 0.0475,
       "5Y": 0.0470, "7Y": 0.0472, "10Y": 0.0480, "15Y": 0.0495, "20Y": 0.0500}  # fmt: skip
BUILDER = CurveBuilder(CD, tuple(OisSwap(CD, t, r, UK) for t, r in OIS.items()),
                       Interpolation.MONOTONE_CONVEX)  # fmt: skip
CURVE = BUILDER.build()
DF = BUILDER.df(CURVE)
MODEL = HullWhite(CURVE, 0.03, 0.01)
PATHS = 60_000
PAYER = SwapPosition(OisSwap(CD, "10Y", 0.048, UK), 1e7)
SW = sim_swap(PAYER, CD)
GRID = build_grid(np.arange(1, 121) / 12, [SW])


@pytest.fixture(scope="module")
def sim_and_values() -> tuple[Paths, np.ndarray]:
    sim = simulate(MODEL, GRID, PATHS, 1)
    return sim, swap_values(MODEL, SW, sim)


def test_value_today_is_the_curve_price(sim_and_values: tuple[Paths, np.ndarray]) -> None:
    _, v = sim_and_values
    assert np.allclose(v[:, 0], PAYER.pv(DF), atol=1e-6)


def test_discount_factors_are_unbiased(sim_and_values: tuple[Paths, np.ndarray]) -> None:
    sim, _ = sim_and_values
    for t in (1.0, 5.0, 9.5):
        k = int(np.argmin(np.abs(GRID - t)))
        d = np.exp(sim.log_disc[:, k]) / MODEL.p0(float(GRID[k]))
        assert abs(d.mean() - 1) < 4 * d.std() / math.sqrt(d.size)


def test_discounted_value_is_the_remaining_cash_flows(
    sim_and_values: tuple[Paths, np.ndarray],
) -> None:
    sim, v = sim_and_values
    disc = np.exp(sim.log_disc)
    for t in (0.5, 2.6, 5.0, 8.3):  # inside periods and on reset dates
        k = int(np.argmin(np.abs(GRID - t)))
        dv = disc[:, k] * v[:, k]
        exact = remaining_value(MODEL, SW, float(GRID[k]))
        assert abs(dv.mean() - exact) < 4 * dv.std() / math.sqrt(dv.size)


def test_discounted_ee_at_reset_dates_is_a_swaption(
    sim_and_values: tuple[Paths, np.ndarray],
) -> None:
    sim, v = sim_and_values
    prof = profiles(v, sim)
    disc = np.exp(sim.log_disc)
    for j in (2, 5, 8):
        t = SW.starts[j]
        k = int(np.argmin(np.abs(GRID - t)))
        rest = (np.array(SW.ends[j:]), np.array(SW.accruals[j:]))
        payer = 1e7 * MODEL.swaption(t, *rest, SW.rate, True)
        receiver = 1e7 * MODEL.swaption(t, *rest, SW.rate, False)
        assert abs(prof.ee_disc[k] - payer) < 4 * prof.ee_disc_se[k]
        neg = disc[:, k] * np.maximum(-v[:, k], 0.0)
        assert abs(neg.mean() - receiver) < 4 * neg.std() / math.sqrt(neg.size)


def test_netting_and_offsetting_swaps() -> None:
    receiver = sim_swap(SwapPosition(PAYER.swap, 1e7, payer=False), CD)
    five = sim_swap(SwapPosition(OisSwap(CD, "5Y", 0.047, UK), 5e6, payer=False), CD)
    grid = build_grid(np.arange(1, 121) / 12, [SW, five])
    sim = simulate(MODEL, grid, 20_000, 2)
    a, b = swap_values(MODEL, SW, sim), swap_values(MODEL, receiver, sim)
    assert np.allclose(a + b, 0.0, atol=1e-6)  # a swap and its mirror net to nothing
    c = swap_values(MODEL, five, sim)
    net, gross = profiles(a + c, sim), profiles(a, sim).ee + profiles(c, sim).ee
    assert np.all(net.ee <= gross + 1e-6)  # netting never adds exposure
    assert net.ee[60] < 0.9 * gross[60]  # and here it saves a lot


def test_forward_start_is_worthless_after_maturity_and_quantiles() -> None:
    start = UK.adjust(add_tenor(CD, "2Y"), BusinessDay.MODIFIED_FOLLOWING)
    fwd = sim_swap(SwapPosition(OisSwap(start, "3Y", 0.05, UK), 1e6), CD)
    grid = build_grid(np.arange(1, 73) / 12, [fwd])
    sim = simulate(MODEL, grid, 5_000, 3)
    v = swap_values(MODEL, fwd, sim)
    assert np.all(v[:, grid >= fwd.maturity] == 0.0)
    low, high = profiles(v, sim, 0.90), profiles(v, sim, 0.99)
    assert np.all(high.pfe >= low.pfe)  # a higher quantile never gives a lower PFE
    assert np.all(low.ee >= 0) and np.all(low.ene >= 0)


def test_validation() -> None:
    with pytest.raises(InvalidParameterError, match="start at 0"):
        simulate(MODEL, np.array([0.5, 1.0]), 10, 1)
    with pytest.raises(InvalidParameterError):
        SimSwap((1.0,), (0.5,), (0.5,), 0.04, 1.0)
    with pytest.raises(InvalidParameterError, match="quantile"):
        sim = simulate(MODEL, np.array([0.0, 1.0]), 10, 1)
        profiles(np.zeros((10, 2)), sim, 1.5)
