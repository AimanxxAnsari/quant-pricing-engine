"""Barrier options: closed forms against QuantLib, parity, limits, PDE and Monte Carlo."""

from __future__ import annotations

import itertools

import pytest
import QuantLib as ql

from quant_pricing.core import BlackScholes, OptionKind
from quant_pricing.errors import InvalidParameterError
from quant_pricing.exotics.barrier import (
    BarrierOption,
    Direction,
    Knock,
    closed_form,
    discrete_bgk,
    monte_carlo,
    pde,
    vanilla,
)

MODEL = BlackScholes(100.0, 0.05, 0.25, 0.02)
CASES = [
    BarrierOption(kind, k, 1.0, 85.0 if d is Direction.DOWN else 115.0, d, kn)
    for kind, d, kn, k in itertools.product(OptionKind, Direction, Knock, (90.0, 110.0))
]


def _ql_price(o: BarrierOption, m: BlackScholes) -> float:
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    proc = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(m.spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, m.dividend, dc, ql.Continuous)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, m.rate, dc, ql.Continuous)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), m.vol, dc)),
    )
    kind = {
        (Direction.DOWN, Knock.IN): ql.Barrier.DownIn,
        (Direction.UP, Knock.IN): ql.Barrier.UpIn,
        (Direction.DOWN, Knock.OUT): ql.Barrier.DownOut,
        (Direction.UP, Knock.OUT): ql.Barrier.UpOut,
    }[(o.direction, o.knock)]
    payoff = ql.PlainVanillaPayoff(
        ql.Option.Call if o.kind is OptionKind.CALL else ql.Option.Put, o.strike
    )
    opt = ql.BarrierOption(kind, o.barrier, 0.0, payoff, ql.EuropeanExercise(today + 365))
    opt.setPricingEngine(ql.AnalyticBarrierEngine(proc))
    return float(opt.NPV())


@pytest.mark.parametrize("o", CASES, ids=lambda o: f"{o.kind}-{o.direction}-{o.knock}-{o.strike}")
def test_closed_form_equals_quantlib(o: BarrierOption) -> None:
    assert closed_form(o, MODEL) == pytest.approx(_ql_price(o, MODEL), abs=1e-12)


@pytest.mark.parametrize("o", CASES[::2], ids=lambda o: f"{o.kind}-{o.direction}-{o.knock}")
def test_in_plus_out_is_the_vanilla(o: BarrierOption) -> None:
    for k in (80.0, 100.0, 120.0):
        pair = [BarrierOption(o.kind, k, 1.0, o.barrier, o.direction, kn) for kn in Knock]
        assert sum(closed_form(x, MODEL) for x in pair) == pytest.approx(
            vanilla(pair[0], MODEL), abs=1e-12
        )


def test_limits() -> None:
    # already past the barrier: out is worth nothing, in is the vanilla
    o = BarrierOption(OptionKind.CALL, 100.0, 1.0, 105.0, Direction.DOWN, Knock.OUT)
    assert closed_form(o, MODEL) == 0.0
    i = BarrierOption(OptionKind.CALL, 100.0, 1.0, 105.0, Direction.DOWN, Knock.IN)
    assert closed_form(i, MODEL) == vanilla(i, MODEL)
    # a barrier far away never matters
    far = BarrierOption(OptionKind.PUT, 100.0, 1.0, 1e-3, Direction.DOWN, Knock.OUT)
    assert closed_form(far, MODEL) == pytest.approx(vanilla(far, MODEL), rel=1e-12)
    # the BGK shift is beta sigma sqrt(T/m), so the gap to continuous falls like 1/sqrt(m)
    d = BarrierOption(OptionKind.CALL, 100.0, 1.0, 90.0, Direction.DOWN, Knock.OUT)
    gaps = [discrete_bgk(d, MODEL, m) - closed_form(d, MODEL) for m in (10**6, 10**8)]
    assert gaps[1] / gaps[0] == pytest.approx(0.1, rel=1e-3)
    # fewer checks means fewer knock-outs: the discrete knock-out is worth more
    assert discrete_bgk(d, MODEL, 12) > discrete_bgk(d, MODEL, 252) > closed_form(d, MODEL)


@pytest.mark.parametrize("o", CASES, ids=lambda o: f"{o.kind}-{o.direction}-{o.knock}-{o.strike}")
def test_pde_agrees_with_the_closed_form(o: BarrierOption) -> None:
    assert pde(o, MODEL) == pytest.approx(closed_form(o, MODEL), abs=5e-4)


def test_pde_converges() -> None:
    o = BarrierOption(OptionKind.CALL, 100.0, 1.0, 90.0, Direction.DOWN, Knock.OUT)
    exact = closed_form(o, MODEL)
    errs = [abs(pde(o, MODEL, n, n) - exact) for n in (100, 200, 400)]
    assert errs[2] < errs[1] < errs[0]


@pytest.mark.parametrize("direction", list(Direction))
def test_bridge_monte_carlo_prices_continuous_monitoring(direction: Direction) -> None:
    h = 90.0 if direction is Direction.DOWN else 120.0
    o = BarrierOption(OptionKind.CALL, 100.0, 1.0, h, direction, Knock.OUT)
    est = monte_carlo(o, MODEL, 52, 100_000, 7, continuous=True)
    assert est.within(closed_form(o, MODEL))
    # knock-in by parity on the same paths
    i = BarrierOption(OptionKind.CALL, 100.0, 1.0, h, direction, Knock.IN)
    assert monte_carlo(i, MODEL, 52, 100_000, 7, continuous=True).within(closed_form(i, MODEL))


def test_discrete_monte_carlo_matches_bgk_where_bgk_is_accurate() -> None:
    o = BarrierOption(OptionKind.CALL, 100.0, 1.0, 90.0, Direction.DOWN, Knock.OUT)
    est = monte_carlo(o, MODEL, 252, 100_000, 3, continuous=False)
    assert est.within(discrete_bgk(o, MODEL, 252))
    # and it is clearly above the continuous price: the monitoring bias is real
    assert est.value - closed_form(o, MODEL) > 4 * est.std_error


def test_batches_do_not_change_the_answer() -> None:
    o = BarrierOption(OptionKind.PUT, 100.0, 1.0, 90.0, Direction.DOWN, Knock.IN)
    a = monte_carlo(o, MODEL, 20, 30_000, 5, continuous=True, batch=30_000)
    b = monte_carlo(o, MODEL, 20, 30_000, 5, continuous=True, batch=7_000)
    assert a.value == pytest.approx(b.value, rel=1e-12)


def test_validation() -> None:
    with pytest.raises(InvalidParameterError):
        BarrierOption(OptionKind.CALL, 100.0, 0.0, 90.0, Direction.DOWN, Knock.OUT)
    with pytest.raises(InvalidParameterError):
        BarrierOption(OptionKind.CALL, -1.0, 1.0, 90.0, Direction.DOWN, Knock.OUT)
    o = BarrierOption(OptionKind.CALL, 100.0, 1.0, 90.0, Direction.DOWN, Knock.OUT)
    with pytest.raises(InvalidParameterError, match="volatility"):
        closed_form(o, BlackScholes(100.0, 0.05, 0.0))
    with pytest.raises(InvalidParameterError, match="monitoring"):
        discrete_bgk(o, MODEL, 0)
