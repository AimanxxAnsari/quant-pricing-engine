"""Asian options: geometric closed forms and Levy against QuantLib, arithmetic Monte Carlo with
the geometric control variate, limits."""

from __future__ import annotations

import itertools
import math

import pytest
import QuantLib as ql

from quant_pricing.analytic import black76_value
from quant_pricing.core import BlackScholes, OptionKind
from quant_pricing.errors import InvalidParameterError
from quant_pricing.exotics.asian import (
    AsianOption,
    geometric_continuous_price,
    geometric_price,
    levy_price,
    monte_carlo,
)

MODEL = BlackScholes(100.0, 0.05, 0.25, 0.02)
DAYS = [30 * (i + 1) for i in range(12)]
T = DAYS[-1] / 365
TODAY = ql.Date(1, 1, 2026)


def _option(kind: OptionKind, k: float) -> AsianOption:
    return AsianOption(kind, k, T, tuple(d / 365 for d in DAYS))


def _process() -> ql.BlackScholesMertonProcess:
    ql.Settings.instance().evaluationDate = TODAY
    dc = ql.Actual365Fixed()
    return ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(MODEL.spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, MODEL.dividend, dc, ql.Continuous)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, MODEL.rate, dc, ql.Continuous)),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(TODAY, ql.NullCalendar(), MODEL.vol, dc)
        ),
    )


def _ql(kind: OptionKind, k: float, average: object, engine: object,
        continuous: bool = False) -> float:  # fmt: skip
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if kind is OptionKind.CALL else ql.Option.Put, k)
    ex = ql.EuropeanExercise(TODAY + DAYS[-1])
    if continuous:
        opt = ql.ContinuousAveragingAsianOption(average, payoff, ex)
    else:
        start = 1.0 if average == ql.Average.Geometric else 0.0
        opt = ql.DiscreteAveragingAsianOption(average, start, 0, [TODAY + d for d in DAYS],
                                              payoff, ex)  # fmt: skip
    opt.setPricingEngine(engine)
    return float(opt.NPV())


CASES = list(itertools.product(OptionKind, (90.0, 100.0, 110.0)))


@pytest.mark.parametrize(("kind", "k"), CASES)
def test_geometric_closed_forms_equal_quantlib(kind: OptionKind, k: float) -> None:
    proc = _process()
    o = _option(kind, k)
    discrete_engine = ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(proc)
    continuous_engine = ql.AnalyticContinuousGeometricAveragePriceAsianEngine(proc)
    disc = _ql(kind, k, ql.Average.Geometric, discrete_engine)
    cont = _ql(kind, k, ql.Average.Geometric, continuous_engine, continuous=True)
    assert geometric_price(o, MODEL) == pytest.approx(disc, abs=1e-12)
    assert geometric_continuous_price(o, MODEL) == pytest.approx(cont, abs=1e-12)


@pytest.mark.parametrize(("kind", "k"), CASES)
def test_levy_equals_quantlib_turnbull_wakeman(kind: OptionKind, k: float) -> None:
    tw = _ql(kind, k, ql.Average.Arithmetic, ql.TurnbullWakemanAsianEngine(_process()))
    assert levy_price(_option(kind, k), MODEL) == pytest.approx(tw, abs=1e-12)


def test_controlled_monte_carlo_agrees_with_quantlib_monte_carlo() -> None:
    o = _option(OptionKind.CALL, 100.0)
    ours = monte_carlo(o, MODEL, 100_000, 3)
    engine = ql.MCDiscreteArithmeticAPEngine(_process(), "pseudorandom", requiredSamples=200_000,
                                            seed=42, controlVariate=True)  # fmt: skip
    payoff = ql.PlainVanillaPayoff(ql.Option.Call, 100.0)
    opt = ql.DiscreteAveragingAsianOption(ql.Average.Arithmetic, 0.0, 0,
                                          [TODAY + d for d in DAYS], payoff,
                                          ql.EuropeanExercise(TODAY + DAYS[-1]))  # fmt: skip
    opt.setPricingEngine(engine)
    theirs, their_se = opt.NPV(), opt.errorEstimate()
    gap = abs(ours.controlled.value - theirs)
    assert gap < 4 * math.hypot(ours.controlled.std_error, their_se)


@pytest.mark.parametrize(("kind", "k"), CASES)
def test_control_variate_is_unbiased_and_cuts_variance(kind: OptionKind, k: float) -> None:
    res = monte_carlo(_option(kind, k), MODEL, 50_000, 9)
    assert abs(res.controlled.value - res.plain.value) < 4 * res.plain.std_error
    assert res.variance_ratio > 100


def test_one_fixing_at_expiry_is_a_vanilla() -> None:
    o = AsianOption(OptionKind.PUT, 95.0, 1.0, (1.0,))
    vanilla = black76_value(-1, MODEL.forward(1.0), 95.0, 1.0, MODEL.vol, MODEL.discount(1.0))
    assert geometric_price(o, MODEL) == pytest.approx(vanilla, rel=1e-13)
    assert levy_price(o, MODEL) == pytest.approx(vanilla, rel=1e-13)


def test_many_fixings_tend_to_continuous_averaging() -> None:
    gaps = []
    for n in (100, 1000):
        o = AsianOption.equally_spaced(OptionKind.CALL, 100.0, 1.0, n)
        gaps.append(abs(geometric_price(o, MODEL) - geometric_continuous_price(o, MODEL)))
    assert gaps[1] < gaps[0] / 5 and gaps[1] < 5e-3


def test_averaging_lowers_the_price() -> None:
    o = _option(OptionKind.CALL, 100.0)
    vanilla = black76_value(1, MODEL.forward(T), 100.0, T, MODEL.vol, MODEL.discount(T))
    # the geometric average is below the arithmetic (AM-GM), and both below the vanilla
    assert geometric_price(o, MODEL) < monte_carlo(o, MODEL, 20_000, 1).controlled.value < vanilla


def test_batches_do_not_change_the_answer() -> None:
    o = _option(OptionKind.CALL, 105.0)
    a = monte_carlo(o, MODEL, 30_000, 4, batch=30_000)
    b = monte_carlo(o, MODEL, 30_000, 4, batch=4_000)
    assert a.controlled.value == pytest.approx(b.controlled.value, rel=1e-12)


def test_validation() -> None:
    with pytest.raises(InvalidParameterError, match="fixings"):
        AsianOption(OptionKind.CALL, 100.0, 1.0, (0.5, 0.4))
    with pytest.raises(InvalidParameterError, match="fixings"):
        AsianOption(OptionKind.CALL, 100.0, 1.0, (0.5, 1.5))
    with pytest.raises(InvalidParameterError, match="positive"):
        AsianOption(OptionKind.CALL, 0.0, 1.0, (1.0,))
    with pytest.raises(InvalidParameterError, match="one fixing"):
        AsianOption.equally_spaced(OptionKind.CALL, 100.0, 1.0, 0)
