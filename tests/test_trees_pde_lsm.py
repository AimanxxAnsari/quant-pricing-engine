"""Trees, PDEs and Longstaff-Schwartz: agreement with the closed forms and with each other,
American exercise, and the convergence orders theory predicts."""

from __future__ import annotations

import numpy as np
import pytest

from quant_pricing import (
    Bachelier,
    Black76,
    BlackScholes,
    Exercise,
    Model,
    OptionKind,
    PricingEngine,
    VanillaOption,
)
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError
from quant_pricing.lsm import LongstaffSchwartzEngine
from quant_pricing.pde import PDEEngine
from quant_pricing.trees import BinomialEngine

CALL, PUT, AM = OptionKind.CALL, OptionKind.PUT, Exercise.AMERICAN
EXACT = AnalyticEngine()
LS = BlackScholes(spot=36.0, rate=0.06, vol=0.2)  # Longstaff and Schwartz (2001), Table 1
LS_PUT = VanillaOption(PUT, 40.0, 1.0, AM)
GRID_ENGINES: dict[str, PricingEngine] = {
    "tree": BinomialEngine(2000),
    "explicit": PDEEngine("explicit", 200, 2000),
    "implicit": PDEEngine("implicit", 800, 800),
    "crank-nicolson": PDEEngine("crank-nicolson", 800, 800),
}


@pytest.mark.parametrize("name", list(GRID_ENGINES))
@pytest.mark.parametrize("model", [BlackScholes(100.0, 0.05, 0.25, 0.02), Black76(80.0, 0.04, 0.3)],
                         ids=["BlackScholes", "Black76"])  # fmt: skip
@pytest.mark.parametrize("kind", [CALL, PUT])
@pytest.mark.parametrize("moneyness", [0.85, 1.0, 1.2])
def test_european_prices_match_the_closed_form(
    name: str, model: Model, kind: OptionKind, moneyness: float
) -> None:
    under = model.spot if isinstance(model, BlackScholes) else model.forward
    option = VanillaOption(kind, under * moneyness, 0.75)
    tol = 2e-3 if name in ("tree", "implicit") else 5e-4
    assert GRID_ENGINES[name].price(option, model) == pytest.approx(
        EXACT.price(option, model), abs=tol * under
    )


def test_american_put_agrees_across_tree_pde_and_lsm() -> None:
    tree = BinomialEngine(10_000).price(LS_PUT, LS)
    cn = PDEEngine("crank-nicolson", 3200, 3200).price(LS_PUT, LS)
    assert cn == pytest.approx(tree, abs=3e-4)
    lsm = LongstaffSchwartzEngine(n_paths=100_000, steps=50, seed=4).estimate(LS_PUT, LS)
    # 50 exercise dates (Bermudan) and a fitted rule can only lose value, a little
    assert tree - 0.03 < lsm.value < tree + 3 * lsm.std_error
    european = EXACT.price(VanillaOption(PUT, 40.0, 1.0), LS)
    assert tree > european + 0.6  # the early exercise premium is large here


@pytest.mark.parametrize("engine", [BinomialEngine(1000), PDEEngine("crank-nicolson", 800, 800)],
                         ids=["tree", "pde"])  # fmt: skip
def test_american_call_without_dividends_is_never_exercised_early(engine: PricingEngine) -> None:
    m = BlackScholes(100.0, 0.05, 0.3)
    am, eu = VanillaOption(CALL, 100.0, 1.0, AM), VanillaOption(CALL, 100.0, 1.0)
    assert engine.price(am, m) == pytest.approx(engine.price(eu, m), abs=1e-9)
    paying = BlackScholes(100.0, 0.05, 0.3, dividend=0.08)  # with a big dividend it can be
    assert engine.price(am, paying) > engine.price(eu, paying) + 0.05


def test_american_values_respect_their_bounds() -> None:
    for strike in (30.0, 36.0, 44.0, 60.0):
        am = BinomialEngine(800).price(VanillaOption(PUT, strike, 1.0, AM), LS)
        eu = EXACT.price(VanillaOption(PUT, strike, 1.0), LS)
        assert am >= max(strike - LS.spot, 0.0) - 1e-12
        assert am >= eu - 1e-3
    deep = BinomialEngine(800).price(VanillaOption(PUT, 60.0, 1.0, AM), LS)
    assert deep == pytest.approx(24.0)  # deep in the money: exercise at once


def _ratios(errors: list[float]) -> np.ndarray:
    e = np.array(errors)
    return e[:-1] / e[1:]


def test_crank_nicolson_is_second_order_and_implicit_first() -> None:
    eu = VanillaOption(PUT, 40.0, 1.0)
    exact = EXACT.price(eu, LS)
    sizes = (100, 200, 400, 800)
    cn = [abs(PDEEngine("crank-nicolson", n, n).price(eu, LS) - exact) for n in sizes]
    assert np.allclose(_ratios(cn), 4.0, atol=0.15)
    implicit_time = [
        abs(PDEEngine("implicit", 2000, n).price(eu, LS) - exact) for n in (20, 40, 80)
    ]
    assert np.allclose(_ratios(implicit_time), 2.0, atol=0.15)


def test_rannacher_start_restores_second_order_with_large_time_steps() -> None:
    m = BlackScholes(100.0, 0.05, 0.25)
    o = VanillaOption(CALL, 100.0, 0.5)
    exact = EXACT.price(o, m)
    plain = [abs(PDEEngine("crank-nicolson", 800, n, rannacher_steps=0).price(o, m) - exact)
             for n in (8, 16, 32)]  # fmt: skip
    smooth = [abs(PDEEngine("crank-nicolson", 800, n).price(o, m) - exact) for n in (8, 16, 32)]
    assert all(s < p / 5 for s, p in zip(smooth, plain, strict=True))
    assert np.all(_ratios(smooth) > 3.4)


def test_tree_error_is_first_order_on_average() -> None:
    eu = VanillaOption(PUT, 40.0, 1.0)
    exact = EXACT.price(eu, LS)
    n = np.array([100, 200, 400, 800, 1600])
    err = [abs(BinomialEngine(int(k)).price(eu, LS) - exact) for k in n]
    slope = np.polyfit(np.log(n), np.log(err), 1)[0]
    assert -1.4 < slope < -0.6


def test_exercise_boundary_rises_towards_the_strike_at_expiry() -> None:
    times, boundary = BinomialEngine(500).exercise_boundary(LS_PUT, LS)
    ok = ~np.isnan(boundary)
    assert ok[-50:].all()
    b = boundary[ok]
    assert np.all(b < 40.0) and b[-1] > 38.0  # just before expiry, exercise when barely ITM
    assert np.polyfit(times[ok], b, 1)[0] > 0  # the boundary rises as expiry approaches


def test_lsm_european_matches_and_seed_reproduces() -> None:
    eu = VanillaOption(PUT, 40.0, 1.0)
    est = LongstaffSchwartzEngine(50_000, 10, seed=3).estimate(eu, LS)
    assert est.within(EXACT.price(eu, LS), 4.0)
    a = LongstaffSchwartzEngine(20_000, 10, seed=3).price(LS_PUT, LS)
    assert a == LongstaffSchwartzEngine(20_000, 10, seed=3).price(LS_PUT, LS)


def test_bad_inputs_fail_loudly() -> None:
    with pytest.raises(InvalidParameterError):
        PDEEngine("explicit", 400, 50).price(VanillaOption(PUT, 40.0, 1.0), LS)
    with pytest.raises(InvalidParameterError):
        PDEEngine(space_steps=101)
    with pytest.raises(UnsupportedProductError):
        BinomialEngine().price(LS_PUT, Bachelier(36.0, 0.06, 7.0))
    with pytest.raises(InvalidParameterError):
        BinomialEngine().price(LS_PUT, BlackScholes(36.0, 0.06, 0.0))
    with pytest.raises(UnsupportedProductError):
        BinomialEngine().exercise_boundary(VanillaOption(CALL, 40.0, 1.0, AM), LS)
    for engine in (BinomialEngine(), PDEEngine(), LongstaffSchwartzEngine(1000, 5)):
        assert engine.price(VanillaOption(PUT, 40.0, 0.0, AM), LS) == 4.0


@pytest.mark.parametrize("vol", [0.05, 0.02, 0.01])
@pytest.mark.parametrize("kind", [OptionKind.CALL, PUT])
@pytest.mark.parametrize("strike", [30.0, 36.0, 40.0, 45.0])
def test_pde_at_low_vol_matches_the_closed_form(
    vol: float, kind: OptionKind, strike: float
) -> None:
    # Issue #5: at 1% vol, 6 standard deviations around the spot missed the strike and the
    # put came out at 0.955 instead of 1.671. The grid now widens to cover the strike.
    option, model = VanillaOption(kind, strike, 1.0), BlackScholes(36.0, 0.06, vol)
    exact = AnalyticEngine().price(option, model)
    assert PDEEngine(space_steps=160, time_steps=160).price(option, model) == pytest.approx(
        exact, abs=1e-3
    )


def test_pde_refuses_inputs_where_central_differences_oscillate() -> None:
    with pytest.raises(InvalidParameterError, match="oscillate"):
        PDEEngine(space_steps=40).price(
            VanillaOption(PUT, 40.0, 1.0), BlackScholes(36.0, 0.06, 0.005)
        )
