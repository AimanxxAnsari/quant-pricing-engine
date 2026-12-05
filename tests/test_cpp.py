"""The C++ core against the Python reference: same numbers, same errors."""

from __future__ import annotations

import math

import numpy as np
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
    cpp,
)
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.cpp import CppAnalyticEngine
from quant_pricing.errors import (
    InvalidParameterError,
    InvalidVolatilityError,
    PricingError,
    UnsupportedProductError,
)
from quant_pricing.heston import Heston, HestonCOSEngine, HestonParams, cos_prices

PY, CPP = AnalyticEngine(), CppAnalyticEngine()
FIELDS = ("price", "delta", "gamma", "vega", "theta", "rho")


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


@settings(max_examples=300, deadline=None)
@given(
    spot=st.floats(1.0, 500.0),
    moneyness=st.floats(0.3, 3.0),
    expiry=st.floats(0.01, 5.0),
    rate=st.floats(-0.02, 0.15),
    dividend=st.floats(0.0, 0.08),
    vol=st.floats(0.01, 1.5),
    kind=st.sampled_from([OptionKind.CALL, OptionKind.PUT]),
)
def test_black_scholes_prices_and_greeks_match_python(
    spot: float, moneyness: float, expiry: float, rate: float, dividend: float, vol: float,
    kind: OptionKind,
) -> None:  # fmt: skip
    option = VanillaOption(kind, spot * moneyness, expiry)
    model = BlackScholes(spot, rate, vol, dividend)
    assert _same(CPP.price(option, model), PY.price(option, model))
    g_cpp, g_py = CPP.greeks(option, model), PY.greeks(option, model)
    for f in FIELDS:
        assert _same(getattr(g_cpp, f), getattr(g_py, f)), f


@pytest.mark.parametrize(
    "model", [Black76(80.0, 0.04, 0.35), Bachelier(-5.0, 0.02, 20.0)], ids=["Black76", "Bachelier"]
)
@pytest.mark.parametrize("strike", [-20.0, 60.0, 80.0, 100.0])
@pytest.mark.parametrize("kind", [OptionKind.CALL, OptionKind.PUT])
def test_forward_models_match_python(model: Model, strike: float, kind: OptionKind) -> None:
    if isinstance(model, Black76) and strike <= 0:
        return
    option = VanillaOption(kind, strike, 0.6)
    g_cpp, g_py = CPP.greeks(option, model), PY.greeks(option, model)
    for f in FIELDS:
        assert _same(getattr(g_cpp, f), getattr(g_py, f)), f
    assert _same(CPP.price(option, model), PY.price(option, model))


def test_edge_cases_match_python() -> None:
    m = BlackScholes(100.0, 0.05, 0.25)
    for option, model in [
        (VanillaOption(OptionKind.CALL, 90.0, 0.0), m),
        (VanillaOption(OptionKind.CALL, 90.0, 1.0), BlackScholes(100.0, 0.05, 0.0)),
        (VanillaOption(OptionKind.CALL, 1e6, 1.0), m),
        (VanillaOption(OptionKind.PUT, 1e-6, 1.0), m),
    ]:
        assert _same(CPP.price(option, model), PY.price(option, model))


def test_cpp_errors_arrive_as_the_python_classes() -> None:
    m = BlackScholes(100.0, 0.05, 0.25)
    with pytest.raises(InvalidParameterError):
        CPP.price(VanillaOption(OptionKind.CALL, 0.0, 1.0), m)  # thrown in C++
    with pytest.raises(InvalidParameterError):
        CPP.greeks(VanillaOption(OptionKind.CALL, 100.0, 0.0), m)
    with pytest.raises(UnsupportedProductError):
        CPP.price(VanillaOption(OptionKind.PUT, 100.0, 1.0, Exercise.AMERICAN), m)
    from quant_pricing import _cpp

    with pytest.raises(InvalidVolatilityError):
        _cpp.black_scholes_price(_cpp.OptionKind.CALL, 100.0, 100.0, 1.0, 0.0, 0.0, -0.1)
    with pytest.raises(PricingError):
        _cpp.black76_price(_cpp.OptionKind.CALL, -1.0, 100.0, 1.0, 0.0, 0.2)


# ---------------------------------------------------------------- random numbers, Monte Carlo


def test_pcg64_matches_numpy_bit_for_bit() -> None:
    import numpy as np

    from quant_pricing import _cpp

    bg = np.random.PCG64(12345)
    st = bg.state["state"]
    state, inc = int(st["state"]), int(st["inc"])
    expected = [int(v) for v in bg.random_raw(1000)]
    mask = (1 << 64) - 1
    got = _cpp.pcg64_raw(state >> 64, state & mask, inc >> 64, inc & mask, 1000)
    assert got == expected


def test_inverse_normal_matches_scipy() -> None:
    import numpy as np
    from scipy.special import ndtri

    from quant_pricing import _cpp

    ps = np.concatenate([np.logspace(-300, -1, 200), np.linspace(0.01, 0.99, 199)])
    ps = np.concatenate([ps, 1 - ps[ps < 0.5][ps[ps < 0.5] > 1e-15]])
    for p in ps:
        x = _cpp.inverse_normal_cdf(float(p))
        assert math.isclose(x, float(ndtri(p)), rel_tol=1e-14, abs_tol=1e-15), p


@pytest.mark.parametrize(
    "model",
    [BlackScholes(100.0, 0.05, 0.2, 0.01), Bachelier(-5.0, 0.02, 20.0)],
    ids=["BlackScholes", "Bachelier"],
)
@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("control", [False, True])
def test_monte_carlo_on_the_same_normals_matches_python(
    model: Model, antithetic: bool, control: bool
) -> None:
    from quant_pricing import _cpp
    from quant_pricing.cpp import _dynamics
    from quant_pricing.montecarlo import MonteCarloEngine, forward_and_vol
    from quant_pricing.paths import normals

    n, seed = 50_000, 9
    strike = 105.0 if isinstance(model, BlackScholes) else -2.0
    option = VanillaOption(OptionKind.CALL, strike, 0.75)
    py = MonteCarloEngine(n, seed, antithetic=antithetic, control_variate=control).estimate(
        option, model
    )
    z = normals(n // 2 if antithetic else n, 1, seed)[:, 0]
    f, vol = forward_and_vol(model, option.expiry)
    cpp = _cpp.mc_european_from_normals(
        _cpp.OptionKind.CALL,
        f,
        strike,
        option.expiry,
        vol,
        model.discount(option.expiry),
        _dynamics(model),
        z,
        antithetic,
        control,
    )
    # not bit for bit: NumPy sums pairwise, the C++ loop sums in order
    assert math.isclose(cpp.value, py.value, rel_tol=1e-12, abs_tol=1e-13)
    assert math.isclose(cpp.std_error, py.std_error, rel_tol=1e-9, abs_tol=1e-13)


def test_cpp_monte_carlo_engine_is_unbiased_and_reproducible() -> None:
    from quant_pricing.cpp import CppMonteCarloEngine

    model = BlackScholes(100.0, 0.05, 0.2, 0.01)
    for kind in (OptionKind.CALL, OptionKind.PUT):
        option = VanillaOption(kind, 95.0, 0.5)
        for flags in ({}, {"antithetic": True, "control_variate": True}):
            est = CppMonteCarloEngine(200_000, 5, **flags).estimate(option, model)
            assert est.within(PY.price(option, model), 4.0)
    o = VanillaOption(OptionKind.CALL, 95.0, 0.5)
    assert CppMonteCarloEngine(seed=3).price(o, model) == CppMonteCarloEngine(seed=3).price(
        o, model
    )
    with pytest.raises(InvalidParameterError):
        CppMonteCarloEngine(n_paths=1001, antithetic=True).price(o, model)


# ---------------------------------------------------------------- tree, PDE, Longstaff-Schwartz

AM = Exercise.AMERICAN
LS = BlackScholes(spot=36.0, rate=0.06, vol=0.2)  # Longstaff and Schwartz (2001), Table 1


@pytest.mark.parametrize(
    "model",
    [BlackScholes(100.0, 0.05, 0.25, 0.02), Black76(80.0, 0.04, 0.3)],
    ids=["BlackScholes", "Black76"],
)
@pytest.mark.parametrize("exercise", [Exercise.EUROPEAN, AM])
@pytest.mark.parametrize("kind", [OptionKind.CALL, OptionKind.PUT])
@pytest.mark.parametrize("moneyness", [0.85, 1.0, 1.2])
def test_grids_match_their_python_twins(
    model: Model, exercise: Exercise, kind: OptionKind, moneyness: float
) -> None:
    from quant_pricing.cpp import CppBinomialEngine, CppPDEEngine
    from quant_pricing.pde import PDEEngine
    from quant_pricing.trees import BinomialEngine

    under = model.spot if isinstance(model, BlackScholes) else model.forward
    option = VanillaOption(kind, under * moneyness, 0.75, exercise)
    tree_py, tree_cpp = (
        BinomialEngine(500).price(option, model),
        CppBinomialEngine(500).price(option, model),
    )
    assert math.isclose(tree_cpp, tree_py, rel_tol=1e-12, abs_tol=1e-12)
    for scheme, n, t in (
        ("crank-nicolson", 200, 200),
        ("implicit", 200, 200),
        ("explicit", 100, 800),
    ):
        py = PDEEngine(scheme, n, t).price(option, model)  # type: ignore[arg-type]
        cpp = CppPDEEngine(scheme, n, t).price(option, model)  # type: ignore[arg-type]
        # LAPACK's banded solver and the Thomas algorithm differ in the last bits
        assert math.isclose(cpp, py, rel_tol=1e-10, abs_tol=1e-11), scheme


@pytest.mark.parametrize("exercise", [Exercise.EUROPEAN, AM])
def test_lsm_on_the_same_normals_matches_python(exercise: Exercise) -> None:
    from quant_pricing import _cpp
    from quant_pricing.cpp import _spot_args
    from quant_pricing.lsm import LongstaffSchwartzEngine
    from quant_pricing.paths import normals

    option = VanillaOption(OptionKind.PUT, 40.0, 1.0, exercise)
    n, steps, seed = 20_000, 25, 4
    py = LongstaffSchwartzEngine(n, steps, 3, seed).estimate(option, LS)
    cpp = _cpp.lsm_price_from_normals(
        *_spot_args(option, LS), 3, normals(n, steps, seed), normals(n, steps, seed + 1)
    )
    # the regressions are solved differently (NumPy lstsq vs Householder QR)
    assert math.isclose(cpp.value, py.value, rel_tol=1e-9)
    assert math.isclose(cpp.std_error, py.std_error, rel_tol=1e-6)


def test_cpp_american_engines_agree_and_refuse_bachelier() -> None:
    from quant_pricing.cpp import CppBinomialEngine, CppLongstaffSchwartzEngine, CppPDEEngine

    put = VanillaOption(OptionKind.PUT, 40.0, 1.0, AM)
    tree = CppBinomialEngine(5000).price(put, LS)
    assert CppPDEEngine("crank-nicolson", 1600, 1600).price(put, LS) == pytest.approx(
        tree, abs=1e-3
    )
    lsm = CppLongstaffSchwartzEngine(100_000, 50, seed=4).estimate(put, LS)
    assert tree - 0.03 < lsm.value < tree + 3 * lsm.std_error
    with pytest.raises(UnsupportedProductError):
        CppBinomialEngine().price(put, Bachelier(36.0, 0.06, 7.0))
    with pytest.raises(InvalidParameterError):
        CppPDEEngine("explicit", 400, 50).price(VanillaOption(OptionKind.PUT, 40.0, 1.0), LS)


def test_batch_black_scholes_matches_python_and_validates() -> None:
    import numpy as np

    from quant_pricing import _cpp

    strikes = np.linspace(20.0, 300.0, 997)
    m = BlackScholes(100.0, 0.05, 0.3, 0.01)
    for kind, ckind in (
        (OptionKind.CALL, _cpp.OptionKind.CALL),
        (OptionKind.PUT, _cpp.OptionKind.PUT),
    ):
        out = _cpp.black_scholes_prices(ckind, 100.0, strikes, 0.7, 0.05, 0.01, 0.3)
        for k, v in zip(strikes, out, strict=True):
            assert _same(float(v), PY.price(VanillaOption(kind, float(k), 0.7), m))
    with pytest.raises(InvalidParameterError):
        _cpp.black_scholes_prices(
            _cpp.OptionKind.CALL, 100.0, np.array([100.0, -1.0]), 1.0, 0.0, 0.0, 0.2
        )
    with pytest.raises(InvalidVolatilityError):
        _cpp.black_scholes_prices(_cpp.OptionKind.CALL, 100.0, strikes, 1.0, 0.0, 0.0, -0.2)


# --- Heston COS (step 3g) -------------------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        HestonParams(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711),
        HestonParams(v0=0.30, kappa=3.0, theta=0.25, xi=1.8, rho=-0.35),
        HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=-0.5),  # near Black-Scholes
    ],
)
@pytest.mark.parametrize("expiry", [2 / 365, 0.25, 3.0])
def test_cpp_heston_cos_matches_python(params: HestonParams, expiry: float) -> None:
    m = Heston(100.0, 0.02, params)
    k = 100 * np.exp(np.linspace(-1, 1, 9) * np.sqrt(expiry * params.theta + 0.005))
    call = k >= 100
    np.testing.assert_allclose(
        cpp.heston_cos_prices(m, k, expiry, call), cos_prices(m, k, expiry, call), atol=1e-11
    )


def test_cpp_heston_engine_and_errors() -> None:
    m = Heston(100.0, 0.0, HestonParams(0.04, 1.5, 0.06, 0.8, -0.7))
    opt = VanillaOption(OptionKind.PUT, 90.0, 0.5)
    assert cpp.CppHestonCOSEngine().price(opt, m) == pytest.approx(
        HestonCOSEngine().price(opt, m), abs=1e-11
    )
    with pytest.raises(InvalidParameterError):
        cpp.heston_cos_prices(m, [-1.0], 0.5, True)
    with pytest.raises(UnsupportedProductError):
        cpp.CppHestonCOSEngine().price(
            VanillaOption(OptionKind.PUT, 90.0, 0.5, Exercise.AMERICAN), m
        )


@pytest.mark.parametrize("vol", [0.05, 0.01])
def test_pde_grid_widening_matches_python(vol: float) -> None:
    from quant_pricing.cpp import CppPDEEngine
    from quant_pricing.pde import PDEEngine

    model = BlackScholes(36.0, 0.06, vol, 0.01)
    for kind in (OptionKind.CALL, OptionKind.PUT):
        for exercise in (Exercise.EUROPEAN, AM):
            option = VanillaOption(kind, 40.0, 1.0, exercise)
            py = PDEEngine("crank-nicolson", 160, 160).price(option, model)
            cpp = CppPDEEngine("crank-nicolson", 160, 160).price(option, model)
            assert math.isclose(cpp, py, rel_tol=1e-10, abs_tol=1e-11)
    with pytest.raises(InvalidParameterError, match="oscillate"):
        CppPDEEngine("crank-nicolson", 40, 400).price(
            VanillaOption(OptionKind.PUT, 40.0, 1.0), BlackScholes(36.0, 0.06, 0.005)
        )
