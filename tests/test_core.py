"""Instruments and models: validation at the boundary, payoffs, forwards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing import Bachelier, Black76, BlackScholes, Exercise, OptionKind, VanillaOption
from quant_pricing.errors import (
    ConvergenceError,
    InvalidParameterError,
    InvalidVolatilityError,
    PricingError,
    PricingInputError,
    UnsupportedProductError,
)


def test_payoffs() -> None:
    call = VanillaOption(OptionKind.CALL, 100.0, 1.0)
    put = VanillaOption(OptionKind.PUT, 100.0, 1.0)
    s = np.array([80.0, 100.0, 120.0])
    assert call.payoff(s).tolist() == [0.0, 0.0, 20.0]
    assert put.payoff(s).tolist() == [20.0, 0.0, 0.0]
    # call minus put is the forward payoff S - K: the root of put-call parity
    assert np.allclose(call.payoff(s) - put.payoff(s), s - 100.0)


def test_defaults_and_signs() -> None:
    opt = VanillaOption(OptionKind.PUT, 40.0, 1.0)
    assert opt.exercise is Exercise.EUROPEAN and opt.sign == -1
    assert VanillaOption(OptionKind.CALL, 40.0, 0.0).sign == 1  # expiry 0 is allowed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "call", "strike": 1.0, "expiry": 1.0},
        {"kind": OptionKind.CALL, "strike": math.nan, "expiry": 1.0},
        {"kind": OptionKind.CALL, "strike": 1.0, "expiry": -0.1},
        {"kind": OptionKind.CALL, "strike": 1.0, "expiry": math.inf},
        {"kind": OptionKind.CALL, "strike": 1.0, "expiry": 1.0, "exercise": "american"},
    ],
)
def test_bad_options_fail(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidParameterError):
        VanillaOption(**kwargs)  # type: ignore[arg-type]


def test_black_scholes_forward_and_discount() -> None:
    m = BlackScholes(spot=100.0, rate=0.05, vol=0.2, dividend=0.02)
    assert m.forward(2.0) == pytest.approx(100.0 * math.exp(0.06))
    assert m.discount(2.0) == pytest.approx(math.exp(-0.1))
    assert BlackScholes(100.0, 0.05, 0.0).vol == 0.0  # zero vol is a valid edge case


@pytest.mark.parametrize("vol", [-0.1, math.nan, math.inf])
def test_bad_volatility_fails_with_its_own_error(vol: float) -> None:
    for build in (
        lambda: BlackScholes(100.0, 0.0, vol),
        lambda: Black76(100.0, 0.0, vol),
        lambda: Bachelier(100.0, 0.0, vol),
    ):
        with pytest.raises(InvalidVolatilityError):
            build()


def test_lognormal_models_need_positive_prices_but_bachelier_does_not() -> None:
    with pytest.raises(InvalidParameterError):
        BlackScholes(0.0, 0.0, 0.2)
    with pytest.raises(InvalidParameterError):
        Black76(-5.0, 0.0, 0.2)
    assert Bachelier(-37.6, 0.0, 30.0).forward == -37.6  # WTI on 20 April 2020


def test_error_family_also_matches_builtins() -> None:
    assert issubclass(InvalidVolatilityError, PricingInputError)
    assert issubclass(PricingInputError, ValueError)
    assert issubclass(UnsupportedProductError, NotImplementedError)
    assert issubclass(ConvergenceError, ArithmeticError)
    for cls in (PricingInputError, UnsupportedProductError, ConvergenceError):
        assert issubclass(cls, PricingError)
