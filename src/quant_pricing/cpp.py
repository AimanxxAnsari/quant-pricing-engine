"""C++ engines behind the same interface as the Python ones (ADR-0007).

``CppMonteCarloEngine`` matches ``MonteCarloEngine`` (antithetic and control variate; no Sobol)
but draws its normals with the C++ PCG64 and inverse normal, so its numbers differ from the
Python engine's by Monte Carlo noise. On the same normals the two agree to rounding.

``CppBinomialEngine``, ``CppPDEEngine`` and ``CppLongstaffSchwartzEngine`` take the same settings
as their Python twins; Black-76 is mapped to Black-Scholes on the futures price with q = r, and
Bachelier is refused, as in Python.

``CppAnalyticEngine`` has the same ``price`` and ``greeks`` as ``AnalyticEngine`` but runs in
the compiled core (quant_pricing._cpp). The tests check the two agree to 1e-12, so the Python
code stays the readable reference and the C++ the fast one.

``CppHestonCOSEngine`` and ``heston_cos_prices`` are the twins of ``HestonCOSEngine`` and
``heston.cos_prices``: the same characteristic function, range and choice of terms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from quant_pricing import _cpp
from quant_pricing.analytic import Greeks
from quant_pricing.core import (
    Bachelier,
    Black76,
    BlackScholes,
    Exercise,
    Model,
    OptionKind,
    VanillaOption,
)
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError
from quant_pricing.heston import Heston
from quant_pricing.montecarlo import Estimate, forward_and_vol
from quant_pricing.paths import FloatArray
from quant_pricing.pde import Scheme
from quant_pricing.trees import as_spot_model


def _kind(kind: OptionKind) -> _cpp.OptionKind:
    return _cpp.OptionKind.CALL if kind is OptionKind.CALL else _cpp.OptionKind.PUT


def _greeks(g: _cpp.Greeks) -> Greeks:
    return Greeks(g.price, g.delta, g.gamma, g.vega, g.theta, g.rho)


def _european(option: VanillaOption) -> None:
    if option.exercise is not Exercise.EUROPEAN:
        raise UnsupportedProductError(
            "closed forms price European options only; use a tree, PDE or Longstaff-Schwartz"
        )


@dataclass(frozen=True)
class CppAnalyticEngine:
    """Closed-form European prices and Greeks, computed in C++."""

    def price(self, option: VanillaOption, model: Model) -> float:
        _european(option)
        k, x, t = _kind(option.kind), option.strike, option.expiry
        match model:
            case BlackScholes():
                return _cpp.black_scholes_price(
                    k, model.spot, x, t, model.rate, model.dividend, model.vol
                )
            case Black76():
                return _cpp.black76_price(k, model.forward, x, t, model.rate, model.vol)
            case Bachelier():
                return _cpp.bachelier_price(k, model.forward, x, t, model.rate, model.normal_vol)
        raise UnsupportedProductError(f"no C++ closed form for {type(model).__name__}")

    def greeks(self, option: VanillaOption, model: Model) -> Greeks:
        _european(option)
        k, x, t = _kind(option.kind), option.strike, option.expiry
        match model:
            case BlackScholes():
                return _greeks(
                    _cpp.black_scholes_greeks(
                        k, model.spot, x, t, model.rate, model.dividend, model.vol
                    )
                )
            case Black76():
                return _greeks(_cpp.black76_greeks(k, model.forward, x, t, model.rate, model.vol))
            case Bachelier():
                return _greeks(
                    _cpp.bachelier_greeks(k, model.forward, x, t, model.rate, model.normal_vol)
                )
        raise UnsupportedProductError(f"no C++ closed form for {type(model).__name__}")


def _dynamics(model: Model) -> _cpp.Dynamics:
    return _cpp.Dynamics.NORMAL if isinstance(model, Bachelier) else _cpp.Dynamics.LOGNORMAL


@dataclass(frozen=True)
class CppMonteCarloEngine:
    """European options by Monte Carlo in C++ (seeded PCG64; same answer on every compiler)."""

    n_paths: int = 100_000
    seed: int = 2026
    antithetic: bool = False
    control_variate: bool = False

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise InvalidParameterError("seed must be >= 0")

    def estimate(self, option: VanillaOption, model: Model) -> Estimate:
        _european(option)
        f, vol = forward_and_vol(model, option.expiry)
        e = _cpp.mc_european(
            _kind(option.kind),
            f,
            option.strike,
            option.expiry,
            vol,
            model.discount(option.expiry),
            _dynamics(model),
            self.n_paths,
            self.seed,
            self.antithetic,
            self.control_variate,
        )
        return Estimate(e.value, e.std_error)

    def price(self, option: VanillaOption, model: Model) -> float:
        return self.estimate(option, model).value


_SCHEMES: dict[str, _cpp.Scheme] = {
    "explicit": _cpp.Scheme.EXPLICIT,
    "implicit": _cpp.Scheme.IMPLICIT,
    "crank-nicolson": _cpp.Scheme.CRANK_NICOLSON,
}


def _spot_args(
    option: VanillaOption, model: Model
) -> tuple[_cpp.OptionKind, bool, float, float, float, float, float, float]:
    m = as_spot_model(model)
    american = option.exercise is Exercise.AMERICAN
    return (
        _kind(option.kind),
        american,
        m.spot,
        option.strike,
        option.expiry,
        m.rate,
        m.dividend,
        m.vol,
    )


@dataclass(frozen=True)
class CppBinomialEngine:
    """Cox-Ross-Rubinstein tree in C++."""

    steps: int = 1000

    def price(self, option: VanillaOption, model: Model) -> float:
        return _cpp.binomial_price(*_spot_args(option, model), self.steps)


@dataclass(frozen=True)
class CppPDEEngine:
    """Theta-scheme PDE in C++ (same settings as ``PDEEngine``)."""

    scheme: Scheme = "crank-nicolson"
    space_steps: int = 400
    time_steps: int = 400
    width: float = 6.0
    rannacher_steps: int = 2

    def __post_init__(self) -> None:
        if self.scheme not in _SCHEMES:
            raise InvalidParameterError(f"scheme must be one of {sorted(_SCHEMES)}")

    def price(self, option: VanillaOption, model: Model) -> float:
        return _cpp.pde_price(
            *_spot_args(option, model),
            _SCHEMES[self.scheme],
            self.space_steps,
            self.time_steps,
            self.width,
            self.rannacher_steps,
        )


@dataclass(frozen=True)
class CppLongstaffSchwartzEngine:
    """Longstaff-Schwartz in C++ (seeded PCG64: fitting set seed, pricing set seed + 1)."""

    n_paths: int = 100_000
    steps: int = 50
    degree: int = 3
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise InvalidParameterError("seed must be >= 0")

    def estimate(self, option: VanillaOption, model: Model) -> Estimate:
        e = _cpp.lsm_price(
            *_spot_args(option, model), self.n_paths, self.steps, self.degree, self.seed
        )
        return Estimate(e.value, e.std_error)

    def price(self, option: VanillaOption, model: Model) -> float:
        return self.estimate(option, model).value


def heston_cos_prices(
    model: Heston, strikes: ArrayLike, expiry: float, is_call: ArrayLike, n_terms: int = 0
) -> FloatArray:
    """Many Heston COS prices on one expiry in one C++ call (twin of heston.cos_prices).
    n_terms = 0 chooses the number of terms from the decay of the characteristic function."""
    k = np.atleast_1d(np.asarray(strikes, dtype=float))
    call = np.ascontiguousarray(np.broadcast_to(np.asarray(is_call, dtype=bool), k.shape))
    p = model.params
    out = _cpp.heston_cos_prices(model.forward, model.rate, p.v0, p.kappa, p.theta, p.xi, p.rho,
                                 k, expiry, call, n_terms)  # fmt: skip
    return np.asarray(out, dtype=float)


@dataclass(frozen=True)
class CppHestonCOSEngine:
    """price(option, Heston) by the COS method in C++."""

    def price(self, option: VanillaOption, model: Heston) -> float:
        if not isinstance(model, Heston):
            raise UnsupportedProductError("the Heston engine prices under a Heston model")
        if option.exercise is not Exercise.EUROPEAN:
            raise UnsupportedProductError("the Heston COS engine prices European options")
        if option.expiry == 0:
            return float(option.payoff(np.array([model.forward]))[0])
        return float(heston_cos_prices(model, option.strike, option.expiry, option.sign > 0)[0])
