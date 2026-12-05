"""The three building blocks every pricer shares: instruments, models and engines (ADR-0002).

* An **instrument** says what is being priced: payoff and exercise style. It knows nothing
  about how prices move.
* A **model** says how the underlying moves: its parameters and nothing else.
* An **engine** is a method (closed form, tree, PDE, Monte Carlo). Every engine has
  ``price(instrument, model)``, so the same option can be priced by every method and the
  answers compared.

Units and conventions (see docs/design/conventions.md):

* time in years; rates and dividend yields continuously compounded, annualised;
* lognormal volatility annualised (0.2 = 20% a year); Bachelier volatility in price units per
  square root of a year;
* prices in the currency of the underlying, for one unit of the underlying.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quant_pricing.errors import InvalidParameterError, InvalidVolatilityError


class OptionKind(StrEnum):
    CALL = "call"
    PUT = "put"


class Exercise(StrEnum):
    EUROPEAN = "european"  # only at expiry
    AMERICAN = "american"  # at any time up to expiry


def _finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise InvalidParameterError(f"{name} must be a finite number, got {value}")


def _positive(name: str, value: float) -> None:
    _finite(name, value)
    if value <= 0:
        raise InvalidParameterError(f"{name} must be positive, got {value}")


def _volatility(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise InvalidVolatilityError(f"{name} must be finite and >= 0, got {value}")


# ---------------------------------------------------------------- instruments


@dataclass(frozen=True)
class VanillaOption:
    """A call or put on one unit of the underlying.

    strike: in price units (may be zero or negative only for normal-model underlyings such as
        spreads; lognormal models reject it).
    expiry: years from today; 0 means it expires now and is worth its intrinsic value.
    """

    kind: OptionKind
    strike: float
    expiry: float
    exercise: Exercise = Exercise.EUROPEAN

    def __post_init__(self) -> None:
        if not isinstance(self.kind, OptionKind):
            raise InvalidParameterError(f"kind must be an OptionKind, got {self.kind!r}")
        if not isinstance(self.exercise, Exercise):
            raise InvalidParameterError(f"exercise must be an Exercise, got {self.exercise!r}")
        _finite("strike", self.strike)
        _finite("expiry", self.expiry)
        if self.expiry < 0:
            raise InvalidParameterError(f"expiry must be >= 0 years, got {self.expiry}")

    @property
    def sign(self) -> int:
        """+1 for a call, -1 for a put: payoff = max(sign * (S - K), 0)."""
        return 1 if self.kind is OptionKind.CALL else -1

    def payoff(self, underlying: ArrayLike) -> NDArray[np.float64]:
        """Exercise value for each underlying price."""
        s = np.asarray(underlying, dtype=float)
        return np.maximum(self.sign * (s - self.strike), 0.0)


# ---------------------------------------------------------------- models


@dataclass(frozen=True)
class BlackScholes:
    """Geometric Brownian motion for a spot price: dS = (r - q) S dt + sigma S dW (risk neutral).

    spot > 0; rate r and dividend yield q continuously compounded; vol sigma >= 0.
    """

    spot: float
    rate: float
    vol: float
    dividend: float = 0.0

    def __post_init__(self) -> None:
        _positive("spot", self.spot)
        _finite("rate", self.rate)
        _finite("dividend", self.dividend)
        _volatility("vol", self.vol)

    def forward(self, t: float) -> float:
        """Forward price for delivery in ``t`` years: S exp((r - q) t)."""
        return self.spot * math.exp((self.rate - self.dividend) * t)

    def discount(self, t: float) -> float:
        return math.exp(-self.rate * t)


@dataclass(frozen=True)
class Black76:
    """Lognormal forward (futures) price: dF = sigma F dW under the forward measure.

    forward > 0 for the option's expiry; rate r discounts the payoff; vol sigma >= 0.
    """

    forward: float
    rate: float
    vol: float

    def __post_init__(self) -> None:
        _positive("forward", self.forward)
        _finite("rate", self.rate)
        _volatility("vol", self.vol)

    def discount(self, t: float) -> float:
        return math.exp(-self.rate * t)


@dataclass(frozen=True)
class Bachelier:
    """Normal forward price: dF = sigma_n dW. The forward can go negative.

    normal_vol is in price units per square root of a year (for example 8.0 for a forward of
    around 70 means a one-year standard deviation of 8 price units).
    """

    forward: float
    rate: float
    normal_vol: float

    def __post_init__(self) -> None:
        _finite("forward", self.forward)
        _finite("rate", self.rate)
        _volatility("normal_vol", self.normal_vol)

    def discount(self, t: float) -> float:
        return math.exp(-self.rate * t)


Model = BlackScholes | Black76 | Bachelier


# ---------------------------------------------------------------- engines


class PricingEngine(Protocol):
    """A pricing method. Raises ``UnsupportedProductError`` for combinations it cannot price."""

    def price(self, option: VanillaOption, model: Model) -> float: ...
