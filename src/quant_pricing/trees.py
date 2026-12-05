"""Cox-Ross-Rubinstein binomial tree for European and American options.

Each step of length dt the price moves up by u = exp(sigma sqrt(dt)) or down by d = 1 / u, with
risk-neutral probability p = (exp((r - q) dt) - d) / (u - d). Work backwards from expiry:

    V_i = exp(-r dt) (p V_up + (1 - p) V_down)            European
    V_i = max(that, exercise value at node i)              American

The tree's error is of order 1/N, but it oscillates as N changes because the strike
falls in a different place relative to the nodes each time (see the README chart).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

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
from quant_pricing.paths import FloatArray


def as_spot_model(model: Model) -> BlackScholes:
    """Black-76 is Black-Scholes on the futures price with the dividend yield equal to r."""
    match model:
        case BlackScholes():
            return model
        case Black76():
            return BlackScholes(
                spot=model.forward, rate=model.rate, vol=model.vol, dividend=model.rate
            )
        case Bachelier():
            raise UnsupportedProductError("trees, PDEs and Longstaff-Schwartz here are lognormal")
    raise UnsupportedProductError(f"unknown model {type(model).__name__}")


@dataclass(frozen=True)
class BinomialEngine:
    """CRR tree with ``steps`` time steps (cost grows like steps^2)."""

    steps: int = 1000

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise InvalidParameterError("a tree needs at least one step")

    def price(self, option: VanillaOption, model: Model) -> float:
        m = as_spot_model(model)
        if option.expiry == 0:
            return float(option.payoff(m.spot))
        return self._roll_back(option, m)[0]

    def exercise_boundary(
        self, option: VanillaOption, model: Model
    ) -> tuple[FloatArray, FloatArray]:
        """Times (years from today) and the critical price at each step of an American put.

        At each step the boundary is the highest node where exercising beats holding: below it
        the put should be exercised. NaN where no node is exercised. Calls are not supported
        (without dividends an American call is never exercised early).
        """
        if option.exercise is not Exercise.AMERICAN or option.kind is not OptionKind.PUT:
            raise UnsupportedProductError("the exercise boundary is computed for American puts")
        if option.expiry <= 0:
            raise InvalidParameterError("the boundary needs expiry > 0")
        _, boundary = self._roll_back(option, as_spot_model(model))
        return np.arange(self.steps) * option.expiry / self.steps, boundary

    def _roll_back(self, option: VanillaOption, m: BlackScholes) -> tuple[float, FloatArray]:
        """Backward induction. Returns today's value and, per step, the highest node where
        early exercise is optimal (NaN if none)."""
        if m.vol == 0:
            raise InvalidParameterError("a CRR tree needs volatility > 0 (u = d otherwise)")
        n = self.steps
        dt = option.expiry / n
        u = math.exp(m.vol * math.sqrt(dt))
        d = 1.0 / u
        p = (math.exp((m.rate - m.dividend) * dt) - d) / (u - d)
        if not 0.0 < p < 1.0:
            raise InvalidParameterError(
                f"risk-neutral probability {p:.4f} is outside (0, 1); use more steps"
            )
        disc = math.exp(-m.rate * dt)
        # prices at expiry, from the lowest node (all down moves) to the highest
        s = m.spot * u ** np.arange(-n, n + 1, 2, dtype=float)
        v = option.payoff(s)
        american = option.exercise is Exercise.AMERICAN
        boundary = np.full(n, np.nan)
        for step in range(n - 1, -1, -1):
            s = s[:-1] * u  # the same nodes one step earlier
            v = disc * (p * v[1:] + (1.0 - p) * v[:-1])
            if american:
                exercise = option.payoff(s)
                stop = (exercise > v) & (exercise > 0)
                if stop.any():
                    boundary[step] = s[stop].max()
                v = np.maximum(v, exercise)
        return float(v[0]), boundary
