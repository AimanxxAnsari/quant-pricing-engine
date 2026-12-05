"""Longstaff-Schwartz (2001): American options by Monte Carlo with regression.

Exercise is allowed on ``steps`` equally spaced dates. Going backwards in time, on each date:

1. take the paths where exercising now pays something (only they face a decision);
2. regress the discounted cash flow they will receive if they hold on (from the later dates)
   on polynomials of the current price: that is the estimated continuation value;
3. exercise where the exercise value beats the estimate; those paths' cash flow becomes the
   exercise value now.

The regression is fitted on one set of paths and the resulting exercise rule is applied to a
second, independent set (``seed + 1``). A rule estimated from noisy data can only be worse than
the optimal one, so the price on fresh paths is biased low, never high; pricing on the fitting
paths would mix in an upward bias from fitting the noise. The standard error is that of the
second set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from quant_pricing.core import Exercise, Model, VanillaOption
from quant_pricing.errors import InvalidParameterError
from quant_pricing.montecarlo import Estimate
from quant_pricing.paths import FloatArray, gbm_paths, normals
from quant_pricing.trees import as_spot_model


@dataclass(frozen=True)
class LongstaffSchwartzEngine:
    """n_paths per set (fitting and pricing); steps: exercise dates; degree: polynomial order."""

    n_paths: int = 100_000
    steps: int = 50
    degree: int = 3
    seed: int = 2026

    def __post_init__(self) -> None:
        if self.n_paths < 100 or self.steps < 1 or not 1 <= self.degree <= 8:
            raise InvalidParameterError("need n_paths >= 100, steps >= 1, 1 <= degree <= 8")

    def _paths(self, option: VanillaOption, model: Model, seed: int) -> FloatArray:
        m = as_spot_model(model)
        z = normals(self.n_paths, self.steps, seed)
        return gbm_paths(m, option.expiry, self.steps, z, "exact")

    def _rule(self, option: VanillaOption, model: Model) -> list[FloatArray | None]:
        """Regression coefficients per exercise date (None where no path is in the money)."""
        s = self._paths(option, model, self.seed)
        disc = math.exp(-as_spot_model(model).rate * option.expiry / self.steps)
        cash = option.payoff(s[:, -1])
        coefs: list[FloatArray | None] = [None] * self.steps
        k = option.strike
        for i in range(self.steps - 1, 0, -1):
            cash = cash * disc
            exercise = option.payoff(s[:, i])
            itm = exercise > 0
            if itm.sum() <= self.degree + 1:
                continue
            # prices scaled by the strike keep the polynomial well conditioned
            beta = np.polynomial.polynomial.polyfit(s[itm, i] / k, cash[itm], self.degree)
            coefs[i] = beta
            cont = np.polynomial.polynomial.polyval(s[itm, i] / k, beta)
            stop = np.zeros_like(itm)
            stop[itm] = exercise[itm] > cont
            cash = np.where(stop, exercise, cash)
        return coefs

    def estimate(self, option: VanillaOption, model: Model) -> Estimate:
        if option.expiry == 0:
            return Estimate(float(option.payoff(as_spot_model(model).spot)), 0.0)
        coefs = self._rule(option, model) if option.exercise is Exercise.AMERICAN else None
        s = self._paths(option, model, self.seed + 1)
        disc = math.exp(-as_spot_model(model).rate * option.expiry / self.steps)
        cash = option.payoff(s[:, -1])
        for i in range(self.steps - 1, 0, -1):
            cash = cash * disc
            beta = coefs[i] if coefs is not None else None
            if beta is None:
                continue
            exercise = option.payoff(s[:, i])
            cont = np.polynomial.polynomial.polyval(s[:, i] / option.strike, beta)
            cash = np.where((exercise > 0) & (exercise > cont), exercise, cash)
        values = cash * disc  # from the first exercise date back to today
        # exercising today (time 0) is also allowed for an American option
        if option.exercise is Exercise.AMERICAN:
            now = float(option.payoff(s[0, 0]))
            if now > values.mean():
                return Estimate(now, 0.0)
        return Estimate(float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size)))

    def price(self, option: VanillaOption, model: Model) -> float:
        return self.estimate(option, model).value
