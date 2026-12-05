"""Monte Carlo pricing of European options, with variance reduction and Monte Carlo Greeks.

A European payoff depends only on the price at expiry, and all three models have an exact
terminal distribution, so one normal per path is enough (no time steps, no bias):

* Black-Scholes / Black-76:  F_T = F exp(-sigma^2 T / 2 + sigma sqrt(T) Z)
* Bachelier:                 F_T = F + sigma_n sqrt(T) Z

price = exp(-r T) mean(payoff(F_T)) (for Black-Scholes the spot at expiry is F_T).

Variance reduction (any combination):

* antithetic: use Z and -Z and average each pair, which cancels the odd part of the payoff;
* control variate: subtract b (X - E[X]) with X = discounted F_T, whose mean is known exactly
  (the discounted forward); b = cov(Y, X) / var(X) is estimated from the same paths;
* Sobol: randomised quasi-Monte Carlo. ``RQMC_REPS`` independent scrambles of a Sobol sequence;
  the spread of their means gives an honest standard error.

The standard error is always computed from independent units (single paths, antithetic pairs,
or scramble means), so it is valid for every combination.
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
    VanillaOption,
)
from quant_pricing.errors import (
    InvalidParameterError,
    UnsupportedProductError,
)
from quant_pricing.paths import FloatArray, normals

RQMC_REPS = 16
CV_MIN_RELATIVE_VAR = 1e-20  # control variance below this share of E[x^2] is rounding


@dataclass(frozen=True)
class Estimate:
    """A Monte Carlo estimate and its standard error."""

    value: float
    std_error: float

    def within(self, target: float, n_se: float = 4.0) -> bool:
        return abs(self.value - target) <= n_se * self.std_error


def forward_and_vol(model: Model, expiry: float) -> tuple[float, float]:
    match model:
        case BlackScholes():
            return model.forward(expiry), model.vol
        case Black76():
            return model.forward, model.vol
        case Bachelier():
            return model.forward, model.normal_vol
    raise UnsupportedProductError(f"no Monte Carlo sampler for {type(model).__name__}")


def terminal(model: Model, expiry: float, z: FloatArray) -> FloatArray:
    """Price at expiry for each standard normal in ``z`` (exact, risk neutral)."""
    f, vol = forward_and_vol(model, expiry)
    std = vol * math.sqrt(expiry)
    if isinstance(model, Bachelier):
        return f + std * z
    return f * np.exp(-0.5 * std**2 + std * z)


@dataclass(frozen=True)
class MonteCarloEngine:
    """European options by Monte Carlo.

    n_paths: payoffs evaluated. With ``antithetic`` it must be even; with ``sobol`` it must be
        ``RQMC_REPS`` times a power of two (times 2 with ``antithetic``).
    seed: the only source of randomness; the same seed always gives the same answer.
    """

    n_paths: int = 100_000
    seed: int = 2026
    antithetic: bool = False
    control_variate: bool = False
    sobol: bool = False

    def __post_init__(self) -> None:
        if self.n_paths < 2:
            raise InvalidParameterError("n_paths must be at least 2")
        per_unit = 2 if self.antithetic else 1
        if self.n_paths % per_unit:
            raise InvalidParameterError("antithetic sampling needs an even number of paths")
        if self.sobol:
            draws, rem = divmod(self.n_paths, RQMC_REPS * per_unit)
            if rem or draws & (draws - 1) or draws < 2:
                raise InvalidParameterError(
                    f"with Sobol, n_paths must be {RQMC_REPS * per_unit} x a power of two >= 2"
                )

    def _normals(self) -> FloatArray:
        """Shape (batches, paths per batch). One batch unless Sobol."""
        half = 2 if self.antithetic else 1
        if self.sobol:
            draws = self.n_paths // (RQMC_REPS * half)
            z = np.stack([normals(draws, 1, self.seed + i, sobol=True)[:, 0]
                          for i in range(RQMC_REPS)])  # fmt: skip
        else:
            z = normals(self.n_paths // half, 1, self.seed)[:, 0][None, :]
        return np.concatenate([z, -z], axis=1) if self.antithetic else z

    def estimate(self, option: VanillaOption, model: Model) -> Estimate:
        if option.exercise is not Exercise.EUROPEAN:
            raise UnsupportedProductError(
                "plain Monte Carlo prices European options; use Longstaff-Schwartz for American"
            )
        t = option.expiry
        d = model.discount(t)
        f, _ = forward_and_vol(model, t)
        if t == 0:
            spot = model.spot if isinstance(model, BlackScholes) else f
            return Estimate(float(option.payoff(spot)), 0.0)
        z = self._normals()
        ft = terminal(model, t, z)
        y = d * option.payoff(ft)
        x = d * ft
        if self.antithetic:  # average each pair into one independent unit
            h = y.shape[1] // 2
            y, x = 0.5 * (y[:, :h] + y[:, h:]), 0.5 * (x[:, :h] + x[:, h:])
        if self.control_variate:
            xc = x - d * f  # E[x] = discounted forward, known exactly
            var = float(np.var(xc))
            # If the control is constant up to rounding (Bachelier with antithetic pairs: each
            # pair's mean is exactly the forward), cov / var divides noise by noise. Skip it.
            if var > CV_MIN_RELATIVE_VAR * float(np.mean(x**2)):
                y = y - float(np.mean((y - y.mean()) * xc) / var) * xc
        units = y.mean(axis=1) if self.sobol else y.ravel()
        return Estimate(float(units.mean()), float(units.std(ddof=1) / math.sqrt(units.size)))

    def price(self, option: VanillaOption, model: Model) -> float:
        return self.estimate(option, model).value

    def greeks(self, option: VanillaOption, model: BlackScholes) -> dict[str, dict[str, Estimate]]:
        """Delta, gamma and vega by the pathwise and likelihood-ratio methods (Black-Scholes).

        Both use the same normals. With S_T = S0 exp((r - q - sigma^2/2) T + sigma sqrt(T) Z):

        * pathwise: differentiate the discounted payoff along each path.
          dS_T/dS0 = S_T / S0 and dS_T/dsigma = S_T (sqrt(T) Z - sigma T); the payoff's
          derivative is s 1{s (S_T - K) > 0}. Gamma has no pathwise estimator (the payoff's
          derivative jumps at the strike).
        * likelihood ratio: keep the payoff, differentiate the density of Z instead:
          delta weight Z / (S0 sigma sqrt T), vega weight (Z^2 - 1) / sigma - Z sqrt T,
          gamma weight ((Z^2 - 1) / (sigma sqrt T) - Z) / (S0^2 sigma sqrt T).
        Works for any payoff, but the weights are noisy, so its errors are larger.
        """
        if not isinstance(model, BlackScholes):
            raise UnsupportedProductError("Monte Carlo Greeks are implemented for Black-Scholes")
        if option.exercise is not Exercise.EUROPEAN or option.expiry <= 0 or model.vol <= 0:
            raise InvalidParameterError("Monte Carlo Greeks need a European option, T > 0, vol > 0")
        t, s0, vol = option.expiry, model.spot, model.vol
        sq = math.sqrt(t)
        z = normals(self.n_paths, 1, self.seed)[:, 0]
        st = terminal(model, t, z)
        d = model.discount(t)
        pay = d * option.payoff(st)
        in_money = d * option.sign * (option.sign * (st - option.strike) > 0)
        samples = {
            "pathwise": {
                "delta": in_money * st / s0,
                "vega": in_money * st * (sq * z - vol * t),
            },
            "likelihood ratio": {
                "delta": pay * z / (s0 * vol * sq),
                "gamma": pay * ((z**2 - 1) / (vol * sq) - z) / (s0**2 * vol * sq),
                "vega": pay * ((z**2 - 1) / vol - z * sq),
            },
        }
        return {
            method: {
                g: Estimate(float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size)))
                for g, v in est.items()
            }
            for method, est in samples.items()
        }
